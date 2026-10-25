"""★ THIS IS THE ONLY FILE YOU NEED TO EDIT. ★

`predict(event)` is called once per competition event, after the webhook has
already been verified for you. Return one prediction per focal asset. Everything
else in this repo (webhook verification, dedupe, submission) is plumbing.

Pipeline: Claude LLM prediction → Ridge post-processing with structured features
(preview scenarios, option-implied stats, pre-event stock returns, prior-quarter
CAR1). The Ridge model is trained on Q3 2026 archive data and loaded from
`analysis/out/ridge_model.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import anthropic
import httpx

from explaining_markets.config import anthropic_model

_anthropic: anthropic.Anthropic | None = None
_anthropic_warned = False

SUMMARY_TIMEOUT_SECONDS = 15.0
LLM_TIMEOUT_SECONDS = 120.0
LLM_MAX_RETRIES = 1

# Ridge model weights, loaded once
_MODEL: dict | None = None
_MODEL_PATH_LOCAL = Path(__file__).resolve().parent / "analysis" / "out" / "ridge_model.json"
_MODEL_PATH_MODAL = Path("/root/analysis/out/ridge_model.json")


def _load_model() -> dict:
    global _MODEL
    if _MODEL is None:
        path = _MODEL_PATH_LOCAL if _MODEL_PATH_LOCAL.exists() else _MODEL_PATH_MODAL
        with open(path) as f:
            _MODEL = json.load(f)
    return _MODEL


# ---------------------------------------------------------------------------
# Feature extraction (mirrors analysis/car1_model.py, adapted for real-time)
# ---------------------------------------------------------------------------

_SIGN = r"[+\-−–—]"


def _parse_scenarios(preview: str) -> list[dict] | None:
    scenarios = []
    for line in preview.split("\n"):
        label_m = re.search(
            r"\*{0,2}\s*(bull|base|bear)\s*\*{0,2}\s*\(?~?(\d{1,3})\s*%\)?",
            line, re.IGNORECASE,
        )
        if not label_m:
            continue
        label = label_m.group(1).lower()
        prob = float(label_m.group(2)) / 100.0
        after_label = line[label_m.end():]
        pcts = list(re.finditer(rf"({_SIGN})\s*(\d+(?:\.\d+)?)\s*%", after_label))
        reaction = None
        if pcts:
            if len(pcts) >= 2:
                gap = after_label[pcts[-2].end():pcts[-1].start()]
                if "to" in gap.lower():
                    vals = []
                    for m in pcts[-2:]:
                        v = float(m.group(2)) / 100.0
                        if m.group(1) != "+":
                            v = -v
                        vals.append(v)
                    reaction = sum(vals) / 2.0
            if reaction is None:
                last = pcts[-1]
                v = float(last.group(2)) / 100.0
                if last.group(1) != "+":
                    v = -v
                reaction = v
        scenarios.append({"scenario": label, "probability": prob, "reaction": reaction})
    return scenarios if scenarios else None


def _get_stat(stats: dict | None, key: str) -> float | None:
    if not isinstance(stats, dict):
        return None
    block = stats.get(key)
    if isinstance(block, dict) and block.get("status") == "ok" and block.get("value") is not None:
        v = block["value"]
        if isinstance(v, (int, float)) and math.isfinite(v):
            return float(v)
    return None


def _parse_52wk_range(text: str) -> tuple[float, float] | None:
    clean = re.sub(r"\*+", "", text)
    for ch in "–—‑‒―":
        clean = clean.replace(ch, "-")
    m = re.search(
        r"52.w(?:ee)?k\s+range[:\s]*(?:of\s+)?"
        r"\$?([\d,]+\.?\d*)\s*-+\s*\$?([\d,]+\.?\d*)",
        clean, re.IGNORECASE,
    )
    if not m:
        m = re.search(
            r"52.w(?:ee)?k\s+range\s*\|\s*\$?([\d,]+\.?\d*)\s*-+\s*\$?([\d,]+\.?\d*)",
            clean, re.IGNORECASE,
        )
    if m:
        lo = float(m.group(1).replace(",", ""))
        hi = float(m.group(2).replace(",", ""))
        if hi > lo > 0:
            return lo, hi
    return None


def _parse_stock_price(text: str) -> float | None:
    clean = re.sub(r"\*+", "", text)
    for ch in "–—‑‒―":
        clean = clean.replace(ch, "-")
    patterns = [
        r"(?:Last|closing|current|recent)\s+price[:\s]*~?\$?([\d,]+\.?\d+)",
        r"\bPrice(?:/valuation)?[:\s]+\$?([\d,]+\.?\d+)",
        r"\bStock[:\s]+\$?([\d,]+\.?\d+)\s+close",
        r"close[ds]?\s+at\s+\$?([\d,]+\.?\d+)",
        r"\$([\d,]+\.?\d+)\s+(?:at\s+(?:the\s+)?)?close",
        r"(?:trading|priced|trades?)\s+at\s+\$?([\d,]+\.?\d+)",
        r"close\s*\([^)]+\)[:\s]+\$?([\d,]+\.?\d+)",
        r"close\)[:\s]+\$?([\d,]+\.?\d+)",
        r"\$([\d,]+\.?\d+)\s*\(close",
        r"\bsetup\b[^.]*?close[^.]*?\$([\d,]+\.?\d+)",
    ]
    for pat in patterns:
        m = re.search(pat, clean, re.IGNORECASE)
        if m:
            price = float(m.group(1).replace(",", ""))
            if 0.5 < price < 5000:
                return price
    return None


def _parse_ytd_return(text: str) -> float | None:
    clean = re.sub(r"\*+", "", text)
    m = re.search(r"([+-]?\d+\.?\d*)\s*%\s*YTD", clean, re.IGNORECASE)
    if not m:
        m = re.search(r"YTD[:\s]+([+-]?\d+\.?\d*)\s*%", clean, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _fetch_pre_event_returns(ticker: str, cutoff_date) -> dict[str, float | None]:
    """Fetch ret_1d and ret_5d from yfinance, using data up to cutoff_date."""
    try:
        import yfinance as yf
    except ImportError:
        return {"ret_1d": None, "ret_5d": None}

    try:
        start = cutoff_date - timedelta(days=20)
        t = yf.Ticker(ticker)
        hist = t.history(start=str(start), end=str(cutoff_date + timedelta(days=1)),
                         auto_adjust=True)
        if hist.empty:
            return {"ret_1d": None, "ret_5d": None}

        closes = hist["Close"].dropna()
        before = closes[closes.index.date <= cutoff_date]
        if len(before) < 2:
            return {"ret_1d": None, "ret_5d": None}

        pre_close = before.iloc[-1]
        ret_1d = (pre_close - before.iloc[-2]) / before.iloc[-2] if len(before) >= 2 else None
        ret_5d = (pre_close - before.iloc[-6]) / before.iloc[-6] if len(before) >= 6 else None
        return {"ret_1d": ret_1d, "ret_5d": ret_5d}
    except Exception as e:
        print(f"[WARN] yfinance fetch failed for {ticker}: {e}")
        return {"ret_1d": None, "ret_5d": None}


def _extract_features(bundle: dict, ticker: str, event_datetime_str: str | None) -> dict:
    """Extract structured features from the event bundle for Ridge post-processing."""
    items = bundle.get("items", [])
    by_id = {i.get("id"): i for i in items if isinstance(i, dict)}

    # Option-implied stats
    stats = (by_id.get("option-implied-stats") or {}).get("content")
    implied_move = _get_stat(stats, "implied_absolute_earnings_move")
    implied_vol = _get_stat(stats, "implied_earnings_volatility")
    skew = _get_stat(stats, "skew_25_delta")

    # Preview / scenario features
    preview_raw = (by_id.get("earnings-preview") or {}).get("content", "")
    preview_text = preview_raw if isinstance(preview_raw, str) else ""
    has_preview = len(preview_text) > 100

    scenarios = _parse_scenarios(preview_text) if has_preview else None
    preview_sentiment = 0
    bull_prob = bear_prob = None
    bull_reaction = bear_reaction = None
    expected_reaction = None
    preview_mixed = 0

    if scenarios:
        by_label = {}
        for s in scenarios:
            by_label[s["scenario"]] = s["probability"]
        bull = by_label.get("bull", 0)
        bear = by_label.get("bear", 0)
        if bull > bear + 0.1:
            preview_sentiment = 1
        elif bear > bull + 0.1:
            preview_sentiment = -1

        weighted_sum = 0.0
        weight_total = 0.0
        for s in scenarios:
            if s["scenario"] == "bull":
                bull_prob = s["probability"]
                if s["reaction"] is not None:
                    bull_reaction = s["reaction"]
            elif s["scenario"] == "bear":
                bear_prob = s["probability"]
                if s["reaction"] is not None:
                    bear_reaction = s["reaction"]
            if s["reaction"] is not None:
                weighted_sum += s["probability"] * s["reaction"]
                weight_total += s["probability"]
        if weight_total > 0:
            expected_reaction = weighted_sum / weight_total
        if bull_prob is not None and bear_prob is not None:
            preview_mixed = int(abs(bull_prob - bear_prob) < 0.01)

    reaction_asymmetry = None
    if bull_reaction is not None and bear_reaction is not None:
        reaction_asymmetry = abs(bull_reaction) - abs(bear_reaction)

    # Pre-event return proxies from preview text
    price_in_52wk = None
    near_52wk_high = None
    ytd_return = None
    if has_preview:
        range_52wk = _parse_52wk_range(preview_text)
        stock_price = _parse_stock_price(preview_text)
        ytd_return = _parse_ytd_return(preview_text)

        if range_52wk and stock_price:
            lo, hi = range_52wk
            if hi > lo and lo <= stock_price <= hi * 1.1:
                price_in_52wk = (stock_price - lo) / (hi - lo)
            near_52wk_high = int(stock_price >= hi * 0.9)

    # Pre-event stock returns from yfinance
    ret_1d = None
    ret_5d = None
    if event_datetime_str:
        try:
            event_dt = datetime.fromisoformat(event_datetime_str.replace("Z", "+00:00"))
            cutoff_date = (event_dt - timedelta(hours=4)).date()
            returns = _fetch_pre_event_returns(ticker, cutoff_date)
            ret_1d = returns["ret_1d"]
            ret_5d = returns["ret_5d"]
        except Exception as e:
            print(f"[WARN] pre-event return extraction failed: {e}")

    # Prior-quarter CAR1
    model = _load_model()
    prev_car1 = model.get("prev_car1", {})
    # prev_car1_q2 slot = most recent prior quarter (Q3 for Q4 deployment)
    prev_car1_q2 = prev_car1.get("2026Q3", {}).get(ticker)
    # prev_car1_q1 slot = two quarters back (Q2 for Q4 deployment)
    prev_car1_q1 = prev_car1.get("2026Q2", {}).get(ticker)

    return {
        "has_preview": int(has_preview),
        "preview_sentiment": preview_sentiment,
        "preview_bull_prob": bull_prob,
        "preview_bear_prob": bear_prob,
        "preview_bull_reaction": bull_reaction,
        "preview_bear_reaction": bear_reaction,
        "preview_expected_reaction": expected_reaction,
        "preview_mixed": preview_mixed,
        "reaction_asymmetry": reaction_asymmetry,
        "implied_move": implied_move,
        "implied_vol": implied_vol,
        "implied_move_pct": None,  # needs cross-sectional ranking; use median
        "skew_25d": skew,
        "skew_bearish": int(skew < 0) if skew is not None else None,
        "surprise_pct": None,  # not available at prediction time
        "surprise_vs_implied": None,  # not available at prediction time
        "price_in_52wk": price_in_52wk,
        "near_52wk_high": near_52wk_high,
        "ytd_return": ytd_return,
        "ret_1d": ret_1d,
        "ret_5d": ret_5d,
        "prev_car1_q2": prev_car1_q2,
        "prev_car1_q1": prev_car1_q1,
    }


def _postprocess(llm_pred: float, features: dict) -> float:
    """Apply Ridge post-processing to the LLM prediction."""
    model = _load_model()
    feat_names = model["features"]
    coefs = model["coefficients"]
    medians = model["medians"]
    intercept = model["intercept"]

    features["deepseek_pred"] = llm_pred

    result = intercept
    for feat in feat_names:
        raw = features.get(feat)
        val = float(raw) if raw is not None and math.isfinite(float(raw)) else medians.get(feat, 0.0)
        result += coefs[feat] * val

    return min(1.0, max(0.0, result))


# ---------------------------------------------------------------------------
# Event materials formatting (unchanged)
# ---------------------------------------------------------------------------

FACTS_ID = "earnings-call-facts"
PREVIEW_ID = "earnings-preview"
OPTION_STATS_ID = "option-implied-stats"

PREVIEW_MAX_CHARS = 8000
OTHER_ITEM_MAX_CHARS = 2000

TEST_BUNDLE = {
    "items": [
        {
            "id": FACTS_ID,
            "kind": "facts",
            "content": [
                "Revenue rose 12% year over year, ahead of the company's own guidance.",
                "EPS of $1.31 versus a consensus estimate of $1.20.",
                "Full-year revenue guidance was raised by 3% at the midpoint.",
                "Gross margin contracted 80 basis points on higher input costs.",
            ],
        },
        {
            "id": OPTION_STATS_ID,
            "kind": "stats",
            "content": {
                "implied_earnings_volatility": {"value": 0.0847, "status": "ok"},
                "implied_absolute_earnings_move": {"value": 0.0676, "status": "ok"},
                "skew_25_delta": {"value": -0.0412, "status": "ok"},
            },
        },
    ],
}


def _percent(block: object) -> str | None:
    if not isinstance(block, dict) or block.get("status") != "ok":
        return None
    value = block.get("value")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return f"{value * 100:+.1f}" if value < 0 else f"{value * 100:.1f}"


def _format_option_stats(stats: dict) -> str | None:
    volatility = _percent(stats.get("implied_earnings_volatility"))
    if volatility is None:
        return None
    lines = [
        f"- Implied earnings volatility: {volatility}% (the standard deviation of the "
        "stock's move on this release that option prices imply)",
    ]
    move = _percent(stats.get("implied_absolute_earnings_move"))
    if move is not None:
        lines.append(
            f"- Implied absolute move: {move}% (the size of move options price in; "
            "it says nothing about direction)"
        )
    skew = _percent(stats.get("skew_25_delta"))
    if skew is not None:
        lines.append(
            f"- 25-delta skew: {skew} volatility points (call minus put implied "
            "volatility; negative means downside protection is priced richer)"
        )
    else:
        lines.append("- 25-delta skew: unavailable (options too thinly traded)")
    as_of = stats.get("as_of")
    header = "Option-market expectations, measured before the release"
    if isinstance(as_of, str) and as_of:
        header += f" (as of {as_of})"
    return header + ":\n" + "\n".join(lines)


def format_materials(bundle: object) -> str:
    if not isinstance(bundle, dict):
        return ""
    raw_items = bundle.get("items")
    items = [i for i in raw_items if isinstance(i, dict)] if isinstance(raw_items, list) else []
    by_id = {i.get("id"): i for i in items}
    sections: list[str] = []

    facts = (by_id.get(FACTS_ID) or {}).get("content")
    if isinstance(facts, list) and facts:
        sections.append(
            "Facts from the earnings call:\n"
            + "\n".join(f"{n}. {fact}" for n, fact in enumerate(facts, start=1))
        )

    stats = (by_id.get(OPTION_STATS_ID) or {}).get("content")
    if isinstance(stats, dict):
        formatted = _format_option_stats(stats)
        if formatted:
            sections.append(formatted)

    for item in items:
        if item.get("id") in (FACTS_ID, PREVIEW_ID, OPTION_STATS_ID):
            continue
        content = item.get("content")
        if isinstance(content, list) and all(isinstance(c, str) for c in content):
            content = "\n".join(content)
        if isinstance(content, str) and content.strip():
            label = item.get("id") or item.get("kind") or "item"
            sections.append(f"Additional material ({label}):\n{content[:OTHER_ITEM_MAX_CHARS]}")

    preview = (by_id.get(PREVIEW_ID) or {}).get("content")
    if isinstance(preview, str) and preview.strip():
        text = preview[:PREVIEW_MAX_CHARS]
        if len(preview) > PREVIEW_MAX_CHARS:
            text += "\n[preview truncated]"
        sections.append(
            "Research note written BEFORE the release (expectations, not results):\n" + text
        )

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

PREDICTION_SCHEMA = {
    "type": "object",
    "properties": {
        "predicted_percentile": {
            "type": "number",
            "description": "Percentile in [0, 1], with at least two decimal places.",
        },
    },
    "required": ["predicted_percentile"],
    "additionalProperties": False,
}

PROMPT_VERSION = "v4-ridge-postprocess"

SYSTEM_PROMPT = """\
You are a senior equity analyst predicting how a stock will react to an event.

Predict a single percentile in [0, 1] for how the focal asset's next-day
abnormal return will rank across all of the quarter's event outcomes:
0 = the quarter's most negative reaction, 0.50 = median, 1 = its most positive.
The relevant return is the *unexpected*, market-adjusted return — a
great-but-fully-priced-in beat is not a top-decile event.

Using option-market data:
- The implied absolute move is the market's best estimate of how much the stock
  will move on this earnings release. Use it as your yardstick: a result that
  surprises by MORE than the implied move deserves an extreme percentile (near 0
  or 1); a result within the implied move is partly priced in and stays closer
  to 0.50.
- The 25-delta skew tells you where the smart money leans. Negative skew means
  the options market prices more downside risk (puts are richer); positive skew
  means more upside expectation. Use this as a tiebreaker: if results are
  ambiguous, lean in the direction the skew points away from (contrarian signal
  — negative skew + solid results = the market was too worried = upside).

Ranking discipline:
- Your answer ranks this event against all of the quarter's events, so use the
  full 0-1 range: an event you expect to be among the quarter's worst reactions
  belongs near 0, one among its best near 1.
- Avoid round or repeated values (0.50, 0.25, 0.70, ...); choose the value that
  places this event precisely among the others.
- Answer with at least two decimal places (for example 0.37 or 0.814).
"""


def _ask_llm(*, summary: dict, ticker: str, event_type: str, event_id: str | None = None) -> float:
    global _anthropic, _anthropic_warned
    if not os.environ.get("ANTHROPIC_API_KEY"):
        if not _anthropic_warned:
            print(
                "[WARN] ANTHROPIC_API_KEY not set — submitting 0.5 placeholder. "
                "Set the key (or edit predict.py) for real predictions."
            )
            _anthropic_warned = True
        return 0.5
    if _anthropic is None:
        workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        _anthropic = anthropic.Anthropic(
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
            default_headers={"anthropic-workspace-id": workspace_id} if workspace_id else None,
        )

    materials = format_materials(summary)
    if not materials:
        materials = json.dumps(summary)[:PREVIEW_MAX_CHARS]

    user_prompt = (
        f"Event type: {event_type}\n"
        f"Ticker: {ticker}\n\n"
        f"{materials}\n\n"
        "ANALYSIS FRAMEWORK:\n"
        "Compare the actual earnings results against the preview's expectations:\n"
        "1. Identify the key quantitative benchmarks from the preview (consensus EPS,\n"
        "   revenue estimates, guidance ranges, bull/base/bear scenario thresholds).\n"
        "2. For each benchmark, determine if the actual result was a strong beat, beat,\n"
        "   inline, miss, or strong miss.\n"
        "3. Assess guidance changes vs the prior trajectory.\n"
        "4. Note any qualitative surprises NOT anticipated by the preview.\n"
        "5. The stock's next-day reaction is driven by the GAP between what was expected\n"
        "   (the preview) and what was delivered (the facts). A strong result that was\n"
        "   already expected moves the stock less than a modest result that was unexpected.\n\n"
        f"Predict the next-day unexpected-return percentile for {ticker}."
    )

    model = anthropic_model()
    request_id = None
    try:
        resp = _anthropic.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
            output_config={"format": {"type": "json_schema", "schema": PREDICTION_SCHEMA}},
        )
        request_id = resp._request_id
        percentile = _parse_percentile(resp)
        outcome = "ok" if percentile is not None else f"unusable:{resp.stop_reason}"
    except anthropic.APIStatusError as exc:
        request_id = exc.request_id
        percentile, outcome = None, f"api_error:{exc.status_code}"
        error = exc.body.get("error", {}) if isinstance(exc.body, dict) else {}
        print(f"[WARN] Anthropic API error {exc.status_code}: {error.get('message', exc.message)}")
    except anthropic.APIError as exc:
        percentile, outcome = None, f"api_error:{type(exc).__name__}"

    if percentile is None:
        print(f"[WARN] no usable prediction for {ticker} ({outcome}) — submitting 0.5")
        percentile = 0.5

    _audit(
        event_id=event_id,
        ticker=ticker,
        model=model,
        user_prompt=user_prompt,
        percentile=percentile,
        outcome=outcome,
        request_id=request_id,
    )
    return percentile


def _parse_percentile(resp) -> float | None:
    if resp.stop_reason != "end_turn":
        return None
    text = next((b.text for b in resp.content if b.type == "text"), None)
    try:
        value = json.loads(text)["predicted_percentile"]
    except (TypeError, ValueError, KeyError):
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return min(1.0, max(0.0, float(value)))


def _audit(*, event_id, ticker, model, user_prompt, percentile, outcome, request_id) -> None:
    print("[AUDIT] " + json.dumps({
        "ts": datetime.now(timezone.utc).isoformat(),
        "event_id": event_id,
        "ticker": ticker,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(user_prompt.encode("utf-8")).hexdigest(),
        "predicted_percentile": percentile,
        "outcome": outcome,
        "request_id": request_id,
    }))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def predict(event: dict) -> list[dict]:
    """Return predictions for one Explaining Markets event.

    Pipeline:
    1. Fetch event materials from information_url
    2. Extract structured features (preview, options, returns, prior CAR1)
    3. Get LLM prediction from Claude
    4. Post-process with Ridge model (LLM pred + features → adjusted pred)
    """
    if event.get("event_type") == "TEST":
        summary_json = TEST_BUNDLE
    else:
        summary = httpx.get(event["information_url"], timeout=SUMMARY_TIMEOUT_SECONDS)
        summary.raise_for_status()
        summary_json = summary.json()

    event_datetime_str = event.get("event_datetime")

    results = []
    for asset in event["focal_assets"]:
        ticker = asset["identifier_value"]

        features = _extract_features(summary_json, ticker, event_datetime_str)

        llm_pred = _ask_llm(
            summary=summary_json,
            ticker=ticker,
            event_type=event["event_type"],
            event_id=event.get("event_id"),
        )

        final_pred = _postprocess(llm_pred, features)

        print(
            f"[POST] {ticker}: llm={llm_pred:.3f} → ridge={final_pred:.3f} "
            f"(ret_1d={features.get('ret_1d')}, prev_q3={features.get('prev_car1_q2')})"
        )

        results.append({
            "identifier_value": ticker,
            "predicted_percentile": final_pred,
        })

    return results
