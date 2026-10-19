"""★ THIS IS THE ONLY FILE YOU NEED TO EDIT. ★

`predict(event)` is called once per competition event, after the webhook has
already been verified for you. Return one prediction per focal asset. Everything
else in this repo (webhook verification, dedupe, submission) is plumbing.

The default implementation asks a Claude model for a percentile. If
`ANTHROPIC_API_KEY` is not set, it returns a 0.5 baseline so the full deploy →
receive → submit round-trip still works without burning credits. Replace the body
of `predict` with whatever strategy you like — the only contract is the return
shape documented below.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone

import anthropic
import httpx

from explaining_markets.config import anthropic_model

_anthropic: anthropic.Anthropic | None = None  # lazy: importing this file must not require a key
_anthropic_warned = False                      # one-shot warning when no key is configured

# Timeouts, sized against the 5-minute prediction window that opens when your
# handler ACKs the webhook. Worst case is 15 + (120 x 2) + 15 = 270s, which
# fits with ~30s to spare. Nothing upstream retries a failed prediction — once
# the delivery is ACKed the platform considers it done — so the one retry here
# is the only one you get. Raising either value can push you past the deadline.
SUMMARY_TIMEOUT_SECONDS = 15.0
LLM_TIMEOUT_SECONDS = 120.0
LLM_MAX_RETRIES = 1


def predict(event: dict) -> list[dict]:
    """Return predictions for one Explaining Markets event.

    `event` is the verified webhook payload. Useful fields:
      event["event_type"]          e.g. "EARNINGS_RELEASE"
      event["focal_assets"]        list of {"identifier_type", "identifier_value"}
      event["information_url"]     short-lived signed URL to the event's materials
                                   (a JSON bundle of items; see `format_materials`)
      event["prediction_deadline"] ISO timestamp; submit before this fires

    Required return: a list of dicts, one per focal asset:
      [{"identifier_value": "AAPL", "predicted_percentile": 0.71}, ...]

    `predicted_percentile` is a float in [0, 1] — where you predict the asset's
    next-day abnormal (market-adjusted) return will rank across all of the
    quarter's event outcomes: 0 = the quarter's most negative reaction,
    0.50 = median, 1 = its most positive. It's a cross-sectional rank across the
    quarter's events, not a percentile within the asset's own history.
    """
    if event.get("event_type") == "TEST":
        # The portal's "Send test event" carries no materials. Run the real
        # model on a built-in sample so the test proves the Claude call works in
        # the deployed container. Test predictions are never scored.
        summary_json = TEST_BUNDLE
    else:
        summary = httpx.get(event["information_url"], timeout=SUMMARY_TIMEOUT_SECONDS)
        summary.raise_for_status()
        summary_json = summary.json()

    # One model call per focal asset, in series — so the LLM budget below is
    # per asset, not per event. Today every event carries a single asset; if
    # that changes and you need several, run them concurrently rather than
    # raising the timeout.
    return [
        {
            "identifier_value": asset["identifier_value"],
            "predicted_percentile": _ask_llm(
                summary=summary_json,
                ticker=asset["identifier_value"],
                event_type=event["event_type"],
                event_id=event.get("event_id"),
            ),
        }
        for asset in event["focal_assets"]
    ]


# ----------------------------------------------------------------------
# Reading the event's materials.
#
# The document behind `information_url` is a bundle: a list of `items`, each
# with an `id`, a `kind`, and a `content` whose JSON type follows the kind.
# Today an earnings event can carry three:
#
#   earnings-call-facts   kind "facts"  a list of strings     always present
#   earnings-preview      kind "text"   one markdown string   may be absent
#   option-implied-stats  kind "stats"  an OBJECT of numbers  may be absent
#
# Select items by `id`, never by position, and expect kinds you have not seen:
# new ones can be added at any time.
# ----------------------------------------------------------------------

FACTS_ID = "earnings-call-facts"
PREVIEW_ID = "earnings-preview"
OPTION_STATS_ID = "option-implied-stats"

# The preview is by far the largest item (often ~8,000 characters). It is the
# only one that gets cut, and it goes LAST in the prompt so a cut never costs
# you the facts or the option statistics.
PREVIEW_MAX_CHARS = 8000
OTHER_ITEM_MAX_CHARS = 2000

# Fictional materials for TEST events (see `predict`). Not real company data.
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
    """A `{value, status}` statistic as a percentage, or None if unavailable."""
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
    """Turn the event's bundle into the text the model reads.

    Each item gets its own labelled section. Items are found by `id`, so the
    order they arrive in does not matter, and an item this code has never heard
    of is included if it is text and skipped otherwise, never an error.
    """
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


# ----------------------------------------------------------------------
# Default strategy: a single calibrated LLM call per asset.
# Swap this out, or rewrite `predict` entirely, to enter your own model.
# ----------------------------------------------------------------------


# Structured outputs constrain the reply to this schema. The API does not
# support numeric `minimum`/`maximum`, so the [0, 1] bound is enforced by the
# clamp in `_parse_percentile`, not here.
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

# Bump whenever SYSTEM_PROMPT or the user prompt changes; it is logged with
# every prediction so each one can be traced to the prompt that produced it.
PROMPT_VERSION = "v3-option-preview"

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
    """Ask the configured Claude model for a percentile via structured outputs.

    Returns the model's `predicted_percentile`, clamped to [0, 1]. Falls back to
    0.5 if no `ANTHROPIC_API_KEY` is configured, the API call fails after the
    SDK's retry, the model refuses, or the reply holds no usable number.
    """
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
        # picks up ANTHROPIC_API_KEY from env. A key that isn't scoped to one
        # workspace must name its workspace on every request.
        workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        _anthropic = anthropic.Anthropic(
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
            default_headers={"anthropic-workspace-id": workspace_id} if workspace_id else None,
        )

    materials = format_materials(summary)
    if not materials:
        # Not a bundle this code recognises. Show the model what arrived rather
        # than nothing.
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
        # No tools, no web access: the event bundle is the only information the
        # model sees (competition rules, section 4).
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
        # The API's own error text (never contains the key) says what to fix.
        error = exc.body.get("error", {}) if isinstance(exc.body, dict) else {}
        print(f"[WARN] Anthropic API error {exc.status_code}: {error.get('message', exc.message)}")
    except anthropic.APIError as exc:  # connection errors and timeouts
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
    """The reply's percentile clamped to [0, 1], or None if there isn't one.

    Structured outputs guarantee the schema only on a normal finish; a refusal
    or a `max_tokens` cut can leave anything in the text, so those are rejected.
    """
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
    """One JSON line per prediction on stdout (Modal keeps it in the app logs)."""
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
