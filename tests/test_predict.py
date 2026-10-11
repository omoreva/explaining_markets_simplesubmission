"""predict() returns the right shape on the no-key fallback path and with a
stubbed Claude client.

With ANTHROPIC_API_KEY unset, predict() must still return one well-formed
prediction per focal asset (the 0.5 baseline) without making any network calls.
We stub the disclosure fetch and the Anthropic client so these tests are fully
offline; the one `live` test is skipped unless run with `-m live`.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

import predict as predict_module


SAMPLE_EVENT = {
    "id": "evt_test_1",
    "event_id": "11111111-1111-1111-1111-111111111111",
    "event_type": "EARNINGS_RELEASE",
    "timing_category": "SCHEDULED",
    "event_datetime": "2026-01-15T21:00:00Z",
    "focal_assets": [
        {"identifier_type": "TICKER", "identifier_value": "AAPL"},
        {"identifier_type": "TICKER", "identifier_value": "MSFT"},
    ],
    "information_url": "https://example.test/disclosure",
    "prediction_deadline": "2026-01-15T21:05:00Z",
}


PREVIEW = "# Acme (ACME) — Q3 FY2026 Earnings Preview\n\n## Consensus Estimates\nEPS $1.20\n"
STATS = {
    "as_of": "2026-10-05T19:36:12Z",
    "methodology": "v1",
    "implied_earnings_volatility": {"value": 0.0847, "status": "ok"},
    "implied_absolute_earnings_move": {"value": 0.0676, "status": "ok"},
    "skew_25_delta": {"value": -0.0412, "status": "ok"},
}
FACTS_ITEM = {
    "id": "earnings-call-facts",
    "kind": "facts",
    "source": "earnings_call",
    "media_type": "application/json",
    "content": ["Revenue rose 12% year over year.", "Full-year guidance was raised."],
}
PREVIEW_ITEM = {
    "id": "earnings-preview",
    "kind": "text",
    "source": "claude_code_web_research",
    "media_type": "text/markdown",
    "content": PREVIEW,
}
STATS_ITEM = {
    "id": "option-implied-stats",
    "kind": "stats",
    "source": "option_market",
    "media_type": "application/json",
    "content": STATS,
}
# The real shape behind `information_url`.
BUNDLE = {
    "schema_version": "1.0",
    "event_id": "11111111-1111-1111-1111-111111111111",
    "generated_at": "2026-10-05T21:30:00Z",
    "items": [FACTS_ITEM, PREVIEW_ITEM, STATS_ITEM],
}


def _bundle(*items) -> dict:
    return {**BUNDLE, "items": list(items)}


class _FakeResponse:
    def raise_for_status(self) -> None:  # noqa: D401 - stub
        return None

    def json(self) -> dict:
        return BUNDLE


def test_predict_fallback_shape(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(predict_module.httpx, "get", lambda *a, **k: _FakeResponse())

    preds = predict_module.predict(SAMPLE_EVENT)

    assert isinstance(preds, list)
    assert len(preds) == len(SAMPLE_EVENT["focal_assets"])
    returned = {p["identifier_value"] for p in preds}
    assert returned == {"AAPL", "MSFT"}
    for p in preds:
        assert set(p) == {"identifier_value", "predicted_percentile"}
        assert 0.0 <= p["predicted_percentile"] <= 1.0
        assert p["predicted_percentile"] == 0.5  # fallback baseline


def test_every_item_reaches_the_prompt_under_its_own_label() -> None:
    text = predict_module.format_materials(BUNDLE)
    assert "1. Revenue rose 12% year over year." in text
    assert "2. Full-year guidance was raised." in text
    assert "Implied earnings volatility: 8.5%" in text
    assert "Implied absolute move: 6.8%" in text
    assert "25-delta skew: -4.1 volatility points" in text
    assert "as of 2026-10-05T19:36:12Z" in text
    assert "## Consensus Estimates" in text
    # The raw envelope is not pasted in.
    for noise in ("schema_version", "media_type", "generated_at", '"kind"'):
        assert noise not in text


def test_items_are_found_by_id_not_by_position() -> None:
    shuffled = predict_module.format_materials(_bundle(STATS_ITEM, PREVIEW_ITEM, FACTS_ITEM))
    assert shuffled == predict_module.format_materials(BUNDLE)


def test_a_long_preview_never_costs_the_facts_or_the_statistics() -> None:
    """The old prompt took the first 8,000 characters of the raw JSON, so a long
    preview pushed every later item out of the model's view."""
    long_preview = {**PREVIEW_ITEM, "content": "# Preview\n" + "x" * 50_000}
    text = predict_module.format_materials(_bundle(FACTS_ITEM, long_preview, STATS_ITEM))
    assert "1. Revenue rose 12% year over year." in text
    assert "Implied earnings volatility: 8.5%" in text
    assert text.endswith("[preview truncated]")
    kept = predict_module.PREVIEW_MAX_CHARS - len("# Preview\n")
    assert "x" * kept in text and "x" * (kept + 1) not in text


def test_optional_items_may_be_absent() -> None:
    facts_only = predict_module.format_materials(_bundle(FACTS_ITEM))
    assert facts_only.startswith("Facts from the earnings call:")
    assert "Option-market" not in facts_only and "Research note" not in facts_only


def test_an_unavailable_skew_is_said_plainly() -> None:
    stats = {**STATS, "skew_25_delta": {"value": None, "status": "illiquid_wings"}}
    text = predict_module.format_materials(_bundle(FACTS_ITEM, {**STATS_ITEM, "content": stats}))
    assert "Implied earnings volatility: 8.5%" in text
    assert "25-delta skew: unavailable" in text


def test_statistics_without_a_usable_volatility_are_left_out() -> None:
    for broken in (
        {**STATS, "implied_earnings_volatility": {"value": None, "status": "illiquid_atm"}},
        {**STATS, "implied_earnings_volatility": {"value": "0.08", "status": "ok"}},
        {},
        {"as_of": "2026-10-05T19:36:12Z"},
    ):
        text = predict_module.format_materials(
            _bundle(FACTS_ITEM, {**STATS_ITEM, "content": broken})
        )
        assert "Option-market" not in text and "Facts from the earnings call" in text


def test_a_kind_this_code_has_never_seen_is_never_an_error() -> None:
    text = predict_module.format_materials(
        _bundle(
            FACTS_ITEM,
            {"id": "analyst-note", "kind": "text", "content": "Street is cautious."},
            {"id": "bullets", "kind": "list", "content": ["one", "two"]},
            {"id": "future-table", "kind": "table", "content": {"rows": [[1, 2]]}},
            {"id": "by-reference", "kind": "document", "url": "https://example.test/x.pdf"},
            "not even an object",
        )
    )
    assert "Additional material (analyst-note):\nStreet is cautious." in text
    assert "Additional material (bullets):\none\ntwo" in text
    assert "future-table" not in text and "by-reference" not in text


def test_anything_that_is_not_a_bundle_formats_to_nothing() -> None:
    for odd in (None, [], "text", {"summary": "legacy shape"}, {"items": "nope"}, {"items": []}):
        assert predict_module.format_materials(odd) == ""


# ----------------------------------------------------------------------
# The Claude call, with a stub client in place of the network.
# ----------------------------------------------------------------------


def _reply(text, stop_reason="end_turn"):
    content = [] if text is None else [SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(stop_reason=stop_reason, content=content, _request_id="req_test")


class _FakeClient:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def _predict_with(monkeypatch, outcome):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(predict_module.httpx, "get", lambda *a, **k: _FakeResponse())
    fake = _FakeClient(outcome)
    monkeypatch.setattr(predict_module, "_anthropic", fake)
    return predict_module.predict(SAMPLE_EVENT), fake


def _assert_shape(preds):
    assert [p["identifier_value"] for p in preds] == ["AAPL", "MSFT"]
    for p in preds:
        assert set(p) == {"identifier_value", "predicted_percentile"}
        assert isinstance(p["predicted_percentile"], float)
        assert 0.0 <= p["predicted_percentile"] <= 1.0


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.734, 0.734), (0, 0.0), (1.37, 1.0), (-0.2, 0.0)],
)
def test_a_normal_reply_is_returned_and_clamped(monkeypatch, value, expected) -> None:
    preds, fake = _predict_with(monkeypatch, _reply(json.dumps({"predicted_percentile": value})))
    _assert_shape(preds)
    assert [p["predicted_percentile"] for p in preds] == [expected, expected]
    # One call per asset, constrained to the schema, with no tools attached.
    assert len(fake.calls) == 2
    for call in fake.calls:
        assert call["output_config"]["format"]["schema"] == predict_module.PREDICTION_SCHEMA
        assert "tools" not in call


@pytest.mark.parametrize(
    "reply",
    [
        _reply("I can't help with that.", stop_reason="refusal"),
        _reply('{"predicted_percentile": 0.6', stop_reason="max_tokens"),
        _reply("not json"),
        _reply("{}"),
        _reply('{"predicted_percentile": "0.6"}'),
        _reply('{"predicted_percentile": true}'),
        _reply('{"predicted_percentile": NaN}'),
        _reply('{"predicted_percentile": Infinity}'),
        _reply(None),
    ],
)
def test_an_unusable_reply_gives_the_baseline(monkeypatch, reply) -> None:
    preds, _ = _predict_with(monkeypatch, reply)
    _assert_shape(preds)
    assert [p["predicted_percentile"] for p in preds] == [0.5, 0.5]


_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    "error",
    [
        anthropic.APIConnectionError(request=_REQUEST),
        anthropic.APITimeoutError(request=_REQUEST),
        anthropic.InternalServerError(
            "overloaded", response=httpx2.Response(529, request=_REQUEST), body=None
        ),
    ],
)
def test_an_api_error_gives_the_baseline(monkeypatch, capsys, error) -> None:
    preds, _ = _predict_with(monkeypatch, error)
    _assert_shape(preds)
    assert [p["predicted_percentile"] for p in preds] == [0.5, 0.5]
    assert "test-key-not-real" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("workspace_id", "expected"),
    [("wrkspc_test", {"anthropic-workspace-id": "wrkspc_test"}), (None, None)],
)
def test_the_workspace_header_is_sent_only_when_configured(
    monkeypatch, workspace_id, expected
) -> None:
    built = {}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    if workspace_id:
        monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", workspace_id)
    else:
        monkeypatch.delenv("ANTHROPIC_WORKSPACE_ID", raising=False)
    monkeypatch.setattr(predict_module, "_anthropic", None)
    monkeypatch.setattr(
        predict_module.anthropic,
        "Anthropic",
        lambda **kw: built.update(kw) or _FakeClient(_reply('{"predicted_percentile": 0.42}')),
    )
    predict_module._ask_llm(summary=BUNDLE, ticker="ACME", event_type="EARNINGS_RELEASE")
    assert built["default_headers"] == expected


def test_every_prediction_leaves_an_audit_line(monkeypatch, capsys) -> None:
    _predict_with(monkeypatch, _reply('{"predicted_percentile": 0.61}'))
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[AUDIT] ")]
    assert len(lines) == 2
    record = json.loads(lines[0].removeprefix("[AUDIT] "))
    assert record["event_id"] == SAMPLE_EVENT["event_id"]
    assert record["ticker"] == "AAPL"
    assert record["model"] == predict_module.anthropic_model()
    assert record["prompt_version"] == predict_module.PROMPT_VERSION
    assert len(record["prompt_sha256"]) == 64
    assert record["predicted_percentile"] == 0.61
    assert "test-key-not-real" not in lines[0]


def test_a_test_event_runs_the_model_on_sample_materials(monkeypatch) -> None:
    def no_fetch(*a, **k):
        raise AssertionError("TEST events must not fetch materials")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(predict_module.httpx, "get", no_fetch)
    fake = _FakeClient(_reply('{"predicted_percentile": 0.66}'))
    monkeypatch.setattr(predict_module, "_anthropic", fake)
    event = {
        "id": "evt_test_abc",
        "event_id": "test_abc",
        "event_type": "TEST",
        "focal_assets": [{"identifier_type": "TICKER", "identifier_value": "TEST"}],
    }

    preds = predict_module.predict(event)

    assert preds == [{"identifier_value": "TEST", "predicted_percentile": 0.66}]
    prompt = fake.calls[0]["messages"][0]["content"]
    assert "EPS of $1.31 versus a consensus estimate of $1.20." in prompt


@pytest.mark.live
def test_live_call_returns_a_percentile(capsys) -> None:
    """One real API call on the TEST sample. Skipped by default; run with
    `uv run pytest -m live -s` (needs ANTHROPIC_API_KEY in the environment)."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")
    event = {
        "event_id": "live-test",
        "event_type": "TEST",
        "focal_assets": [{"identifier_type": "TICKER", "identifier_value": "TEST"}],
    }
    preds = predict_module.predict(event)
    out = capsys.readouterr().out
    print(out)  # shown with -s
    audit = json.loads(next(l for l in out.splitlines() if l.startswith("[AUDIT] "))[8:])
    # 0.5 alone would not prove anything: the fallback also returns 0.5.
    assert audit["outcome"] == "ok", audit
    assert 0.0 <= preds[0]["predicted_percentile"] <= 1.0
