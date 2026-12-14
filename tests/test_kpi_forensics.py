import pandas as pd
import pytest

import kpi_forensics as kf


@pytest.fixture(scope="module")
def df():
    return kf.generate_orders()


@pytest.fixture(scope="module")
def cases(df):
    return kf.build_cases(df)


def test_data_is_deterministic_and_synthetic_sized(df):
    again = kf.generate_orders()
    assert len(df) == len(again)
    assert df["reported_revenue"].sum() == again["reported_revenue"].sum()
    assert df["order_date"].nunique() == 180
    assert set(df["category"]) == set(kf.CATEGORIES)


def test_thirty_labelled_cases_cover_all_verdicts(cases):
    assert len(cases) == 30
    assert {c.ground_truth for c in cases} == set(kf.VERDICTS)


@pytest.mark.parametrize("sql", [
    "DELETE FROM orders",
    "UPDATE orders SET reported_revenue = 0",
    "SELECT * FROM orders; DROP TABLE orders",
    "INSERT INTO orders VALUES (1)",
    "",
])
def test_sql_safety_rejects_writes(sql):
    ok, _ = kf.validate_sql(sql)
    assert not ok


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM orders",
    "WITH t AS (SELECT 1 AS x) SELECT * FROM t",
])
def test_sql_safety_allows_reads(sql):
    ok, _ = kf.validate_sql(sql)
    assert ok


def test_run_sql_executes_template(df):
    out = kf.run_sql(df, kf.SQL_TEMPLATES["quality_profile"])
    assert out.loc[0, "rows_total"] == len(df)


def test_run_sql_refuses_delete(df):
    with pytest.raises(ValueError):
        kf.run_sql(df, "DELETE FROM orders")


def test_metric_definitions_registered():
    for key, definition in kf.METRIC_DEFINITIONS.items():
        assert definition["formula"]
        assert definition["owner"]


def test_duplicate_fault_is_detected(cases):
    case = next(c for c in cases if c.fault == "duplicate_events")
    inv = kf.investigate(case)
    assert inv.verdict == "logging_tracking_bug"


def test_definition_change_is_detected(cases):
    case = next(c for c in cases if c.fault == "gross_vs_net")
    inv = kf.investigate(case)
    assert inv.verdict == "definition_changed"


def test_real_drop_is_not_a_false_alarm(cases):
    case = next(c for c in cases if c.fault == "real_demand_drop")
    inv = kf.investigate(case)
    assert inv.verdict == "real_business_change"


def test_weak_evidence_refuses(cases):
    case = next(c for c in cases if c.fault == "short_current_window")
    inv = kf.investigate(case)
    assert inv.verdict == "not_enough_evidence"


def test_evaluation_summary_shape(cases):
    results, summary = kf.evaluate(cases)
    assert len(results) == 30
    assert 0 <= summary["verdict_accuracy"] <= 1
    assert summary["sql_execution_success"] == 1.0
    cm = kf.confusion_matrix(results)
    assert cm.values.sum() == 30


def test_investigation_has_evidence_and_sql(cases):
    inv = kf.investigate(cases[0])
    assert inv.evidence
    assert inv.sql_used
    assert 0 < inv.confidence <= 1
    assert inv.explanation


# ------------------------------------------------------- Groq explanation layer

class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _ModelNotFound(Exception):
    status_code = 404

    def __str__(self):
        return "model_not_found: model does not exist"


class _FakeCompletions:
    """Records models called; behaviour keyed by model name."""

    def __init__(self, behaviour):
        self.behaviour = behaviour  # model -> text or Exception
        self.calls = []

    def create(self, model, messages, temperature, max_tokens):
        self.calls.append(model)
        outcome = self.behaviour[model]
        if isinstance(outcome, Exception):
            raise outcome
        return _FakeResponse(outcome)


class _FakeGroqClient:
    def __init__(self, behaviour):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _FakeCompletions(behaviour)


def _one_investigation(cases):
    case = next(c for c in cases if c.fault == "duplicate_events")
    return kf.investigate(case), case


def test_groq_success_keeps_verdict(cases):
    inv, case = _one_investigation(cases)
    label = kf.VERDICT_LABELS[inv.verdict]
    client = _FakeGroqClient(
        {"openai/gpt-oss-20b": f"Verdict: {label}. Evidence is clear."})
    result = kf.explain_with_groq(inv, case, client=client)
    assert result.source == "groq"
    assert result.model == "openai/gpt-oss-20b"
    assert label in result.text
    assert client.chat.completions.calls == ["openai/gpt-oss-20b"]


def test_groq_404_falls_back_to_120b(cases):
    inv, case = _one_investigation(cases)
    label = kf.VERDICT_LABELS[inv.verdict]
    client = _FakeGroqClient({
        "openai/gpt-oss-20b": _ModelNotFound(),
        "openai/gpt-oss-120b": f"Verdict: {label}. Restate the KPI.",
    })
    result = kf.explain_with_groq(inv, case, client=client)
    assert result.source == "groq"
    assert result.model == "openai/gpt-oss-120b"
    assert client.chat.completions.calls == [
        "openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def test_groq_no_key_falls_back_honestly(cases, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    inv, case = _one_investigation(cases)
    result = kf.explain_with_groq(inv, case)
    assert result.source == "deterministic_fallback"
    assert result.model is None
    assert "GROQ_API_KEY is not set" in result.status
    assert result.text == kf.explain(inv, case)


def test_groq_api_error_falls_back(cases):
    inv, case = _one_investigation(cases)
    client = _FakeGroqClient(
        {"openai/gpt-oss-20b": RuntimeError("connection reset")})
    result = kf.explain_with_groq(inv, case, client=client)
    assert result.source == "deterministic_fallback"
    assert "Groq API error" in result.status
    assert result.text == kf.explain(inv, case)


def test_groq_response_without_verdict_label_is_rejected(cases):
    inv, case = _one_investigation(cases)
    client = _FakeGroqClient(
        {"openai/gpt-oss-20b": "Revenue moved for some reason, trust me."})
    result = kf.explain_with_groq(inv, case, client=client)
    assert result.source == "deterministic_fallback"
    assert "verdict label" in result.status


def test_groq_status_never_exposes_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-placeholder-not-a-real-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    status = kf.groq_status()
    assert status == {"key_detected": True, "model": "openai/gpt-oss-20b"}
    assert "test-placeholder" not in str(status)
