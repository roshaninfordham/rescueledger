import datetime as dt
import os

from data_rescue.pipeline import load_default_data, run_rescue_pipeline
from data_rescue.agentic import run_agentic_rescue
from data_rescue.assistant import answer_assistant_message, make_figure, make_table
from data_rescue.cognee_memory import compose_memory_document, configure_cognee_llm_from_env, cognee_status


def test_default_pipeline_finds_core_seeded_issues():
    records, customers = load_default_data()
    bundle = run_rescue_pipeline(records, customers, audit_date=dt.date(2026, 6, 11))
    issue_counts = bundle["summary"]["issue_counts"]

    assert bundle["summary"]["source_rows"] == 5000
    assert issue_counts["duplicate_shipment"] == 130
    assert issue_counts["orphan_customer"] == 80
    assert issue_counts["impossible_quantity"] == 5
    assert issue_counts["weight_decimal_shift"] == 35
    assert issue_counts["date_contradiction"] == 10


def test_actions_are_logged_with_reasons():
    records, customers = load_default_data()
    bundle = run_rescue_pipeline(records, customers, audit_date=dt.date(2026, 6, 11))
    actions = bundle["actions_df"]

    assert not actions.empty
    assert actions["reason"].str.len().min() > 0
    assert bundle["clean_export_df"]["include_in_clean_export"].all()
    assert len(bundle["clean_export_df"]) == 4870


def test_agentic_rescue_emits_named_tool_trace_without_llms():
    records, customers = load_default_data()
    bundle = run_agentic_rescue(records, customers, audit_date=dt.date(2026, 6, 11), use_llm=False)
    trace = bundle["agent_trace"]

    assert [step["name"] for step in trace] == [
        "Scopewright",
        "Atlas Finder",
        "Risk Marshal",
        "Remedy Pilot",
        "Audit Scribe",
        "Safety Gate",
    ]
    assert all(step["tools"] for step in trace)
    assert all(step["reasoning_summary"] for step in trace)
    assert bundle["agent_mode"]["llm_requested"] is False


def test_assistant_analysis_returns_visualization_and_table_specs():
    records, customers = load_default_data()
    bundle = run_rescue_pipeline(records, customers, audit_date=dt.date(2026, 6, 11))
    response = answer_assistant_message("show before and after results", bundle, use_llm=False)

    assert response["type"] == "analysis"
    assert response["visualizations"]
    assert response["tables"]
    assert make_figure(response["visualizations"][0], bundle).data
    assert not make_table(response["tables"][0], bundle).empty


def test_contract_request_generates_pdf_packet():
    records, customers = load_default_data()
    bundle = run_rescue_pipeline(records, customers, audit_date=dt.date(2026, 6, 11))
    response = answer_assistant_message(
        "generate a contract with the compliance officer for audit remediation",
        bundle,
        use_llm=False,
    )

    assert response["type"] == "contract"
    packet = response["contract_packet"]
    assert packet["pdf_bytes"].startswith(b"%PDF")
    assert packet["contract_json"]["counterparty"] == "the compliance officer"
    assert len(packet["trace"]) == 4


def test_cognee_config_uses_demo_embedding_fallback(monkeypatch):
    for key in [
        "LLM_API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_ENDPOINT",
        "LLM_MAX_COMPLETION_TOKENS",
        "COGNEE_SKIP_CONNECTION_TEST",
        "COGNEE_RUN_COGNIFY",
        "MOCK_EMBEDDING",
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "EMBEDDING_ENDPOINT",
        "EMBEDDING_API_KEY",
        "EMBEDDING_DIMENSIONS",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NVIDIA_NEMOTRON_49B_API_KEY", "test-key")

    configure_cognee_llm_from_env()
    status = cognee_status()

    assert os.getenv("COGNEE_SKIP_CONNECTION_TEST") == "true"
    assert os.getenv("MOCK_EMBEDDING") == "true"
    assert os.getenv("EMBEDDING_MODEL") == "openai/text-embedding-3-small"
    assert os.getenv("EMBEDDING_DIMENSIONS") == "1536"
    assert os.getenv("LLM_PROVIDER") == "custom"
    assert os.getenv("LLM_MAX_COMPLETION_TOKENS") == "2048"
    assert status["mock_embedding"] is True
    assert status["skip_connection_test"] is True
    assert status["run_cognify"] is False


def test_cognee_memory_packet_stays_compact_and_plain_text():
    records, customers = load_default_data()
    bundle = run_rescue_pipeline(records, customers, audit_date=dt.date(2026, 6, 11))
    document = compose_memory_document(bundle)

    assert "Top ranked findings:" in document
    assert "Representative action log entries:" in document
    assert '"ranked_findings"' not in document
    assert len(document) < 9000
