from __future__ import annotations

import asyncio
import importlib.util
import os
from typing import Any


DATASET_NAME = "harven_data_rescue_audit"
NVIDIA_DEFAULT_ENDPOINT = "https://integrate.api.nvidia.com/v1"
NVIDIA_COGNEE_MODEL = "hosted_vllm/nvidia/llama-3.3-nemotron-super-49b-v1.5"
DEMO_EMBEDDING_MODEL = "openai/text-embedding-3-small"
DEMO_EMBEDDING_DIMENSIONS = "1536"

EMBEDDING_ENV_KEYS = (
    "EMBEDDING_PROVIDER",
    "EMBEDDING_MODEL",
    "EMBEDDING_ENDPOINT",
    "EMBEDDING_API_KEY",
    "EMBEDDING_DIMENSIONS",
    "MOCK_EMBEDDING",
)


def cognee_status() -> dict[str, Any]:
    installed = importlib.util.find_spec("cognee") is not None
    nvidia_fallback_key = os.getenv("NVIDIA_NEMOTRON_49B_API_KEY")
    has_key = bool(os.getenv("LLM_API_KEY") or nvidia_fallback_key)
    has_embedding_config = any(os.getenv(key) for key in EMBEDDING_ENV_KEYS)
    mock_embedding = _is_truthy(os.getenv("MOCK_EMBEDDING")) or not has_embedding_config
    return {
        "installed": installed,
        "has_llm_key": has_key,
        "provider": os.getenv("LLM_PROVIDER", "custom" if nvidia_fallback_key else "openai"),
        "model": os.getenv("LLM_MODEL", NVIDIA_COGNEE_MODEL if nvidia_fallback_key else "gpt-5-mini"),
        "endpoint": os.getenv("LLM_ENDPOINT", os.getenv("NVIDIA_API_BASE_URL", NVIDIA_DEFAULT_ENDPOINT) if nvidia_fallback_key else ""),
        "using_nvidia_fallback": bool(nvidia_fallback_key and not os.getenv("LLM_API_KEY")),
        "skip_connection_test": _is_truthy(os.getenv("COGNEE_SKIP_CONNECTION_TEST")) or not has_embedding_config,
        "embedding_provider": os.getenv("EMBEDDING_PROVIDER", "openai"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", DEMO_EMBEDDING_MODEL),
        "embedding_dimensions": os.getenv("EMBEDDING_DIMENSIONS", DEMO_EMBEDDING_DIMENSIONS),
        "mock_embedding": mock_embedding,
        "embedding_source": "environment" if has_embedding_config else "demo fallback",
        "run_cognify": _is_truthy(os.getenv("COGNEE_RUN_COGNIFY")),
        "dataset_name": DATASET_NAME,
        "ready": installed and has_key,
    }


def configure_cognee_llm_from_env() -> None:
    """Let Cognee use the NVIDIA OpenAI-compatible endpoint when no explicit LLM key is set."""
    os.environ.setdefault("COGNEE_SKIP_CONNECTION_TEST", "true")
    os.environ.setdefault("LLM_MAX_COMPLETION_TOKENS", "2048")
    _configure_cognee_embeddings_from_env()
    if os.getenv("LLM_API_KEY"):
        _clear_cognee_embedding_caches()
        return
    nvidia_key = os.getenv("NVIDIA_NEMOTRON_49B_API_KEY")
    if not nvidia_key:
        _clear_cognee_embedding_caches()
        return
    os.environ.setdefault("LLM_API_KEY", nvidia_key)
    os.environ.setdefault("LLM_PROVIDER", "custom")
    os.environ.setdefault("LLM_MODEL", os.getenv("NVIDIA_COGNEE_MODEL", NVIDIA_COGNEE_MODEL))
    os.environ.setdefault("LLM_ENDPOINT", os.getenv("NVIDIA_API_BASE_URL", NVIDIA_DEFAULT_ENDPOINT))
    _clear_cognee_embedding_caches()


def _configure_cognee_embeddings_from_env() -> None:
    """Avoid Cognee defaulting to a network embedding endpoint when none is configured."""
    if any(os.getenv(key) for key in EMBEDDING_ENV_KEYS):
        return
    os.environ.setdefault("MOCK_EMBEDDING", "true")
    os.environ.setdefault("EMBEDDING_PROVIDER", "openai")
    os.environ.setdefault("EMBEDDING_MODEL", DEMO_EMBEDDING_MODEL)
    os.environ.setdefault("EMBEDDING_DIMENSIONS", DEMO_EMBEDDING_DIMENSIONS)


def _clear_cognee_embedding_caches() -> None:
    """Refresh Cognee's cached embedding config after Streamlit env changes."""
    try:
        from cognee.infrastructure.llm.config import get_llm_config
        from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.get_llm_client import (
            _get_llm_client_cached,
        )
        from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine
        from cognee.infrastructure.databases.vector.embeddings.config import get_embedding_config
        from cognee.infrastructure.databases.vector.embeddings.get_embedding_engine import (
            create_embedding_engine,
        )

        get_llm_config.cache_clear()
        _get_llm_client_cached.cache_clear()
        _create_vector_engine.cache_clear()
        get_embedding_config.cache_clear()
        create_embedding_engine.cache_clear()
    except Exception:
        return


def _is_truthy(value: str | None) -> bool:
    return (value or "").lower() in {"true", "1", "yes"}


def compose_memory_document(bundle: dict[str, Any]) -> str:
    summary = bundle["summary"]
    findings = bundle["findings"][:12]
    actions = bundle["action_log"][:24]
    issue_counts = ", ".join(f"{key}: {value}" for key, value in summary["issue_counts"].items())
    action_counts = ", ".join(f"{key}: {value}" for key, value in summary["action_counts"].items())
    severity_counts = ", ".join(f"{key}: {value}" for key, value in summary["severity_counts"].items())

    finding_lines = [
        (
            f"- Rank {item['rank']} {item['finding_id']}: {item['title']}. "
            f"Issue type {item['issue_type']}; risk score {item['risk_score']}; "
            f"action {item['action_type']}; records {', '.join(item['record_ids'][:5])}. "
            f"Reason: {item['reason']}"
        )
        for item in findings
    ]
    action_lines = [
        (
            f"- {item['action_id']} for {item['finding_id']}: {item['action_type']} by "
            f"{item['owner']}; affected rows {item['affected_rows']}. "
            f"Reason: {item['reason']}"
        )
        for item in actions
    ]
    narrative_excerpt = " ".join(bundle["narrative"].split())[:1200]

    return "\n".join(
        [
            "Harven Manufacturing Track 01 Data Rescue memory packet for Cognee.",
            "Product brief: RescueLedger helps a non-technical compliance officer find, rank, fix, flag, and explain broken manufacturing CSV data before a regulatory audit.",
            f"Audit date: {summary['audit_date']}.",
            f"Source rows: {summary['source_rows']}. Customer master rows: {summary['customer_rows']}.",
            f"Ranked findings: {summary['finding_count']}. Confirmed affected records: {summary['confirmed_affected_records']}. Systemic affected records: {summary['systemic_affected_records']}.",
            f"Action counts: {action_counts}.",
            f"Severity counts: {severity_counts}.",
            f"Issue counts: {issue_counts}.",
            f"Auto-fixed records: {summary['auto_fixed_records']}. Quarantined duplicate records: {summary['quarantined_records']}. Escalated records: {summary['escalated_records']}.",
            "Top ranked findings:",
            *finding_lines,
            "Representative action log entries:",
            *action_lines,
            f"Officer narrative excerpt: {narrative_excerpt}",
        ]
    )


def build_cognee_memory(bundle: dict[str, Any], dataset_name: str = DATASET_NAME) -> dict[str, Any]:
    status = cognee_status()
    if not status["installed"]:
        raise RuntimeError("Cognee is not installed. Run `pip install -r requirements.txt`.")
    if not status["has_llm_key"]:
        raise RuntimeError("Set LLM_API_KEY before building Cognee memory.")

    memory_document = compose_memory_document(bundle)

    async def _build() -> dict[str, Any]:
        configure_cognee_llm_from_env()
        import cognee

        await cognee.add(
            memory_document,
            dataset_name=dataset_name,
            node_set=["harven", "track01", "data_rescue", "audit"],
        )
        result = {
            "dataset_name": dataset_name,
            "document_chars": len(memory_document),
            "stored": True,
            "graph_status": "skipped",
            "message": (
                "Audit packet stored in Cognee. Full graph extraction is disabled in demo mode; "
                "set COGNEE_RUN_COGNIFY=true to run Cognee cognify/search."
            ),
        }
        if not _is_truthy(os.getenv("COGNEE_RUN_COGNIFY")):
            return result

        try:
            await cognee.cognify(
                datasets=[dataset_name],
                custom_prompt=(
                    "Extract manufacturing audit entities, broken data patterns, ranked risks, "
                    "record IDs, and action rationales. Preserve links between findings and actions."
                ),
            )
            result["graph_status"] = "built"
            result["message"] = "Audit packet stored and Cognee graph extraction completed."
        except Exception as exc:
            result["graph_status"] = "failed"
            result["message"] = f"Cognee stored the packet, but graph extraction failed: {_compact_error(exc)}"
        return result

    return _run_async(_build())


def ask_cognee_memory(query: str, dataset_name: str = DATASET_NAME) -> list[str]:
    status = cognee_status()
    if not status["installed"]:
        raise RuntimeError("Cognee is not installed. Run `pip install -r requirements.txt`.")
    if not status["has_llm_key"]:
        raise RuntimeError("Set LLM_API_KEY before querying Cognee memory.")
    if not status["run_cognify"]:
        raise RuntimeError("Cognee graph search is disabled. Set COGNEE_RUN_COGNIFY=true and rebuild memory first.")

    async def _ask() -> list[str]:
        configure_cognee_llm_from_env()
        import cognee

        results = await cognee.search(query_text=query, datasets=[dataset_name])
        return [str(result) for result in results]

    return _run_async(_ask())


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _compact_error(exc: Exception) -> str:
    message = str(exc).strip()
    first_line = message.splitlines()[0] if message else type(exc).__name__
    return first_line[:400]
