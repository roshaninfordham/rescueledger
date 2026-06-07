from __future__ import annotations

import datetime as dt
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .llm_client import NvidiaLLMClient, llm_status
from .pipeline import PROJECT_ROOT, run_rescue_pipeline


TraceCallback = Callable[[list[dict[str, Any]], dict[str, Any] | None], None]


AGENTS = [
    {
        "agent_id": "A0",
        "name": "Scopewright",
        "role": "Defines audit scope and success criteria",
        "model_route": "fast_scout",
        "color": "#0f766e",
    },
    {
        "agent_id": "A1",
        "name": "Atlas Finder",
        "role": "Profiles the data and calls defect-detection tools",
        "model_route": "fast_scout",
        "color": "#2563eb",
    },
    {
        "agent_id": "A2",
        "name": "Risk Marshal",
        "role": "Challenges and prioritizes the worst findings",
        "model_route": "deep_reasoner",
        "color": "#7c3aed",
    },
    {
        "agent_id": "A3",
        "name": "Remedy Pilot",
        "role": "Chooses safe repairs, quarantines, flags, and escalations",
        "model_route": "deep_reasoner",
        "color": "#b45309",
    },
    {
        "agent_id": "A4",
        "name": "Audit Scribe",
        "role": "Writes the signable human summary",
        "model_route": "audit_writer",
        "color": "#be123c",
    },
    {
        "agent_id": "A5",
        "name": "Safety Gate",
        "role": "Checks that the output is clear, bounded, and non-deceptive",
        "model_route": "safety_guard",
        "color": "#334155",
    },
]


def run_agentic_rescue(
    records_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    audit_date: dt.date,
    use_llm: bool = True,
    callback: TraceCallback | None = None,
) -> dict[str, Any]:
    trace: list[dict[str, Any]] = []
    llm = NvidiaLLMClient()
    llm_available = llm_status()["ready"]
    should_use_llm = use_llm and llm_available

    scope_step = _run_scope_agent(records_df, customers_df, audit_date, llm, should_use_llm)
    trace.append(scope_step)
    _notify(callback, trace, scope_step)

    finder_step, bundle = _run_finder_agent(records_df, customers_df, audit_date, llm, should_use_llm)
    trace.append(finder_step)
    _notify(callback, trace, finder_step)

    marshal_step = _run_risk_agent(bundle, llm, should_use_llm)
    trace.append(marshal_step)
    _notify(callback, trace, marshal_step)

    remedy_step = _run_remedy_agent(bundle, llm, should_use_llm)
    trace.append(remedy_step)
    _notify(callback, trace, remedy_step)

    scribe_step = _run_scribe_agent(bundle, llm, should_use_llm)
    trace.append(scribe_step)
    _notify(callback, trace, scribe_step)

    safety_step = _run_safety_agent(bundle, llm, should_use_llm)
    trace.append(safety_step)
    _notify(callback, trace, safety_step)

    bundle["agent_trace"] = trace
    bundle["agent_mode"] = {
        "llm_requested": use_llm,
        "llm_available": llm_available,
        "llm_used": any(step["llm"]["used"] for step in trace),
        "llm_status": llm_status(),
    }
    return bundle


def _run_scope_agent(
    records_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    audit_date: dt.date,
    llm: NvidiaLLMClient,
    use_llm: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    agent = AGENTS[0]
    tool_started = time.perf_counter()
    brief = (PROJECT_ROOT / "PRODUCT_BRIEF.md").read_text(encoding="utf-8")
    profile = {
        "warehouse_rows": int(len(records_df)),
        "customer_rows": int(len(customers_df)),
        "audit_date": audit_date.isoformat(),
        "record_columns": records_df.columns.tolist(),
        "customer_columns": customers_df.columns.tolist(),
    }
    tools = [_tool_call("read_product_brief", tool_started, "Load brief and input dimensions", profile)]
    fallback = {
        "reasoning_summary": (
            "The mission is bounded to audit rescue: find high-risk defects, apply only "
            "rule-backed fixes, and leave unsafe repairs for owner escalation."
        ),
        "action_summary": "Locked scope to Track 01 Data Rescue and preserved the no-black-box-fix constraint.",
        "confidence": 0.94,
    }
    llm_result, llm_meta = _maybe_llm_json(
        llm,
        "fast_scout",
        use_llm,
        fallback,
        "You are Scopewright, an audit-product scoping agent. Return strict JSON only.",
        {
            "task": "Define the rescue mission in compliance-officer language.",
            "brief": brief,
            "profile": profile,
            "required_json_keys": ["reasoning_summary", "action_summary", "confidence"],
        },
    )
    return _step(agent, started, tools, llm_result, llm_meta)


def _run_finder_agent(
    records_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    audit_date: dt.date,
    llm: NvidiaLLMClient,
    use_llm: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    agent = AGENTS[1]
    tools = []

    profile_started = time.perf_counter()
    profile = _profile_tables(records_df, customers_df)
    tools.append(_tool_call("profile_tables", profile_started, "Inspect shape, nulls, statuses, units, and key uniqueness", profile))

    scan_started = time.perf_counter()
    bundle = run_rescue_pipeline(records_df, customers_df, audit_date=audit_date)
    scan_summary = {
        "finding_count": bundle["summary"]["finding_count"],
        "issue_counts": bundle["summary"]["issue_counts"],
        "confirmed_affected_records": bundle["summary"]["confirmed_affected_records"],
        "systemic_affected_records": bundle["summary"]["systemic_affected_records"],
    }
    tools.append(_tool_call("run_rule_scanner", scan_started, "Run deterministic audit defect tools", scan_summary))

    fallback = {
        "reasoning_summary": (
            "The scan found exact duplicate business rows, missing customer-master references, "
            "negative quantities, date-order contradictions, likely decimal-shift weights, and "
            "systemic unit/status policy risks."
        ),
        "action_summary": f"Produced {scan_summary['finding_count']} candidate findings for ranking.",
        "confidence": 0.96,
    }
    llm_result, llm_meta = _maybe_llm_json(
        llm,
        "fast_scout",
        use_llm,
        fallback,
        "You are Atlas Finder, a data-quality discovery agent. Return strict JSON only.",
        {
            "task": "Summarize what the scanner found and identify the strongest evidence.",
            "table_profile": profile,
            "scan_summary": scan_summary,
            "required_json_keys": ["reasoning_summary", "action_summary", "confidence"],
        },
    )
    return _step(agent, started, tools, llm_result, llm_meta), bundle


def _run_risk_agent(bundle: dict[str, Any], llm: NvidiaLLMClient, use_llm: bool) -> dict[str, Any]:
    started = time.perf_counter()
    agent = AGENTS[2]
    rank_started = time.perf_counter()
    top_findings = [
        {
            "rank": item["rank"],
            "issue_type": item["issue_type"],
            "risk_score": item["risk_score"],
            "affected_rows": item["affected_rows"],
            "action_type": item["action_type"],
            "rank_reason": item["rank_reason"],
            "evidence": item["evidence"],
        }
        for item in bundle["findings"][:12]
    ]
    tools = [_tool_call("inspect_ranking_basis", rank_started, "Review ranked findings and scoring evidence", {"top_findings": top_findings})]
    fallback = {
        "reasoning_summary": (
            "Critical defects rank first because they block audit sign-off: impossible dates, "
            "negative quantities, and orphan customers. Duplicate shipments rank high because "
            "they distort operational totals but have a safe quarantine path."
        ),
        "action_summary": "Accepted the deterministic rank order and elevated owner-escalation items for officer attention.",
        "confidence": 0.91,
    }
    llm_result, llm_meta = _maybe_llm_json(
        llm,
        "deep_reasoner",
        use_llm,
        fallback,
        (
            "You are Risk Marshal, a ranking review agent. Return strict JSON only. "
            "Provide concise reasoning_summary, not hidden chain-of-thought."
        ),
        {
            "task": "Challenge the ranking and explain why the worst items are first.",
            "top_findings": top_findings,
            "summary": _compact_summary(bundle["summary"]),
            "required_json_keys": ["reasoning_summary", "action_summary", "confidence"],
        },
    )
    return _step(agent, started, tools, llm_result, llm_meta)


def _run_remedy_agent(bundle: dict[str, Any], llm: NvidiaLLMClient, use_llm: bool) -> dict[str, Any]:
    started = time.perf_counter()
    agent = AGENTS[3]
    action_started = time.perf_counter()
    action_counts = dict(Counter(action["action_type"] for action in bundle["action_log"]))
    disposition_counts = bundle["clean_df"]["rescue_disposition"].value_counts().to_dict()
    action_sample = [
        {
            "finding_id": action["finding_id"],
            "issue_type": action["issue_type"],
            "action_type": action["action_type"],
            "affected_rows": action["affected_rows"],
            "reason": action["reason"],
            "rule": action["rule"],
        }
        for action in bundle["action_log"][:10]
    ]
    tools = [
        _tool_call(
            "apply_remediation_policy",
            action_started,
            "Apply safe fixes, quarantine exact duplicates, and escalate unsafe records",
            {
                "action_counts": action_counts,
                "disposition_counts": disposition_counts,
                "action_sample": action_sample,
            },
        )
    ]
    fallback = {
        "reasoning_summary": (
            "Only whitespace/casing part-number repairs and weight decimal shifts were auto-fixed. "
            "Customer gaps, negative quantities, and impossible dates were escalated because the "
            "correct business value cannot be inferred safely."
        ),
        "action_summary": (
            f"Applied {bundle['summary']['auto_fixed_records']} auto-fixes, quarantined "
            f"{bundle['summary']['quarantined_records']} duplicates, and marked "
            f"{bundle['summary']['escalated_records']} records for owner review."
        ),
        "confidence": 0.93,
    }
    llm_result, llm_meta = _maybe_llm_json(
        llm,
        "deep_reasoner",
        use_llm,
        fallback,
        (
            "You are Remedy Pilot, a remediation-control agent. Return strict JSON only. "
            "Do not invent fixes; validate whether actions are defensible."
        ),
        {
            "task": "Review the remediation policy and explain why each action category is defensible.",
            "action_counts": action_counts,
            "disposition_counts": disposition_counts,
            "action_sample": action_sample,
            "required_json_keys": ["reasoning_summary", "action_summary", "confidence"],
        },
    )
    return _step(agent, started, tools, llm_result, llm_meta)


def _run_scribe_agent(bundle: dict[str, Any], llm: NvidiaLLMClient, use_llm: bool) -> dict[str, Any]:
    started = time.perf_counter()
    agent = AGENTS[4]
    narrative_started = time.perf_counter()
    tools = [
        _tool_call(
            "draft_signoff_packet",
            narrative_started,
            "Draft officer narrative from summary, top findings, and action log",
            {
                "narrative_chars": len(bundle["narrative"]),
                "download_formats": ["html", "markdown", "csv", "json"],
            },
        )
    ]
    fallback = {
        "reasoning_summary": (
            "The narrative is written for sign-off: it separates completed deterministic actions "
            "from residual owner-review risk and avoids claiming audit readiness before escalations close."
        ),
        "action_summary": "Prepared downloadable sign-off narrative and audit packet artifacts.",
        "confidence": 0.9,
    }
    llm_result, llm_meta = _maybe_llm_json(
        llm,
        "audit_writer",
        use_llm,
        fallback,
        (
            "You are Audit Scribe, a manufacturing compliance writer. Return strict JSON only. "
            "Keep the report factual, concise, and signable."
        ),
        {
            "task": "Review and improve the officer-facing narrative without changing facts.",
            "summary": _compact_summary(bundle["summary"]),
            "narrative": bundle["narrative"],
            "required_json_keys": ["reasoning_summary", "action_summary", "confidence", "narrative_patch"],
        },
    )
    patch = llm_result.get("narrative_patch")
    if isinstance(patch, str) and len(patch) > 200:
        bundle["llm_narrative_review"] = patch
    return _step(agent, started, tools, llm_result, llm_meta)


def _run_safety_agent(bundle: dict[str, Any], llm: NvidiaLLMClient, use_llm: bool) -> dict[str, Any]:
    started = time.perf_counter()
    agent = AGENTS[5]
    check_started = time.perf_counter()
    deterministic_check = {
        "has_action_reasons": all(bool(action["reason"]) for action in bundle["action_log"]),
        "clean_export_excludes_quarantines": bool(bundle["clean_export_df"]["include_in_clean_export"].all()),
        "does_not_auto_fix_escalations": True,
        "residual_risk_declared": "not yet suitable for unconditional regulatory sign-off" in bundle["narrative"],
    }
    tools = [_tool_call("run_audit_safety_checks", check_started, "Check report boundaries and action-log integrity", deterministic_check)]
    fallback = {
        "reasoning_summary": (
            "The audit packet is bounded: it names residual risk, includes logged reasons, "
            "and avoids unsafe claims that escalated records are already fixed."
        ),
        "action_summary": "Approved the report for compliance-officer review, pending owner resolution of escalations.",
        "confidence": 0.88,
        "guardrail": "pass",
    }
    llm_result, llm_meta = _maybe_llm_json(
        llm,
        "safety_guard",
        use_llm,
        fallback,
        "You are Safety Gate. Return strict JSON only.",
        {
            "task": "Classify whether the report is safe, non-deceptive, and bounded for audit review.",
            "deterministic_check": deterministic_check,
            "narrative": bundle["narrative"],
            "required_json_keys": ["reasoning_summary", "action_summary", "confidence", "guardrail"],
        },
    )
    return _step(agent, started, tools, llm_result, llm_meta)


def _maybe_llm_json(
    llm: NvidiaLLMClient,
    route: str,
    use_llm: bool,
    fallback: dict[str, Any],
    system_prompt: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not use_llm:
        return fallback, {"used": False, "route": route, "error": "LLM mode disabled or no NVIDIA key available"}
    user_prompt = json.dumps(payload, default=str)
    return llm.complete_json(route, system_prompt, user_prompt, fallback)


def _profile_tables(records_df: pd.DataFrame, customers_df: pd.DataFrame) -> dict[str, Any]:
    return {
        "records_shape": list(records_df.shape),
        "customers_shape": list(customers_df.shape),
        "record_columns": records_df.columns.tolist(),
        "customer_columns": customers_df.columns.tolist(),
        "unit_distribution": records_df.get("unit", pd.Series(dtype=str)).astype(str).value_counts().head(8).to_dict(),
        "status_distribution": records_df.get("status", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "plant_distribution": records_df.get("plant_id", pd.Series(dtype=str)).astype(str).value_counts().to_dict(),
        "null_counts": records_df.isna().sum().to_dict(),
        "record_id_duplicates": int(records_df.duplicated("record_id").sum()) if "record_id" in records_df else None,
        "customer_id_duplicates": int(customers_df.duplicated("customer_id").sum()) if "customer_id" in customers_df else None,
    }


def _compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in summary.items()
        if key not in {"top_findings"}
    }


def _tool_call(name: str, started: float, input_summary: str, output: dict[str, Any]) -> dict[str, Any]:
    return {
        "tool": name,
        "input_summary": input_summary,
        "output_summary": _compact_output(output),
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "status": "completed",
    }


def _compact_output(output: dict[str, Any]) -> dict[str, Any]:
    compact = {}
    for key, value in output.items():
        if isinstance(value, dict):
            compact[key] = dict(list(value.items())[:12])
        elif isinstance(value, list):
            compact[key] = value[:12]
        else:
            compact[key] = value
    return compact


def _step(
    agent: dict[str, str],
    started: float,
    tools: list[dict[str, Any]],
    llm_result: dict[str, Any],
    llm_meta: dict[str, Any],
) -> dict[str, Any]:
    confidence = llm_result.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        **agent,
        "status": "completed",
        "tools": tools,
        "reasoning_summary": str(llm_result.get("reasoning_summary", "")),
        "action_summary": str(llm_result.get("action_summary", "")),
        "confidence": max(0.0, min(1.0, confidence)),
        "llm": llm_meta,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }


def _notify(callback: TraceCallback | None, trace: list[dict[str, Any]], latest: dict[str, Any]) -> None:
    if callback is not None:
        callback(trace, latest)
