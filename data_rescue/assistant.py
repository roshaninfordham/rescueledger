from __future__ import annotations

import datetime as dt
import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from .llm_client import NvidiaLLMClient
from .pdf_contract import fallback_contract_intent, generate_contract_packet


DEFAULT_INTENT = {
    "intent_type": "analysis",
    "topic": "overview",
    "chart": "health_before_after",
    "question": "",
    "contract": None,
}


def answer_assistant_message(message: str, bundle: dict[str, Any], use_llm: bool = True) -> dict[str, Any]:
    intent = parse_assistant_intent(message, bundle, use_llm)
    if intent.get("intent_type") == "contract":
        contract_intent = intent.get("contract") or fallback_contract_intent(message)
        packet = generate_contract_packet(contract_intent, bundle)
        return {
            "type": "contract",
            "intent": intent,
            "answer": (
                "I parsed the request into a structured contract intent, mapped it to the "
                "data-remediation agreement template, and generated the PDF without asking the "
                "LLM to draft legal text free-form."
            ),
            "action_points": [
                "Review the counterparty, purpose, and special terms before sending.",
                "Attach the clean CSV and action log from the Actions tab.",
                "Do not treat the draft as legal approval until compliance/legal signs it.",
            ],
            "visualizations": [{"type": "health_before_after", "title": "Audit Readiness Context"}],
            "tables": [{"type": "contract_context", "title": "Contract Data Context"}],
            "contract_packet": packet,
        }

    topic = intent.get("topic", "overview")
    response = _analysis_response(topic, bundle)
    return {
        "type": "analysis",
        "intent": intent,
        "answer": response["answer"],
        "action_points": response["action_points"],
        "visualizations": response["visualizations"],
        "tables": response["tables"],
    }


def parse_assistant_intent(message: str, bundle: dict[str, Any], use_llm: bool = True) -> dict[str, Any]:
    fallback = _keyword_intent(message)
    if not use_llm:
        return fallback

    llm = NvidiaLLMClient()
    system = (
        "You are an intent parser for a compliance data-rescue assistant. Return strict JSON only. "
        "Do not answer the user. Classify intent_type as analysis or contract. "
        "For analysis, choose topic from overview, duplicates, customers, quantities, dates, weights, units, actions. "
        "For contract, include contract object with requesting_party, counterparty, purpose, effective_date, include_data_context, special_terms."
    )
    prompt = {
        "message": message,
        "summary": {
            "source_rows": bundle["summary"]["source_rows"],
            "finding_count": bundle["summary"]["finding_count"],
            "issue_counts": bundle["summary"]["issue_counts"],
            "action_counts": bundle["summary"]["action_counts"],
        },
        "required_schema": DEFAULT_INTENT,
    }
    parsed, meta = llm.complete_json("fast_scout", system, json.dumps(prompt, default=str), fallback)
    parsed = fallback | {key: value for key, value in parsed.items() if key in DEFAULT_INTENT}
    parsed["llm"] = meta
    if parsed.get("intent_type") == "contract" and not parsed.get("contract"):
        parsed["contract"] = fallback_contract_intent(message)
    return parsed


def _keyword_intent(message: str) -> dict[str, Any]:
    lowered = message.lower()
    if any(word in lowered for word in ["contract", "agreement", "sow", "work order", "generate a pdf"]):
        return {
            **DEFAULT_INTENT,
            "intent_type": "contract",
            "topic": "contract",
            "chart": "health_before_after",
            "question": message,
            "contract": fallback_contract_intent(message),
        }
    topic = "overview"
    if "duplicate" in lowered:
        topic = "duplicates"
    elif "customer" in lowered or "orphan" in lowered:
        topic = "customers"
    elif "quantity" in lowered or "negative" in lowered:
        topic = "quantities"
    elif "date" in lowered or "future" in lowered or "timeline" in lowered:
        topic = "dates"
    elif "weight" in lowered or "decimal" in lowered:
        topic = "weights"
    elif "unit" in lowered or "schema" in lowered:
        topic = "units"
    elif "action" in lowered or "fix" in lowered or "after" in lowered or "before" in lowered:
        topic = "actions"
    return {
        **DEFAULT_INTENT,
        "topic": topic,
        "chart": _default_chart_for_topic(topic),
        "question": message,
    }


def _analysis_response(topic: str, bundle: dict[str, Any]) -> dict[str, Any]:
    summary = bundle["summary"]
    templates = {
        "overview": {
            "answer": (
                f"The rescue run reviewed {summary['source_rows']:,} rows, ranked "
                f"{summary['finding_count']:,} findings, auto-fixed {summary['auto_fixed_records']:,} records, "
                f"quarantined {summary['quarantined_records']:,} duplicates, and escalated "
                f"{summary['escalated_records']:,} records for owner review."
            ),
            "action_points": [
                "Start with critical escalations before signing the audit packet.",
                "Use the clean export for review, not as final sign-off evidence until escalations close.",
                "Download the action log to show every rule-backed decision.",
            ],
            "visualizations": [
                {"type": "health_before_after", "title": "Before vs After Data Health"},
                {"type": "issue_mix", "title": "Ranked Issue Mix"},
            ],
            "tables": [{"type": "top_findings", "title": "Worst Findings"}],
        },
        "duplicates": {
            "answer": "Duplicate shipment rows are exact business-field matches. The pipeline keeps the earliest record ID and excludes the duplicate IDs from the clean export.",
            "action_points": [
                "Review quarantined duplicate IDs before deleting anything upstream.",
                "Use the clean export to avoid double-counting shipments.",
            ],
            "visualizations": [{"type": "duplicates_by_plant", "title": "Duplicate Groups by Plant"}],
            "tables": [{"type": "duplicates", "title": "Duplicate Quarantine Sample"}],
        },
        "customers": {
            "answer": "Orphan customer IDs are shipments that do not match the customer master, so they are escalated instead of auto-filled.",
            "action_points": [
                "Send orphan customer IDs to the customer-master owner.",
                "Do not invent customer names from patterns.",
            ],
            "visualizations": [{"type": "orphans_by_plant", "title": "Orphan Customers by Plant"}],
            "tables": [{"type": "orphans", "title": "Orphan Customer Records"}],
        },
        "quantities": {
            "answer": "Negative quantities are impossible for manufactured shipment records and were escalated for plant inventory review.",
            "action_points": [
                "Confirm whether each negative value is a return, reversal, or entry error.",
                "Keep them out of final audit totals until the plant owner resolves them.",
            ],
            "visualizations": [{"type": "quantity_issues", "title": "Quantity Issue Exposure"}],
            "tables": [{"type": "quantities", "title": "Impossible Quantity Records"}],
        },
        "dates": {
            "answer": "Date contradictions include shipments before production and non-pending records dated after the audit window.",
            "action_points": [
                "Ask plant schedulers to correct source dates.",
                "Separate impossible sequences from merely future-dated records.",
            ],
            "visualizations": [{"type": "date_issues", "title": "Date Issues by Type"}],
            "tables": [{"type": "dates", "title": "Date Contradiction Records"}],
        },
        "weights": {
            "answer": "Weight anomalies were auto-fixed only when the value was about 10x the part median and dividing by 10 landed back inside the peer pattern.",
            "action_points": [
                "Spot-check the decimal-shift fixes against part-master expectations.",
                "Keep the action log as evidence for every fixed weight.",
            ],
            "visualizations": [{"type": "weight_fixes", "title": "Weight Fixes: Original vs Corrected"}],
            "tables": [{"type": "weights", "title": "Weight Decimal Shift Fixes"}],
        },
        "units": {
            "answer": "The unit column is a systemic schema risk because quantity is paired with length units across the file. The product flags it for owner sign-off rather than remapping it automatically.",
            "action_points": [
                "Ask the data owner whether unit means item unit, dimension unit, or another inherited field.",
                "Document the decision before regulatory sign-off.",
            ],
            "visualizations": [{"type": "unit_distribution", "title": "Unit Distribution"}],
            "tables": [{"type": "unit_risks", "title": "Unit Risk Finding"}],
        },
        "actions": {
            "answer": "The before/after view separates deterministic fixes, duplicate quarantines, and records that still need human resolution.",
            "action_points": [
                "Use auto-fixed and quarantined counts to show progress.",
                "Use needs-review counts to drive the remaining owner queue.",
            ],
            "visualizations": [
                {"type": "health_before_after", "title": "Before vs After Data Health"},
                {"type": "action_mix", "title": "Action Mix"},
            ],
            "tables": [{"type": "actions", "title": "Action Log Sample"}],
        },
    }
    return templates.get(topic, templates["overview"])


def make_figure(spec: dict[str, Any], bundle: dict[str, Any]) -> go.Figure:
    chart_type = spec["type"]
    if chart_type == "health_before_after":
        return build_health_before_after_figure(bundle)
    if chart_type == "issue_mix":
        counts = bundle["summary"]["issue_counts"]
        return px.bar(x=list(counts.keys()), y=list(counts.values()), labels={"x": "Issue", "y": "Findings"}, title=spec["title"])
    if chart_type == "action_mix":
        counts = bundle["summary"]["action_counts"]
        return px.pie(names=list(counts.keys()), values=list(counts.values()), title=spec["title"])
    if chart_type == "duplicates_by_plant":
        rows = _findings_records(bundle, "duplicate_shipment")
        return _bar_from_records(rows, "affected_plants", "Duplicate findings", spec["title"])
    if chart_type == "orphans_by_plant":
        rows = _findings_records(bundle, "orphan_customer")
        return _bar_from_records(rows, "affected_plants", "Orphan findings", spec["title"])
    if chart_type == "quantity_issues":
        rows = _findings_records(bundle, "impossible_quantity")
        return _bar_from_records(rows, "affected_plants", "Quantity findings", spec["title"])
    if chart_type == "date_issues":
        rows = _findings_records(bundle, "date_contradiction") + _findings_records(bundle, "future_dated_closed_record")
        return _bar_from_records(rows, "issue_type", "Date findings", spec["title"])
    if chart_type == "weight_fixes":
        return build_weight_fix_figure(bundle)
    if chart_type == "unit_distribution":
        counts = bundle["records"]["unit"].astype(str).value_counts().to_dict()
        return px.bar(x=list(counts.keys()), y=list(counts.values()), labels={"x": "Unit", "y": "Rows"}, title=spec["title"])
    return build_health_before_after_figure(bundle)


def make_table(spec: dict[str, Any], bundle: dict[str, Any]) -> pd.DataFrame:
    table_type = spec["type"]
    findings_df = bundle["findings_df"]
    actions_df = bundle["actions_df"]
    if table_type == "top_findings":
        return findings_df[["rank", "risk_score", "severity", "title", "issue_type", "action_type", "record_ids_text"]].head(15)
    if table_type == "duplicates":
        return findings_df[findings_df["issue_type"] == "duplicate_shipment"][["rank", "record_ids_text", "evidence_json"]].head(20)
    if table_type == "orphans":
        return findings_df[findings_df["issue_type"] == "orphan_customer"][["rank", "record_ids_text", "evidence_json"]].head(30)
    if table_type == "quantities":
        return findings_df[findings_df["issue_type"] == "impossible_quantity"][["rank", "record_ids_text", "evidence_json"]]
    if table_type == "dates":
        return findings_df[findings_df["issue_type"].isin(["date_contradiction", "future_dated_closed_record"])][["rank", "issue_type", "record_ids_text", "evidence_json"]].head(30)
    if table_type == "weights":
        return findings_df[findings_df["issue_type"] == "weight_decimal_shift"][["rank", "record_ids_text", "evidence_json"]].head(30)
    if table_type == "unit_risks":
        return findings_df[findings_df["issue_type"] == "quantity_unit_schema_risk"][["rank", "title", "rank_reason", "evidence_json"]]
    if table_type == "actions":
        return actions_df.head(30)
    if table_type == "contract_context":
        summary = bundle["summary"]
        return pd.DataFrame(
            [
                ["Source rows", summary["source_rows"]],
                ["Ranked findings", summary["finding_count"]],
                ["Auto-fixed records", summary["auto_fixed_records"]],
                ["Quarantined records", summary["quarantined_records"]],
                ["Escalated records", summary["escalated_records"]],
            ],
            columns=["Metric", "Value"],
        )
    return findings_df.head(20)


def build_health_before_after_figure(bundle: dict[str, Any]) -> go.Figure:
    summary = bundle["summary"]
    source_rows = summary["source_rows"]
    before = {
        "Rows requiring rescue": summary["confirmed_affected_records"],
        "Duplicate exposure": summary["quarantined_records"],
        "Unresolved escalations": summary["escalated_records"],
    }
    after = {
        "Rows requiring rescue": summary["escalated_records"],
        "Duplicate exposure": 0,
        "Unresolved escalations": summary["escalated_records"],
    }
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Before", x=list(before.keys()), y=list(before.values()), marker_color="#b42318"))
    fig.add_trace(go.Bar(name="After deterministic actions", x=list(after.keys()), y=list(after.values()), marker_color="#0f766e"))
    fig.update_layout(
        title="Before vs After Data Health",
        barmode="group",
        yaxis_title="Records",
        margin=dict(l=20, r=20, t=60, b=80),
        annotations=[
            dict(
                text=f"Clean export rows: {len(bundle['clean_export_df']):,} of {source_rows:,}",
                xref="paper",
                yref="paper",
                x=0,
                y=1.12,
                showarrow=False,
                align="left",
            )
        ],
    )
    return fig


def build_weight_fix_figure(bundle: dict[str, Any]) -> go.Figure:
    rows = []
    for finding in bundle["findings"]:
        if finding["issue_type"] != "weight_decimal_shift":
            continue
        evidence = finding["evidence"]
        rows.append(
            {
                "record_id": finding["record_ids"][0],
                "original_weight": evidence["weight_kg"],
                "fixed_weight": evidence["fixed_weight_kg"],
                "peer_median": evidence["peer_median_kg"],
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["record_id"], y=df["original_weight"], mode="markers", name="Original", marker=dict(color="#b42318", size=9)))
    fig.add_trace(go.Scatter(x=df["record_id"], y=df["fixed_weight"], mode="markers", name="Fixed", marker=dict(color="#0f766e", size=9)))
    fig.add_trace(go.Scatter(x=df["record_id"], y=df["peer_median"], mode="markers", name="Part median", marker=dict(color="#2563eb", size=7)))
    fig.update_layout(title="Weight Decimal Shift Fixes", yaxis_title="kg", xaxis_title="Record ID", margin=dict(l=20, r=20, t=60, b=80))
    return fig


def _default_chart_for_topic(topic: str) -> str:
    return {
        "overview": "health_before_after",
        "duplicates": "duplicates_by_plant",
        "customers": "orphans_by_plant",
        "quantities": "quantity_issues",
        "dates": "date_issues",
        "weights": "weight_fixes",
        "units": "unit_distribution",
        "actions": "health_before_after",
    }.get(topic, "health_before_after")


def _findings_records(bundle: dict[str, Any], issue_type: str) -> list[dict[str, Any]]:
    return [finding for finding in bundle["findings"] if finding["issue_type"] == issue_type]


def _bar_from_records(rows: list[dict[str, Any]], field: str, y_label: str, title: str) -> go.Figure:
    if not rows:
        return go.Figure()
    df = pd.DataFrame(rows)
    counts = df[field].astype(str).value_counts().reset_index()
    counts.columns = [field, "count"]
    return px.bar(counts, x=field, y="count", labels={field: field.replace("_", " ").title(), "count": y_label}, title=title)
