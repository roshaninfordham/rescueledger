from __future__ import annotations

import datetime as dt
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "track01_data_rescue.csv"
DEFAULT_CUSTOMERS_PATH = DATA_DIR / "track01_customers.csv"
DEFAULT_AUDIT_DATE = dt.date.today() + dt.timedelta(days=4)

RAW_COLUMNS = [
    "record_id",
    "plant_id",
    "part_number",
    "part_name",
    "quantity",
    "unit",
    "weight_kg",
    "production_date",
    "ship_date",
    "customer_id",
    "status",
    "last_modified",
]

PART_LABELS = {
    "BOLT": "Bolt",
    "SHFT": "Shft",
    "PLTE": "Plte",
    "BRKT": "Brkt",
    "VALV": "Valv",
    "CASE": "Case",
    "RING": "Ring",
    "GEAR": "Gear",
}

SEVERITY_BASE = {
    "critical": 90,
    "high": 76,
    "medium": 58,
    "low": 36,
}

ACTION_OWNER = {
    "auto_fix": "Data steward",
    "quarantine": "Compliance officer",
    "flag": "Compliance officer",
    "escalate": "Domain owner",
}


def load_default_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(DEFAULT_DATA_PATH), pd.read_csv(DEFAULT_CUSTOMERS_PATH)


def run_rescue_pipeline(
    records_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    audit_date: dt.date | None = None,
) -> dict[str, Any]:
    """Run the four-agent rescue workflow."""
    audit_date = audit_date or DEFAULT_AUDIT_DATE
    prepared = _prepare_records(records_df)
    customers = _prepare_customers(customers_df)

    candidate_findings = _agent_1_find(prepared, customers, audit_date)
    ranked_findings = _agent_2_rank(candidate_findings)
    clean_df, action_log = _agent_3_act(prepared, customers, ranked_findings)
    summary = _make_summary(prepared, customers, ranked_findings, action_log, audit_date)
    narrative = _agent_4_explain(summary, ranked_findings, action_log)

    findings_df = pd.DataFrame(ranked_findings)
    actions_df = pd.DataFrame(action_log)
    if not findings_df.empty:
        findings_df["record_ids_text"] = findings_df["record_ids"].apply(_join_sample)
        findings_df["evidence_json"] = findings_df["evidence"].apply(json.dumps)
        findings_df["metadata_json"] = findings_df["metadata"].apply(json.dumps)

    return {
        "audit_date": audit_date,
        "records": prepared,
        "customers": customers,
        "findings": ranked_findings,
        "findings_df": findings_df,
        "action_log": action_log,
        "actions_df": actions_df,
        "clean_df": clean_df,
        "clean_export_df": clean_df[clean_df["include_in_clean_export"]].copy(),
        "summary": summary,
        "narrative": narrative,
        "html_report": build_html_report(summary, ranked_findings, action_log, narrative),
    }


def _prepare_records(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for column in RAW_COLUMNS:
        if column not in work.columns:
            work[column] = pd.NA

    work = work[RAW_COLUMNS].copy()
    text_columns = [
        "record_id",
        "plant_id",
        "part_number",
        "part_name",
        "unit",
        "customer_id",
        "status",
    ]
    for column in text_columns:
        work[column] = work[column].astype("string").fillna("")

    work["quantity_num"] = pd.to_numeric(work["quantity"], errors="coerce")
    work["weight_kg_num"] = pd.to_numeric(work["weight_kg"], errors="coerce")
    for column in ["production_date", "ship_date", "last_modified"]:
        work[f"{column}_dt"] = pd.to_datetime(work[column], errors="coerce").dt.date

    work["part_number_display_clean"] = work["part_number"].apply(clean_part_display)
    work["part_number_canonical"] = work["part_number"].apply(canonical_part_number)
    work["expected_part_name"] = work["part_number_canonical"].apply(expected_part_name)
    return work


def _prepare_customers(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for column in ["customer_id", "company_name", "region"]:
        if column not in work.columns:
            work[column] = pd.NA
        work[column] = work[column].astype("string").fillna("")
    work["customer_id_clean"] = work["customer_id"].str.strip()
    return work


def clean_part_display(value: Any) -> str:
    return str(value).strip().upper()


def canonical_part_number(value: Any) -> str:
    return clean_part_display(value).replace("_", "-")


def expected_part_name(canonical_part: str) -> str | None:
    match = re.match(r"^([A-Z]{4})-(\d{3})$", canonical_part)
    if not match:
        return None
    prefix, number = match.groups()
    label = PART_LABELS.get(prefix, prefix.title())
    return f"{label} Assembly {number}"


def _agent_1_find(
    df: pd.DataFrame,
    customers: pd.DataFrame,
    audit_date: dt.date,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    valid_customers = set(customers["customer_id_clean"])

    _find_duplicate_shipments(findings, df)
    _find_orphan_customers(findings, df, valid_customers)
    _find_part_format_issues(findings, df)
    _find_part_name_mismatches(findings, df)
    _find_quantity_issues(findings, df)
    _find_weight_anomalies(findings, df)
    _find_date_contradictions(findings, df, audit_date)
    _find_schema_policy_risks(findings, df, audit_date)
    return findings


def _find_duplicate_shipments(findings: list[dict[str, Any]], df: pd.DataFrame) -> None:
    business_columns = [column for column in RAW_COLUMNS if column != "record_id"]
    grouped = df.groupby(business_columns, dropna=False)["record_id"].apply(list)
    for record_ids in grouped[grouped.apply(len) > 1]:
        ordered_ids = sorted(record_ids, key=_record_sort_key)
        keep_id = ordered_ids[0]
        duplicate_ids = ordered_ids[1:]
        subset = df[df["record_id"].isin(record_ids)]
        _add_finding(
            findings,
            issue_type="duplicate_shipment",
            title="Duplicate shipment record",
            severity="high",
            confidence=0.99,
            action_type="quarantine",
            disposition="Quarantine duplicate record IDs and retain earliest record ID.",
            reason=(
                "All business fields match; keeping both would overstate shipment "
                "activity during the audit."
            ),
            record_ids=ordered_ids,
            subset=subset,
            evidence={
                "matching_fields": business_columns,
                "keep_record_id": keep_id,
                "quarantine_record_ids": duplicate_ids,
            },
            metadata={
                "keep_record_id": keep_id,
                "quarantine_record_ids": duplicate_ids,
                "rule": "all_business_fields_equal",
            },
        )


def _find_orphan_customers(
    findings: list[dict[str, Any]],
    df: pd.DataFrame,
    valid_customers: set[str],
) -> None:
    mask = ~df["customer_id"].isin(valid_customers)
    for _, row in df[mask].iterrows():
        _add_finding(
            findings,
            issue_type="orphan_customer",
            title="Customer ID missing from customer master",
            severity="critical",
            confidence=0.98,
            action_type="escalate",
            disposition="Escalate to customer master owner; do not invent customer data.",
            reason="The shipment cannot be tied to an approved customer master record.",
            record_ids=[row["record_id"]],
            subset=df.loc[[row.name]],
            evidence={"customer_id": row["customer_id"], "customer_master_match": False},
            metadata={"customer_id": row["customer_id"], "rule": "foreign_key_missing"},
        )


def _find_part_format_issues(findings: list[dict[str, Any]], df: pd.DataFrame) -> None:
    mask = df["part_number"] != df["part_number_display_clean"]
    for _, row in df[mask].iterrows():
        _add_finding(
            findings,
            issue_type="part_number_format",
            title="Part number has casing or whitespace corruption",
            severity="medium",
            confidence=0.96,
            action_type="auto_fix",
            disposition="Strip surrounding whitespace and uppercase the part number.",
            reason="The normalized value preserves the same part while restoring the master format.",
            record_ids=[row["record_id"]],
            subset=df.loc[[row.name]],
            evidence={
                "original_part_number": row["part_number"],
                "fixed_part_number": row["part_number_display_clean"],
            },
            metadata={
                "field": "part_number",
                "new_value": row["part_number_display_clean"],
                "rule": "strip_uppercase",
            },
        )


def _find_part_name_mismatches(findings: list[dict[str, Any]], df: pd.DataFrame) -> None:
    mask = df["expected_part_name"].notna() & (df["part_name"] != df["expected_part_name"])
    for _, row in df[mask].iterrows():
        _add_finding(
            findings,
            issue_type="part_name_mismatch",
            title="Part name contradicts part number",
            severity="high",
            confidence=0.9,
            action_type="escalate",
            disposition="Escalate to item master owner before renaming.",
            reason="The part label and part code disagree, so the correct item identity is uncertain.",
            record_ids=[row["record_id"]],
            subset=df.loc[[row.name]],
            evidence={
                "part_number": row["part_number"],
                "part_name": row["part_name"],
                "expected_part_name": row["expected_part_name"],
            },
            metadata={"rule": "part_name_from_code"},
        )


def _find_quantity_issues(findings: list[dict[str, Any]], df: pd.DataFrame) -> None:
    bad_numeric = df[df["quantity_num"].isna()]
    for _, row in bad_numeric.iterrows():
        _add_finding(
            findings,
            issue_type="quantity_parse_error",
            title="Quantity is not numeric",
            severity="critical",
            confidence=0.99,
            action_type="escalate",
            disposition="Escalate; no safe numeric value can be inferred.",
            reason="A non-numeric quantity cannot support inventory or shipment totals.",
            record_ids=[row["record_id"]],
            subset=df.loc[[row.name]],
            evidence={"quantity": row["quantity"]},
            metadata={"field": "quantity", "rule": "numeric_parse"},
        )

    impossible = df[df["quantity_num"] <= 0]
    for _, row in impossible.iterrows():
        _add_finding(
            findings,
            issue_type="impossible_quantity",
            title="Quantity is zero or negative",
            severity="critical",
            confidence=0.99,
            action_type="escalate",
            disposition="Escalate to plant inventory owner; do not auto-correct quantity.",
            reason="Manufactured shipment quantity must be positive.",
            record_ids=[row["record_id"]],
            subset=df.loc[[row.name]],
            evidence={"quantity": row["quantity"]},
            metadata={"field": "quantity", "rule": "quantity_positive"},
        )


def _find_weight_anomalies(findings: list[dict[str, Any]], df: pd.DataFrame) -> None:
    valid = df[df["weight_kg_num"].notna()].copy()
    medians = valid.groupby("part_number_canonical")["weight_kg_num"].median()
    counts = valid.groupby("part_number_canonical")["record_id"].count()

    for _, row in valid.iterrows():
        part = row["part_number_canonical"]
        peer_count = int(counts.get(part, 0))
        if peer_count < 5:
            continue
        median = float(medians[part])
        if median <= 0:
            continue
        ratio = float(row["weight_kg_num"]) / median
        divided_ratio = abs((float(row["weight_kg_num"]) / 10) - median) / median
        if 5 <= ratio <= 15 and divided_ratio <= 0.15:
            fixed_value = round(float(row["weight_kg_num"]) / 10, 2)
            _add_finding(
                findings,
                issue_type="weight_decimal_shift",
                title="Weight appears shifted by one decimal place",
                severity="high",
                confidence=0.93,
                action_type="auto_fix",
                disposition="Divide weight_kg by 10 and log the peer-median evidence.",
                reason=(
                    "The value is about 10x the part median; dividing by 10 lands "
                    "inside the observed peer range."
                ),
                record_ids=[row["record_id"]],
                subset=df.loc[[row.name]],
                evidence={
                    "part_number_canonical": part,
                    "weight_kg": round(float(row["weight_kg_num"]), 2),
                    "peer_median_kg": round(median, 2),
                    "ratio_to_median": round(ratio, 2),
                    "fixed_weight_kg": fixed_value,
                    "peer_count": peer_count,
                },
                metadata={
                    "field": "weight_kg",
                    "new_value": fixed_value,
                    "rule": "decimal_shift_against_part_median",
                },
            )


def _find_date_contradictions(
    findings: list[dict[str, Any]],
    df: pd.DataFrame,
    audit_date: dt.date,
) -> None:
    for _, row in df.iterrows():
        record_ids = [row["record_id"]]
        evidence: dict[str, Any] = {}
        if _date_lt(row["ship_date_dt"], row["production_date_dt"]):
            evidence["ship_before_production"] = {
                "production_date": str(row["production_date"]),
                "ship_date": str(row["ship_date"]),
            }
        if _date_lt(row["last_modified_dt"], row["production_date_dt"]):
            evidence["last_modified_before_production"] = {
                "production_date": str(row["production_date"]),
                "last_modified": str(row["last_modified"]),
            }
        if evidence:
            _add_finding(
                findings,
                issue_type="date_contradiction",
                title="Dates contradict the manufacturing sequence",
                severity="critical",
                confidence=0.99,
                action_type="escalate",
                disposition="Escalate to plant scheduler; no safe date can be inferred.",
                reason="The record timeline violates production before shipment and update rules.",
                record_ids=record_ids,
                subset=df.loc[[row.name]],
                evidence=evidence,
                metadata={"rule": "production_ship_last_modified_order"},
            )

        future_fields = {}
        for field in ["production_date", "ship_date", "last_modified"]:
            value = row[f"{field}_dt"]
            if isinstance(value, dt.date) and value > audit_date:
                future_fields[field] = str(row[field])
        if future_fields and row["status"] in {"completed", "shipped", "in_qa"}:
            _add_finding(
                findings,
                issue_type="future_dated_closed_record",
                title="Record is future-dated for the audit window",
                severity="high",
                confidence=0.9,
                action_type="escalate",
                disposition="Escalate to plant owner; confirm whether date or status is wrong.",
                reason=(
                    "The record has a non-pending status but contains dates after the audit date."
                ),
                record_ids=record_ids,
                subset=df.loc[[row.name]],
                evidence={"audit_date": str(audit_date), "future_fields": future_fields},
                metadata={"rule": "non_pending_record_after_audit_date"},
            )


def _find_schema_policy_risks(
    findings: list[dict[str, Any]],
    df: pd.DataFrame,
    audit_date: dt.date,
) -> None:
    units = Counter(df["unit"].dropna().astype(str).str.strip().str.lower())
    length_units = {"mm", "cm", "m", "in", "ft"}
    if units and set(units).issubset(length_units):
        _add_finding(
            findings,
            issue_type="quantity_unit_schema_risk",
            title="Quantity unit uses length units across the file",
            severity="medium",
            confidence=0.65,
            action_type="flag",
            disposition="Flag as schema risk; require data owner confirmation before mapping units.",
            reason=(
                "The quantity column is paired only with length units. This may be a unit conflict "
                "or a mislabeled field, so it cannot be safely changed without ownership review."
            ),
            record_ids=df["record_id"].astype(str).tolist(),
            subset=df,
            evidence={"unit_distribution": dict(units), "audit_date": str(audit_date)},
            metadata={"rule": "quantity_unit_not_count_unit", "systemic": True},
        )

    status_mask = (
        df["status"].isin(["pending", "in_qa"])
        & df["ship_date_dt"].apply(lambda value: isinstance(value, dt.date) and value <= audit_date)
    )
    if status_mask.any():
        subset = df[status_mask]
        _add_finding(
            findings,
            issue_type="status_ship_date_policy_risk",
            title="Open statuses carry historical ship dates",
            severity="low",
            confidence=0.55,
            action_type="flag",
            disposition="Flag for policy review; do not alter status or ship date automatically.",
            reason=(
                "Pending and in-QA records already have ship dates in the audit period. "
                "This may be a planned-ship-date convention, but it needs sign-off."
            ),
            record_ids=subset["record_id"].astype(str).tolist(),
            subset=subset,
            evidence={
                "affected_statuses": dict(Counter(subset["status"])),
                "audit_date": str(audit_date),
            },
            metadata={"rule": "open_status_with_ship_date", "systemic": True},
        )


def _add_finding(
    findings: list[dict[str, Any]],
    issue_type: str,
    title: str,
    severity: str,
    confidence: float,
    action_type: str,
    disposition: str,
    reason: str,
    record_ids: list[str],
    subset: pd.DataFrame,
    evidence: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> None:
    finding_id = f"F-{len(findings) + 1:04d}"
    metadata = metadata or {}
    affected_plants = sorted(
        plant for plant in subset.get("plant_id", pd.Series(dtype=str)).astype(str).unique() if plant
    )
    affected_statuses = dict(Counter(subset.get("status", pd.Series(dtype=str)).astype(str)))
    findings.append(
        {
            "finding_id": finding_id,
            "issue_type": issue_type,
            "title": title,
            "severity": severity,
            "confidence": confidence,
            "action_type": action_type,
            "disposition": disposition,
            "reason": reason,
            "record_ids": [str(record_id) for record_id in record_ids],
            "affected_rows": len(record_ids),
            "affected_plants": ", ".join(affected_plants) if affected_plants else "All",
            "affected_statuses": affected_statuses,
            "evidence": evidence,
            "metadata": metadata,
            "source_agent": "Agent 1 - Find It",
            "ranking_agent": "Agent 2 - Rank It",
            "action_agent": "Agent 3 - Act On It",
        }
    )


def _agent_2_rank(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for finding in findings:
        finding["risk_score"] = _risk_score(finding)
        finding["rank_reason"] = _rank_reason(finding)

    ranked = sorted(
        findings,
        key=lambda item: (
            item["risk_score"],
            item["confidence"],
            item["affected_rows"],
            item["finding_id"],
        ),
        reverse=True,
    )
    for index, finding in enumerate(ranked, start=1):
        finding["rank"] = index
    return ranked


def _risk_score(finding: dict[str, Any]) -> int:
    base = SEVERITY_BASE[finding["severity"]]
    row_boost = min(10, math.log10(finding["affected_rows"] + 1) * 4)
    confidence_adjustment = (finding["confidence"] - 0.75) * 12
    status_boost = 0
    statuses = finding.get("affected_statuses", {})
    if statuses.get("shipped") or statuses.get("completed"):
        status_boost += 5
    if finding["action_type"] == "escalate":
        status_boost += 3
    if finding["metadata"].get("systemic"):
        status_boost -= 4
    return int(max(1, min(100, round(base + row_boost + confidence_adjustment + status_boost))))


def _rank_reason(finding: dict[str, Any]) -> str:
    exposure = "includes shipped/completed records" if (
        finding.get("affected_statuses", {}).get("shipped")
        or finding.get("affected_statuses", {}).get("completed")
    ) else "affects non-final records"
    return (
        f"{finding['severity'].title()} severity, {finding['confidence']:.0%} confidence, "
        f"{finding['affected_rows']} affected row(s), {exposure}; "
        f"recommended action is {finding['action_type'].replace('_', ' ')}."
    )


def _agent_3_act(
    df: pd.DataFrame,
    customers: pd.DataFrame,
    findings: list[dict[str, Any]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    clean = df[RAW_COLUMNS].copy()
    clean["part_number_original"] = df["part_number"]
    clean["part_number_canonical"] = df["part_number_canonical"]
    clean["include_in_clean_export"] = True
    clean["rescue_flags"] = ""
    clean["rescue_disposition"] = "kept"
    clean["rescue_reason"] = ""

    customer_lookup = customers.set_index("customer_id_clean")["company_name"].to_dict()
    region_lookup = customers.set_index("customer_id_clean")["region"].to_dict()
    clean["customer_company"] = clean["customer_id"].map(customer_lookup).fillna("")
    clean["customer_region"] = clean["customer_id"].map(region_lookup).fillna("")

    flags_by_record: dict[str, list[str]] = defaultdict(list)
    reasons_by_record: dict[str, list[str]] = defaultdict(list)
    action_log: list[dict[str, Any]] = []

    for finding in findings:
        metadata = finding["metadata"]
        action_type = finding["action_type"]
        disposition = finding["disposition"]
        field = metadata.get("field", "")
        original_preview = ""
        new_preview = ""

        if finding["issue_type"] == "duplicate_shipment":
            duplicate_ids = metadata["quarantine_record_ids"]
            clean.loc[clean["record_id"].isin(duplicate_ids), "include_in_clean_export"] = False
            clean.loc[clean["record_id"].isin(duplicate_ids), "rescue_disposition"] = "quarantined"
            _append_record_notes(flags_by_record, reasons_by_record, duplicate_ids, "duplicate_quarantined", finding["reason"])
            original_preview = ", ".join(duplicate_ids)
            new_preview = f"Excluded; kept {metadata['keep_record_id']}"
        elif action_type == "auto_fix" and field:
            for record_id in finding["record_ids"]:
                mask = clean["record_id"] == record_id
                if field == "part_number":
                    original_preview = str(clean.loc[mask, field].iloc[0])
                    new_preview = str(metadata["new_value"])
                    clean.loc[mask, field] = metadata["new_value"]
                    clean.loc[mask, "part_number_canonical"] = canonical_part_number(metadata["new_value"])
                elif field == "weight_kg":
                    original_preview = str(clean.loc[mask, field].iloc[0])
                    new_preview = str(metadata["new_value"])
                    clean.loc[mask, field] = metadata["new_value"]
                disposition_mask = mask & (clean["rescue_disposition"] != "quarantined")
                clean.loc[disposition_mask, "rescue_disposition"] = "auto_fixed"
                _append_record_notes(flags_by_record, reasons_by_record, [record_id], finding["issue_type"], finding["reason"])
        else:
            is_systemic = bool(finding["metadata"].get("systemic"))
            if not is_systemic:
                _append_record_notes(
                    flags_by_record,
                    reasons_by_record,
                    finding["record_ids"],
                    finding["issue_type"],
                    finding["reason"],
                )
            if action_type == "escalate":
                disposition_mask = (
                    clean["record_id"].isin(finding["record_ids"])
                    & (clean["rescue_disposition"] != "quarantined")
                )
                clean.loc[disposition_mask, "rescue_disposition"] = "needs_review"
            elif action_type == "flag" and not is_systemic:
                disposition_mask = (
                    clean["record_id"].isin(finding["record_ids"])
                    & (clean["rescue_disposition"] == "kept")
                )
                clean.loc[disposition_mask, "rescue_disposition"] = "flagged"

        action_log.append(
            {
                "action_id": f"A-{len(action_log) + 1:04d}",
                "finding_id": finding["finding_id"],
                "rank": finding["rank"],
                "issue_type": finding["issue_type"],
                "action_type": action_type,
                "disposition": disposition,
                "owner": ACTION_OWNER[action_type],
                "affected_rows": finding["affected_rows"],
                "record_ids": _join_sample(finding["record_ids"]),
                "field": field,
                "original_value_sample": original_preview,
                "new_value_sample": new_preview,
                "reason": finding["reason"],
                "rule": metadata.get("rule", ""),
                "logged_at": dt.datetime.now().replace(microsecond=0).isoformat(),
            }
        )

    clean["rescue_flags"] = clean["record_id"].map(lambda value: "; ".join(flags_by_record.get(value, [])))
    clean["rescue_reason"] = clean["record_id"].map(lambda value: " | ".join(reasons_by_record.get(value, [])))
    return clean, action_log


def _append_record_notes(
    flags_by_record: dict[str, list[str]],
    reasons_by_record: dict[str, list[str]],
    record_ids: list[str],
    flag: str,
    reason: str,
) -> None:
    for record_id in record_ids:
        if flag not in flags_by_record[record_id]:
            flags_by_record[record_id].append(flag)
        if reason not in reasons_by_record[record_id]:
            reasons_by_record[record_id].append(reason)


def _make_summary(
    df: pd.DataFrame,
    customers: pd.DataFrame,
    findings: list[dict[str, Any]],
    action_log: list[dict[str, Any]],
    audit_date: dt.date,
) -> dict[str, Any]:
    affected_records = {
        record_id
        for finding in findings
        for record_id in finding["record_ids"]
        if not finding["metadata"].get("systemic")
    }
    systemic_records = {
        record_id
        for finding in findings
        if finding["metadata"].get("systemic")
        for record_id in finding["record_ids"]
    }
    action_counts = dict(Counter(action["action_type"] for action in action_log))
    severity_counts = dict(Counter(finding["severity"] for finding in findings))
    issue_counts = dict(Counter(finding["issue_type"] for finding in findings))
    auto_fixed_records = {
        record_id
        for finding in findings
        if finding["action_type"] == "auto_fix"
        for record_id in finding["record_ids"]
    }
    quarantined_records = {
        record_id
        for finding in findings
        if finding["issue_type"] == "duplicate_shipment"
        for record_id in finding["metadata"].get("quarantine_record_ids", [])
    }
    escalated_records = {
        record_id
        for finding in findings
        if finding["action_type"] == "escalate"
        for record_id in finding["record_ids"]
    }

    return {
        "product": "RescueLedger",
        "company": "Harven Manufacturing",
        "audit_date": audit_date.isoformat(),
        "source_rows": int(len(df)),
        "customer_rows": int(len(customers)),
        "finding_count": int(len(findings)),
        "confirmed_affected_records": int(len(affected_records)),
        "systemic_affected_records": int(len(systemic_records)),
        "action_counts": action_counts,
        "severity_counts": severity_counts,
        "issue_counts": issue_counts,
        "auto_fixed_records": int(len(auto_fixed_records)),
        "quarantined_records": int(len(quarantined_records)),
        "escalated_records": int(len(escalated_records)),
        "top_findings": findings[:8],
        "generated_at": dt.datetime.now().replace(microsecond=0).isoformat(),
    }


def _agent_4_explain(
    summary: dict[str, Any],
    findings: list[dict[str, Any]],
    action_log: list[dict[str, Any]],
) -> str:
    top_lines = []
    for finding in findings[:5]:
        top_lines.append(
            f"- Rank {finding['rank']}: {finding['title']} "
            f"({finding['issue_type']}) affecting {finding['affected_rows']} row(s). "
            f"Action: {finding['action_type'].replace('_', ' ')}. "
            f"Reason: {finding['reason']}"
        )

    action_counts = summary["action_counts"]
    return "\n".join(
        [
            "# Harven Manufacturing Data Rescue Summary",
            "",
            f"Generated: {summary['generated_at']}",
            f"Audit date: {summary['audit_date']}",
            "",
            "## Executive Position",
            (
                f"RescueLedger reviewed {summary['source_rows']} warehouse rows against "
                f"{summary['customer_rows']} customer master rows. The pipeline produced "
                f"{summary['finding_count']} ranked findings. Confirmed record-level defects "
                f"touch {summary['confirmed_affected_records']} records, with "
                f"{summary['systemic_affected_records']} records also covered by lower-confidence "
                "schema or policy risks."
            ),
            "",
            "## Actions Taken",
            (
                f"Auto-fixes were applied to {summary['auto_fixed_records']} record(s), "
                f"{summary['quarantined_records']} duplicate record(s) were excluded from the "
                f"clean export, and {summary['escalated_records']} record(s) require owner review. "
                f"Action types logged: {action_counts}."
            ),
            "",
            "## Worst Findings",
            *top_lines,
            "",
            "## Residual Risk",
            (
                "The cleaned export is suitable for review because deterministic fixes and duplicate "
                "quarantines are logged. It is not yet suitable for unconditional regulatory sign-off "
                "until escalated customer, quantity, and date contradictions are resolved by their owners."
            ),
            "",
            "## Sign-Off",
            "Compliance owner: ____________________",
            "Date: ____________________",
        ]
    )


def build_html_report(
    summary: dict[str, Any],
    findings: list[dict[str, Any]],
    action_log: list[dict[str, Any]],
    narrative: str,
) -> str:
    top_rows = []
    for finding in findings[:20]:
        top_rows.append(
            "<tr>"
            f"<td>{finding['rank']}</td>"
            f"<td>{html.escape(finding['title'])}</td>"
            f"<td>{finding['risk_score']}</td>"
            f"<td>{finding['affected_rows']}</td>"
            f"<td>{html.escape(finding['action_type'])}</td>"
            f"<td>{html.escape(finding['reason'])}</td>"
            "</tr>"
        )

    narrative_html = "<br>".join(html.escape(line) for line in narrative.splitlines())
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Harven Data Rescue Audit Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 40px; color: #1f2937; }}
    h1, h2 {{ color: #111827; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 8px; vertical-align: top; }}
    th {{ background: #f3f4f6; text-align: left; }}
    .metric {{ display: inline-block; margin: 0 18px 18px 0; }}
    .metric strong {{ display: block; font-size: 28px; }}
    .narrative {{ white-space: normal; line-height: 1.55; }}
  </style>
</head>
<body>
  <h1>Harven Manufacturing Data Rescue Audit Report</h1>
  <div class="metric"><strong>{summary['source_rows']}</strong> Source rows</div>
  <div class="metric"><strong>{summary['finding_count']}</strong> Ranked findings</div>
  <div class="metric"><strong>{summary['auto_fixed_records']}</strong> Auto-fixed records</div>
  <div class="metric"><strong>{summary['quarantined_records']}</strong> Quarantined duplicates</div>
  <h2>Officer Narrative</h2>
  <div class="narrative">{narrative_html}</div>
  <h2>Top Findings</h2>
  <table>
    <thead>
      <tr><th>Rank</th><th>Finding</th><th>Risk</th><th>Rows</th><th>Action</th><th>Reason</th></tr>
    </thead>
    <tbody>{''.join(top_rows)}</tbody>
  </table>
  <p>Action log entries: {len(action_log)}</p>
</body>
</html>"""


def _join_sample(record_ids: list[str], limit: int = 8) -> str:
    if len(record_ids) <= limit:
        return ", ".join(record_ids)
    return ", ".join(record_ids[:limit]) + f" ... (+{len(record_ids) - limit} more)"


def _record_sort_key(record_id: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", str(record_id))
    if not match:
        return (10**9, str(record_id))
    return (int(match.group(1)), str(record_id))


def _date_lt(left: Any, right: Any) -> bool:
    return isinstance(left, dt.date) and isinstance(right, dt.date) and left < right
