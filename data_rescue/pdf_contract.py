from __future__ import annotations

import datetime as dt
from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


CONTRACT_TEMPLATE = {
    "document_title": "Data Remediation and Audit Support Agreement",
    "version": "1.0",
    "governing_note": (
        "Draft operational agreement for review by compliance, legal, and data owners. "
        "This document is not legal advice and should be approved before external use."
    ),
    "standard_sections": [
        "Purpose",
        "Scope of Data Rescue",
        "Responsibilities",
        "Evidence and Audit Trail",
        "Deliverables",
        "Limitations",
        "Signatures",
    ],
}


def fallback_contract_intent(message: str) -> dict[str, Any]:
    cleaned = " ".join(message.split())
    counterparty = "Compliance Officer"
    purpose = "reviewing and signing the Harven Manufacturing data remediation packet"

    lowered = cleaned.lower()
    if " for " in lowered:
        after_for = cleaned[lowered.index(" for ") + 5 :]
        purpose = after_for.strip(" .") or purpose
    if " with " in lowered:
        after_with = cleaned[lowered.index(" with ") + 6 :]
        counterparty = after_with.split(" for ")[0].strip(" .") or counterparty

    return {
        "contract_kind": "data_remediation_audit_support",
        "requesting_party": "Harven Manufacturing",
        "counterparty": counterparty,
        "purpose": purpose,
        "effective_date": dt.date.today().isoformat(),
        "include_data_context": True,
        "special_terms": [],
    }


def generate_contract_packet(
    contract_intent: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    contract_json = build_contract_json(contract_intent, bundle)
    pdf_bytes = render_contract_pdf(contract_json)
    safe_counterparty = "".join(
        char.lower() if char.isalnum() else "_" for char in contract_json["counterparty"]
    ).strip("_")
    filename = f"data_remediation_agreement_{safe_counterparty or 'counterparty'}.pdf"
    trace = [
        {
            "agent": "Contract Intent Parser",
            "tool": "llm_or_keyword_parse",
            "result": "Parsed party, purpose, effective date, and data-context flag.",
        },
        {
            "agent": "Template Mapper",
            "tool": "json_contract_template",
            "result": f"Mapped to {CONTRACT_TEMPLATE['document_title']} template.",
        },
        {
            "agent": "Clause Builder",
            "tool": "deterministic_clause_assembly",
            "result": "Inserted audit metrics, obligations, deliverables, and limitations.",
        },
        {
            "agent": "PDF Renderer",
            "tool": "reportlab",
            "result": f"Rendered {len(pdf_bytes):,} bytes.",
        },
    ]
    return {
        "contract_json": contract_json,
        "pdf_bytes": pdf_bytes,
        "filename": filename,
        "trace": trace,
    }


def build_contract_json(contract_intent: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    summary = bundle["summary"]
    action_counts = summary.get("action_counts", {})
    issue_counts = summary.get("issue_counts", {})
    effective_date = contract_intent.get("effective_date") or dt.date.today().isoformat()
    purpose = contract_intent.get("purpose") or "supporting the Track 01 data rescue audit packet"

    return {
        "template": CONTRACT_TEMPLATE,
        "document_title": CONTRACT_TEMPLATE["document_title"],
        "requesting_party": contract_intent.get("requesting_party") or "Harven Manufacturing",
        "counterparty": contract_intent.get("counterparty") or "Compliance Officer",
        "effective_date": effective_date,
        "purpose": purpose,
        "data_context": {
            "company": summary["company"],
            "audit_date": summary["audit_date"],
            "source_rows": summary["source_rows"],
            "ranked_findings": summary["finding_count"],
            "confirmed_affected_records": summary["confirmed_affected_records"],
            "auto_fixed_records": summary["auto_fixed_records"],
            "quarantined_records": summary["quarantined_records"],
            "escalated_records": summary["escalated_records"],
            "action_counts": action_counts,
            "issue_counts": issue_counts,
        },
        "responsibilities": [
            "Data steward will maintain the clean export and action log produced by RescueLedger.",
            "Compliance owner will review escalated records before final regulatory sign-off.",
            "Plant and customer-master owners will resolve orphan customer IDs, impossible quantities, and date contradictions.",
            "No party will treat deterministic auto-fixes as legal approval without owner review.",
        ],
        "deliverables": [
            "Clean CSV export with duplicate records excluded.",
            "Remediation action log with rule-backed reasons.",
            "Ranked findings JSON and sign-off narrative.",
            "Owner-review list for unresolved escalations.",
        ],
        "limitations": [
            "This agreement is a draft operational template, not legal advice.",
            "The pipeline does not invent missing customer, quantity, or date values.",
            "Final audit readiness depends on closure of escalated records.",
        ],
        "special_terms": contract_intent.get("special_terms") or [],
    }


def render_contract_pdf(contract: dict[str, Any]) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=LETTER,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="SmallMuted",
            parent=styles["Normal"],
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#4b5563"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHead",
            parent=styles["Heading2"],
            fontSize=13,
            leading=16,
            spaceBefore=12,
            spaceAfter=6,
            textColor=colors.HexColor("#111827"),
        )
    )

    story: list[Any] = [
        Paragraph(contract["document_title"], styles["Title"]),
        Paragraph(f"Effective date: {contract['effective_date']}", styles["Normal"]),
        Paragraph(
            f"Parties: {contract['requesting_party']} and {contract['counterparty']}",
            styles["Normal"],
        ),
        Spacer(1, 0.12 * inch),
        Paragraph(contract["template"]["governing_note"], styles["SmallMuted"]),
    ]

    _add_section(story, styles, "Purpose", contract["purpose"])
    _add_section(
        story,
        styles,
        "Scope of Data Rescue",
        (
            "This agreement covers review and remediation support for the Harven Manufacturing "
            "Track 01 warehouse and customer-master datasets."
        ),
    )

    context = contract["data_context"]
    rows = [
        ["Metric", "Value"],
        ["Source rows", f"{context['source_rows']:,}"],
        ["Ranked findings", f"{context['ranked_findings']:,}"],
        ["Confirmed affected records", f"{context['confirmed_affected_records']:,}"],
        ["Auto-fixed records", f"{context['auto_fixed_records']:,}"],
        ["Quarantined duplicate records", f"{context['quarantined_records']:,}"],
        ["Escalated records", f"{context['escalated_records']:,}"],
    ]
    table = Table(rows, colWidths=[2.7 * inch, 2.3 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111827")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([Paragraph("Evidence Snapshot", styles["SectionHead"]), table])

    _add_bullets(story, styles, "Responsibilities", contract["responsibilities"])
    _add_bullets(story, styles, "Deliverables", contract["deliverables"])
    _add_bullets(story, styles, "Limitations", contract["limitations"])
    if contract["special_terms"]:
        _add_bullets(story, styles, "Special Terms", contract["special_terms"])

    story.extend(
        [
            Paragraph("Signatures", styles["SectionHead"]),
            Spacer(1, 0.18 * inch),
            Paragraph("Harven Manufacturing: ______________________________ Date: ____________", styles["Normal"]),
            Spacer(1, 0.18 * inch),
            Paragraph(f"{contract['counterparty']}: ______________________________ Date: ____________", styles["Normal"]),
        ]
    )

    doc.build(story)
    return buffer.getvalue()


def _add_section(story: list[Any], styles, title: str, text: str) -> None:
    story.append(Paragraph(title, styles["SectionHead"]))
    story.append(Paragraph(text, styles["Normal"]))


def _add_bullets(story: list[Any], styles, title: str, bullets: list[str]) -> None:
    story.append(Paragraph(title, styles["SectionHead"]))
    for bullet in bullets:
        story.append(Paragraph(f"- {bullet}", styles["Normal"]))
