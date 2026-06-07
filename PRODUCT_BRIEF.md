# Product Brief: RescueLedger

## User
Compliance officers at manufacturers who must prepare messy operational data for a regulatory audit and do not know SQL or database tooling.

## One-Sentence Product
RescueLedger reads a corrupted manufacturing CSV, finds the audit-risky records, ranks the worst problems first, takes defensible repair or escalation actions, and produces a signable audit narrative.

## Success
- A compliance officer can load Harven Manufacturing's dataset and customer master without opening a database.
- The product separates confirmed defects from lower-confidence policy risks.
- Every ranked finding explains why it matters to the audit.
- Every action has a rule-backed reason, an owner, and a disposition: auto-fixed, quarantined, flagged, or escalated.
- The officer can download a cleaned CSV, a remediation action log, and a human-readable report.
- Cognee stores the brief, findings, decisions, and report so agents can retrieve connected audit context later.

## Will Not Build
- No black-box auto-correction for orphan customers, negative quantities, or impossible dates.
- No database migration or ERP write-back.
- No hidden LLM-generated changes. Models may explain and retrieve context, but fixes come from explicit rules and logged evidence.
- No broad BI dashboard. The workflow is built for the four-day audit rescue.

## Demo Story
The officer opens RescueLedger, uses the bundled Track 01 data, reviews the pipeline from brief to sign-off, accepts deterministic fixes, escalates unresolved records, and downloads the audit packet.
