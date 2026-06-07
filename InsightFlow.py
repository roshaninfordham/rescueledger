import datetime as dt
import html
import json
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from data_rescue.agentic import run_agentic_rescue
from data_rescue.assistant import (
    answer_assistant_message,
    build_health_before_after_figure,
    make_figure,
    make_table,
)
from data_rescue.cognee_memory import (
    DATASET_NAME,
    ask_cognee_memory,
    build_cognee_memory,
    cognee_status,
)
from data_rescue.llm_client import llm_status
from data_rescue.pipeline import (
    DEFAULT_AUDIT_DATE,
    DEFAULT_CUSTOMERS_PATH,
    DEFAULT_DATA_PATH,
    PROJECT_ROOT,
    load_default_data,
)


load_dotenv()

st.set_page_config(
    page_title="RescueLedger | Data Rescue",
    page_icon="RL",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    :root {
      --border: #d8dee8;
      --ink: #172033;
      --muted: #5b6575;
      --band: #f6f8fb;
      --accent: #0f766e;
      --danger: #b42318;
    }
    .main .block-container {
      padding-top: 1.6rem;
      max-width: 1440px;
    }
    h1, h2, h3 {
      letter-spacing: 0;
      color: var(--ink);
    }
    .lede {
      color: var(--muted);
      font-size: 1rem;
      margin-top: -0.4rem;
    }
    .agent-strip {
      display: grid;
      grid-template-columns: repeat(3, minmax(180px, 1fr));
      gap: 12px;
      margin: 14px 0 4px 0;
    }
    .agent {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      background: #ffffff;
    }
    .agent b {
      display: block;
      color: var(--ink);
      font-size: 0.95rem;
      margin-bottom: 4px;
    }
    .agent span {
      color: var(--muted);
      font-size: 0.86rem;
    }
    .callout {
      border-left: 4px solid var(--accent);
      background: var(--band);
      padding: 12px 14px;
      margin: 12px 0;
    }
    .danger {
      border-left-color: var(--danger);
    }
    .small-muted {
      color: var(--muted);
      font-size: 0.86rem;
    }
    .trace-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(260px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }
    .trace-card {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
      background: #fff;
      min-height: 190px;
    }
    .trace-top {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: flex-start;
      margin-bottom: 8px;
    }
    .trace-name {
      font-weight: 750;
      color: var(--ink);
      font-size: 1rem;
    }
    .trace-role {
      color: var(--muted);
      font-size: 0.83rem;
      margin-top: 2px;
    }
    .trace-pill {
      border-radius: 999px;
      color: white;
      padding: 3px 9px;
      font-size: 0.75rem;
      white-space: nowrap;
    }
    .tool-chip {
      display: inline-block;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 3px 8px;
      margin: 2px 4px 4px 0;
      color: var(--ink);
      background: var(--band);
      font-size: 0.76rem;
    }
    .trace-section-title {
      color: var(--muted);
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      margin-top: 8px;
      margin-bottom: 2px;
    }
    .trace-text {
      color: var(--ink);
      font-size: 0.87rem;
      line-height: 1.4;
    }
    @media (max-width: 900px) {
      .agent-strip { grid-template-columns: 1fr; }
      .trace-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def _load_default_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_default_data()


@st.cache_data(show_spinner=False)
def _run_agentic_cached(
    records_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    audit_date: dt.date,
) -> dict:
    return run_agentic_rescue(records_df, customers_df, audit_date=audit_date, use_llm=False)


def _read_product_brief() -> str:
    brief_path = PROJECT_ROOT / "PRODUCT_BRIEF.md"
    return brief_path.read_text(encoding="utf-8")


def _download_name(prefix: str, extension: str) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}.{extension}"


def _filter_findings(findings_df: pd.DataFrame) -> pd.DataFrame:
    filtered = findings_df.copy()
    with st.container():
        c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1.4])
        severities = c1.multiselect(
            "Severity",
            sorted(filtered["severity"].unique()),
            default=sorted(filtered["severity"].unique()),
        )
        actions = c2.multiselect(
            "Action",
            sorted(filtered["action_type"].unique()),
            default=sorted(filtered["action_type"].unique()),
        )
        issue_types = c3.multiselect(
            "Issue type",
            sorted(filtered["issue_type"].unique()),
            default=sorted(filtered["issue_type"].unique()),
        )
        record_query = c4.text_input("Record ID contains", "")

    filtered = filtered[
        filtered["severity"].isin(severities)
        & filtered["action_type"].isin(actions)
        & filtered["issue_type"].isin(issue_types)
    ]
    if record_query:
        filtered = filtered[filtered["record_ids_text"].str.contains(record_query, case=False, na=False)]
    return filtered.sort_values("rank")


def _agent_trace_html(trace: list[dict], latest_name: str | None = None) -> str:
    if not trace:
        return "<div class='callout'>No agent run yet.</div>"

    cards = []
    for step in trace:
        color = html.escape(step.get("color", "#334155"))
        model = step.get("llm", {}).get("model") or step.get("model_route", "deterministic")
        llm_used = "LLM" if step.get("llm", {}).get("used") else "rules"
        latest = " latest" if latest_name == step.get("name") else ""
        tools = "".join(
            f"<span class='tool-chip'>{html.escape(tool['tool'])} · {tool['elapsed_ms']}ms</span>"
            for tool in step.get("tools", [])
        )
        cards.append(
            f'<div class="trace-card{latest}">'
            f'<div class="trace-top"><div>'
            f'<div class="trace-name">{html.escape(step["agent_id"])} · {html.escape(step["name"])}</div>'
            f'<div class="trace-role">{html.escape(step["role"])}</div>'
            f'</div><span class="trace-pill" style="background:{color}">{html.escape(llm_used)}</span></div>'
            f'<div class="trace-section-title">Tool calls</div><div>{tools}</div>'
            f'<div class="trace-section-title">Reasoning summary</div>'
            f'<div class="trace-text">{html.escape(step.get("reasoning_summary", ""))}</div>'
            f'<div class="trace-section-title">Action</div>'
            f'<div class="trace-text">{html.escape(step.get("action_summary", ""))}</div>'
            f'<div class="small-muted">Model route: {html.escape(str(model))} · '
            f'Confidence: {step.get("confidence", 0):.0%}</div>'
            f'</div>'
        )
    return "<div class='trace-grid'>" + "".join(cards) + "</div>"


def _run_live_agentic(records_df: pd.DataFrame, customers_df: pd.DataFrame, audit_date: dt.date, use_llm: bool) -> dict:
    progress = st.progress(0, text="Starting agent run")
    trace_box = st.empty()

    def _callback(trace: list[dict], latest: dict | None) -> None:
        progress.progress(
            min(1.0, len(trace) / 6),
            text=f"{latest['name']} completed" if latest else "Running agents",
        )
        trace_box.markdown(
            _agent_trace_html(trace, latest.get("name") if latest else None),
            unsafe_allow_html=True,
        )
        time.sleep(0.2)

    bundle = run_agentic_rescue(
        records_df,
        customers_df,
        audit_date=audit_date,
        use_llm=use_llm,
        callback=_callback,
    )
    progress.progress(1.0, text="Agent run complete")
    return bundle


def _render_assistant_payload(payload: dict, bundle: dict, message_index: int) -> None:
    st.markdown(payload["answer"])
    if payload.get("action_points"):
        st.markdown("**Actionable points**")
        for point in payload["action_points"]:
            st.markdown(f"- {point}")

    visualizations = payload.get("visualizations", [])
    if visualizations:
        for viz_index, spec in enumerate(visualizations):
            st.plotly_chart(
                make_figure(spec, bundle),
                use_container_width=True,
                key=f"assistant_plot_{message_index}_{viz_index}_{spec['type']}",
            )

    tables = payload.get("tables", [])
    for spec in tables:
        st.markdown(f"**{spec['title']}**")
        st.dataframe(make_table(spec, bundle), use_container_width=True, hide_index=True)

    packet = payload.get("contract_packet")
    if packet:
        st.markdown("**PDF generation pipeline**")
        st.dataframe(pd.DataFrame(packet["trace"]), use_container_width=True, hide_index=True)
        st.download_button(
            "Download generated PDF",
            data=packet["pdf_bytes"],
            file_name=packet["filename"],
            mime="application/pdf",
            key=f"contract_download_{message_index}",
            use_container_width=True,
        )
        with st.expander("Parsed contract JSON"):
            st.json(packet["contract_json"])


with st.sidebar:
    st.header("Dataset")
    dataset_mode = st.radio(
        "Source",
        ["Bundled Harven sample", "Upload CSVs"],
        horizontal=False,
    )

    if dataset_mode == "Bundled Harven sample":
        records_df, customers_df = _load_default_data()
        st.caption(f"Records: {DEFAULT_DATA_PATH.relative_to(PROJECT_ROOT)}")
        st.caption(f"Customers: {DEFAULT_CUSTOMERS_PATH.relative_to(PROJECT_ROOT)}")
    else:
        records_file = st.file_uploader("Warehouse records CSV", type=["csv"])
        customers_file = st.file_uploader("Customer master CSV", type=["csv"])
        if records_file and customers_file:
            records_df = pd.read_csv(records_file)
            customers_df = pd.read_csv(customers_file)
        else:
            records_df = None
            customers_df = None

    audit_date = st.date_input("Audit date", value=DEFAULT_AUDIT_DATE)

    st.divider()
    st.header("Agent Mode")
    nvidia_status = llm_status()
    llm_ready = nvidia_status["ready"]
    use_llm = st.toggle(
        "Use NVIDIA LLM reasoning",
        value=llm_ready,
        disabled=not llm_ready,
    )
    if llm_ready:
        st.caption("NVIDIA routes detected. Agents will request bounded reasoning summaries.")
    else:
        st.caption("No NVIDIA keys detected. Agents will run with deterministic reasoning summaries.")
    with st.expander("Model routes"):
        for route_name, route in nvidia_status["routes"].items():
            st.caption(f"{route_name}: {'set' if route['api_key_set'] else 'missing'} · {route['model']}")

    run_clicked = st.button("Run live agentic rescue", type="primary", use_container_width=True)

    st.divider()
    st.header("Cognee")
    status = cognee_status()
    st.caption(f"Installed: {'yes' if status['installed'] else 'no'}")
    st.caption(f"LLM key: {'set' if status['has_llm_key'] else 'missing'}")
    st.caption(f"Provider: {status['provider']} / {status['model']}")
    st.caption(
        f"Embeddings: {status['embedding_provider']} / {status['embedding_model']} "
        f"({'mock demo mode' if status['mock_embedding'] else status['embedding_source']})"
    )
    st.caption(f"Connection test: {'skipped' if status['skip_connection_test'] else 'live check'}")
    st.caption(f"Graph extraction: {'enabled' if status['run_cognify'] else 'stored packet only'}")


if records_df is None or customers_df is None:
    st.title("RescueLedger")
    st.info("Upload both CSV files to run the rescue pipeline.")
    st.stop()

if run_clicked:
    st.session_state.bundle = _run_live_agentic(records_df, customers_df, audit_date, use_llm)
    st.session_state.audit_date = audit_date
elif "bundle" not in st.session_state or st.session_state.get("audit_date") != audit_date:
    with st.spinner("Preparing deterministic agent baseline..."):
        st.session_state.bundle = _run_agentic_cached(records_df, customers_df, audit_date)
        st.session_state.audit_date = audit_date

bundle = st.session_state.bundle
summary = bundle["summary"]
findings_df = bundle["findings_df"]
actions_df = bundle["actions_df"]
clean_df = bundle["clean_df"]
clean_export_df = bundle["clean_export_df"]

if "assistant_messages" not in st.session_state:
    st.session_state.assistant_messages = [
        {
            "role": "assistant",
            "payload": {
                "type": "analysis",
                "answer": (
                    "Ask me about duplicates, orphan customers, negative quantities, date contradictions, "
                    "weight fixes, before/after results, or say: generate a contract with the compliance "
                    "officer for audit remediation."
                ),
                "action_points": [
                    "I will generate charts and tables from the current rescue run.",
                    "For contracts, I parse intent and then use a deterministic PDF template.",
                ],
                "visualizations": [{"type": "health_before_after", "title": "Before vs After Data Health"}],
                "tables": [{"type": "top_findings", "title": "Worst Findings"}],
            },
        }
    ]


st.title("RescueLedger")
st.markdown(
    "<p class='lede'>Harven Manufacturing audit console for finding, ranking, fixing, and explaining broken CSV data.</p>",
    unsafe_allow_html=True,
)

metric_cols = st.columns(6)
metric_cols[0].metric("Source rows", f"{summary['source_rows']:,}")
metric_cols[1].metric("Ranked findings", f"{summary['finding_count']:,}")
metric_cols[2].metric("Confirmed records", f"{summary['confirmed_affected_records']:,}")
metric_cols[3].metric("Auto-fixed", f"{summary['auto_fixed_records']:,}")
metric_cols[4].metric("Quarantined", f"{summary['quarantined_records']:,}")
metric_cols[5].metric("Escalated", f"{summary['escalated_records']:,}")

st.markdown(
    """
    <div class="agent-strip">
      <div class="agent"><b>A0 Scopewright</b><span>Defines the audit rescue boundary and success criteria.</span></div>
      <div class="agent"><b>A1 Atlas Finder</b><span>Profiles data and calls defect-detection tools.</span></div>
      <div class="agent"><b>A2 Risk Marshal</b><span>Challenges rank order and worst-first rationale.</span></div>
      <div class="agent"><b>A3 Remedy Pilot</b><span>Applies safe fixes, quarantines, flags, and escalations.</span></div>
      <div class="agent"><b>A4 Audit Scribe</b><span>Writes the signable human audit narrative.</span></div>
      <div class="agent"><b>A5 Safety Gate</b><span>Checks report boundaries and non-deceptive claims.</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs(["Agent Run", "Assistant", "Brief", "Pipeline", "Findings", "Actions", "Explain", "Cognee Memory"])

with tabs[0]:
    st.subheader("Live Agent Trace")
    mode = bundle.get("agent_mode", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("LLM requested", "yes" if mode.get("llm_requested") else "no")
    c2.metric("NVIDIA available", "yes" if mode.get("llm_available") else "no")
    c3.metric("LLM used", "yes" if mode.get("llm_used") else "no")
    st.markdown(_agent_trace_html(bundle.get("agent_trace", [])), unsafe_allow_html=True)

    with st.expander("Raw tool outputs"):
        for step in bundle.get("agent_trace", []):
            st.markdown(f"**{step['agent_id']} · {step['name']}**")
            st.json(step.get("tools", []), expanded=False)

with tabs[1]:
    st.subheader("Intelligent Compliance Assistant")
    st.markdown(
        "<div class='callout'><b>How it works:</b> LLMs parse intent and explain results; deterministic tools build charts, tables, fixes, and PDFs.</div>",
        unsafe_allow_html=True,
    )
    quick_cols = st.columns(4)
    quick_prompts = [
        "Show before and after rescue results",
        "Explain duplicate shipments with charts",
        "Which records still block sign-off?",
        "Generate a contract with the compliance officer for audit remediation",
    ]
    for index, quick_prompt in enumerate(quick_prompts):
        if quick_cols[index].button(quick_prompt, key=f"quick_prompt_{index}", use_container_width=True):
            st.session_state.pending_assistant_prompt = quick_prompt

    for index, message in enumerate(st.session_state.assistant_messages):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                _render_assistant_payload(message["payload"], bundle, index)

    prompt = st.chat_input("Ask about the rescue run, charts, or PDF contracts...")
    pending_prompt = st.session_state.pop("pending_assistant_prompt", None)
    prompt = pending_prompt or prompt
    if prompt:
        st.session_state.assistant_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Routing request through assistant agents..."):
                payload = answer_assistant_message(prompt, bundle, use_llm=use_llm)
            _render_assistant_payload(payload, bundle, len(st.session_state.assistant_messages))
        st.session_state.assistant_messages.append({"role": "assistant", "payload": payload})

with tabs[2]:
    st.markdown(_read_product_brief())

with tabs[3]:
    left, right = st.columns([1.1, 1])

    st.subheader("Before / After Rescue Results")
    st.plotly_chart(
        build_health_before_after_figure(bundle),
        use_container_width=True,
        key="pipeline_before_after_health",
    )
    before_after_cols = st.columns(4)
    before_after_cols[0].metric("Raw rows", f"{summary['source_rows']:,}")
    before_after_cols[1].metric("Clean export rows", f"{len(clean_export_df):,}", delta=f"-{summary['quarantined_records']:,} duplicates")
    before_after_cols[2].metric("Auto-fixed records", f"{summary['auto_fixed_records']:,}")
    before_after_cols[3].metric("Needs owner review", f"{summary['escalated_records']:,}")

    with left:
        st.subheader("Issue Mix")
        issue_counts = (
            findings_df.groupby("issue_type")["finding_id"]
            .count()
            .sort_values(ascending=False)
            .rename("findings")
        )
        st.bar_chart(issue_counts)

    with right:
        st.subheader("Disposition Mix")
        disposition_counts = clean_df["rescue_disposition"].value_counts().rename("records")
        st.bar_chart(disposition_counts)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Severity")
        severity_table = (
            findings_df.groupby("severity")
            .agg(findings=("finding_id", "count"), affected_rows=("affected_rows", "sum"))
            .reset_index()
            .sort_values("findings", ascending=False)
        )
        st.dataframe(severity_table, use_container_width=True, hide_index=True)
    with c2:
        st.subheader("Action Types")
        action_table = (
            actions_df.groupby("action_type")
            .agg(actions=("action_id", "count"), affected_rows=("affected_rows", "sum"))
            .reset_index()
            .sort_values("actions", ascending=False)
        )
        st.dataframe(action_table, use_container_width=True, hide_index=True)

    st.markdown(
        "<div class='callout danger'><b>Audit posture:</b> deterministic fixes and duplicate quarantines are complete; owner escalations remain open before final regulatory sign-off.</div>",
        unsafe_allow_html=True,
    )

with tabs[4]:
    st.subheader("Ranked Findings")
    filtered = _filter_findings(findings_df)
    display_cols = [
        "rank",
        "risk_score",
        "severity",
        "title",
        "issue_type",
        "action_type",
        "affected_rows",
        "affected_plants",
        "rank_reason",
        "record_ids_text",
    ]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True, height=430)

    if not filtered.empty:
        options = filtered["finding_id"].tolist()
        labels = {
            row.finding_id: f"Rank {row.rank} | {row.title} | {row.record_ids_text}"
            for row in filtered.itertuples()
        }
        selected_id = st.selectbox("Finding detail", options, format_func=lambda value: labels[value])
        finding = next(item for item in bundle["findings"] if item["finding_id"] == selected_id)

        d1, d2 = st.columns([0.9, 1.1])
        with d1:
            st.markdown(f"### {finding['title']}")
            st.write(f"Risk score: **{finding['risk_score']}**")
            st.write(f"Rank reason: {finding['rank_reason']}")
            st.write(f"Action: **{finding['action_type'].replace('_', ' ').title()}**")
            st.write(f"Disposition: {finding['disposition']}")
            st.write(f"Logged reason: {finding['reason']}")
        with d2:
            st.markdown("### Evidence")
            st.json(finding["evidence"], expanded=True)

        selected_records = clean_df[clean_df["record_id"].isin(finding["record_ids"])]
        st.dataframe(
            selected_records.head(50),
            use_container_width=True,
            hide_index=True,
            height=260,
        )

with tabs[5]:
    st.subheader("Remediation Log")
    st.dataframe(actions_df, use_container_width=True, hide_index=True, height=360)

    st.subheader("Clean Export Preview")
    preview_cols = [
        "record_id",
        "plant_id",
        "part_number",
        "part_number_canonical",
        "quantity",
        "unit",
        "weight_kg",
        "customer_id",
        "customer_company",
        "status",
        "include_in_clean_export",
        "rescue_disposition",
        "rescue_flags",
    ]
    st.dataframe(clean_df[preview_cols].head(300), use_container_width=True, hide_index=True, height=360)

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "Download clean CSV",
        clean_export_df.to_csv(index=False).encode("utf-8"),
        file_name=_download_name("harven_clean_export", "csv"),
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Download action log",
        actions_df.to_csv(index=False).encode("utf-8"),
        file_name=_download_name("harven_action_log", "csv"),
        mime="text/csv",
        use_container_width=True,
    )
    d3.download_button(
        "Download findings JSON",
        json.dumps(bundle["findings"], indent=2, default=str).encode("utf-8"),
        file_name=_download_name("harven_ranked_findings", "json"),
        mime="application/json",
        use_container_width=True,
    )
    d4.download_button(
        "Download all flagged rows",
        clean_df[clean_df["rescue_flags"] != ""].to_csv(index=False).encode("utf-8"),
        file_name=_download_name("harven_flagged_rows", "csv"),
        mime="text/csv",
        use_container_width=True,
    )

with tabs[6]:
    st.subheader("Officer Summary")
    st.markdown(bundle["narrative"])
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download sign-off HTML",
        bundle["html_report"].encode("utf-8"),
        file_name=_download_name("harven_audit_report", "html"),
        mime="text/html",
        use_container_width=True,
    )
    c2.download_button(
        "Download sign-off Markdown",
        bundle["narrative"].encode("utf-8"),
        file_name=_download_name("harven_audit_report", "md"),
        mime="text/markdown",
        use_container_width=True,
    )

with tabs[7]:
    st.subheader("Cognee Memory")
    status = cognee_status()
    if status["ready"]:
        st.markdown(
            f"<div class='callout'><b>Ready:</b> Cognee can store audit memory in dataset <code>{DATASET_NAME}</code>.</div>",
            unsafe_allow_html=True,
        )
        if status["mock_embedding"]:
            st.caption(
                "Embedding mode: demo fallback with Cognee connection tests skipped. "
                "Set real EMBEDDING_* values to use a live embedding endpoint."
            )
        else:
            st.caption(
                f"Embedding mode: {status['embedding_provider']} / {status['embedding_model']} "
                f"({status['embedding_dimensions']} dimensions)."
            )
        if not status["run_cognify"]:
            st.caption(
                "Fast demo mode stores the audit packet in Cognee and skips full graph extraction. "
                "Set COGNEE_RUN_COGNIFY=true to enable Cognee search after rebuild."
            )
    else:
        missing = []
        if not status["installed"]:
            missing.append("install `cognee` from requirements")
        if not status["has_llm_key"]:
            missing.append("set `LLM_API_KEY`")
        st.markdown(
            f"<div class='callout danger'><b>Waiting:</b> {', '.join(missing)}.</div>",
            unsafe_allow_html=True,
        )

    if st.button("Build Cognee audit memory", disabled=not status["ready"], use_container_width=True):
        with st.spinner("Storing brief, findings, action log, and narrative in Cognee..."):
            try:
                build_result = build_cognee_memory(bundle)
                st.session_state.cognee_dataset = build_result["dataset_name"]
                st.session_state.cognee_graph_ready = build_result["graph_status"] == "built"
                if build_result["graph_status"] == "built":
                    st.success(build_result["message"])
                elif build_result["graph_status"] == "failed":
                    st.warning(build_result["message"])
                else:
                    st.success(build_result["message"])
            except Exception as exc:
                st.error(str(exc)[:500])

    st.divider()
    query = st.text_input("Ask audit memory", value="Which records need owner escalation before sign-off?")
    graph_ready = st.session_state.get("cognee_graph_ready", False)
    if not graph_ready:
        st.caption("Cognee search is available after full graph extraction completes.")
    if st.button("Query Cognee", disabled=not status["ready"] or not graph_ready, use_container_width=True):
        with st.spinner("Querying Cognee memory..."):
            try:
                results = ask_cognee_memory(query, st.session_state.get("cognee_dataset", DATASET_NAME))
                for result in results:
                    st.write(result)
            except Exception as exc:
                st.error(str(exc))

st.caption("RescueLedger uses explicit audit rules for data changes. Cognee stores audit context; retrieval is enabled after full graph extraction.")
