import os
import datetime
import warnings
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(
    page_title="Ask Your CSV | Groq AI",
    page_icon="📊",
    layout="wide"
)

# Initialize Groq client
if not GROQ_API_KEY:
    st.error("⚠️ Missing GROQ_API_KEY in .env file!")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)


def export_conversation():
    """Export conversation history as HTML"""
    if not st.session_state.messages:
        return None

    html_start = """
    <html>
    <head><style>
        body { font-family: sans-serif; margin: 40px; line-height: 1.6; }
        .user { background: #f0f2f6; padding: 15px; border-radius: 10px; }
        .assistant { background: #ffffff; border: 1px solid #ddd; padding: 15px; }
        pre { background: #262730; color: white; padding: 10px; }
    </style></head>
    <body><h1>📊 Data Analysis Report</h1>
    """
    now_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    html_content = html_start + f"<p>Generated: {now_str}</p><hr>"

    for msg in st.session_state.messages:
        role = "User Question" if msg["role"] == "user" else "AI Analysis"
        div_class = msg["role"]
        # Wrap long strings to satisfy E501
        raw_content = msg["content"]
        clean_content = raw_content.replace("```python", "<pre>").replace(
            "```", "</pre>"
        )
        html_content += f'<div class="{div_class}"><strong>{role}:</strong>'
        html_content += f'<br>{clean_content}</div>'

    html_content += "</body></html>"
    return html_content


if "messages" not in st.session_state:
    st.session_state.messages = []
if "df" not in st.session_state:
    st.session_state.df = None
if "data_summary" not in st.session_state:
    st.session_state.data_summary = None

st.title("📊 Ask Your CSV (Groq AI Agent)")

with st.sidebar:
    st.header("📁 Data Upload")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            st.session_state.data_summary = {
                "shape": df.shape,
                "columns": df.columns.tolist(),
                "stats": df.describe().to_dict() if not df.empty else {}
            }
            st.success(f"✅ {df.shape[0]} rows loaded")
            with st.expander("Preview"):
                st.dataframe(df.head())
        except Exception as e:
            st.error(f"Error: {str(e)}")

    if st.session_state.messages:
        st.markdown("---")
        report_html = export_conversation()
        st.download_button(
            "📥 Download Report",
            data=report_html,
            file_name=f"report_{datetime.datetime.now():%H%M%S}.html",
            mime="text/html"
        )

if st.session_state.df is not None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "fig" in msg and msg["fig"] is not None:
                st.pyplot(msg["fig"])

    u_input = st.chat_input("Ask a question about your data...")

    if u_input:
        st.session_state.messages.append({"role": "user", "content": u_input})
        with st.chat_message("user"):
            st.markdown(u_input)

        df = st.session_state.df
        summ = st.session_state.data_summary
        ctx = f"Cols: {summ['columns']}\nStats: {summ['stats']}"
        sys_p = f"You are a data analyst. Data is in `df`.\n{ctx}"

        hist = [{"role": "system", "content": sys_p}]
        for m in st.session_state.messages[-6:]:
            hist.append({"role": m["role"], "content": m["content"]})

        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                try:
                    res = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=hist,
                        temperature=0.1
                    )
                    reply = res.choices[0].message.content
                    st.markdown(reply)

                    c_fig = None
                    if "```python" in reply:
                        code = reply.split("```python")[1].split("```")[0]
                        try:
                            with warnings.catch_warnings(record=True) as w:
                                warnings.simplefilter("always")
                                env = {
                                    "df": df, "pd": pd, "plt": plt,
                                    "sns": sns, "st": st
                                }
                                exec(code.strip(), env)
                                if plt.get_fignums():
                                    c_fig = plt.gcf()
                                    st.pyplot(c_fig)
                                    plt.close()
                        except Exception as err:
                            st.warning(f"⚠️ Note: {err}")
                            st.code(code, language="python")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": reply,
                        "fig": c_fig
                    })
                except Exception as api_err:
                    st.error(f"Groq API Error: {api_err}")
else:
    st.info("👈 Please upload a CSV file to start!")

st.caption("Llama 3.3 70B Analyst | Groq")