"""Natural-language SQL chatbot with auto-generated charts.

Flow per question:
    1. Pick best free model on OpenRouter (or use sidebar override).
    2. LLM writes SQL from question + schema.
    3. Execute SQL -> pandas DataFrame.
    4. LLM writes a plain-English answer using the DataFrame.
    5. Inspect DataFrame shape -> auto-pick a chart (bar / line / pie) -> render it.

Run:  streamlit run app.py
"""
import os
import re
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

API_KEY     = os.getenv("OPENROUTER_API_KEY", "").strip()
FORCE_MODEL = os.getenv("OPENROUTER_MODEL", "").strip()
DB_PATH     = os.getenv("DB_PATH", "sales.db")
BASE_URL    = "https://openrouter.ai/api/v1"

PREFERRED = [
    "qwen/qwen-2.5-coder-32b-instruct:free",
    "deepseek/deepseek-chat-v3-0324:free",
    "deepseek/deepseek-r1:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen-2.5-72b-instruct:free",
    "google/gemini-2.0-flash-exp:free",
    "mistralai/mistral-small-3.1-24b-instruct:free",
    "meta-llama/llama-3.1-70b-instruct:free",
]

st.set_page_config(page_title="DB Chatbot", page_icon="💬", layout="wide")
st.title("💬 Talk to your database")

if not API_KEY:
    st.error("OPENROUTER_API_KEY is missing. Copy `.env.example` to `.env` and add your key.")
    st.stop()

if not Path(DB_PATH).exists():
    st.error(f"Database `{DB_PATH}` not found. Run `python create_demo_db.py` first.")
    st.stop()


# ──────────────────────────────────────────────────────────────────────────────
# Model discovery
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Fetching free models from OpenRouter…")
def list_free_models() -> list[str]:
    r = requests.get(
        f"{BASE_URL}/models",
        headers={"Authorization": f"Bearer {API_KEY}"},
        timeout=15,
    )
    r.raise_for_status()
    free = []
    for m in r.json().get("data", []):
        p = m.get("pricing", {}) or {}
        try:
            if float(p.get("prompt", "0")) == 0 and float(p.get("completion", "0")) == 0:
                free.append(m["id"])
        except (TypeError, ValueError):
            continue
    return sorted(free)


def auto_pick(free: list[str]) -> str | None:
    for p in PREFERRED:
        if p in free:
            return p
    for m in free:
        low = m.lower()
        if "instruct" in low or "chat" in low:
            return m
    return free[0] if free else None


try:
    free_models = list_free_models()
except Exception as e:
    st.error(f"Could not fetch model list from OpenRouter: {e}")
    st.stop()

if not free_models:
    st.error("No free models available on OpenRouter right now.")
    st.stop()

default_model = FORCE_MODEL if FORCE_MODEL in free_models else (auto_pick(free_models) or free_models[0])


# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────
SQL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a SQLite expert. Given a question, write ONE valid SQLite SQL query "
     "that answers it.\n\n"
     "Rules:\n"
     "- Output ONLY the SQL query. No explanation. No markdown. No ``` fences.\n"
     "- Use only the tables and columns shown in the schema.\n"
     "- Never use SELECT *. Pick the columns the question needs.\n"
     "- When grouping/aggregating, ALWAYS include the grouping label column AND "
     "the aggregate value column in SELECT (so the result can be charted).\n"
     "- Add LIMIT 20 unless the user asked for a specific number or an aggregate.\n\n"
     "Schema:\n{schema}"),
    ("human", "{question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about a database in plain English. "
     "You are given the user's question, the SQL that was run, and the result table. "
     "Give a short, direct answer based ONLY on the result. "
     "If the result is empty, say so."),
    ("human",
     "Question: {question}\n\nSQL: {sql}\n\nResult (CSV):\n{result}\n\nAnswer:"),
])


def clean_sql(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:sql)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^sql\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    return text.strip().rstrip(";")


# ──────────────────────────────────────────────────────────────────────────────
# DB + LLM
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Connecting to DB…")
def get_db():
    return SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")


def get_llm(model: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0,
        default_headers={
            "HTTP-Referer": "http://localhost",
            "X-Title": "DB Chatbot",
        },
    )


def run_sql(sql: str) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(sql, conn)


# ──────────────────────────────────────────────────────────────────────────────
# Auto chart detection
# ──────────────────────────────────────────────────────────────────────────────
def _looks_like_date(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(5)
    if sample.empty:
        return False
    try:
        pd.to_datetime(sample, errors="raise")
        return True
    except (ValueError, TypeError):
        return False


def detect_chart(df: pd.DataFrame):
    """Inspect a result DataFrame and decide what to plot.
    Returns (chart_type, x_col, y_col, color_col) or None when not chartable.
    """
    if df is None or df.empty:
        return None
    if df.shape == (1, 1):
        return None   # single scalar — show as text, not a chart

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        return None

    datetime_cols = []
    for c in df.columns:
        if c in numeric_cols:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[c]) or _looks_like_date(df[c]):
            datetime_cols.append(c)

    categorical_cols = [c for c in df.columns
                        if c not in numeric_cols and c not in datetime_cols]

    # Time series  →  line
    if datetime_cols:
        color = categorical_cols[0] if categorical_cols else None
        return ("line", datetime_cols[0], numeric_cols[0], color)

    # Categorical + numeric  →  bar (pie if very few slices and one metric)
    if categorical_cols:
        if len(df) <= 6 and len(numeric_cols) == 1 and len(categorical_cols) == 1:
            return ("pie", categorical_cols[0], numeric_cols[0], None)
        color = categorical_cols[1] if len(categorical_cols) >= 2 else None
        return ("bar", categorical_cols[0], numeric_cols[0], color)

    # Multiple numeric columns only  →  bar of all metrics
    if len(numeric_cols) >= 2:
        return ("bar", numeric_cols[0], numeric_cols[1], None)

    return None


def build_chart(df: pd.DataFrame, info):
    chart_type, x, y, color = info
    if chart_type == "line":
        df = df.copy()
        df[x] = pd.to_datetime(df[x], errors="coerce")
        df = df.sort_values(x)
        fig = px.line(df, x=x, y=y, color=color, markers=True,
                      title=f"{y} over {x}")
    elif chart_type == "bar":
        df = df.copy().sort_values(y, ascending=False)
        fig = px.bar(df, x=x, y=y, color=color, text_auto=".2s",
                     title=f"{y} by {x}")
    elif chart_type == "pie":
        fig = px.pie(df, names=x, values=y, hole=0.35,
                     title=f"{y} share by {x}")
    else:
        return None
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=400)
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Q & A pipeline
# ──────────────────────────────────────────────────────────────────────────────
def answer_question(question: str, llm) -> dict:
    schema = get_db().get_table_info()
    sql_msg = llm.invoke(SQL_PROMPT.format_messages(schema=schema, question=question))
    sql = clean_sql(sql_msg.content)

    try:
        df = run_sql(sql)
    except Exception as e:
        return {"sql": sql, "df": None, "answer": f"⚠️ SQL error: {e}", "fig": None}

    result_for_llm = "(no rows)" if df.empty else df.head(30).to_csv(index=False)
    ans_msg = llm.invoke(ANSWER_PROMPT.format_messages(
        question=question, sql=sql, result=result_for_llm,
    ))

    info = detect_chart(df)
    fig = build_chart(df, info) if info else None

    return {"sql": sql, "df": df, "answer": ans_msg.content.strip(), "fig": fig}


# ──────────────────────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────────────────────
db = get_db()

with st.sidebar:
    st.subheader("Model")
    idx = free_models.index(default_model) if default_model in free_models else 0
    chosen_model = st.selectbox(
        f"Auto-picked: `{default_model}`",
        options=free_models,
        index=idx,
        help="Free models from OpenRouter. Auto-picked the best one for SQL — change if you like.",
    )

    st.subheader("Schema")
    st.code(db.get_table_info(), language="sql")

    st.subheader("Try asking")
    st.markdown(
        "- Total revenue per category\n"
        "- Top 5 customers by spend\n"
        "- Sales per month in 2026\n"
        "- How many customers per city?\n"
        "- Top 3 products by quantity sold"
    )
    show_sql   = st.checkbox("Show generated SQL", value=True)
    show_table = st.checkbox("Show result table",   value=True)
    show_chart = st.checkbox("Auto-generate chart", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.caption(f"Model: `{chosen_model}`  |  DB: `{DB_PATH}`  |  {len(free_models)} free models available")

llm = get_llm(chosen_model)


def render_message(m: dict, idx: int):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        df = m.get("df")
        if show_table and df is not None and not df.empty:
            st.dataframe(df, use_container_width=True, hide_index=True)
        fig = m.get("fig")
        if show_chart and fig is not None:
            st.plotly_chart(fig, use_container_width=True, key=f"chart_{idx}")
        sql = m.get("sql")
        if show_sql and sql:
            with st.expander("🔍 SQL"):
                st.code(sql, language="sql")


if "messages" not in st.session_state:
    st.session_state.messages = []

for i, m in enumerate(st.session_state.messages):
    render_message(m, i)

prompt = st.chat_input("Ask a question about your data…")
if prompt:
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    render_message(user_msg, len(st.session_state.messages) - 1)

    with st.spinner("Thinking…"):
        try:
            out = answer_question(prompt, llm)
            assistant_msg = {
                "role": "assistant",
                "content": out["answer"],
                "df":  out["df"],
                "fig": out["fig"],
                "sql": out["sql"],
            }
        except Exception as e:
            assistant_msg = {
                "role": "assistant",
                "content": f"⚠️ Error from `{chosen_model}`: {e}\n\nTry a different model from the sidebar.",
                "df": None, "fig": None, "sql": None,
            }

    st.session_state.messages.append(assistant_msg)
    render_message(assistant_msg, len(st.session_state.messages) - 1)
