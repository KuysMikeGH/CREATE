import csv
import io
import json
import math
import os
from datetime import datetime, timezone
from urllib import error as urllib_error
from urllib import request as urllib_request

import numpy as np
import streamlit as st
import sympy as sp

from algebra_solver import (
    X,
    Y,
    graph_expression,
    parse_equation,
    solution_steps,
    solve_equation,
)


st.set_page_config(page_title="EngiGraph.io", page_icon="📈", layout="wide")


def _factorial_values(values):
    def factorial(value):
        try:
            return math.gamma(float(value) + 1)
        except (OverflowError, ValueError):
            return np.nan

    return np.vectorize(factorial, otypes=[float])(values)


def _ai_configuration():
    def secret_value(name, default=""):
        try:
            return st.secrets[name]
        except Exception:
            return os.getenv(name, default)

    base_url = str(
        secret_value("AI_BASE_URL", "https://api.openai.com/v1")
    ).rstrip("/")
    api_key = str(secret_value("AI_API_KEY", "")).strip()
    model = str(secret_value("AI_MODEL", "gpt-4o-mini")).strip()
    return api_key, base_url, model


def _request_ai(messages):
    api_key, base_url, model = _ai_configuration()
    if not api_key:
        return None

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
        }
    ).encode("utf-8")
    http_request = urllib_request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib_request.urlopen(http_request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
        return result["choices"][0]["message"]["content"].strip()
    except urllib_error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        return (
            f"The AI provider returned an HTTP {error.code} error. "
            f"{detail[:500]}"
        )
    except (urllib_error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as error:
        return f"I could not reach the AI provider: {error}"


def _local_math_tutor(question):
    lowered = question.lower().strip()
    if any(word in lowered for word in ("how", "syntax", "use", "supported")):
        return (
            "EngiGraph accepts equations and expressions such as `2x + 3`, "
            "`y = x^2 - 3x + 2`, `x^2 + y^2 = 25`, or `sin(x)`. "
            "Use `^` or `**` for powers, `pi` and `e` for constants, and "
            "supported functions like `sqrt`, `sin`, `cos`, `log`, `abs`, "
            "`floor`, `ceil`, `sign`, and `factorial`. "
            "For clarification, include the exact expression you want to solve."
        )

    expression = lowered
    for prefix in ("solve ", "graph ", "please solve ", "please graph "):
        if expression.startswith(prefix):
            expression = expression[len(prefix):].strip()
    if "=" in expression or "^" in expression or "*" in expression:
        try:
            left, right, difference = parse_equation(expression)
            has_y = Y in left.free_symbols or Y in right.free_symbols
            if has_y:
                try:
                    plotted_expression = graph_expression(left, right)
                except (ValueError, NotImplementedError, TypeError):
                    return (
                        "I recognized this as an implicit relation. "
                        f"`{sp.sstr(difference)} = 0` is graphed as a curve "
                        "in the selected x-y window."
                    )
                return (
                    f"This is an explicit function: `y = "
                    f"{sp.sstr(plotted_expression)}`. "
                    "Load it in Math Solver to see the graph."
                )
            solutions = solve_equation(difference, X)
            if isinstance(solutions, sp.FiniteSet):
                if solutions:
                    roots = ", ".join(f"x = {sp.sstr(root)}" for root in solutions)
                    return f"The real solutions are: {roots}."
                return "This equation has no real solutions."
            return f"The real solution set is: `{sp.sstr(solutions)}`."
        except (ValueError, NotImplementedError, TypeError):
            pass

    return (
        "I can help with supported equations, graph types, and syntax. "
        "Try: `solve x^2 - 4 = 0`, `graph y = sin(x)`, or "
        "`How do I enter a circle?`"
    )


def _get_ai_answer(prompt):
    system_message = {
        "role": "system",
        "content": (
            "You are EngiGraph's helpful mathematics tutor. "
            "Explain clearly, show steps, verify assumptions, and "
            "identify unsupported or ambiguous inputs. The app "
            "supports real equation solving and graphing of "
            "arithmetic expressions, functions, and implicit relations "
            "using syntax such as 2x+3, y=x^2, x^2+y^2=25, sin(x), "
            "log(x), and factorial(x)."
        ),
    }
    ai_messages = [
        system_message,
        *[
            {"role": message["role"], "content": message["content"]}
            for message in st.session_state.chat_messages[-10:]
        ],
    ]
    ai_answer = _request_ai(ai_messages)
    if ai_answer is None:
        ai_answer = _local_math_tutor(prompt)
    return ai_answer


st.markdown(
    """
    <style>
    :root {
        --ink: #f8fafc;
        --muted: #aab6c8;
        --violet: #818cf8;
        --cyan: #67e8f9;
        --panel: rgba(17, 24, 39, 0.82);
        --border: rgba(148, 163, 184, 0.16);
    }
    .stApp {
        background:
            radial-gradient(circle at 92% 8%, rgba(34, 211, 238, 0.10), transparent 24rem),
            radial-gradient(circle at 8% 18%, rgba(129, 140, 248, 0.16), transparent 28rem),
            linear-gradient(145deg, #090d18 0%, #101624 58%, #0b101a 100%);
        color: #e5e7eb;
    }
    .block-container {
        max-width: 1160px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    section[data-testid="stSidebar"] {
        background: rgba(9, 13, 24, 0.94);
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 1.35rem;
    }
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.25rem;
        border-bottom: 1px solid var(--border);
        padding: 0 0.15rem;
        margin-bottom: 1.15rem;
    }
    [data-testid="stTabs"] [role="tab"] {
        border: 0;
        border-radius: 11px 11px 4px 4px;
        padding: 0.72rem 1.05rem;
        color: var(--muted);
        transition: all 160ms ease;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: var(--ink);
        background: linear-gradient(180deg, rgba(129, 140, 248, 0.20), rgba(129, 140, 248, 0.06));
        border-bottom: 2px solid var(--violet);
    }
    [data-testid="stTabs"] [role="tab"]:hover {
        color: var(--ink);
        background: rgba(129, 140, 248, 0.08);
    }
    [data-testid="stMetric"] {
        border: 1px solid var(--border);
        border-radius: 18px;
        background:
            linear-gradient(145deg, rgba(129, 140, 248, 0.10), transparent 60%),
            var(--panel);
        padding: 1.15rem 1.2rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.14);
        transition: transform 180ms ease, border-color 180ms ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: rgba(129, 140, 248, 0.38);
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8;
    }
    [data-testid="stMetricValue"] {
        color: var(--ink);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        overflow: hidden;
    }
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {
        border-radius: 10px;
        min-height: 2.4rem;
        border: 1px solid rgba(148, 163, 184, 0.18);
        background: rgba(30, 41, 59, 0.72);
        color: #e5e7eb;
        transition: all 160ms ease;
    }
    div[data-testid="stButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        border-color: rgba(129, 140, 248, 0.52);
        background: rgba(99, 102, 241, 0.16);
        color: #ffffff;
        transform: translateY(-1px);
    }
    .hero {
        position: relative;
        overflow: hidden;
        min-height: 176px;
        padding: 2.15rem 2.35rem;
        margin-bottom: 1.35rem;
        border: 1px solid rgba(129, 140, 248, 0.24);
        border-radius: 24px;
        background:
            radial-gradient(circle at 82% 48%, rgba(103, 232, 249, 0.16), transparent 11rem),
            radial-gradient(circle at 76% 130%, rgba(129, 140, 248, 0.28), transparent 15rem),
            linear-gradient(125deg, rgba(28, 37, 68, 0.96), rgba(15, 23, 42, 0.96));
        box-shadow: 0 20px 54px rgba(0, 0, 0, 0.24);
    }
    .hero-content {
        position: relative;
        z-index: 2;
        padding-right: 175px;
    }
    .hero::after {
        content: "";
        position: absolute;
        right: -70px;
        top: -90px;
        width: 260px;
        height: 260px;
        border: 1px solid rgba(103, 232, 249, 0.12);
        border-radius: 50%;
        box-shadow:
            0 0 0 38px rgba(129, 140, 248, 0.025),
            0 0 0 76px rgba(103, 232, 249, 0.018);
    }
    .hero-guide {
        position: absolute;
        z-index: 1;
        right: 7%;
        top: 50%;
        width: 116px;
        height: 116px;
        display: grid;
        place-items: center;
        border: 1px solid rgba(165, 180, 252, 0.38);
        border-radius: 35px;
        background: linear-gradient(145deg, rgba(129, 140, 248, 0.22), rgba(103, 232, 249, 0.12));
        box-shadow: 0 14px 40px rgba(3, 7, 18, 0.28), inset 0 1px rgba(255,255,255,.12);
        transform: translateY(-50%);
        animation: guide-float 3.8s ease-in-out infinite;
        backdrop-filter: blur(8px);
    }
    .hero-guide-face {
        font-size: 3.8rem;
        filter: drop-shadow(0 6px 12px rgba(0,0,0,.24));
        animation: guide-wave 2.8s ease-in-out infinite;
    }
    .hero-sticker {
        position: absolute;
        z-index: 3;
        display: grid;
        place-items: center;
        width: 36px;
        height: 36px;
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 13px;
        background: rgba(15, 23, 42, .84);
        box-shadow: 0 8px 18px rgba(0,0,0,.22);
        font-size: 1.15rem;
        animation: sticker-drift 4s ease-in-out infinite;
    }
    .hero-sticker-one { right: 5%; top: 19%; animation-delay: -.8s; }
    .hero-sticker-two { right: 19%; bottom: 13%; animation-delay: -2.1s; }
    .hero-sticker-three { right: 3%; bottom: 16%; animation-delay: -1.3s; }
    @keyframes guide-float {
        0%, 100% { transform: translateY(-50%) rotate(-2deg); }
        50% { transform: translateY(calc(-50% - 8px)) rotate(2deg); }
    }
    @keyframes guide-wave {
        0%, 100% { transform: rotate(0) scale(1); }
        35% { transform: rotate(-7deg) scale(1.04); }
        70% { transform: rotate(5deg) scale(1.02); }
    }
    @keyframes sticker-drift {
        0%, 100% { translate: 0 0; rotate: -5deg; }
        50% { translate: 0 -7px; rotate: 7deg; }
    }
    .hero-kicker {
        color: #a5b4fc;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }
    .hero h1 {
        color: #f8fafc;
        font-size: clamp(2rem, 5vw, 3.1rem);
        line-height: 1.08;
        margin: 0;
        letter-spacing: -0.04em;
    }
    .hero p {
        color: #cbd5e1;
        font-size: 1.04rem;
        margin: 0.8rem 0 0;
        max-width: 650px;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 1rem;
    }
    .hero-badge {
        border: 1px solid rgba(203, 213, 225, 0.12);
        border-radius: 999px;
        background: rgba(15, 23, 42, 0.48);
        color: #dbeafe;
        font-size: 0.78rem;
        padding: 0.32rem 0.62rem;
        backdrop-filter: blur(8px);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        background: rgba(20, 27, 39, 0.75);
    }
    div[data-testid="stForm"] {
        border: 0;
        padding: 0;
    }
    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input {
        border-radius: 10px;
        background: rgba(15, 23, 42, 0.72);
        border-color: var(--border);
    }
    div[data-testid="stTextArea"] textarea {
        border-radius: 13px;
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(129, 140, 248, 0.22);
        font-size: 1.05rem;
        line-height: 1.55;
        padding: 0.85rem 1rem;
    }
    div[data-testid="stFormSubmitButton"] > button {
        width: 100%;
        min-height: 2.8rem;
        border: 0;
        border-radius: 10px;
        color: #fff;
        font-weight: 700;
        background: linear-gradient(100deg, #6366f1, #3b82f6);
        box-shadow: 0 5px 18px rgba(79, 70, 229, 0.28);
        transition: transform 120ms ease, filter 120ms ease;
    }
    div[data-testid="stFormSubmitButton"] > button:hover {
        filter: brightness(1.12);
        transform: translateY(-1px);
        border: 0;
    }
    .section-label {
        color: #a5b4fc;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        margin: 0 0 0.35rem;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        box-shadow: 0 14px 34px rgba(0, 0, 0, 0.12);
    }
    div[data-testid="stSuccess"],
    div[data-testid="stInfo"],
    div[data-testid="stWarning"] {
        border-radius: 12px;
    }
    div[data-testid="stCaptionContainer"] {
        color: #8f9bb0;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 16px;
        background: rgba(17, 24, 39, 0.68);
        padding: 0.15rem 0.35rem;
    }
    [data-testid="stChatMessage"]:hover {
        border-color: rgba(129, 140, 248, 0.26);
    }
    [data-testid="stChatInput"] textarea {
        border-radius: 14px;
        border: 1px solid rgba(129, 140, 248, 0.28);
    }
    .guide-card {
        display: flex;
        align-items: center;
        gap: .75rem;
        margin: .25rem 0 .65rem;
        padding: .8rem;
        border: 1px solid rgba(129, 140, 248, .25);
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(99,102,241,.14), rgba(34,211,238,.07));
    }
    .guide-avatar {
        flex: 0 0 42px;
        display: grid;
        place-items: center;
        width: 42px;
        height: 42px;
        border-radius: 14px;
        background: rgba(129,140,248,.18);
        font-size: 1.5rem;
        animation: guide-float 3.8s ease-in-out infinite;
    }
    .guide-copy {
        color: #dbeafe;
        font-size: .82rem;
        line-height: 1.4;
    }
    .guide-copy strong {
        display: block;
        color: #fff;
        font-size: .88rem;
        margin-bottom: .15rem;
    }
    @media (max-width: 700px) {
        .hero { padding: 1.6rem; }
        .hero-content { padding-right: 0; }
        .hero-guide, .hero-sticker { display: none; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: .01ms !important;
            animation-iteration-count: 1 !important;
            scroll-behavior: auto !important;
            transition-duration: .01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
        <div class="hero-content">
            <div class="hero-kicker">Interactive math workspace</div>
            <h1>EngiGraph.io</h1>
            <p>Turn equations into clear solutions and beautiful graphs.</p>
            <div class="hero-badges">
                <span class="hero-badge">Symbolic solving</span>
                <span class="hero-badge">Live graphing</span>
                <span class="hero-badge">Export ready</span>
            </div>
        </div>
        <div class="hero-guide" aria-label="Friendly AI math guide">
            <span class="hero-guide-face" role="img" aria-label="Robot guide">🤖</span>
        </div>
        <span class="hero-sticker hero-sticker-one" aria-hidden="true">✨</span>
        <span class="hero-sticker hero-sticker-two" aria-hidden="true">π</span>
        <span class="hero-sticker hero-sticker-three" aria-hidden="true">📐</span>
    </section>
    """,
    unsafe_allow_html=True,
)

if "records" not in st.session_state:
    st.session_state.records = []
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "guide_tip_index" not in st.session_state:
    st.session_state.guide_tip_index = 0

with st.sidebar:
    st.markdown("### ✦ Quick examples")
    st.caption("Choose an example to load it into the solver.")
    examples = {
        "Quadratic": "x^2 - 4 = 0",
        "Parabola": "y = x^2 - 3x + 2",
        "Sine wave": "y = sin(x)",
        "Circle": "x^2 + y^2 = 25",
        "Logarithm": "y = log(x)",
        "Absolute value": "y = abs(x)",
    }
    for label, expression in examples.items():
        if st.button(label, use_container_width=True, key=f"example_{label}"):
            st.session_state.equation_input = expression
            st.rerun()

    guide_tips = [
        "Try `x^2 - 4 = 0` to find roots and see them marked on the graph.",
        "Use `y = sin(x)` to explore a function, or `x^2 + y^2 = 25` for a circle.",
        "Need help? Ask me about equations, graph types, or supported syntax.",
    ]
    with st.container():
        st.markdown(
            f"""
            <div class="guide-card">
                <div class="guide-avatar" aria-hidden="true">🧙‍♀️</div>
                <div class="guide-copy">
                    <strong>Your math sidekick</strong>
                    {guide_tips[st.session_state.guide_tip_index]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if st.button("✨ Another tip", use_container_width=True, key="next_guide_tip"):
        st.session_state.guide_tip_index = (
            st.session_state.guide_tip_index + 1
        ) % len(guide_tips)
        st.rerun()

    st.divider()
    st.markdown("### View presets")
    if st.button("Standard  [-10, 10]", use_container_width=True):
        st.session_state.x_min = -10.0
        st.session_state.x_max = 10.0
        st.session_state.y_min = -10.0
        st.session_state.y_max = 10.0
        st.rerun()
    if st.button("Zoomed  [-5, 5]", use_container_width=True):
        st.session_state.x_min = -5.0
        st.session_state.x_max = 5.0
        st.session_state.y_min = -5.0
        st.session_state.y_max = 5.0
        st.rerun()
    if st.button("Wide  [-20, 20]", use_container_width=True):
        st.session_state.x_min = -20.0
        st.session_state.x_max = 20.0
        st.session_state.y_min = -20.0
        st.session_state.y_max = 20.0
        st.rerun()

    st.divider()
    with st.expander("✦ AI Assistant", expanded=False):
        st.caption("Available in every tab")
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

        for message in st.session_state.chat_messages[-4:]:
            with st.chat_message(
                message["role"],
                avatar="🧙‍♀️" if message["role"] == "assistant" else "🙂",
            ):
                st.markdown(message["content"])

        if prompt := st.chat_input(
            "Ask EngiGraph",
            key="sidebar_ai_chat",
        ):
            st.session_state.chat_messages.append(
                {"role": "user", "content": prompt}
            )
            with st.spinner("Thinking"):
                ai_answer = _get_ai_answer(prompt)
            st.session_state.chat_messages.append(
                {"role": "assistant", "content": ai_answer}
            )
            st.rerun()

dashboard_tab, solver_tab, history_tab, ai_tab, about_tab = st.tabs(
    ["Dashboard", "Math Solver", "Records / History", "AI Tutor", "About"]
)

with dashboard_tab:
    records = st.session_state.records
    unique_equations = {record["equation"] for record in records}
    st.markdown(
        '<div class="section-label">Session overview</div>',
        unsafe_allow_html=True,
    )
    metric_col, unique_col, latest_col = st.columns(3)
    metric_col.metric("Successful solves", len(records))
    unique_col.metric("Unique equations", len(unique_equations))
    latest_col.metric(
        "Latest solve",
        records[0]["timestamp"][11:16] if records else "None",
    )
    if not records:
        with st.container(border=True):
            welcome_col, action_col = st.columns([2, 1])
            with welcome_col:
                st.markdown("#### Start with something visual")
                st.write(
                    "Try a function, solve a polynomial, or explore an implicit curve."
                )
            with action_col:
                st.write("")
                if st.button("Load a parabola", use_container_width=True):
                    st.session_state.equation_input = "y = x^2 - 3x + 2"
                    st.rerun()
    st.subheader("Recent activity")
    if records:
        st.dataframe(
            records[:10],
            use_container_width=True,
            hide_index=True,
            column_config={
                "timestamp": st.column_config.TextColumn("Time (UTC)", width="medium"),
                "equation": st.column_config.TextColumn("Equation", width="large"),
                "variable": st.column_config.TextColumn("Variable"),
                "result": st.column_config.TextColumn("Result", width="large"),
            },
        )
    else:
        st.info("Solve an equation to start your history.")

with solver_tab:
    st.markdown(
        '<div class="section-label">Expression laboratory</div>',
        unsafe_allow_html=True,
    )
    with st.form("equation_form"):
        st.markdown(
            '<div class="section-label">Your expression or equation</div>',
            unsafe_allow_html=True,
        )
        equation = st.text_area(
            "Type an expression or equation",
            value="2x + 3",
            key="equation_input",
            height=90,
            help=(
                "A bare expression such as sin(x) is graphed as y = sin(x). "
                "Use x and y for implicit relations. Multiplication may be "
                "written as 2x or 2*x."
            ),
            label_visibility="collapsed",
            placeholder="For example: sin(x), y=2x+3, x^2+y^2=25, or x^2=4",
        )
        st.caption("Graph window")
        x_min_col, x_max_col, y_min_col, y_max_col = st.columns(4)
        with x_min_col:
            x_min = st.number_input("x minimum", value=-10.0, step=1.0, key="x_min")
        with x_max_col:
            x_max = st.number_input("x maximum", value=10.0, step=1.0, key="x_max")
        with y_min_col:
            y_min = st.number_input("y minimum", value=-10.0, step=1.0, key="y_min")
        with y_max_col:
            y_max = st.number_input("y maximum", value=10.0, step=1.0, key="y_max")
        resolution_col, button_col = st.columns([1, 2])
        with resolution_col:
            resolution = st.select_slider(
                "Plot resolution",
                options=[201, 301, 401, 501, 601, 801],
                value=401,
            )
        with button_col:
            st.write("")
            st.write("")
            submitted = st.form_submit_button("✦  Solve & Graph")

    st.caption(
        "Examples: `sin(x)`  ·  `y=x^2-3x+2`  ·  `x^2+y^2=25`  ·  `x^2=4`"
    )

    if submitted:
        if x_min >= x_max or y_min >= y_max:
            st.error("Each graph minimum must be less than its maximum.")
        else:
            try:
                left, right, difference = parse_equation(equation)
                has_y = Y in left.free_symbols or Y in right.free_symbols
                variable = Y if has_y else X
                solutions = solve_equation(difference, variable) if not has_y else None
                if has_y:
                    try:
                        plotted_expression = graph_expression(left, right)
                    except (ValueError, NotImplementedError, TypeError):
                        plotted_expression = None
                    steps = (
                        solution_steps(left, right, difference, variable)
                        if plotted_expression is not None
                        else []
                    )
                else:
                    plotted_expression = graph_expression(left, right)
                    steps = solution_steps(left, right, difference, variable)
            except (ValueError, NotImplementedError, TypeError) as error:
                st.error(str(error))
            else:
                if has_y:
                    if plotted_expression is None:
                        result_text = (
                            f"Implicit relation: {sp.sstr(difference)} = 0"
                        )
                        result_variable = "relation"
                    else:
                        result_text = f"y = {sp.sstr(plotted_expression)}"
                        result_variable = "y"
                elif isinstance(solutions, sp.FiniteSet):
                    result_text = (
                        ", ".join(
                            f"x = {sp.sstr(solution)}" for solution in solutions
                        )
                        if solutions
                        else "No real solutions"
                    )
                    result_variable = "x"
                else:
                    result_text = f"Real solution set: {sp.sstr(solutions)}"
                    result_variable = "x"

                st.session_state.records.insert(
                    0,
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(
                            timespec="seconds"
                        ),
                        "equation": equation.strip(),
                        "variable": result_variable,
                        "result": result_text,
                    },
                )
                st.session_state.records = st.session_state.records[:200]

                st.markdown("---")
                solution_col, graph_col = st.columns([0.85, 1.5], gap="large")
                with solution_col:
                    st.markdown(
                        '<div class="section-label">Worked solution</div>',
                        unsafe_allow_html=True,
                    )
                    if steps:
                        st.subheader("Step by step")
                        with st.container(border=True):
                            for index, (description, result) in enumerate(
                                steps, start=1
                            ):
                                st.markdown(f"**{index}. {description}**")
                                st.latex(sp.latex(result))
                    else:
                        st.subheader("Relation")
                        st.info(
                            "This relation cannot be written as one single-valued "
                            "function of x. Its implicit curve is graphed on the right."
                        )

                    if has_y and plotted_expression is not None:
                        st.success(result_text)
                    elif has_y:
                        st.info(result_text)
                    elif isinstance(solutions, sp.FiniteSet):
                        if solutions:
                            st.success(result_text)
                        else:
                            st.info("There are no real solutions.")
                    else:
                        st.info(result_text)

                with graph_col:
                    st.markdown(
                        '<div class="section-label">Visual result</div>',
                        unsafe_allow_html=True,
                    )
                    st.subheader("Equation graph")
                    try:
                        with np.errstate(all="ignore"):
                            if plotted_expression is None:
                                xs = np.linspace(x_min, x_max, resolution)
                                graph_ys = np.linspace(y_min, y_max, resolution)
                                grid_x, grid_y = np.meshgrid(xs, graph_ys)
                                function = sp.lambdify(
                                    (X, Y),
                                    difference,
                                    modules=[{"factorial": _factorial_values}, "numpy"],
                                )
                                values = np.asarray(function(grid_x, grid_y))
                                values = np.broadcast_to(values, grid_x.shape)
                            else:
                                xs = np.linspace(x_min, x_max, resolution)
                                function = sp.lambdify(
                                    X,
                                    plotted_expression,
                                    modules=[{"factorial": _factorial_values}, "numpy"],
                                )
                                values = np.asarray(function(xs))
                                values = np.broadcast_to(values, xs.shape)

                            if np.iscomplexobj(values):
                                values = np.where(
                                    np.abs(values.imag) < 1e-10,
                                    values.real,
                                    np.nan,
                                )
                            values = values.astype(float)
                            values[~np.isfinite(values)] = np.nan
                    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
                        st.error(f"Could not graph this equation: {error}")
                    else:
                        import matplotlib.pyplot as plt

                        plt.style.use("dark_background")
                        figure, axis = plt.subplots(figsize=(8, 5))
                        figure.patch.set_facecolor("#141b27")
                        axis.set_facecolor("#141b27")
                        if plotted_expression is None:
                            finite_values = values[np.isfinite(values)]
                            if finite_values.size == 0:
                                st.warning(
                                    "This relation has no finite values in the "
                                    "selected graph window."
                                )
                            elif np.all(np.abs(finite_values) < 1e-12):
                                st.info(
                                    "Every point in the selected graph window "
                                    "satisfies this relation."
                                )
                            elif finite_values.min() > 0 or finite_values.max() < 0:
                                st.info(
                                    "This relation has no points in the selected "
                                    "graph window."
                                )
                            else:
                                axis.contourf(
                                    xs,
                                    graph_ys,
                                    values,
                                    levels=12,
                                    cmap="mako",
                                    alpha=0.28,
                                )
                                axis.contour(
                                    xs,
                                    graph_ys,
                                    values,
                                    levels=[0],
                                    colors=["#818cf8"],
                                    linewidths=2.8,
                                )
                            axis.set_ylim(y_min, y_max)
                            axis.set_ylabel("y")
                            axis.set_title("Implicit curve")
                        else:
                            axis.plot(
                                xs,
                                values,
                                color="#818cf8",
                                linewidth=2.8,
                                label=sp.sstr(plotted_expression),
                            )
                            axis.axhline(
                                0,
                                color="#475569",
                                linewidth=1.0,
                                alpha=0.7,
                            )
                            axis.axvline(
                                0,
                                color="#475569",
                                linewidth=1.0,
                                alpha=0.7,
                            )
                            if not has_y:
                                axis.axhline(0, color="#94a3b8", linewidth=1)
                                if isinstance(solutions, sp.FiniteSet):
                                    roots = [
                                        float(sp.N(solution))
                                        for solution in solutions
                                        if solution.is_real
                                        and float(sp.N(solution)) >= x_min
                                        and float(sp.N(solution)) <= x_max
                                    ]
                                    if roots:
                                        axis.scatter(
                                            roots,
                                            [0] * len(roots),
                                            s=70,
                                            color="#fbbf24",
                                            edgecolor="#141b27",
                                            linewidth=1.5,
                                            zorder=5,
                                            label="Real solutions",
                                        )
                            axis.set_ylim(y_min, y_max)
                            axis.set_ylabel(
                                "y" if has_y else "Left side - right side"
                            )
                            axis.set_title(
                                "Graph of the expression"
                                if has_y
                                else "Solutions are where the curve crosses y = 0"
                            )
                            axis.legend(frameon=False)
                        axis.set_xlabel("x")
                        axis.set_xlim(x_min, x_max)
                        axis.grid(True, color="#64748b", alpha=0.22)
                        axis.spines[["top", "right"]].set_visible(False)
                        figure.tight_layout()
                        st.pyplot(figure)
                        plot_buffer = io.BytesIO()
                        figure.savefig(
                            plot_buffer,
                            format="png",
                            dpi=180,
                            bbox_inches="tight",
                            facecolor=figure.get_facecolor(),
                        )
                        st.download_button(
                            "Download graph",
                            data=plot_buffer.getvalue(),
                            file_name="engigraph_plot.png",
                            mime="image/png",
                        )
                        plt.close(figure)

    st.caption(
        "Supports arithmetic, powers, parentheses, x/y, pi, e, square roots, "
        "trigonometric and hyperbolic functions, logarithms, exponentials, "
        "absolute value, floor, ceiling, sign, and factorial."
    )

with history_tab:
    st.subheader("Solve history")
    records = st.session_state.records
    if records:
        search_col, variable_col, clear_col = st.columns([2, 1, 1])
        with search_col:
            history_search = st.text_input(
                "Search history",
                placeholder="Equation or result",
                label_visibility="collapsed",
            )
        with variable_col:
            variable_filter = st.selectbox(
                "Variable",
                ["All", "x", "y", "relation"],
                label_visibility="collapsed",
            )
        with clear_col:
            if st.button("Clear history", use_container_width=True):
                st.session_state.records = []
                st.rerun()

        filtered_records = [
            record
            for record in records
            if (variable_filter == "All" or record["variable"] == variable_filter)
            and (
                not history_search
                or history_search.lower()
                in f'{record["equation"]} {record["result"]}'.lower()
            )
        ]
        if filtered_records:
            st.dataframe(
                filtered_records,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No records match the current filters.")
    else:
        st.info("No records yet. Solve an equation to add it here.")

    csv_buffer = io.StringIO()
    fieldnames = ["timestamp", "equation", "variable", "result"]
    writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)
    st.download_button(
        "Download history as CSV",
        data=csv_buffer.getvalue(),
        file_name="engigraph_history.csv",
        mime="text/csv",
    )

with ai_tab:
    st.markdown(
        '<div class="section-label">AI math assistant</div>',
        unsafe_allow_html=True,
    )
    ai_col, controls_col = st.columns([3, 1])
    with ai_col:
        st.subheader("Ask EngiGraph")
    with controls_col:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    api_key, _, model = _ai_configuration()
    if api_key:
        st.caption(f"Provider connected · Model: `{model}`")
    else:
        st.caption(
            "Built-in math tutor active. Configure AI_API_KEY, AI_BASE_URL, "
            "and AI_MODEL to connect an OpenAI-compatible provider."
        )

    if not st.session_state.chat_messages:
        st.markdown(
            '<div class="hero-badges">'
            '<span class="hero-badge">Solve an equation</span>'
            '<span class="hero-badge">Explain a graph</span>'
            '<span class="hero-badge">Check syntax</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    suggested_col, syntax_col, graph_col = st.columns(3)
    if suggested_col.button("Solve x^2 - 4 = 0", use_container_width=True):
        st.session_state.chat_messages.append(
            {"role": "user", "content": "Solve x^2 - 4 = 0"}
        )
        ai_answer = _get_ai_answer("Solve x^2 - 4 = 0")
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": ai_answer}
        )
        st.rerun()
    if syntax_col.button("Supported syntax", use_container_width=True):
        st.session_state.chat_messages.append(
            {"role": "user", "content": "How do I enter expressions?"}
        )
        ai_answer = _get_ai_answer("How do I enter expressions?")
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": ai_answer}
        )
        st.rerun()
    if graph_col.button("Explain an implicit curve", use_container_width=True):
        st.session_state.chat_messages.append(
            {
                "role": "user",
                "content": "How do I graph an implicit relation?",
            }
        )
        ai_answer = _get_ai_answer("How do I graph an implicit relation?")
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": ai_answer}
        )
        st.rerun()

    for message in st.session_state.chat_messages:
        with st.chat_message(
            message["role"],
            avatar="🧙‍♀️" if message["role"] == "assistant" else "🙂",
        ):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a math question or clarify a result"):
        st.session_state.chat_messages.append(
            {"role": "user", "content": prompt}
        )
        with st.spinner("Thinking"):
            ai_answer = _get_ai_answer(prompt)
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": ai_answer}
        )

with about_tab:
    st.subheader("About EngiGraph.io")
    left_about, right_about = st.columns(2)
    with left_about:
        st.markdown("#### What you can explore")
        st.markdown(
            "- Symbolic real equation solving\n"
            "- Explicit and implicit curve plotting\n"
            "- Step-by-step linear and quadratic solutions\n"
            "- Built-in math tutoring and clarification chat\n"
            "- Exportable graph images and solve history"
        )
    with right_about:
        st.markdown("#### Privacy")
        st.markdown(
            "Expressions are evaluated locally by this app. Solve history is "
            "kept only in the current browser session and is limited to the "
            "most recent 200 solves. Without an AI provider configured, chat "
            "uses the built-in local math tutor; external chat sends messages "
            "only to the provider configured with AI_API_KEY."
        )
    st.caption(
        "Built with Streamlit, SymPy, NumPy, and Matplotlib."
    )
