import csv
import io
import math
from datetime import datetime, timezone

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


st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(76, 110, 245, 0.13), transparent 34%),
            #0e1117;
        color: #e5e7eb;
    }
    .block-container {
        max-width: 1160px;
        padding-top: 2.4rem;
        padding-bottom: 3rem;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.35rem;
    }
    [data-testid="stTabs"] [role="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 0.7rem 1rem;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background: rgba(99, 102, 241, 0.14);
    }
    [data-testid="stMetric"] {
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        background: rgba(20, 27, 39, 0.72);
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8;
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
    }
    .hero {
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(33, 48, 86, 0.92), rgba(20, 27, 44, 0.96));
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.2);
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
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
        <div class="hero-kicker">Math, made visual</div>
        <h1>EngiGraph.io</h1>
        <p>Explore mathematical expressions, equations, and graphs in one place.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

if "records" not in st.session_state:
    st.session_state.records = []

with st.sidebar:
    st.markdown("### Quick examples")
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

dashboard_tab, solver_tab, history_tab, about_tab = st.tabs(
    ["Dashboard", "Math Solver", "Records / History", "About"]
)

with dashboard_tab:
    records = st.session_state.records
    unique_equations = {record["equation"] for record in records}
    metric_col, unique_col, latest_col = st.columns(3)
    metric_col.metric("Successful solves", len(records))
    unique_col.metric("Unique equations", len(unique_equations))
    latest_col.metric(
        "Latest solve",
        records[0]["timestamp"][11:16] if records else "None",
    )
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

with about_tab:
    st.subheader("About EngiGraph.io")
    left_about, right_about = st.columns(2)
    with left_about:
        st.markdown("#### What you can explore")
        st.markdown(
            "- Symbolic real equation solving\n"
            "- Explicit and implicit curve plotting\n"
            "- Step-by-step linear and quadratic solutions\n"
            "- Exportable graph images and solve history"
        )
    with right_about:
        st.markdown("#### Privacy")
        st.markdown(
            "Expressions are evaluated locally by this app. Solve history is "
            "kept only in the current browser session and is limited to the "
            "most recent 200 solves."
        )
    st.caption(
        "Built with Streamlit, SymPy, NumPy, and Matplotlib."
    )
