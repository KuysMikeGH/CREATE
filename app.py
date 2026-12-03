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

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(76, 110, 245, 0.13), transparent 34%),
            #0e1117;
    }
    .block-container {
        max-width: 1160px;
        padding-top: 2.4rem;
        padding-bottom: 3rem;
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
        <div class="hero-kicker">Algebra, made visual</div>
        <h1>EngiGraph.io</h1>
        <p>Turn an equation into clear steps and a graph you can understand.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.form("equation_form"):
    st.markdown(
        '<div class="section-label">Your equation</div>', unsafe_allow_html=True
    )
    equation = st.text_input(
        "Type an equation",
        value="y=2x+3",
        help="Use ^ or ** for powers. Multiplication can be written as 2x or 2*x.",
        label_visibility="collapsed",
        placeholder="For example: y=2x+3 or x^2-4=0",
    )
    range_col, _, button_col = st.columns([1, 1, 1])
    with range_col:
        st.caption("Graph window")
        x_min_col, x_max_col = st.columns(2)
        with x_min_col:
            x_min = st.number_input("x minimum", value=-10.0, step=1.0)
        with x_max_col:
            x_max = st.number_input("x maximum", value=10.0, step=1.0)
    with button_col:
        st.write("")
        st.write("")
        submitted = st.form_submit_button("✦  Solve & Graph")

st.caption("Examples: `y=2x+3`  ·  `x^2-4=0`  ·  `y=x^2-3x+2`")

if submitted:
    if x_min >= x_max:
        st.error("The x minimum must be less than the x maximum.")
    else:
        try:
            left, right, difference = parse_equation(equation)
            has_y = Y in left.free_symbols or Y in right.free_symbols
            variable = Y if has_y else X
            solutions = solve_equation(difference, variable) if not has_y else None
            plotted_expression = graph_expression(left, right)
            steps = solution_steps(left, right, difference, variable)
        except (ValueError, NotImplementedError, TypeError) as error:
            st.error(str(error))
        else:
            st.markdown("---")
            solution_col, graph_col = st.columns([0.85, 1.5], gap="large")
            with solution_col:
                st.markdown(
                    '<div class="section-label">Worked solution</div>',
                    unsafe_allow_html=True,
                )
                st.subheader("Step by step")
                with st.container(border=True):
                    for index, (description, result) in enumerate(steps, start=1):
                        st.markdown(f"**{index}. {description}**")
                        st.latex(sp.latex(result))

                if has_y:
                    st.success(f"y = {sp.sstr(plotted_expression)}")
                elif isinstance(solutions, sp.FiniteSet):
                    if solutions:
                        formatted_solutions = ", ".join(
                            f"x = {sp.sstr(solution)}" for solution in solutions
                        )
                        st.success(formatted_solutions)
                    else:
                        st.info("There are no real solutions.")
                else:
                    st.info(f"Real solution set: {sp.sstr(solutions)}")

            with graph_col:
                st.markdown(
                    '<div class="section-label">Visual result</div>',
                    unsafe_allow_html=True,
                )
                st.subheader("Equation graph")
                xs = np.linspace(x_min, x_max, 1000)
                function = sp.lambdify(X, plotted_expression, modules="numpy")
                try:
                    with np.errstate(all="ignore"):
                        ys = np.asarray(function(xs))
                        if np.iscomplexobj(ys):
                            ys = np.where(np.abs(ys.imag) < 1e-10, ys.real, np.nan)
                        ys = np.broadcast_to(ys, xs.shape).astype(float)
                        ys[~np.isfinite(ys)] = np.nan
                except (TypeError, ValueError, ZeroDivisionError) as error:
                    st.error(f"Could not graph this equation: {error}")
                else:
                    import matplotlib.pyplot as plt

                    plt.style.use("dark_background")
                    figure, axis = plt.subplots(figsize=(8, 5))
                    figure.patch.set_facecolor("#141b27")
                    axis.set_facecolor("#141b27")
                    axis.plot(
                        xs,
                        ys,
                        color="#818cf8",
                        linewidth=2.8,
                        label=sp.sstr(plotted_expression),
                    )
                    if not has_y:
                        axis.axhline(0, color="#94a3b8", linewidth=1)
                    axis.set_xlabel("x")
                    axis.set_ylabel("y" if has_y else "Left side - right side")
                    axis.set_title(
                        "Graph of the equation"
                        if has_y
                        else "Solutions are where the curve crosses y = 0"
                    )
                    axis.grid(True, color="#64748b", alpha=0.22)
                    axis.spines[["top", "right"]].set_visible(False)
                    axis.legend(frameon=False)
                    figure.tight_layout()
                    st.pyplot(figure)
                    plt.close(figure)

st.caption(
    "Supported: x, y, numbers, +, -, *, /, powers, parentheses, pi, and sqrt."
)
