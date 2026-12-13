# CREATE

## EngiGraph.io

An interactive Streamlit graphing and equation-solving app. Enter an
expression such as `sin(x)` to graph it as `y = sin(x)`, an explicit function
such as `y=2x+3`, an implicit relation such as `x^2+y^2=25`, or an equation
such as `x^2-4=0` to view its real solution set.

### Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Multiplication can be written as `2x` or `2*x`; use `^` or `**` for powers.
Supported functions include square root, trigonometric and hyperbolic
functions (and their inverses), logarithms, exponentials, absolute value,
floor, ceiling, sign, and factorial. The constants `pi` and `e` are available.
Implicit relations are rendered as contours within the selected x-y window.
The expression parser only accepts mathematical syntax and does not execute
arbitrary Python code. Symbolic solving and plotting remain subject to the
capabilities and practical runtime limits of SymPy, NumPy, and the browser.

### AI Tutor

The **AI Tutor** tab includes a built-in local math assistant that can solve
basic equations and explain EngiGraph syntax. The sidebar **AI Assistant**
expander provides the same persistent chat from every tab, including
Dashboard, Math Solver, Records, and About.

To connect a hosted OpenAI-compatible assistant (OpenAI,
Azure-compatible gateways, local OpenAI-style servers, or other compatible
providers), configure:

```bash
export AI_API_KEY="your-api-key"
export AI_BASE_URL="https://api.openai.com/v1"
export AI_MODEL="gpt-4o-mini"
```

These values can also be set as Streamlit secrets:

```toml
AI_API_KEY = "your-api-key"
AI_BASE_URL = "https://api.openai.com/v1"
AI_MODEL = "gpt-4o-mini"
```

When no API key is configured, chat remains available through the local
math tutor and does not send conversation data outside the app.
