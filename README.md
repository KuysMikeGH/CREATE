# CREATE

## EngiGraph.io

A simple, beginner-friendly Streamlit app for solving basic linear and
quadratic equations step by step and graphing lines, parabolas, and other
simple curves. Enter function equations such as `y=2x+3` or equations to
solve such as `x^2-4=0`.

### Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Multiplication can be written as `2x` or `2*x`; use `^` or `**` for powers.
The input supports `x`, `y`, numbers, `+`, `-`, `*`, `/`, powers,
parentheses, `pi`, and `sqrt`. It does not evaluate arbitrary Python code.
