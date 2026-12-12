"""Safe expression parsing and real-valued equation solving for the app."""

import ast
import io
import math
import operator
import tokenize

import sympy as sp


X = sp.Symbol("x", real=True)
Y = sp.Symbol("y", real=True)

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "asinh": sp.asinh,
    "acosh": sp.acosh,
    "atanh": sp.atanh,
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
    "floor": sp.floor,
    "ceil": sp.ceiling,
    "sign": sp.sign,
    "factorial": sp.factorial,
}
_CONSTANTS = {"pi": sp.pi, "e": sp.E}
_ATOMIC_NAMES = {"x", "y", "pi", "e"}
_FUNCTION_NAMES = set(_FUNCTIONS)


def _normalize_expression(source):
    """Translate common algebra notation to Python's explicit operators."""
    source = source.replace("^", "**")
    ignored_tokens = {
        tokenize.ENDMARKER,
        tokenize.NEWLINE,
        tokenize.NL,
        tokenize.INDENT,
        tokenize.DEDENT,
    }
    try:
        tokens = [
            token
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type not in ignored_tokens
        ]
    except tokenize.TokenError:
        return source

    normalized = []
    for previous, current in zip([None, *tokens], tokens):
        if previous is not None:
            previous_is_factor = (
                previous.type == tokenize.NUMBER
                or previous.type == tokenize.OP and previous.string == ")"
                or previous.type == tokenize.NAME
                and previous.string in _ATOMIC_NAMES
            )
            current_starts_factor = (
                current.type == tokenize.NUMBER
                or current.type == tokenize.OP and current.string == "("
                or current.type == tokenize.NAME
                and current.string in _ATOMIC_NAMES | _FUNCTION_NAMES
            )
            is_function_call = (
                previous.type == tokenize.NAME
                and previous.string in _FUNCTION_NAMES
                and current.type == tokenize.OP
                and current.string == "("
            )
            if previous_is_factor and current_starts_factor and not is_function_call:
                normalized.append("*")
        normalized.append(current.string)
    return "".join(normalized)


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ValueError("Numbers must be finite.")
        return sp.sympify(node.value)
    if isinstance(node, ast.Name):
        if node.id in ("x", "y"):
            return {"x": X, "y": Y}[node.id]
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ValueError(f"Unknown name: {node.id}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        return _BINARY_OPERATORS[type(node.op)](
            _evaluate(node.left), _evaluate(node.right)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        function = _FUNCTIONS.get(node.func.id)
        if function is None or node.keywords:
            raise ValueError(
                "Use a supported function: sqrt, trig, log, exp, abs, floor, "
                "ceil, sign, or factorial."
            )
        argument_count = len(node.args)
        if argument_count != 1 and not (node.func.id == "log" and argument_count == 2):
            if node.func.id == "log":
                raise ValueError("log expects one or two arguments.")
            raise ValueError(f"{node.func.id} expects one argument.")
        return function(*(_evaluate(argument) for argument in node.args))
    raise ValueError("Use numbers, x, y, arithmetic, and supported functions only.")


def parse_equation(source):
    """Parse an equation or bare expression into left, right, and difference."""
    source = source.strip()
    if not source:
        raise ValueError("Enter an expression or equation.")

    if "=" in source:
        if source.count("=") != 1:
            raise ValueError("Enter an equation with exactly one equals sign.")
        left_text, right_text = source.split("=")
    else:
        expression = _parse_expression(source)
        if Y in expression.free_symbols:
            return expression, sp.S.Zero, expression
        return Y, expression, Y - expression

    left = _parse_expression(left_text.strip())
    right = _parse_expression(right_text.strip())
    return left, right, sp.simplify(left - right)


def _parse_expression(source):
    try:
        return _evaluate(ast.parse(_normalize_expression(source), mode="eval"))
    except (SyntaxError, TypeError, ZeroDivisionError) as error:
        raise ValueError("Enter a valid expression or equation.") from error


def solve_equation(expression, variable=X):
    """Find all real solutions, or return SymPy's description of the solution set."""
    return sp.solveset(expression, variable, domain=sp.S.Reals)


def graph_expression(left, right):
    """Return a function of x for y-equations, or the equation difference."""
    if Y not in left.free_symbols and Y not in right.free_symbols:
        return sp.simplify(left - right)

    y_solutions = sp.solve(sp.Eq(left, right), Y)
    if len(y_solutions) != 1 or Y in y_solutions[0].free_symbols:
        raise ValueError("Enter a y-equation that can be written as y = an expression.")
    return y_solutions[0]


def solution_steps(left, right, difference, variable=X):
    """Build beginner-friendly solution steps for common algebra equations."""
    steps = [("Start with the equation", sp.Eq(left, right))]

    if variable == Y and left == Y and Y not in right.free_symbols:
        steps.append(("y is already isolated", sp.Eq(Y, right)))
        return steps

    steps.append(
        (
            "Move everything to the left so the equation equals zero",
            sp.Eq(difference, 0),
        )
    )
    simplified = sp.expand(difference)
    if simplified != difference:
        steps.append(("Expand and simplify", sp.Eq(simplified, 0)))

    try:
        polynomial = sp.Poly(simplified, variable)
    except sp.PolynomialError:
        polynomial = None

    if polynomial is not None and polynomial.degree() == 1:
        a, b = polynomial.all_coeffs()
        steps.extend(
            [
                ("Identify the coefficient and constant", sp.Eq(a * variable + b, 0)),
                ("Move the constant to the other side", sp.Eq(a * variable, -b)),
                ("Divide both sides by the coefficient", sp.Eq(variable, -b / a)),
            ]
        )
    elif polynomial is not None and polynomial.degree() == 2:
        a, b, c = polynomial.all_coeffs()
        discriminant = sp.simplify(b**2 - 4 * a * c)
        roots = solve_equation(simplified, variable)
        steps.extend(
            [
                ("Identify a, b, and c", sp.Eq(a * variable**2 + b * variable + c, 0)),
                (
                    "Calculate the discriminant b^2 - 4ac",
                    sp.Eq(sp.Symbol("D"), discriminant),
                ),
            ]
        )
        if discriminant.is_nonnegative:
            formula = (-b + sp.sqrt(discriminant)) / (2 * a)
            other_formula = (-b - sp.sqrt(discriminant)) / (2 * a)
            steps.append(
                (
                    "Use the quadratic formula",
                    sp.Eq(variable, sp.Tuple(formula, other_formula)),
                )
            )
            steps.append(("Simplify to get the real solution(s)", sp.Eq(variable, roots)))
        elif discriminant.is_negative:
            steps.append(
                (
                    "The discriminant is negative, so there are no real roots",
                    sp.Eq(variable, roots),
                )
            )
        else:
            steps.append(
                ("Solve for the real solution(s)", sp.Eq(variable, roots))
            )
    else:
        factored = sp.factor(simplified)
        if factored != simplified:
            steps.append(("Factor the expression", sp.Eq(factored, 0)))
        solutions = solve_equation(simplified, variable)
        if solutions == sp.S.Reals:
            steps.append(
                ("Every real number is a solution", sp.Eq(variable, solutions))
            )
        else:
            steps.append(
                (
                    "Solve the resulting equation over the real numbers",
                    sp.Eq(variable, solutions),
                )
            )
    return steps
