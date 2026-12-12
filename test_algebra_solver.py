import unittest

import sympy as sp

from algebra_solver import (
    X,
    Y,
    graph_expression,
    parse_equation,
    solution_steps,
    solve_equation,
)


class AlgebraSolverTests(unittest.TestCase):
    def test_solves_quadratic_equation(self):
        _, _, difference = parse_equation("x**2 - 4 = 0")
        self.assertEqual(solve_equation(difference), sp.FiniteSet(-2, 2))

    def test_parses_supported_function(self):
        _, _, difference = parse_equation("sqrt(x) = 2")
        self.assertEqual(difference, sp.sqrt(X) - 2)

    def test_graphs_bare_expression_and_common_functions(self):
        left, right, _ = parse_equation("sin(x)")
        self.assertEqual(
            graph_expression(left, right),
            sp.sin(X),
        )
        left, right, _ = parse_equation("log(x, 10)")
        self.assertEqual(graph_expression(left, right), sp.log(X, 10))

    def test_accepts_powers_above_previous_limit(self):
        left, right, _ = parse_equation("y = x^20")
        self.assertEqual(graph_expression(left, right), X**20)

    def test_keeps_implicit_relations_for_curve_plotting(self):
        left, right, difference = parse_equation("x^2 + y^2 = 25")
        self.assertEqual(difference, X**2 + Y**2 - 25)
        with self.assertRaises(ValueError):
            graph_expression(left, right)

    def test_rejects_unsupported_python_expression(self):
        with self.assertRaises(ValueError):
            parse_equation("__import__('os').system('echo unsafe') = 0")

    def test_requires_exactly_one_equals_sign(self):
        with self.assertRaises(ValueError):
            parse_equation("x = 2 = 3")

    def test_graphs_slope_intercept_equation_as_y_of_x(self):
        left, right, _ = parse_equation("y = 2*x + 1")
        self.assertEqual(graph_expression(left, right), 2 * X + 1)

    def test_accepts_algebra_shorthand(self):
        left, right, _ = parse_equation("y=2x+3")
        self.assertEqual(graph_expression(left, right), 2 * X + 3)

        _, _, difference = parse_equation("x^2-4=0")
        self.assertEqual(solve_equation(difference), sp.FiniteSet(-2, 2))

    def test_bare_x_expression_is_graphed_as_a_function(self):
        left, right, _ = parse_equation("x^2 - 4")
        self.assertEqual(graph_expression(left, right), X**2 - 4)

    def test_solves_factored_cubic_polynomial(self):
        _, _, difference = parse_equation("x^3-x=0")
        self.assertEqual(
            solve_equation(difference), sp.FiniteSet(-1, 0, 1)
        )

    def test_linear_equation_has_isolation_steps(self):
        left, right, difference = parse_equation("2*x + 4 = 0")
        steps = solution_steps(left, right, difference)
        self.assertIn("Divide both sides by the coefficient", [label for label, _ in steps])
        self.assertEqual(solve_equation(difference), sp.FiniteSet(-2))

    def test_quadratic_steps_include_formula_and_real_roots(self):
        left, right, difference = parse_equation("x**2 - 4 = 0")
        steps = solution_steps(left, right, difference)
        labels = [label for label, _ in steps]
        self.assertIn("Use the quadratic formula", labels)
        self.assertEqual(solve_equation(difference, X), sp.FiniteSet(-2, 2))

    def test_quadratic_with_negative_discriminant_reports_no_real_roots(self):
        left, right, difference = parse_equation("x**2 + 1 = 0")
        steps = solution_steps(left, right, difference)
        labels = [label for label, _ in steps]
        self.assertIn(
            "The discriminant is negative, so there are no real roots", labels
        )
        self.assertEqual(solve_equation(difference, X), sp.S.EmptySet)

    def test_y_equation_is_already_isolated(self):
        left, right, difference = parse_equation("y = x**2")
        steps = solution_steps(left, right, difference, Y)
        self.assertEqual(steps[-1][0], "y is already isolated")


if __name__ == "__main__":
    unittest.main()
