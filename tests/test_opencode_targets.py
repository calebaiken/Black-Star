"""Cross-check the frozen targets without MIR, the rule engine or SymPy diff."""

import ast
import json
from pathlib import Path

import sympy as sp


def _dual(text, variable=None, substitutions=None):
    """Evaluate the frozen grammar with first-order dual numbers over exact expressions."""

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return sp.Integer(node.value), sp.S.Zero
        if isinstance(node, ast.Name):
            return (substitutions or {}).get(
                node.id, sp.Symbol(node.id, real=True)
            ), sp.Integer(int(node.id == variable))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            a, da = visit(node.operand)
            return -a, -da
        if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
            a, da = visit(node.args[0])
            if node.func.id == "sin":
                return sp.sin(a), sp.cos(a) * da
            if node.func.id == "cos":
                return sp.cos(a), -sp.sin(a) * da
            if node.func.id == "exp":
                return sp.exp(a), sp.exp(a) * da
        if isinstance(node, ast.BinOp):
            a, da = visit(node.left)
            b, db = visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b, da + db
            if isinstance(node.op, ast.Sub):
                return a - b, da - db
            if isinstance(node.op, ast.Mult):
                return a * b, da * b + a * db
            if isinstance(node.op, ast.Div):
                return a / b, (da * b - a * db) / b**2
            if isinstance(node.op, ast.Pow) and b.is_Integer and db == 0:
                return a**b, b * a ** (b - 1) * da
        raise AssertionError(ast.dump(node))

    return visit(ast.parse(text, mode="eval").body)


def test_all_frozen_targets_by_forward_differentiation_and_direct_substitution():
    raw = json.loads(Path("opencode-research/results/frozen_tasks_confirm.json").read_text())
    assert len(raw["tasks"]) == 158
    for row in raw["tasks"]:
        replacements = {name: _dual(expr)[0] for name, expr in row["substitutions"]}
        value, derivative = _dual(row["source"], row["variable"], replacements)
        expected = derivative if row["variable"] else value
        actual, _ = _dual(row["target"])
        assert sp.cancel(expected - actual) == 0, row["id"]
        for excluded in row["assumptions"]["excluded"]:
            assert sp.cancel(_dual(excluded)[0]) != 0, row["id"]
