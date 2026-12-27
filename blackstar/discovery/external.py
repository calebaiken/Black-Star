"""Bound algebraic input before passing a declarative claim to isolated NEXUS verification."""

import ast
import json

from ..schemas import validate
from ..sentinel_v3.isolation import isolated


def bounds(source, cfg):
    tree = ast.parse(source, mode="eval")
    if len(list(ast.walk(tree))) > cfg["max_nodes"]:
        raise ValueError("expression node limit")

    def visit(n):
        if isinstance(n, ast.Name):
            return (1, 0, 1, 1)
        if isinstance(n, ast.Constant) and type(n.value) is int:
            result = (0, 0, max(1, n.value.bit_length()), 1)
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            result = visit(n.operand)
        elif isinstance(n, ast.BinOp):
            a, b, c, d = visit(n.left)
            if isinstance(n.op, ast.Pow):
                if (
                    not isinstance(n.right, ast.Constant)
                    or type(n.right.value) is not int
                    or not 0 <= n.right.value <= 24
                ):
                    raise ValueError("power limit")
                e = n.right.value
                result = (a * e, b * e, c * e, d * e)
            else:
                h, j, k, l = visit(n.right)
                if isinstance(n.op, (ast.Sub, ast.Add)):
                    result = (max(a + j, h + b), b + j, 1 + max(c + l, k + d), d + l)
                elif isinstance(n.op, ast.Mult):
                    result = (a + h, b + j, c + k, d + l)
                elif isinstance(n.op, ast.Div):
                    result = (a + j, b + h, c + l, d + k)
                else:
                    raise TypeError("unsupported syntax")
        else:
            raise TypeError("unsupported syntax")
        if max(result[:2]) > cfg["max_degree"] or max(result[2:]) > cfg["max_bits"]:
            raise ValueError("expression degree or coefficient limit")
        return result

    return visit(tree.body)


def verify_file(path, cfg):
    with path.open("rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError("candidate file size limit")
    req = validate("request", json.loads(raw))
    if req["operation"] != "verify":
        raise ValueError("expected NEXUS verify")
    claim = req["inputs"]
    if claim["check"] != "identity":
        return {"status": "unsupported", "detail": "bounded scalar identity requests only"}
    for key in ("candidate", "reference"):
        bounds(claim[key], cfg)
    return validate("verification_report", isolated(claim, timeout=cfg["symbolic_seconds"]))
