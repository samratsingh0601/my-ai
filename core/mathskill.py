"""Built-in arithmetic skill.

If a query is (or contains) a pure arithmetic expression, the assistant
computes it exactly instead of looking it up -- real reasoning, zero cost.
Parsing goes through the `ast` module with a strict node whitelist, so
nothing but arithmetic can ever execute.
"""

import ast
import re

_EXPR_RE = re.compile(r"[-+]?[\d\.\s\+\-\*\/\(\)%]*\d[\d\.\s\+\-\*\/\(\)%]*")
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
            ast.Pow, ast.USub, ast.UAdd)
_WORD_OPS = [("plus", "+"), ("minus", "-"), ("times", "*"),
             ("multiplied by", "*"), ("divided by", "/"), ("x", "*")]


def _safe_eval(expr: str):
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            return None
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and abs(node.right.value) > 64:
                return None  # keep exponents sane
    return eval(compile(tree, "<math>", "eval"))


def try_math(query: str) -> str | None:
    """Return a computed answer if the query is arithmetic, else None."""
    text = query.lower()
    for word, op in _WORD_OPS:
        text = re.sub(rf"\b{re.escape(word)}\b", op, text)
    match = _EXPR_RE.search(text)
    if not match:
        return None
    expr = match.group().strip()
    # Require an actual operation, not just a lone number.
    if not re.search(r"\d\s*[\+\-\*\/%]\s*[\d\(]|\(\s*\d", expr):
        return None
    try:
        result = _safe_eval(expr)
    except (SyntaxError, ZeroDivisionError, ValueError, OverflowError):
        return None
    if result is None:
        return None
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expr} = {result}"
