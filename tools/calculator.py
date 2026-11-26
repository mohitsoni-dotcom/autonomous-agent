"""
Calculator tool for precise mathematical computations.
Wraps Python's math capabilities with a safe evaluator.
"""

import math
import statistics
import ast
import operator as op
from langchain_core.tools import tool


# Safe arithmetic operators
_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}

# Safe math functions
_SAFE_FUNCS = {
    name: getattr(math, name)
    for name in dir(math)
    if not name.startswith("_")
}
_SAFE_FUNCS.update({
    "abs": abs, "round": round, "min": min, "max": max,
    "sum": sum, "len": len, "int": int, "float": float,
    "mean": statistics.mean,
    "median": statistics.median,
    "stdev": statistics.stdev,
    "variance": statistics.variance,
})


def _safe_eval(node):
    """Recursively evaluate a safe arithmetic AST."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    elif isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.BinOp):
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        op_func = _OPERATORS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op_func(left, right)
    elif isinstance(node, ast.UnaryOp):
        operand = _safe_eval(node.operand)
        op_func = _OPERATORS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_func(operand)
    elif isinstance(node, ast.Call):
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if func_name not in _SAFE_FUNCS:
            raise ValueError(f"Function not allowed: {func_name}")
        args = [_safe_eval(arg) for arg in node.args]
        return _SAFE_FUNCS[func_name](*args)
    elif isinstance(node, ast.Name):
        if node.id in _SAFE_FUNCS:
            return _SAFE_FUNCS[node.id]
        if node.id == "pi":
            return math.pi
        if node.id == "e":
            return math.e
        if node.id == "inf":
            return math.inf
        raise ValueError(f"Unknown name: {node.id}")
    elif isinstance(node, ast.List):
        return [_safe_eval(el) for el in node.elts]
    else:
        raise ValueError(f"Unsupported node type: {type(node).__name__}")


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression precisely.
    Supports arithmetic, trigonometry, logarithms, and statistical functions.

    Supported: +, -, *, /, //, **, %, sin, cos, tan, sqrt, log, log10,
               exp, abs, round, min, max, sum, mean, median, stdev, pi, e

    Args:
        expression: Mathematical expression as a string (e.g., "sqrt(2) * pi").

    Returns:
        The numeric result or an error message.

    Examples:
        "2 ** 10"             → 1024
        "sqrt(144)"           → 12.0
        "mean([1, 2, 3, 4])"  → 2.5
        "log10(1000)"         → 3.0
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree)
        if isinstance(result, float):
            if result == int(result):
                return str(int(result))
            return f"{result:.10g}"
        return str(result)
    except ZeroDivisionError:
        return "[ERROR] Division by zero"
    except Exception as e:
        return f"[ERROR] Could not evaluate '{expression}': {e}"
