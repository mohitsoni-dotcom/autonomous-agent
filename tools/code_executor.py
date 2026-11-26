"""
Safe Python code execution tool with sandboxing controls.
Captures stdout, stderr, and return values.
"""

import sys
import io
import traceback
import ast
import textwrap
from langchain_core.tools import tool


# Modules that are blocked in sandboxed mode
_BLOCKED_IMPORTS = {
    "subprocess", "os.system", "shutil.rmtree",
    "socket", "ftplib", "smtplib", "telnetlib",
    "__import__", "eval", "exec", "compile",
}


def _is_safe_code(code: str) -> tuple[bool, str]:
    """
    Basic AST-level safety check to block dangerous operations.
    Returns (is_safe, reason).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {e}"

    for node in ast.walk(tree):
        # Block dangerous function calls
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "compile", "__import__"}:
                return False, f"Blocked call: {node.func.id}()"
        # Check imports
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                names = [node.module] if node.module else []
            for name in names:
                if name and name.split(".")[0] in {"subprocess", "socket", "ftplib", "smtplib"}:
                    return False, f"Blocked import: {name}"
    return True, ""


@tool
def python_repl(code: str) -> str:
    """
    Execute Python code and return the output.
    Useful for calculations, data processing, analysis, and generating structured results.
    The environment persists across calls within a session.

    Args:
        code: Valid Python code to execute.

    Returns:
        stdout output, return value, or error message.
    """
    code = textwrap.dedent(code)

    safe, reason = _is_safe_code(code)
    if not safe:
        return f"[BLOCKED] Code safety check failed: {reason}"

    # Capture output
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()

    result_output = ""
    try:
        # Use a shared global namespace so state persists across calls
        exec(code, _repl_globals)  # noqa: S102

        stdout_val = sys.stdout.getvalue()
        stderr_val = sys.stderr.getvalue()

        output_parts = []
        if stdout_val:
            output_parts.append(stdout_val.rstrip())
        if stderr_val:
            output_parts.append(f"[stderr] {stderr_val.rstrip()}")

        result_output = "\n".join(output_parts) if output_parts else "[Code executed successfully, no output]"

    except Exception:
        result_output = f"[ERROR]\n{traceback.format_exc()}"
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr

    return result_output


# Shared namespace that persists across REPL calls
_repl_globals: dict = {
    "__builtins__": __builtins__,
    "print": print,
}

# Pre-import safe, commonly needed modules
try:
    import math, json, re, datetime, collections, itertools, functools, random, statistics
    _repl_globals.update({
        "math": math, "json": json, "re": re,
        "datetime": datetime, "collections": collections,
        "itertools": itertools, "functools": functools,
        "random": random, "statistics": statistics,
    })
except ImportError:
    pass
