"""
Phase 3: Tool-Using Agent.

Decides which tool to use for a message, with simple word rules (FR-3.1), and
runs the two tools: live web search (FR-3.2) and a Python code executor (FR-3.3).
"""

import ast
import re
import subprocess
import sys

# Trigger words from FRD Section 6.3, FR-3.1. They are matched as whole words,
# so "summarize" does not count as "sum".
WEB_SEARCH_KEYWORDS = ["today", "latest", "current", "currently", "news", "this week", "right now"]
MATH_KEYWORDS = ["calculate", "compute", "sum"]

# A question about the user's own files goes to the documents, even when it says "current".
DOCUMENT_WORDS = ["document", "documents", "file", "files", "pdf", "cv", "resume", "uploaded", "notes"]

# Two numbers with an operator between them, for example "348 * 27".
MATH_PATTERN = re.compile(r"\d\s*[-+*/%^]\s*\d")


def _has_word(lowered: str, words: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in words)


def needs_web_search(message: str) -> bool:
    lowered = message.lower()
    return _has_word(lowered, WEB_SEARCH_KEYWORDS) and not _has_word(lowered, DOCUMENT_WORDS)


def needs_code_executor(message: str) -> bool:
    return _has_word(message.lower(), MATH_KEYWORDS) or MATH_PATTERN.search(message) is not None


def pick_tool(message: str) -> str:
    """
    Returns exactly one of: "web_search", "code_executor", "none".
    Web search is checked first, then the code executor (FR-3.1), so only one
    tool ever runs for a message (FRD Section 3.2).
    """
    if needs_web_search(message):
        return "web_search"
    if needs_code_executor(message):
        return "code_executor"
    return "none"


def run_web_search(message: str) -> dict:
    """
    Live web search with the ddgs library (FR-3.2).
    Returns {"success": True, "results": [...]} or {"success": False, "error": "..."}.
    A failed or rate-limited search must never crash the app (FRD Section 8).
    """
    from ddgs import DDGS  # imported here so the app still starts if ddgs is missing

    try:
        results = DDGS().text(message, max_results=3)
    except Exception:
        results = None
    if not results:
        return {"success": False, "error": "Web search is unavailable right now."}
    return {"success": True, "results": results}


# --- FR-3.3: Python code executor -------------------------------------------------
#
# The first version ran the code with exec() in a thread of the app itself, with a
# short list of allowed functions. Code that walked through Python's internal
# attributes, such as ().__class__.__base__.__subclasses__(), got past that list and
# could run system commands. A thread also cannot be stopped, so an endless loop kept
# running after the timeout.
#
# The code now goes through three checks:
#   1. Before running: imports, internal names and attributes are checked in the code.
#   2. It runs in a separate Python process with a restricted set of functions.
#   3. That process is killed after TIMEOUT_SECONDS.
# This is safer, but it is not a full sandbox. Use it only on your own computer.

TIMEOUT_SECONDS = 5
MAX_OUTPUT_CHARS = 5000

# Blocked modules from FRD Section 9. Any other module that is not allowed is refused too.
BLOCKED_MODULES = ["os", "sys", "subprocess", "shutil", "socket", "requests", "urllib"]
ALLOWED_MODULES = ["math", "statistics", "fractions", "decimal", "datetime", "random"]

# Attributes that lead from a normal object to the running program.
BLOCKED_ATTRIBUTES = {
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "ag_frame", "ag_code",
    "f_back", "f_globals", "f_builtins", "f_locals", "f_code", "tb_frame", "tb_next", "mro",
}

# Runs inside the separate process. It reads the code from stdin.
_RUNNER = r'''
import builtins, importlib, sys, types

ALLOWED = {allowed!r}
SAFE = [
    "print", "len", "range", "sum", "min", "max", "abs", "round", "pow", "divmod",
    "int", "float", "str", "bool", "list", "dict", "tuple", "set", "frozenset",
    "enumerate", "zip", "sorted", "reversed", "map", "filter", "any", "all", "isinstance",
    "Exception", "ValueError", "TypeError", "ZeroDivisionError", "ArithmeticError", "KeyError", "IndexError",
]

def public_part(module):
    """Only the module's public functions, classes and values, never a module inside it."""
    return types.SimpleNamespace(**{{
        name: value for name, value in vars(module).items()
        if not name.startswith("_") and not isinstance(value, types.ModuleType)
    }})

MODULES = {{name: public_part(importlib.import_module(name)) for name in ALLOWED}}

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in MODULES:
        raise ImportError(f"'{{name}}' is not allowed")
    return MODULES[name]

safe_builtins = {{name: getattr(builtins, name) for name in SAFE}}
safe_builtins["__import__"] = safe_import
code = sys.stdin.read()
del builtins, importlib, types

try:
    exec(compile(code, "<generated>", "exec"), {{"__builtins__": safe_builtins}})
except BaseException as error:
    print(f"{{type(error).__name__}}: {{error}}", file=sys.stderr)
    sys.exit(1)
'''.format(allowed=ALLOWED_MODULES)


def find_blocked_import(code: str):
    """Returns the first module the code tries to import that is not allowed, otherwise None."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "."] if node.level == 0 else ["."]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if top not in ALLOWED_MODULES:
                return top
    return None


def find_unsafe_part(code: str):
    """Returns a short reason when the code uses internal names or attributes, otherwise None."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in BLOCKED_ATTRIBUTES):
            return f"the attribute '{node.attr}' is not allowed"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return f"the name '{node.id}' is not allowed"
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef)):
            return "this kind of statement is not allowed"
    return None


def run_code_executor(code: str) -> dict:
    """
    Runs an AI-generated Python snippet (FR-3.3).
    Returns {"success": True, "output": ...} or {"success": False, "error": ...},
    plus "blocked_module" when a blocked import was the reason.
    """
    blocked = find_blocked_import(code)
    if blocked:
        return {
            "success": False,
            "error": f"This action is blocked for safety: '{blocked}' is not allowed.",
            "blocked_module": blocked,
        }

    try:
        reason = find_unsafe_part(code)
    except SyntaxError as error:
        return {"success": False, "error": f"SyntaxError: {error.msg} (line {error.lineno})"}
    if reason:
        return {"success": False, "error": f"This action is blocked for safety: {reason}."}

    try:
        finished = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER],
            input=code, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "Execution timed out."}

    if finished.returncode != 0:
        message = finished.stderr.strip().splitlines()
        return {"success": False, "error": message[-1] if message else "Unknown error during execution."}

    output = finished.stdout
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n... (output cut)"
    return {"success": True, "output": output}
