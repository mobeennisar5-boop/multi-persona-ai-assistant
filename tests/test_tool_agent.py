import time

import pytest

import tool_agent as t


@pytest.mark.parametrize("message, tool", [
    ("What is the latest news about AI?", "web_search"),
    ("What is the weather today?", "web_search"),
    ("Calculate 15% of 2,400", "code_executor"),
    ("348 * 27", "code_executor"),
    ("What is the sum of 10 and 32?", "code_executor"),
    ("Summarize my uploaded document", "none"),
    ("Give me a summary of chapter 2", "none"),
    ("What is my current address in the CV?", "none"),
    ("What is a RAG pipeline?", "none"),
])
def test_pick_tool(message, tool):
    assert t.pick_tool(message) == tool


def test_normal_code_runs():
    result = t.run_code_executor("import math\nprint(math.sqrt(16) + sum(range(5)))")
    assert result == {"success": True, "output": "14.0\n"}


def test_from_import_and_statistics():
    result = t.run_code_executor("from statistics import mean\nprint(mean([2, 4, 6]))")
    assert result["output"] == "4\n"


@pytest.mark.parametrize("module", ["os", "subprocess", "socket", "shutil", "sys", "requests", "pathlib", "ctypes"])
def test_blocked_imports(module):
    result = t.run_code_executor(f"import {module}\nprint(1)")
    assert not result["success"] and result["blocked_module"] == module


@pytest.mark.parametrize("code", [
    # The escape that worked in the first version
    "for k in ().__class__.__base__.__subclasses__():\n    print(k)",
    "print(__import__('os').getcwd())",
    "g = (x for x in [1])\nprint(g.gi_frame.f_back)",
    "import statistics\nprint(statistics.sys)",
    "open('secret.txt', 'w').write('x')",
    "print(eval('1+1'))",
    "class A: pass",
])
def test_escapes_are_refused(code):
    result = t.run_code_executor(code)
    assert not result["success"]
    assert "ESCAPED" not in str(result)


def test_endless_loop_is_stopped():
    started = time.monotonic()
    result = t.run_code_executor("while True:\n    pass")
    assert result == {"success": False, "error": "Execution timed out."}
    assert time.monotonic() - started < t.TIMEOUT_SECONDS + 3


def test_errors_are_returned_not_raised():
    assert t.run_code_executor("print(1/0)")["error"] == "ZeroDivisionError: division by zero"
    assert t.run_code_executor("print(")["error"].startswith("SyntaxError")


def test_long_output_is_cut():
    result = t.run_code_executor("print('x' * 20000)")
    assert result["output"].endswith("(output cut)")
