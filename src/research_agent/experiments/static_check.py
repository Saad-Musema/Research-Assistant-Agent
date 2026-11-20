import ast
from typing import Literal

from research_agent.experiments.splice import region_bodies

MAX_LINES = 300
_COMMON = {"numpy", "math", "functools", "dataclasses", "typing"}
ALLOWED_IMPORTS: dict[str, frozenset[str]] = {
    "torch": frozenset(_COMMON | {"torch"}),
    "fabricpc": frozenset(_COMMON | {"fabricpc", "jax", "optax"}),
}
FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "__builtins__",
        "importlib",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "compile",
        "eval",
        "exec",
        "open",
        "input",
        "breakpoint",
        "exit",
        "quit",
    }
)
FORBIDDEN_ATTRS = frozenset(
    {
        "__builtins__",
        "__dict__",
        "__class__",
        "__subclasses__",
        "__globals__",
        "__import__",
        "__bases__",
        "__mro__",
        "__code__",
        "import_module",
    }
)


def static_check(source: str, backend: Literal["fabricpc", "torch"]) -> list[str]:
    """Problems found in agent code; empty means it passes. Only marked regions are
    checked and counted when the source contains region markers."""
    bodies = region_bodies(source)
    code = "\n".join(bodies.values()) if bodies else source
    problems: list[str] = []
    n_lines = len(code.splitlines())
    if n_lines > MAX_LINES:
        problems.append(f"agent code has {n_lines} lines; the limit is {MAX_LINES}")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [*problems, f"syntax error at line {e.lineno}: {e.msg}"]
    allowed = ALLOWED_IMPORTS[backend]
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    problems.append(f"line {line}: import of {alias.name!r} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in allowed:
                problems.append(f"line {line}: import from {node.module or '.'!r} is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"line {line}: use of {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            problems.append(f"line {line}: access to attribute {node.attr!r} is not allowed")
    return problems
