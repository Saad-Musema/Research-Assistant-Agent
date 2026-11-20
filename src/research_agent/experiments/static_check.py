"""AST checks on agent-written regions. Defence in depth: the sandbox and the parent-side
evaluation are the actual boundary, so these rules aim to make cheating loud, not impossible."""

import ast
from typing import Literal

from research_agent.experiments.splice import region_bodies

MAX_LINES = 300
_COMMON = {"numpy", "math", "functools", "dataclasses", "typing"}
ALLOWED_IMPORTS: dict[str, frozenset[str]] = {
    "torch": frozenset(_COMMON | {"torch"}),
    "fabricpc": frozenset(_COMMON | {"fabricpc", "jax", "optax"}),
}
# Module names the skeletons bind at module level; attribute stores on them are monkeypatching.
SKELETON_MODULES = frozenset(
    {"np", "numpy", "math", "torch", "nn", "jax", "jnp", "optax", "functools", "dataclasses",
     "typing", "fabricpc"}
)  # fmt: skip
_ESCAPE_HATCHES = {
    "__import__",
    "importlib",
    "builtins",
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
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "inspect",
    "pickle",
    "signal",
    "threading",
    "multiprocessing",
    "ctypes",
    "ctypeslib",
    "cpp_extension",
    "load_library",
    "hub",
    "serialization",
    "SystemExit",
    "BaseException",
    "KeyboardInterrupt",
    "GeneratorExit",
    "get_type_hints",
    "ForwardRef",
    "mro",
}
_FRAMES = {
    "tb_frame",
    "tb_next",
    "f_back",
    "f_locals",
    "f_globals",
    "f_builtins",
    "f_code",
    "gi_frame",
    "gi_code",
    "cr_frame",
    "cr_code",
    "ag_frame",
    "ag_code",
}
_FILE_IO = {
    "load",
    "save",
    "savez",
    "savez_compressed",
    "savetxt",
    "loadtxt",
    "genfromtxt",
    "fromfile",
    "tofile",
    "frombuffer",
    "memmap",
    "from_file",
    "dump",
    "dumps",
}
FORBIDDEN_NAMES = frozenset(_ESCAPE_HATCHES | _FRAMES | _FILE_IO)
FORBIDDEN_ATTRS = FORBIDDEN_NAMES


def _private(name: str) -> bool:
    # a bare "_" is only a throwaway variable
    return name.startswith("_") and name != "_"


def _root_name(node: ast.expr) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _annotations(node: ast.AST) -> list[ast.expr]:
    out: list[ast.expr | None] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        out.append(node.returns)
    elif isinstance(node, ast.arg):
        out.append(node.annotation)
    elif isinstance(node, ast.AnnAssign):
        out.append(node.annotation)
    return [a for a in out if a is not None]


def _identifiers(node: ast.AST) -> list[str]:
    """Every identifier a node introduces or references (names, attributes, imports, defs)."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        return [node.attr]
    if isinstance(node, ast.alias):
        return [*node.name.split("."), *([node.asname] if node.asname else [])]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.keyword) and node.arg:
        return [node.arg]
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return list(node.names)
    if isinstance(node, ast.ExceptHandler) and node.name:
        return [node.name]
    if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
        return [node.name]
    return []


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
    modules = set(SKELETON_MODULES)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules.update(a.asname or a.name.split(".")[0] for a in node.names)

    def add(line: int, msg: str) -> None:
        item = f"line {line}: {msg}"
        if item not in problems:
            problems.append(item)

    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    add(line, f"import of {alias.name!r} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in allowed:
                add(line, f"import from {node.module or '.'!r} is not allowed")
            for part in (node.module or "").split("."):
                if part in FORBIDDEN_NAMES or _private(part):
                    add(line, f"import from {node.module!r} is not allowed")
        for ident in _identifiers(node):
            if ident in FORBIDDEN_NAMES:
                add(line, f"use of {ident!r} is not allowed")
            elif _private(ident):
                add(line, f"names starting with '_' are not allowed ({ident!r})")
        for ann in _annotations(node):
            for sub in ast.walk(ann):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    add(line, "string annotations are not allowed")
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            root_name = _root_name(node)
            if root_name in modules:
                add(line, f"assigning to attributes of module {root_name!r} is not allowed")
    return problems
