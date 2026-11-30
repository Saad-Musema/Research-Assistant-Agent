"""AST checks on agent-written regions. Defence in depth: the sandbox and the parent-side
evaluation are the actual boundary, so these rules aim to make cheating loud, not impossible."""

import ast
from collections import Counter
from typing import Literal

from research_agent.experiments.splice import region_bodies, splice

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
# Roots whose attributes region code may assign: the learner object it is handed.
MUTABLE_ROOTS = frozenset({"learner", "self"})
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
    "type",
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
    "tempfile",
    "inspect",
    "pickle",
    "marshal",
    "shelve",
    "signal",
    "threading",
    "multiprocessing",
    "ctypes",
    "ctypeslib",
    "cpp_extension",
    "load_library",
    "hub",
    "serialization",
    "package",
    "distributed",
    "testing",
    "f2py",
    "distutils",
    "profiler",
    "tensorboard",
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
    "lib",
    "npyio",
    "DataSource",
    "load",
    "save",
    "savez",
    "savez_compressed",
    "savetxt",
    "loadtxt",
    "genfromtxt",
    "fromfile",
    "fromregex",
    "tofile",
    "frombuffer",
    "memmap",
    "open_memmap",
    "read_array",
    "write_array",
    "rundocs",
    "from_file",
    "dump",
    "dumps",
}
FORBIDDEN_NAMES = frozenset(_ESCAPE_HATCHES | _FRAMES | _FILE_IO)
FORBIDDEN_ATTRS = FORBIDDEN_NAMES
# Blocked inside any identifier, so prefixed aliases (python_multiprocessing, io_callback) fail.
FORBIDDEN_SUBSTRINGS = (
    "multiprocessing", "subprocess", "thread", "pickle", "marshal", "shelve", "memmap",
    "callback", "fromregex",
)  # fmt: skip


def _private(name: str) -> bool:
    # a bare "_" is only a throwaway variable
    return name.startswith("_") and name != "_"


def _forbidden(name: str) -> bool:
    return name in FORBIDDEN_NAMES or any(s in name for s in FORBIDDEN_SUBSTRINGS)


def _root_name(node: ast.expr) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _annotations(node: ast.AST) -> list[ast.expr]:
    out: list[ast.expr | None] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        out.append(node.returns)
    elif isinstance(node, (ast.arg, ast.AnnAssign)):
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


def _target_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for t in target.elts for n in _target_names(t)]
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return []


def _top_level_bindings(tree: ast.Module) -> Counter[str]:
    """How often each module-level name is bound by a top-level statement."""
    out: Counter[str] = Counter()
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            out.update(a.asname or a.name.split(".")[0] for a in stmt.names)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[stmt.name] += 1
        elif isinstance(stmt, ast.Assign):
            out.update(n for t in stmt.targets for n in _target_names(t))
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
            out.update(_target_names(stmt.target))
        elif isinstance(stmt, ast.Delete):
            out.update(n for t in stmt.targets for n in _target_names(t))
    return out


SAFE_METHOD_DEFS = frozenset({"__init__", "__call__"})


def _safe_dunders(tree: ast.Module) -> set[int]:
    """Nodes whose dunder name is harmless: `__init__`/`__call__` defined directly in a class
    body, and the exact call `super().__init__(...)` that torch modules need."""
    safe: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            safe.update(
                id(s)
                for s in node.body
                if isinstance(s, ast.FunctionDef) and s.name in SAFE_METHOD_DEFS
            )
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "__init__"
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "super"
            and not node.value.args
            and not node.value.keywords
        ):
            safe.add(id(node))
    return safe


def _import_targets(stmts: list[ast.stmt]) -> dict[str, str]:
    """Bound name -> fully qualified module or object for top-level import statements."""
    out: dict[str, str] = {}
    for stmt in stmts:
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                out[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(stmt, ast.ImportFrom) and not stmt.level:
            for a in stmt.names:
                out[a.asname or a.name] = f"{stmt.module}.{a.name}"
    return out


def _fixed_names(source: str, region_tree: ast.Module) -> set[str]:
    """Module-level names the fixed template binds (imports, the learner class, build)."""
    try:
        full = ast.parse(source)
    except SyntaxError:
        return set(SKELETON_MODULES)
    total, region = _top_level_bindings(full), _top_level_bindings(region_tree)
    return {n for n, k in total.items() if k > region.get(n, 0)} | set(SKELETON_MODULES)


def _constructed_locals(tree: ast.Module, library: set[str]) -> set[str]:
    """Names bound only to objects built by a library call or to a literal, so storing their
    attributes cannot patch a module, a class or a template function."""
    good: set[str] = set()
    bad: set[str] = set()

    def fresh(value: ast.expr | None) -> bool:
        if isinstance(value, (ast.Constant, ast.List, ast.Dict, ast.Set, ast.Tuple)):
            return not any(isinstance(n, (ast.Name, ast.Attribute)) for n in ast.walk(value))
        return isinstance(value, ast.Call) and _root_name(value.func) in library

    assigned: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                assigned.update(id(n) for n in ast.walk(t) if isinstance(n, ast.Name))
            names = [n for t in targets for n in _target_names(t)]
            (good if fresh(node.value) else bad).update(names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if id(node) not in assigned:
                bad.add(node.id)  # every other binding form: loops, with, walrus, del
        elif isinstance(node, ast.arg):
            bad.add(node.arg)
    return good - bad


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
    fixed = _fixed_names(source, tree) if bodies else set(SKELETON_MODULES)
    library = set(fixed)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            library.update(a.asname or a.name.split(".")[0] for a in node.names)
    mutable = MUTABLE_ROOTS | _constructed_locals(tree, library)

    def add(line: int, msg: str) -> None:
        item = f"line {line}: {msg}"
        if item not in problems:
            problems.append(item)

    template_imports: dict[str, str] = {}
    if bodies:
        try:
            # The template's own imports, with the agent regions emptied out.
            blank = splice(source, {name: "pass" for name in bodies})  # type: ignore[misc]
            template_imports = _import_targets(ast.parse(blank).body)
        except (SyntaxError, ValueError):
            pass
    for stmt in tree.body:
        if bodies:
            same = _import_targets([stmt])
            for name in sorted(set(_top_level_bindings(ast.Module([stmt], []))) & fixed):
                # Re-importing the very module the template already binds changes nothing.
                if name in same and template_imports.get(name) == same[name]:
                    continue
                add(stmt.lineno, f"rebinding template name {name!r} is not allowed")
    safe = _safe_dunders(tree)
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
                if _forbidden(part) or _private(part):
                    add(line, f"import from {node.module!r} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            add(line, f"{type(node).__name__.lower()} statements are not allowed")
        for ident in _identifiers(node):
            if _forbidden(ident):
                add(line, f"use of {ident!r} is not allowed")
            elif _private(ident) and id(node) not in safe:
                add(line, f"names starting with '_' are not allowed ({ident!r})")
        for ann in _annotations(node):
            for sub in ast.walk(ann):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    add(line, "string annotations are not allowed")
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            root_name = _root_name(node)
            if root_name in library:
                add(line, f"assigning to attributes of module {root_name!r} is not allowed")
            elif root_name not in mutable:
                add(
                    line,
                    "assigning to attributes is only allowed on learner, self, or objects "
                    f"the region builds ({root_name or 'expression'!r})",
                )
    return problems
