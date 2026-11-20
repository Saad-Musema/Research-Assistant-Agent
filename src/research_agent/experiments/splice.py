import re
import textwrap
from typing import Literal

Region = Literal["model", "train_task"]
MARKER = re.compile(r"#\s*---\s*AGENT:")


class SpliceError(ValueError):
    pass


def region_markers(name: str) -> tuple[str, str]:
    return f"# --- AGENT: {name} ---", f"# --- AGENT: {name} end ---"


def region_bodies(source: str) -> dict[str, str]:
    """Text strictly between each start/end marker pair found in source."""
    lines = source.splitlines()
    bodies: dict[str, list[str]] = {}
    for name in ("model", "train_task"):
        start_m, end_m = region_markers(name)
        starts = [i for i, ln in enumerate(lines) if ln.strip() == start_m]
        ends = [i for i, ln in enumerate(lines) if ln.strip() == end_m]
        if len(starts) == 1 and len(ends) == 1 and starts[0] < ends[0]:
            bodies[name] = lines[starts[0] + 1 : ends[0]]
    return {k: "\n".join(v) for k, v in bodies.items()}


def splice(template: str, regions: dict[Region, str]) -> str:
    lines = template.splitlines()
    for name, body in regions.items():
        if MARKER.search(body):
            raise SpliceError(f"region {name!r} contains a marker")
        start_m, end_m = region_markers(name)
        starts = [i for i, ln in enumerate(lines) if ln.strip() == start_m]
        ends = [i for i, ln in enumerate(lines) if ln.strip() == end_m]
        if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
            raise SpliceError(f"template needs exactly one {name!r} marker pair")
        s, e = starts[0], ends[0]
        indent = lines[s][: len(lines[s]) - len(lines[s].lstrip())]
        text = textwrap.dedent(body).strip("\n")
        new = [indent + ln if ln.strip() else "" for ln in text.splitlines()]
        lines = lines[: s + 1] + new + lines[e:]
    return "\n".join(lines) + ("\n" if template.endswith("\n") else "")
