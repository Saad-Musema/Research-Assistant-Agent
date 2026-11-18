import re

_BRACKET = re.compile(r"\[([^\[\]]*)\]")
_EID = re.compile(r"\bE\d+\b")
_QUOTE = re.compile(r"[\"“](.+?)[\"”]", re.DOTALL)
_CURLY = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def cited_eids(text: str) -> list[str]:
    """Every E-id inside square brackets, deduplicated in order of appearance."""
    out: list[str] = []
    for group in _BRACKET.findall(text):
        for eid in _EID.findall(group):
            if eid not in out:
                out.append(eid)
    return out


def normalise(text: str) -> str:
    return " ".join(text.translate(_CURLY).casefold().split())


def quoted_spans(text: str, min_len: int = 20) -> list[str]:
    spans = (normalise(m) for m in _QUOTE.findall(text))
    return [s for s in spans if len(s) >= min_len]
