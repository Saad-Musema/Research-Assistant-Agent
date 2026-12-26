import re
import unicodedata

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
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    return " ".join(text.translate(_CURLY).casefold().split())


def clean_eids(raw: list[str]) -> list[str]:
    """Pull `E<digits>` out of each entry, uppercase it, and drop entries without one."""
    out: list[str] = []
    for entry in raw:
        for eid in _EID.findall(str(entry).upper()):
            if eid not in out:
                out.append(eid)
    return out


def quoted_spans(text: str, min_len: int = 20) -> list[str]:
    spans = (normalise(m) for m in _QUOTE.findall(text))
    return [s for s in spans if len(s) >= min_len]
