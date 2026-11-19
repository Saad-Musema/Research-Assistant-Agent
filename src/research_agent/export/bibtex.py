import re
import unicodedata

from research_agent.crew.messages import Brief
from research_agent.export.references import Reference, build_references
from research_agent.types import DocMeta

_STOP = {"a", "an", "the", "on", "of", "for", "with", "and", "to", "in"}
_ESCAPE = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "^": r"\^{}",
        "~": r"\~{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
    }
)


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def _surname(authors: tuple[str, ...]) -> str:
    if not authors or not authors[0].split():
        return ""
    return re.sub(r"[^a-z0-9]", "", _ascii(authors[0].split()[-1]).lower())


def _first_word(title: str) -> str:
    for w in re.findall(r"[A-Za-z0-9]+", _ascii(title)):
        if w.lower() not in _STOP:
            return w.lower()
    return ""


def _base_key(ref: Reference) -> str:
    year = "" if ref.year is None else str(ref.year)
    return f"{_surname(ref.authors)}{year}{_first_word(ref.title)}" or "ref"


def _keys(refs: list[Reference]) -> list[str]:
    bases = [_base_key(r) for r in refs]
    seen: dict[str, int] = {}
    out: list[str] = []
    for b in bases:
        key = b
        if bases.count(b) > 1:
            i = seen.get(b, 0)
            seen[b] = i + 1
            key = f"{b}{chr(ord('a') + i)}"
        while key in out or (key != b and key in bases):
            key += "x"
        out.append(key)
    return out


def _name(author: str) -> str:
    # " and " inside one name would otherwise split it into two authors.
    return "{" + author + "}" if " and " in author else author


def _entry(key: str, ref: Reference) -> str:
    fields: list[tuple[str, str]] = [("title", "{" + ref.title.translate(_ESCAPE) + "}")]
    if ref.authors:
        names = [a.translate(_ESCAPE) for a in ref.authors]
        fields.append(("author", " and ".join(_name(n) for n in names)))
    if ref.year is not None:
        fields.append(("year", str(ref.year)))
    if ref.arxiv_id:
        fields += [("eprint", ref.arxiv_id), ("archivePrefix", "arXiv")]
    else:
        fields.append(("note", "local file"))
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields)
    return f"@misc{{{key},\n{body}\n}}"


def to_bibtex(brief: Brief, docs: dict[str, DocMeta]) -> str:
    refs, _ = build_references(brief, docs)
    if not refs:
        return ""
    return "\n\n".join(_entry(k, r) for k, r in zip(_keys(refs), refs, strict=True)) + "\n"
