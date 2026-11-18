import re

from research_agent.types import Chunk

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_NUMBERED = re.compile(r"^\d+(\.\d+)*\s+\S")
_BLANK = re.compile(r"\n\s*\n")


def _is_heading(block: str) -> bool:
    if len(block) > 80 or block.endswith("."):
        return False
    return block.istitle() or block.isupper() or bool(_NUMBERED.match(block))


def _split_long(block: str, target: int) -> list[str]:
    pieces: list[str] = []
    cur = ""
    for sent in _SENTENCE.split(block):
        while len(sent) > target:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(sent[:target])
            sent = sent[target:]
        if cur and len(cur) + 1 + len(sent) > target:
            pieces.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}" if cur else sent
    if cur:
        pieces.append(cur)
    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or not text:
        return ""
    tail = text[-overlap:]
    if len(text) > overlap and not text[-overlap - 1].isspace():
        _, _, tail = tail.partition(" ")
    return tail.strip()


def chunk_document(
    doc_id: str,
    pages: list[tuple[int, str]],
    target_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[Chunk]:
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    # (text, page, section) units: headings are merged into the following block
    units: list[tuple[str, int, str | None]] = []
    section: str | None = None
    pending: tuple[str, int] | None = None
    for page_no, text in pages:
        for raw in _BLANK.split(text):
            block = " ".join(raw.split())
            if not block:
                continue
            if _is_heading(block):
                section = block
                pending = (
                    (block, page_no) if pending is None else (f"{pending[0]}\n{block}", pending[1])
                )
                continue
            if pending is not None:
                head, head_page = pending
                pieces = _split_long(block, target_chars)
                pieces[0] = f"{head}\n{pieces[0]}"
                units.extend(
                    (p, head_page if i == 0 else page_no, section) for i, p in enumerate(pieces)
                )
                pending = None
            else:
                units.extend((p, page_no, section) for p in _split_long(block, target_chars))
    if pending is not None:
        units.append((pending[0], pending[1], section))

    chunks: list[Chunk] = []
    parts: list[str] = []
    body_len = 0
    first: tuple[int, str | None] = (1, None)
    prev_text = ""

    def flush() -> None:
        nonlocal parts, body_len, prev_text
        if not parts:
            return
        tail = _overlap_tail(prev_text, overlap_chars)
        body = "\n\n".join(parts)
        text = f"{tail} {body}" if tail else body
        seq = len(chunks)
        chunks.append(Chunk(f"{doc_id}:{seq:04d}", doc_id, seq, text, first[0], first[1]))
        prev_text = text
        parts, body_len = [], 0

    for text, page_no, sec in units:
        if parts and body_len + 2 + len(text) > target_chars:
            flush()
        if not parts:
            first = (page_no, sec)
            body_len = len(text)
        else:
            body_len += 2 + len(text)
        parts.append(text)
    flush()
    return chunks
