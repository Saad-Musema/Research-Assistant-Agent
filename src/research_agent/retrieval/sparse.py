import math
import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class _LuceneBM25(BM25Okapi):
    """BM25Okapi with the non-negative idf log(1 + (N-n+0.5)/(n+0.5)); stays positive for tiny N."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


class SparseIndex:
    def __init__(self) -> None:
        # ids and scorer are swapped as one tuple so readers never see a mismatched pair
        self._state: tuple[list[str], BM25Okapi | None] = ([], None)

    def build(self, ids: list[str], texts: list[str]) -> None:
        bm25 = _LuceneBM25([tokenize(t) for t in texts]) if ids else None
        self._state = (list(ids), bm25)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        ids, bm25 = self._state
        tokens = tokenize(query)
        if bm25 is None or not tokens:
            return []
        scores = bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))
        return [(ids[i], float(scores[i])) for i in order[:k] if scores[i] > 0]
