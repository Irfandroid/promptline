from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from .spec import ROOT

SOP_DIR = ROOT / "data" / "sops"

STOPWORDS = {
    "ada", "adalah", "apa", "apakah", "atau", "bagaimana", "bisa", "boleh", "dalam",
    "dan", "dari", "dengan", "di", "dia", "ini", "itu", "jika", "juga", "kalau",
    "ke", "kami", "kapan", "kita", "mau", "mereka", "nya", "pada", "para", "saya",
    "sebuah", "sedang", "seperti", "si", "sih", "sudah", "tanpa", "tidak", "untuk",
    "yang", "the", "and", "for", "how", "what", "when", "with", "you", "your",
}

SYNONYMS = {
    "disimpan": "simpan",
    "menyimpan": "simpan",
    "penyimpanan": "simpan",
    "tahan": "simpan",
    "kadaluarsa": "simpan",
    "refund": "refund",
    "pengembalian": "refund",
    "dibatalkan": "batal",
    "pembatalan": "batal",
}


@dataclass(frozen=True)
class Passage:
    id: str
    document: str
    title: str
    section: str
    text: str
    score: float = 0.0


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [SYNONYMS.get(token, token) for token in tokens if token not in STOPWORDS]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_passages(directory: Path = SOP_DIR) -> list[Passage]:
    passages: list[Passage] = []
    for path in sorted(directory.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        doc_id = ""
        title = ""
        section = "Umum"
        buffer: list[str] = []

        def flush() -> None:
            text = "\n".join(buffer).strip()
            if text and doc_id:
                passages.append(
                    Passage(
                        id=f"{doc_id}#{_slug(section)}",
                        document=doc_id,
                        title=title,
                        section=section,
                        text=text,
                    )
                )

        for line in lines:
            if line.startswith("# "):
                match = re.match(r"#\s+(SOP-[A-Z]+-\d+)\s+[—-]\s+(.+)", line)
                if not match:
                    raise ValueError(f"invalid SOP heading in {path}: {line}")
                doc_id, title = match.group(1), match.group(2).strip()
            elif line.startswith("## "):
                flush()
                buffer = []
                section = line[3:].strip()
            else:
                buffer.append(line)
        flush()
    return passages


class BM25Index:
    def __init__(self, passages: list[Passage] | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages if passages is not None else load_passages()
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(f"{p.title} {p.section} {p.text}") for p in self.passages]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.avg_length = sum(self.lengths) / max(len(self.lengths), 1)
        self.df: dict[str, int] = {}
        for tokens in self.tokens:
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1

    def score(self, query: str, index: int) -> float:
        query_terms = set(tokenize(query))
        tokens = self.tokens[index]
        total = 0.0
        for term in query_terms:
            if term not in self.df:
                continue
            frequency = tokens.count(term)
            if not frequency:
                continue
            idf = math.log((len(self.passages) - self.df[term] + 0.5) / (self.df[term] + 0.5) + 1)
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * self.lengths[index] / max(self.avg_length, 1)
            )
            total += idf * frequency * (self.k1 + 1) / denominator
        return total

    def search(self, query: str, k: int = 4) -> list[Passage]:
        scored = [self.score(query, index) for index in range(len(self.passages))]
        ranked = sorted(range(len(self.passages)), key=lambda index: scored[index], reverse=True)[:k]
        return [
            Passage(
                id=self.passages[index].id,
                document=self.passages[index].document,
                title=self.passages[index].title,
                section=self.passages[index].section,
                text=self.passages[index].text,
                score=round(scored[index], 4),
            )
            for index in ranked
            if scored[index] > 0
        ]


@dataclass(frozen=True)
class Evidence:
    passages: list[Passage]
    sufficient: bool
    coverage: float
    top_score: float
    reason: str


def find_evidence(
    question: str,
    index: BM25Index | None = None,
    k: int = 4,
    min_score: float = 0.8,
    min_coverage: float = 0.35,
) -> Evidence:
    index = index or BM25Index()
    passages = index.search(question, k=k)
    query_terms = set(tokenize(question))
    corpus_terms: set[str] = set()
    for tokens in index.tokens:
        corpus_terms.update(tokens)
    matched = query_terms & corpus_terms
    coverage = len(matched) / max(len(query_terms), 1)
    top_score = passages[0].score if passages else 0.0

    if not passages or top_score < min_score:
        reason = "no passage scored above the retrieval threshold"
        sufficient = False
    elif coverage < min_coverage:
        reason = f"query coverage {coverage:.0%} is below {min_coverage:.0%}"
        sufficient = False
    else:
        reason = f"top score {top_score:.2f}, coverage {coverage:.0%}"
        sufficient = True
    return Evidence(passages=passages, sufficient=sufficient, coverage=coverage, top_score=top_score, reason=reason)


def format_passages(passages: list[Passage]) -> str:
    blocks = []
    for passage in passages:
        blocks.append(
            f"[{passage.id}] {passage.title} — {passage.section}\n{passage.text}"
        )
    return "\n\n".join(blocks)
