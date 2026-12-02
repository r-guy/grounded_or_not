"""A local RAG checker: sentence embeddings + FAISS + keyword reranking."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

try:
    import faiss
except ImportError:  # Use exact NumPy search when FAISS is not installed.
    faiss = None


WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "i", "in", "is", "it", "its", "may", "of", "on", "or",
    "our", "shall", "should", "that", "the", "their", "there", "this",
    "to", "was", "we", "were", "will", "with", "would", "you", "your",
    "include", "includes", "included",
}
NEGATIONS = {"no", "not", "never", "cannot", "can't", "prohibited", "without"}
OPPOSITE_PAIRS = (
    ("opened", "unopened"),
    ("free", "paid"),
    ("eligible", "ineligible"),
    ("refundable", "nonrefundable"),
    ("allowed", "prohibited"),
)
COSINE_WEIGHT = 0.65
KEYWORD_WEIGHT = 0.35
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class ClaimResult:
    claim: str
    verdict: str
    score: float
    evidence: str | None
    cosine_similarity: float
    keyword_overlap: float
    matched_terms: list[str]


def split_claims(text: str) -> list[str]:
    """Use each non-empty line as a claim; split sentences within a line too."""
    claims: list[str] = []
    for line in text.splitlines():
        claims.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", line) if part.strip())
    return claims


def terms(text: str) -> list[str]:
    return [word for word in WORD.findall(text.lower()) if word not in STOP_WORDS]


def policy_text(chunk: str) -> str:
    """Drop the leading rule number before embedding or keyword matching."""
    return re.sub(r"^\s*\d+\.\s*", "", chunk)


def _opposes(claim: str, evidence: str, overlap: float) -> bool:
    """Catch simple numeric and polarity conflicts, not general entailment."""
    if overlap < 0.3:
        return False
    claim_terms, evidence_terms = set(terms(claim)), set(terms(evidence))
    # The reference numbers each policy rule; do not mistake its ID for a fact.
    evidence = re.sub(r"^\s*\d+\.\s*", "", evidence)
    claim_numbers = set(re.findall(r"\b\d+\b", claim))
    evidence_numbers = set(re.findall(r"\b\d+\b", evidence))
    if claim_numbers and evidence_numbers and claim_numbers.isdisjoint(evidence_numbers):
        return True
    if bool(claim_terms & NEGATIONS) != bool(evidence_terms & NEGATIONS):
        return True
    return any(left in claim_terms and right in evidence_terms or
               right in claim_terms and left in evidence_terms
               for left, right in OPPOSITE_PAIRS)


class PolicyChecker:
    """Build an exact FAISS index over policy-line embeddings and check claims."""

    def __init__(self, reference_text: str, top_k: int = 5,
                 embedding_model: str = DEFAULT_MODEL, encoder=None):
        self.chunks = [line.strip() for line in reference_text.splitlines() if line.strip()]
        if not self.chunks:
            raise ValueError("The reference document has no extractable text.")
        self.top_k = min(top_k, len(self.chunks))
        if encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "Install the embedding dependencies with: python -m pip install -r requirements.txt"
                ) from error
            encoder = SentenceTransformer(embedding_model)
        self.encoder = encoder
        searchable_chunks = [policy_text(chunk) for chunk in self.chunks]
        vectors = np.asarray(
            self.encoder.encode(
                searchable_chunks, normalize_embeddings=True, convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if faiss is not None:
            faiss.normalize_L2(vectors)
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
        else:
            self.index = None
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            self.vectors = vectors
        self.chunk_terms = [set(terms(chunk)) for chunk in searchable_chunks]

    def check(self, answer: str) -> list[ClaimResult]:
        results: list[ClaimResult] = []
        for claim in split_claims(answer):
            query_terms = set(terms(claim))
            query = np.asarray(
                self.encoder.encode(
                    [claim], normalize_embeddings=True, convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            ).reshape(1, -1)
            if faiss is not None:
                faiss.normalize_L2(query)
                similarities, ids = self.index.search(query, self.top_k)
            else:
                query /= max(float(np.linalg.norm(query)), 1e-12)
                scores = self.vectors @ query[0]
                ids = np.argsort(scores)[::-1][:self.top_k].reshape(1, -1)
                similarities = scores[ids]
            candidates = []
            for cosine, chunk_id in zip(similarities[0], ids[0]):
                if chunk_id < 0:
                    continue
                overlap_terms = query_terms & self.chunk_terms[chunk_id]
                keyword_score = len(overlap_terms) / max(1, len(query_terms))
                hybrid_score = COSINE_WEIGHT * float(cosine) + KEYWORD_WEIGHT * keyword_score
                candidates.append((hybrid_score, float(cosine), keyword_score,
                                   chunk_id, overlap_terms))
            candidates.sort(reverse=True)

            if not candidates:
                results.append(ClaimResult(claim, "off_topic", 0, None, 0, 0, []))
                continue
            score, cosine, overlap, chunk_id, matched = candidates[0]
            evidence = self.chunks[chunk_id]
            if not query_terms or (cosine < 0.10 and overlap == 0) or (overlap <= 0.15 and score < 0.30):
                verdict = "off_topic"
            elif _opposes(claim, evidence, overlap):
                verdict = "contradicts"
            elif (score >= 0.68 and overlap >= 0.70) or (cosine >= 0.80 and score >= 0.58):
                verdict = "supported"
            elif overlap <= 0.20 and score < 0.40:
                verdict = "unsupported"
            else:
                verdict = "uncertain"
            results.append(ClaimResult(
                claim=claim, verdict=verdict, score=round(score, 3),
                evidence=None if verdict == "off_topic" else evidence,
                cosine_similarity=round(cosine, 3), keyword_overlap=round(overlap, 3),
                matched_terms=[] if verdict == "off_topic" else sorted(matched),
            ))
        return results


def read_reference(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check answer claims against a local reference text file.")
    parser.add_argument("--reference", required=True, type=Path, help="Path to reference text file")
    parser.add_argument("--answer", required=True, type=Path, help="Text file with one answer per line")
    parser.add_argument("--top-k", type=int, default=5, help="FAISS candidates reranked per claim")
    args = parser.parse_args()
    checker = PolicyChecker(read_reference(args.reference), top_k=args.top_k)
    print(json.dumps([asdict(item) for item in checker.check(args.answer.read_text(encoding="utf-8"))],
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
