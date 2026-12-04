"""Text vector sets for the method comparison: the same articles represented
under different preprocessing and representation choices. Reads text only.

Names are {input}.{representation}:
  input           lead (title + lead section) or full (whole article)
  representation  lsa       TF-IDF (1-2 grams, as the text pipeline) + SVD 100
                  lsa_stop  the same on cleaner tokens: single words made of
                            letters only, English stop words removed
                  nmf, nmf_stop   NMF with 50 topics on the same two matrices
                  minilm    Sentence-BERT all-MiniLM-L6-v2
                  mpnet     Sentence-BERT all-mpnet-base-v2 (lead only: the
                            full text is too slow on a CPU)

Sentence-BERT reads a limited number of tokens, so full.minilm cuts each
article into pieces of CHUNK_WORDS words (at most MAX_CHUNKS of them) and
averages the piece vectors, weighted by their length.

Writes data/derived/methods/features/{corpus}.{name}.npy: one unit-length row
per article, in sorted page_id order. Existing files are kept; --force redoes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("lib", "links")]
from corpora import CORPUS_FILES
from detect_link_communities import LINKS_DIR, PROCESSED, log

DERIVED = LINKS_DIR.parent
METHODS_DIR = DERIVED / "methods"
FEATURES_DIR = METHODS_DIR / "features"
INPUTS = ["lead", "full"]
SPARSE = ["lsa", "lsa_stop", "nmf", "nmf_stop"]
SBERT = {"minilm": "all-MiniLM-L6-v2", "mpnet": "all-mpnet-base-v2"}
TEXT_SETS = [*(f"{i}.{r}" for r in SPARSE for i in INPUTS), "lead.minilm", "full.minilm", "lead.mpnet"]
CHUNK_WORDS = 180
MAX_CHUNKS = 40


def page_ids(corpus: str) -> list[int]:
    return sorted(int(x) for x in (PROCESSED / CORPUS_FILES[corpus]).read_text().split())


def read_texts(corpus: str) -> dict[str, list[tuple[str, str]]]:
    """{input: [(title, body)] in page_id order}."""
    with open(DERIVED / "cleaned" / f"{corpus}.cleaned.jsonl", encoding="utf-8") as f:
        records = {r["page_id"]: r for r in map(json.loads, f)}
    ordered = [records[p] for p in page_ids(corpus)]
    return {i: [(r["title"], r[f"{i}_text"] or "") for r in ordered] for i in INPUTS}


def sparse_features(documents: list[str], representation: str) -> np.ndarray:
    options: dict = {"min_df": 3, "max_df": 0.6, "sublinear_tf": True}
    if representation.endswith("_stop"):
        options.update(stop_words="english", token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
    else:
        options.update(ngram_range=(1, 2))
    matrix = TfidfVectorizer(**options).fit_transform(documents)
    if representation.startswith("lsa"):
        vectors = TruncatedSVD(n_components=100, random_state=42).fit_transform(matrix)
    else:
        vectors = NMF(n_components=50, init="nndsvda", max_iter=400, random_state=42).fit_transform(matrix)
    return normalize(vectors).astype(np.float32)


def chunks(title: str, body: str) -> list[str]:
    words = f"{title}. {body}".split()
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)][:MAX_CHUNKS]


def sbert_features(model, texts: list[tuple[str, str]], whole: bool) -> np.ndarray:
    if not whole:
        documents = [f"{t}. {b}" if b else t for t, b in texts]
        return model.encode(documents, batch_size=32, normalize_embeddings=True).astype(np.float32)
    pieces = [chunks(t, b) for t, b in texts]
    flat = [p for mine in pieces for p in mine]
    vectors = model.encode(flat, batch_size=32, normalize_embeddings=True)
    weights = np.array([len(p.split()) for p in flat], dtype=np.float64)
    owner = np.repeat(np.arange(len(texts)), [len(mine) for mine in pieces])
    total = np.zeros((len(texts), vectors.shape[1]))
    np.add.at(total, owner, vectors * weights[:, None])
    return normalize(total).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["sparse", *SBERT])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    texts = {c: read_texts(c) for c in CORPUS_FILES}

    def wanted(corpus: str, name: str) -> Path | None:
        path = FEATURES_DIR / f"{corpus}.{name}.npy"
        return path if args.force or not path.exists() else None

    def save(path: Path, vectors: np.ndarray) -> None:
        temporary = path.with_name(path.name + ".part.npy")
        np.save(temporary, vectors)
        temporary.replace(path)
        log(f"wrote {path.name} {vectors.shape}")

    if args.only in (None, "sparse"):
        for corpus in CORPUS_FILES:
            for name in TEXT_SETS:
                source, representation = name.split(".")
                if representation in SPARSE and (path := wanted(corpus, name)):
                    # the title is already the start of the full text
                    documents = [f"{t}. {b}" if source == "lead" else (b or t) for t, b in texts[corpus][source]]
                    save(path, sparse_features(documents, representation))

    for model_name, model_id in SBERT.items():
        if args.only not in (None, model_name):
            continue
        jobs = [(c, n) for n in TEXT_SETS for c in CORPUS_FILES if n.endswith(model_name) and wanted(c, n)]
        if not jobs:
            continue
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_id, device="cpu")
        for corpus, name in jobs:
            source = name.split(".")[0]
            save(FEATURES_DIR / f"{corpus}.{name}.npy", sbert_features(model, texts[corpus][source], source == "full"))


if __name__ == "__main__":
    main()
