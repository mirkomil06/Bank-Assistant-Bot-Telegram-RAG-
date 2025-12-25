# app/services/rag.py
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from app.config import RAG_FALLBACK_LANG, RAG_MAX_CONTEXT_CHARS
from app.services.embeddings import embed_texts
from app.utils.logger import get_logger

logger = get_logger(__name__)

KB_DIR = Path(__file__).resolve().parents[1] / "data" / "kb"
INDEX_DIR = Path(__file__).resolve().parents[1] / "data" / "indexes"

KB_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

LANGS = ["en", "ru"]


def _kb_path(lang: str) -> Path:
    return KB_DIR / f"kb_{lang}.jsonl"


def _index_path(lang: str) -> Path:
    return INDEX_DIR / f"kb_{lang}.faiss"


def _meta_path(lang: str) -> Path:
    return INDEX_DIR / f"kb_{lang}.meta.json"


def load_kb(lang: str) -> List[Dict]:
    path = _kb_path(lang)
    if not path.exists():
        return []
    items: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


async def build_index(lang: str) -> None:
    items = load_kb(lang)
    if not items:
        raise RuntimeError(f"No KB items found for lang={lang}. Create {_kb_path(lang)}")

    texts = [it.get("text", "") for it in items if it.get("text")]
    if not texts:
        raise RuntimeError(f"No valid KB texts found for lang={lang}.")

    embs = await embed_texts(texts)
    vecs = np.array(embs, dtype="float32")
    dim = vecs.shape[1]

    # Cosine similarity = inner product on normalized vectors
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(dim)
    index.add(vecs)

    faiss.write_index(index, str(_index_path(lang)))

    meta = [{"id": it.get("id"), "text": it.get("text")} for it in items if it.get("text")]
    with open(_meta_path(lang), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _load_index_and_meta(lang: str) -> Tuple[Optional[faiss.Index], Optional[List[Dict]]]:
    ipath, mpath = _index_path(lang), _meta_path(lang)
    if not ipath.exists() or not mpath.exists():
        return None, None

    index = faiss.read_index(str(ipath))
    with open(mpath, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta


def _trim_meta_to_index(meta: List[Dict], index: faiss.Index, lang: str) -> List[Dict]:
    if not hasattr(index, "ntotal"):
        return meta
    if index.ntotal != len(meta):
        logger.warning(
            "Meta/index mismatch for lang=%s: index.ntotal=%s meta=%s",
            lang,
            index.ntotal,
            len(meta),
        )
        size = min(int(index.ntotal), len(meta))
        return meta[:size]
    return meta


def _limit_context_chunks(chunks: List[Dict]) -> List[Dict]:
    if RAG_MAX_CONTEXT_CHARS <= 0:
        return chunks
    total = 0
    limited: List[Dict] = []
    for c in chunks:
        text = c.get("text") or ""
        if not text:
            continue
        if total + len(text) > RAG_MAX_CONTEXT_CHARS:
            break
        limited.append(c)
        total += len(text)
    return limited


@dataclass(frozen=True)
class IndexBundle:
    lang: str
    index: faiss.Index
    meta: List[Dict]


class RAGStore:
    def __init__(self, langs: Optional[List[str]] = None) -> None:
        self._langs = langs or list(LANGS)
        self._indexes: Dict[str, IndexBundle] = {}
        self._lock = asyncio.Lock()

    async def load_all(self) -> None:
        async with self._lock:
            self._indexes.clear()
            for lang in self._langs:
                bundle = self._load_bundle(lang)
                if bundle is not None:
                    self._indexes[lang] = bundle
            if not self._indexes:
                logger.warning("No FAISS indexes loaded. Did you run build_indexes?")

    def _load_bundle(self, lang: str) -> Optional[IndexBundle]:
        index, meta = _load_index_and_meta(lang)
        if index is None or meta is None:
            logger.warning("Missing index/meta for lang=%s", lang)
            return None
        meta = _trim_meta_to_index(meta, index, lang)
        return IndexBundle(lang=lang, index=index, meta=meta)

    def get_bundle(self, lang: str) -> Optional[IndexBundle]:
        lang = lang if lang in self._langs else RAG_FALLBACK_LANG
        bundle = self._indexes.get(lang)
        if bundle:
            return bundle
        fallback = self._indexes.get(RAG_FALLBACK_LANG)
        return fallback


_RAG_STORE = RAGStore()


def get_rag_store() -> RAGStore:
    return _RAG_STORE


async def retrieve(
    lang: str, query: str, k: int = 5, store: Optional[RAGStore] = None
) -> Tuple[List[Dict], float]:
    """
    Returns: (top_chunks, best_score)
    best_score is cosine similarity (0..~1).
    """
    if not query.strip():
        return [], 0.0

    store = store or get_rag_store()
    bundle = store.get_bundle(lang)
    if bundle is None:
        logger.warning("RAG store empty or missing index for lang=%s", lang)
        return [], 0.0

    if k <= 0:
        return [], 0.0

    k = min(k, int(bundle.index.ntotal))
    if k <= 0:
        return [], 0.0

    try:
        q_emb = (await embed_texts([query]))[0]
    except Exception as exc:
        logger.exception("Embedding failed: %s", exc)
        return [], 0.0

    q = np.array([q_emb], dtype="float32")
    faiss.normalize_L2(q)

    scores, idxs = bundle.index.search(q, k)
    scores = scores[0].tolist()
    idxs = idxs[0].tolist()

    chunks: List[Dict] = []
    for score, i in zip(scores, idxs):
        if i == -1:
            continue
        item = bundle.meta[i]
        chunks.append(
            {
                "score": float(score),
                "id": item.get("id"),
                "text": item.get("text"),
            }
        )

    chunks = _limit_context_chunks(chunks)
    best = chunks[0]["score"] if chunks else 0.0
    return chunks, float(best)
