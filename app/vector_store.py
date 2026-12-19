import chromadb
from chromadb.config import Settings as ChromaSettings
import hashlib
import math
import os
import re

from app.config import CHROMA_PATH, EMBEDDING_MODEL, OPENAI_API_KEY, EMBEDDING_BACKEND, LOCAL_EMBEDDING_DIM

if EMBEDDING_BACKEND not in {"local_hash", "sentence_transformers", "openai"}:
    raise ValueError("EMBEDDING_BACKEND must be local_hash, sentence_transformers, or openai")

_client = chromadb.PersistentClient(
    path=CHROMA_PATH,
    settings=ChromaSettings(anonymized_telemetry=False),
)
_collection = _client.get_or_create_collection(
    # Different vector providers must never share a collection, even if dimensions match.
    name=f"knowledge_base_{EMBEDDING_BACKEND}",
    metadata={"hnsw:space": "cosine", "embedding_backend": EMBEDDING_BACKEND}
)
_sentence_model = None

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "should", "the", "this", "to", "was", "what", "when", "where", "which", "who", "why", "with"}


def local_hash_embedding(text: str) -> list[float]:
    """Deterministic, dependency-free local vector for offline demos and small corpora."""
    words = [word for word in _TOKEN_RE.findall(text.lower()) if word not in _STOP_WORDS]
    features: list[tuple[str, float]] = [(f"w:{word}", 1.0) for word in words]
    features.extend((f"b:{words[i]}_{words[i + 1]}", 0.5) for i in range(len(words) - 1))
    for word in set(words):
        padded = f"^{word}$"
        for n in (3, 4):
            features.extend((f"c{n}:{padded[i:i+n]}", 0.10) for i in range(max(0, len(padded) - n + 1)))
    vector = [0.0] * LOCAL_EMBEDDING_DIM
    for feature, weight in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        index = value % LOCAL_EMBEDDING_DIM
        sign = 1.0 if value >> 63 else -1.0
        vector[index] += sign * weight
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]

def _openai():
    if not OPENAI_API_KEY:
        raise RuntimeError("The OpenAI backend is selected but OPENAI_API_KEY is not configured.")
    from openai import OpenAI
    return OpenAI(api_key=OPENAI_API_KEY)

def embed_texts(texts: list[str]) -> list[list[float]]:
    if EMBEDDING_BACKEND == "local_hash":
        return [local_hash_embedding(text) for text in texts]
    if EMBEDDING_BACKEND == "sentence_transformers":
        global _sentence_model
        if _sentence_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Install sentence-transformers to use the local semantic model backend.") from exc
            model_name = os.getenv("LOCAL_SENTENCE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            _sentence_model = SentenceTransformer(model_name)
        return _sentence_model.encode(texts, normalize_embeddings=True).tolist()
    client = _openai()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]

def index_records(records: list[dict]):
    if not records:
        return 0
    vectors = embed_texts([r["text"] for r in records])
    _collection.upsert(
        ids=[r["id"] for r in records],
        documents=[r["text"] for r in records],
        metadatas=[r["metadata"] for r in records],
        embeddings=vectors,
    )
    return len(records)

def search(query: str, top_k: int = 5, domain: str | None = None):
    if _collection.count() == 0:
        return []
    query_vector = embed_texts([query])[0]
    where = {"domain": domain} if domain else None
    result = _collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, _collection.count()),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    ids = (result.get("ids") or [[]])[0]
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    for cid, doc, meta, distance in zip(ids, docs, metas, distances):
        hits.append({
            "chunk_id": cid,
            "text": doc,
            "metadata": meta,
            "distance": float(distance),
        })
    return hits

def collection_count():
    return _collection.count()

def list_documents():
    """Return unique source documents and indexed chunk counts."""
    result = _collection.get(include=["metadatas"])
    documents = {}
    for metadata in result.get("metadatas") or []:
        if not metadata:
            continue
        document_id = metadata.get("document_id", "")
        if not document_id:
            continue
        item = documents.setdefault(document_id, {
            "document_id": document_id,
            "filename": metadata.get("filename", "unknown"),
            "domain": metadata.get("domain", ""),
            "file_type": metadata.get("file_type", ""),
            "chunks": 0,
        })
        item["chunks"] += 1
    return sorted(documents.values(), key=lambda item: (item["domain"], item["filename"].lower()))
