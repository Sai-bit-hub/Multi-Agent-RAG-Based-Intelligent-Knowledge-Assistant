import chromadb
from openai import OpenAI

from app.config import CHROMA_PATH, EMBEDDING_MODEL, OPENAI_API_KEY

_client = chromadb.PersistentClient(path=CHROMA_PATH)
_collection = _client.get_or_create_collection(
    name="knowledge_base",
    metadata={"hnsw:space": "cosine"}
)

def _openai():
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to .env and restart the server.")
    return OpenAI(api_key=OPENAI_API_KEY)

def embed_texts(texts: list[str]) -> list[list[float]]:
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
    query_vector = embed_texts([query])[0]
    where = {"domain": domain} if domain else None
    result = _collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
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
