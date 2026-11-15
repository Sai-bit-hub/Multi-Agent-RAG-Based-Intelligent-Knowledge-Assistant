from openai import OpenAI
from app.config import OPENAI_API_KEY, CHAT_MODEL
from app.vector_store import search

SYSTEM_PROMPT = """You are a careful knowledge-base assistant.
Answer only using the supplied context. If the context does not contain the answer,
say that the available knowledge base does not provide enough information.
Do not invent facts or citations. Cite supporting sources using [filename, chunk N]."""

def answer_question(question: str, top_k: int = 5, domain: str | None = None):
    hits = search(question, top_k=top_k, domain=domain)
    if not hits:
        return {
            "answer": "I could not find relevant information in the indexed knowledge base.",
            "sources": [],
            "retrieval_status": "no_results",
        }
    context_parts = []
    sources = []
    for hit in hits:
        meta = hit["metadata"]
        label = f'{meta.get("filename", "unknown")}, chunk {meta.get("chunk_index", "?")}'
        context_parts.append(f"[{label}]\n{hit['text']}")
        sources.append({
            "document_id": meta.get("document_id", ""),
            "filename": meta.get("filename", ""),
            "domain": meta.get("domain", ""),
            "chunk_id": hit["chunk_id"],
            "chunk_index": meta.get("chunk_index", 0),
            "text": hit["text"],
            "distance": hit["distance"],
        })
    if not OPENAI_API_KEY:
        return {
            "answer": "Retrieval succeeded. Add OPENAI_API_KEY to .env to enable generated answers.",
            "sources": sources,
            "retrieval_status": "retrieved_generation_unavailable",
        }
    client = OpenAI(api_key=OPENAI_API_KEY)
    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nContext:\n" + "\n\n---\n\n".join(context_parts)},
        ],
    )
    return {
        "answer": completion.choices[0].message.content or "",
        "sources": sources,
        "retrieval_status": "answered",
    }
