import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local_hash").strip().lower()
QUERY_CLASSIFIER_BACKEND = os.getenv("QUERY_CLASSIFIER_BACKEND", "rules").strip().lower()
GENERATION_BACKEND = os.getenv("GENERATION_BACKEND", "extractive").strip().lower()
LOCAL_EMBEDDING_DIM = int(os.getenv("LOCAL_EMBEDDING_DIM", "1024"))
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
ANALYTICS_DB_PATH = os.getenv("ANALYTICS_DB_PATH", "./analytics.db")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
if EMBEDDING_BACKEND == "local_hash":
    # Keep the legacy OpenAI threshold in an existing .env from suppressing local matches.
    MIN_RELEVANCE_SCORE = float(os.getenv("LOCAL_MIN_RELEVANCE_SCORE", "0.08"))
else:
    MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.30"))
