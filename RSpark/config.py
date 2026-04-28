from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MIN_TOKEN_LENGTH = 30
DISTANCE_THRESHOLD = 0.9
CHUNK_SIZE = 10
MODEL_PATH = BASE_DIR / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
FRONTEND_PATH = BASE_DIR / "index.html"
UPLOAD_DIR = BASE_DIR / "uploaded_pdfs"
CHROMA_DIR = BASE_DIR / "chroma_db"
UPLOAD_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)

state = {
    "nlp": None,
    "embedding_model": None,
    "llm_model": None,
    "chroma_client": None,
    "abstract_collection": None,
    "fulltext_collection": None,
    "startup_errors": [],
}
