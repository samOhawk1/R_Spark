import chromadb
import shutil
from pathlib import Path
from contextlib import asynccontextmanager
from spacy.lang.en import English
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from llama_cpp import Llama

try:
    from .config import state, MODEL_PATH, FRONTEND_PATH, UPLOAD_DIR, CHROMA_DIR
    from .database import _ensure_collections
    from .routes import router
except ImportError:
    from config import state, MODEL_PATH, FRONTEND_PATH, UPLOAD_DIR, CHROMA_DIR
    from database import _ensure_collections
    from routes import router


def _record_startup_error(message: str):
    print(f"[Startup] WARNING: {message}")
    state["startup_errors"].append(message)


def _clear_directory_contents(path: Path):
    path.mkdir(exist_ok=True)
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _reset_runtime_session():
    print("[Startup] Clearing previous session data...")
    _clear_directory_contents(UPLOAD_DIR)
    _clear_directory_contents(CHROMA_DIR)

    state["chroma_client"] = None
    state["abstract_collection"] = None
    state["fulltext_collection"] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    state["startup_errors"] = []
    _reset_runtime_session()

    print("\n[Startup] Loading NLP pipeline...")
    try:
        nlp = English()
        nlp.add_pipe("sentencizer")
        state["nlp"] = nlp
    except Exception as exc:
        state["nlp"] = None
        _record_startup_error(f"NLP pipeline failed to load: {exc}")

    print("[Startup] Loading embedding model (all-MiniLM-L6-v2)...")
    try:
        state["embedding_model"] = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    except Exception as exc:
        state["embedding_model"] = None
        _record_startup_error(f"Embedding model failed to load: {exc}")

    print(f"[Startup] Loading optimized GGUF model: {MODEL_PATH}...")
    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        state["llm_model"] = None
        _record_startup_error(f"GGUF model file not found at {model_path}")
    else:
        try:
            llm_model = Llama(
                model_path=str(model_path),
                n_ctx=2048,
                n_threads=6,
                verbose=False
            )
            state["llm_model"] = llm_model
        except Exception as exc:
            state["llm_model"] = None
            _record_startup_error(f"GGUF model failed to load: {exc}")

    print("[Startup] Initializing ChromaDB...")
    try:
        chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        state["chroma_client"] = chroma_client
        _ensure_collections()
    except Exception as exc:
        state["chroma_client"] = None
        state["abstract_collection"] = None
        state["fulltext_collection"] = None
        _record_startup_error(f"ChromaDB failed to initialize: {exc}")

    if state["startup_errors"]:
        print("[Startup] App started with setup warnings.\n")
    else:
        print("[Startup] All systems ready!\n")
    yield

    print("[Shutdown] Cleaning up...")


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploaded_pdfs", StaticFiles(directory=str(UPLOAD_DIR)), name="uploaded_pdfs")


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(FRONTEND_PATH)


app.include_router(router, prefix="/api")
