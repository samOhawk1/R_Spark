from pathlib import Path
from urllib.parse import quote

import fitz
import requests
from fastapi import APIRouter, UploadFile, File, HTTPException

try:
    from .config import state, UPLOAD_DIR
    from .database import _ensure_collections
    from .pdf_processing import ingest_pdf
    from .search import search, build_context_items
    from .llm import generate_answer
    from .schemas import QueryRequest, BulkDownloadRequest
except ImportError:
    from config import state, UPLOAD_DIR
    from database import _ensure_collections
    from pdf_processing import ingest_pdf
    from search import search, build_context_items
    from llm import generate_answer
    from schemas import QueryRequest, BulkDownloadRequest

router = APIRouter()

def _missing_components() -> list[str]:
    missing = []
    checks = {
        "nlp": state["nlp"],
        "embedding_model": state["embedding_model"],
        "llm_model": state["llm_model"],
        "chroma_client": state["chroma_client"],
        "abstract_collection": state["abstract_collection"],
        "fulltext_collection": state["fulltext_collection"],
    }
    for name, value in checks.items():
        if value is None:
            missing.append(name)
    return missing


def _ensure_backend_ready(require_llm: bool = False):
    if state["chroma_client"] is not None:
        _ensure_collections()

    missing = _missing_components()
    if not require_llm and "llm_model" in missing:
        missing.remove("llm_model")

    relevant_errors = state["startup_errors"]
    if not require_llm:
        relevant_errors = [
            error for error in state["startup_errors"]
            if "gguf model" not in error.lower() and "llm model" not in error.lower()
        ]

    if missing or relevant_errors:
        problems = []
        if missing:
            problems.append(f"Missing components: {', '.join(missing)}")
        if relevant_errors:
            problems.extend(relevant_errors)
        raise HTTPException(status_code=503, detail=" | ".join(problems))


def _normalized_pdf_name(filename: str) -> str:
    base_name = Path(filename).name.strip()
    if not base_name:
        raise HTTPException(status_code=400, detail="Filename cannot be empty.")
    if not base_name.lower().endswith(".pdf"):
        base_name += ".pdf"
    return base_name


def _allocate_pdf_path(filename: str) -> tuple[str, Path]:
    safe_name = _normalized_pdf_name(filename)
    candidate = UPLOAD_DIR / safe_name

    if not candidate.exists():
        return safe_name, candidate

    stem = Path(safe_name).stem
    suffix = Path(safe_name).suffix
    counter = 1
    while True:
        candidate_name = f"{stem}_{counter}{suffix}"
        candidate = UPLOAD_DIR / candidate_name
        if not candidate.exists():
            return candidate_name, candidate
        counter += 1


def _ensure_pdf_bytes(content: bytes):
    header_window = content[:1024]
    if b"%PDF-" not in header_window:
        raise HTTPException(status_code=400, detail="The file is not a valid PDF.")


def _validate_saved_pdf(path: Path):
    try:
        with fitz.open(path) as doc:
            if doc.page_count == 0:
                raise ValueError("PDF has no pages.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid PDF: {exc}") from exc


async def _ingest_uploaded_file(file: UploadFile) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Not a PDF file.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

    _ensure_pdf_bytes(content)
    safe_name, save_path = _allocate_pdf_path(file.filename)

    try:
        save_path.write_bytes(content)
        _validate_saved_pdf(save_path)
        doc_id = ingest_pdf(str(save_path))
    except HTTPException:
        if save_path.exists():
            save_path.unlink()
        raise
    except Exception as exc:
        if save_path.exists():
            save_path.unlink()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
    finally:
        await file.close()

    return {
        "message": "PDF ingested successfully.",
        "filename": safe_name,
        "doc_id": doc_id,
    }


def _download_pdf_bytes(url: str) -> bytes:
    try:
        response = requests.get(
            url,
            timeout=60,
            allow_redirects=True,
            headers={"User-Agent": "RSpark/1.0"},
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=400, detail=f"Download failed: {exc}") from exc

    if response.status_code != 200:
        raise HTTPException(status_code=400, detail=f"Download failed: HTTP {response.status_code}")

    content = response.content
    if not content:
        raise HTTPException(status_code=400, detail="Downloaded file is empty.")

    _ensure_pdf_bytes(content)
    return content


def _ingest_downloaded_pdf(url: str, filename: str) -> dict:
    content = _download_pdf_bytes(url)
    safe_name, file_path = _allocate_pdf_path(filename)

    try:
        file_path.write_bytes(content)
        _validate_saved_pdf(file_path)
        doc_id = ingest_pdf(str(file_path))
    except HTTPException:
        if file_path.exists():
            file_path.unlink()
        raise
    except Exception as exc:
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return {"filename": safe_name, "doc_id": doc_id}


@router.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "RSpark API is running"}

@router.get("/health", tags=["Health"])
def health():
    missing = _missing_components()
    return {
        "status": "ok" if not state["startup_errors"] and not missing else "degraded",
        "models_loaded": state["llm_model"] is not None,
        "missing_components": missing,
        "startup_errors": state["startup_errors"],
        "collections": {
            "abstracts": state["abstract_collection"].count() if state["abstract_collection"] else 0,
            "chunks": state["fulltext_collection"].count() if state["fulltext_collection"] else 0,
        }
    }

@router.post("/upload", tags=["Ingestion"])
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF file and ingest it into the vector store."""
    _ensure_backend_ready(require_llm=False)
    result = await _ingest_uploaded_file(file)
    result["chunks_total"] = state["fulltext_collection"].count()
    return result


@router.post("/upload-many", tags=["Ingestion"])
async def upload_many_pdfs(files: list[UploadFile] = File(...)):
    """Upload multiple PDF files and ingest them into the vector store."""
    _ensure_backend_ready(require_llm=False)

    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one PDF first.")

    results = []
    failed = []
    for file in files:
        try:
            results.append(await _ingest_uploaded_file(file))
        except HTTPException as exc:
            failed.append({
                "filename": file.filename or "unknown.pdf",
                "reason": exc.detail,
            })

    return {
        "message": f"{len(results)} PDF(s) ingested, {len(failed)} failed.",
        "success": results,
        "failed": failed,
        "chunks_total": state["fulltext_collection"].count(),
    }

@router.post("/download-and-ingest", tags=["Ingestion"])
def download_and_ingest(req: BulkDownloadRequest):
    """Download one or multiple PDFs from URLs and ingest them."""
    _ensure_backend_ready(require_llm=False)

    results = []
    failed = []

    for item in req.pdfs:
        try:
            results.append(_ingest_downloaded_pdf(item.url, item.filename))
        except HTTPException as exc:
            failed.append({
                "filename": _normalized_pdf_name(item.filename),
                "reason": exc.detail,
            })
        except Exception as exc:
            failed.append({
                "filename": _normalized_pdf_name(item.filename),
                "reason": str(exc),
            })

    return {
        "message": f"{len(results)} PDF(s) ingested, {len(failed)} failed.",
        "success": results,
        "failed": failed,
        "chunks_total": state["fulltext_collection"].count()
    }

@router.post("/query", tags=["Query"])
def query(req: QueryRequest):
    """Send a query and get an LLM-generated answer from the ingested PDFs."""
    _ensure_backend_ready(require_llm=True)

    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if state["abstract_collection"].count() == 0:
        raise HTTPException(status_code=400, detail="No PDFs have been ingested yet. Upload a PDF first.")

    try:
        _, child_results = search(req.query)
        context_items = build_context_items(child_results) # returns organized child_results data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

    if not context_items:
        return {"answer": "No relevant context found for your query.", "sources": []}

    try:
        answer = generate_answer(
            req.query, context_items,
            temperature=req.temperature,
            max_new_tokens=req.max_new_tokens
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    return {
        "answer": answer,
        "sources": [
            {
                "page": item["page_number"],
                "file": item["pdf_link"],
                "file_url": f"/uploaded_pdfs/{quote(item['pdf_link'])}",
                "relevance_score": round(1 - item["distance"], 4),
                "excerpt": item["text"][:200] + "..."
            }
            for item in context_items
        ]
    }

@router.delete("/reset", tags=["Admin"])
def reset_collections():
    """Delete and recreate all collections (clears all ingested PDFs)."""
    client = state["chroma_client"]
    try:
        client.delete_collection("paper_abstracts")
        client.delete_collection("paper_fulltexts")
    except Exception:
        pass
    _ensure_collections()
    return {"message": "Collections reset successfully."}


@router.get("/collections/info", tags=["Admin"])
def collection_info():
    """Get counts for both collections."""
    return {
        "abstract_count": state["abstract_collection"].count(),
        "fulltext_chunk_count": state["fulltext_collection"].count()
    }
