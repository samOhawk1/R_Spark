import os

try:
    from .config import state, DISTANCE_THRESHOLD
    from .database import _ensure_collections
except ImportError:
    from config import state, DISTANCE_THRESHOLD
    from database import _ensure_collections


# ─────────────────────────────────────────────
# SEARCH & CONTEXT BUILDING
# ─────────────────────────────────────────────
def search(query_text: str):
    _ensure_collections()

    embedding_model = state["embedding_model"]
    abstract_collection = state["abstract_collection"]
    fulltext_collection = state["fulltext_collection"]
    if embedding_model is None or abstract_collection is None or fulltext_collection is None:
        raise RuntimeError("Search components are not initialized.")

    query_embedding = embedding_model.encode(query_text).tolist()

    abstract_count = abstract_collection.count()
    fulltext_count = fulltext_collection.count()

    parent_results = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }
    if abstract_count > 0:
        parent_results = abstract_collection.query(
            query_embeddings=[query_embedding],
            n_results=min(5, abstract_count),
        )

    if fulltext_count == 0:
        child_results = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }
        return parent_results, child_results

    # Search globally across all chunks so newly ingested PDFs participate
    # immediately instead of being gated behind a small parent-doc shortlist.
    child_results = fulltext_collection.query(
        query_embeddings=[query_embedding],
        n_results=min(12, fulltext_count),
    )
    return parent_results, child_results


def build_context_items(child_results) -> list[dict]:
    context_items = []
    fallback_items = []
    per_doc_counts = {}
    max_chunks_per_doc = 2

    for group_idx, result_group in enumerate(child_results["metadatas"]): # chroma return list of list (groups)
        for i, meta in enumerate(result_group):
            dist = child_results["distances"][group_idx][i]
            pdf_link = os.path.basename(meta.get("pdf_link", "Unknown"))
            item = {
                "page_number": meta.get("page_number", "N/A"),
                "pdf_link": pdf_link,
                "text": child_results["documents"][group_idx][i],
                "distance": round(dist, 4)
            }
            fallback_items.append(item)
            doc_hits = per_doc_counts.get(pdf_link, 0)
            if dist <= DISTANCE_THRESHOLD and doc_hits < max_chunks_per_doc:
                context_items.append(item)
                per_doc_counts[pdf_link] = doc_hits + 1

    # Broad summary questions can still be useful even when every match is
    # slightly above the threshold, so fall back to the top-ranked chunks.
    if not context_items:
        diversified = []
        seen_counts = {}
        for item in fallback_items:
            pdf_link = item["pdf_link"]
            doc_hits = seen_counts.get(pdf_link, 0)
            if doc_hits >= max_chunks_per_doc:
                continue
            diversified.append(item)
            seen_counts[pdf_link] = doc_hits + 1
            if len(diversified) >= 5:
                break
        return diversified

    return context_items
