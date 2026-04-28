try:
    from .config import state
except ImportError:
    from config import state


def _format_context(context_items: list[dict]) -> str:
    formatted_sections = []
    for index, item in enumerate(context_items, start=1):
        source = item.get("pdf_link", "Unknown source")
        page = item.get("page_number", "N/A")
        text = " ".join(str(item.get("text", "")).split())
        formatted_sections.append(
            f"[Source {index} | File: {source} | Page: {page}]\n{text}"
        )
    return "\n\n".join(formatted_sections)


# ─────────────────────────────────────────────
# LLM GENERATION
# ─────────────────────────────────────────────
def generate_answer(query: str, context_items: list[dict],
                    temperature: float = 0.2, max_new_tokens: int = 256) -> str:
    llm_model = state["llm_model"]
    if llm_model is None:
        raise RuntimeError("LLM model is not loaded.")

    context = _format_context(context_items)

    base_prompt = (
        "You are a retrieval-grounded assistant.\n"
        "Answer using only the provided context.\n"
        "Treat each source chunk as separate evidence.\n"
        "Never merge facts across different people, resumes, or files unless the context explicitly connects them.\n"
        "If the question compares people or candidates, keep evidence separated by person and source.\n"
        "Do not guess missing details. If the context is ambiguous or insufficient, say so plainly.\n"
        "Cite every substantive claim with the source label and page, for example [Source 2, p. 1].\n"
        "If the retrieved chunks conflict, mention the conflict instead of choosing one silently.\n"
        "Keep the answer concise but precise.\n\n"
        f"Context:\n{context}"
    )

    response = llm_model.create_chat_completion(
        messages=[
            {"role": "system", "content": base_prompt},
            {"role": "user", "content": query}
        ],
        temperature=temperature,
        max_tokens=max_new_tokens,
    )

    # Extract the text from the response dictionary
    output_text = response["choices"][0]["message"]["content"].strip()

    return output_text
