import os
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "ai_research_papers"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"


@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_chroma_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


@lru_cache(maxsize=1)
def get_chroma_collection():
    return get_chroma_client().get_or_create_collection(name=COLLECTION_NAME)


@lru_cache(maxsize=1)
def get_groq_client():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY in .env file.")
    return Groq(api_key=api_key)


def retrieve_context(
    question: str,
    top_k: int = 4,
    category: str | None = None,
    *,
    embedding_model=None,
    collection=None,
):
    embed_model = embedding_model if embedding_model is not None else get_embedding_model()
    collection = collection if collection is not None else get_chroma_collection()

    query_vec = embed_model.encode([question]).tolist()
    where_filter = {"category": category} if category and category != "All" else None

    results = collection.query(
        query_embeddings=query_vec,
        n_results=top_k,
        where=where_filter,
    )

    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({
            "source_file": meta.get("source_file", "Unknown"),
            "page": meta.get("page", "?"),
            "category": meta.get("category", "Unknown"),
            "text": doc,
        })
    return chunks


def _build_messages(question: str, chunks: list[dict]) -> list[dict[str, str]]:
    context_text = "\n\n---\n\n".join(
        f"[Source {i}] File: {c['source_file']} | Page: {c['page']} | Category: {c['category']}\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    return [
        {
            "role": "system",
            "content": (
                "You are an AI/ML Research Assistant. Answer strictly using only the provided "
                "research paper excerpts; do not rely on outside knowledge. Cite every factual "
                "claim in the format (source_file, Page X), using the actual source filename and "
                "page number from the excerpts. If the excerpts do not contain enough information, "
                "say so clearly and do not guess. Use clean Markdown only; do not include raw HTML "
                "tags such as <sub> or <sup>, especially inside tables."
            ),
        },
        {
            "role": "user",
            "content": f"Excerpts:\n{context_text}\n\nQuestion: {question}",
        },
    ]


def generate_answer(question: str, top_k: int = 4, category: str | None = None) -> tuple[str, list[dict]]:
    client = get_groq_client()
    chunks = retrieve_context(question, top_k=top_k, category=category)
    if not chunks:
        return "No relevant excerpts found in the indexed research papers.", []

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        max_tokens=1400,
        reasoning_effort="low",
        messages=_build_messages(question, chunks),
    )
    content = (response.choices[0].message.content or "").strip()
    if not content:
        content = "The model returned an empty response. Please try again."
    return content, chunks


def stream_answer(
    question: str,
    top_k: int = 4,
    category: str | None = None,
    *,
    embedding_model=None,
    collection=None,
    groq_client=None,
) -> tuple[Iterator[str], list[dict]]:
    client = groq_client if groq_client is not None else get_groq_client()
    chunks = retrieve_context(
        question,
        top_k=top_k,
        category=category,
        embedding_model=embedding_model,
        collection=collection,
    )
    if not chunks:
        return iter(["No relevant excerpts found in the indexed research papers."]), []

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        max_tokens=1400,
        reasoning_effort="low",
        messages=_build_messages(question, chunks),
        stream=True,
    )

    def text_chunks() -> Iterator[str]:
        has_content = False
        for chunk in response:
            if chunk.choices:
                content = chunk.choices[0].delta.content
                if content:
                    has_content = has_content or bool(content.strip())
                    yield content
        if not has_content:
            yield "The model returned an empty response. Please try again."

    return text_chunks(), chunks


if __name__ == "__main__":
    q = "What is multi-head attention and why is it useful in Transformers?"
    answer, _ = generate_answer(q)
    print("Question:", q)
    print("\nAnswer:\n", answer)