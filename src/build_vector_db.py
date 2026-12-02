import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.json"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "ai_research_papers"
MODEL_NAME = "all-MiniLM-L6-v2"


def main():
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"Chunks file not found at {CHUNKS_FILE}. Run chunk_papers.py first.")

    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Loaded {len(chunks)} chunks. Loading embedding model '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    batch_size = 100
    total = len(chunks)

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        ids = [item["chunk_id"] for item in batch]
        documents = [item["text"] for item in batch]
        metadatas = [item["metadata"] for item in batch]

        embeddings = model.encode(documents, show_progress_bar=False).tolist()

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"Indexed {min(start + batch_size, total)} / {total} chunks...")

    # Quick test query to verify semantic retrieval works
    test_query = "How does self-attention work in Transformers?"
    query_embedding = model.encode([test_query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=3)

    print("\nSample retrieval test:")
    for i, doc in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][i]
        print(f"Result {i+1} | {meta.get('source_file')} (Page {meta.get('page')}): {doc[:140].replace(chr(10), ' ')}...")


if __name__ == "__main__":
    main()