import json
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
PAPERS_DIR = BASE_DIR / "data" / "research_papers"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def extract_and_chunk(chunk_size: int = 1000, chunk_overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    pdf_files = list(PAPERS_DIR.rglob("*.pdf"))

    for pdf_path in pdf_files:
        category = pdf_path.parent.name
        reader = PdfReader(str(pdf_path))

        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue

            page_chunks = splitter.split_text(text)
            for idx, chunk_text in enumerate(page_chunks):
                chunks.append({
                    "chunk_id": f"{pdf_path.stem}_p{page_num}_c{idx}",
                    "text": chunk_text,
                    "metadata": {
                        "category": category,
                        "source_file": pdf_path.name,
                        "page": page_num,
                    },
                })

    output_file = PROCESSED_DIR / "chunks.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"Processed {len(pdf_files)} PDFs into {len(chunks)} chunks.")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    extract_and_chunk()