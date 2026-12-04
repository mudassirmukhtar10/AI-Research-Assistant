import argparse
import http.client
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import arxiv
import chromadb
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PDF_DIR = BASE_DIR / "data" / "raw_pdfs"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "ai_research_papers"
MODEL_NAME = "all-MiniLM-L6-v2"
USER_AGENT = "AI-Research-Assistant/1.0 (+https://arxiv.org/)"
BATCH_SIZE = 64

CATEGORY_QUERIES = {
    "artificial_intelligence": 'cat:cs.AI AND (ti:agent OR abs:reasoning)',
    "computer_vision": 'cat:cs.CV AND (ti:"computer vision" OR abs:"object detection")',
    "deep_learning": 'cat:cs.LG AND (ti:"deep learning" OR abs:"deep neural")',
    "machine_learning": 'cat:cs.LG AND (ti:"machine learning" OR abs:"reinforcement learning")',
    "nlp": 'cat:cs.CL AND (ti:"language model" OR abs:"natural language processing")',
}
DEFAULT_CATEGORIES = [
    "artificial_intelligence",
    "computer_vision",
    "machine_learning",
    "nlp",
]
SECTION_NAMES = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "method",
    "methods",
    "methodology",
    "experiments",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "references",
}


class DownloadError(Exception):
    pass


class PdfParseError(Exception):
    pass


class PolitePdfDownloader:
    def __init__(self, delay: float):
        self.delay = delay
        self.last_request_at = None

    def download(self, url: str, destination: Path) -> None:
        if not url:
            raise DownloadError("No PDF URL was provided.")

        if self.last_request_at is not None:
            elapsed = time.monotonic() - self.last_request_at
            time.sleep(max(0.0, self.delay - elapsed))
        self.last_request_at = time.monotonic()

        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        temporary_path = destination.with_suffix(destination.suffix + ".part")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                with temporary_path.open("wb") as output:
                    shutil.copyfileobj(response, output)
            if temporary_path.stat().st_size == 0:
                raise DownloadError("The downloaded PDF was empty.")
            temporary_path.replace(destination)
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, ValueError) as exc:
            temporary_path.unlink(missing_ok=True)
            raise DownloadError(str(exc)) from exc
        except DownloadError:
            temporary_path.unlink(missing_ok=True)
            raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Fetch arXiv papers, chunk their text, and upsert embeddings into ChromaDB."
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=tuple(CATEGORY_QUERIES),
        default=DEFAULT_CATEGORIES,
        metavar="CATEGORY",
        help="Categories to search (default: AI, computer vision, machine learning, and NLP).",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=10,
        help="Maximum papers per category (default: 10).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Minimum seconds between arXiv/PDF requests (default: 3.0).",
    )
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap in characters.")
    args = parser.parse_args(argv)

    if args.max_results < 1:
        parser.error("--max-results must be at least 1.")
    if args.delay < 0:
        parser.error("--delay cannot be negative.")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be at least 1.")
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        parser.error("--chunk-overlap must be non-negative and smaller than --chunk-size.")
    return args


def canonical_arxiv_id(paper) -> str:
    return re.sub(r"v\d+$", "", paper.get_short_id())


def safe_filename_part(value: str, max_length: int) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    return value[:max_length].strip(" .") or "untitled"


def clean_text(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


def infer_section(page_text: str) -> str:
    for line in page_text.splitlines():
        heading = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", line).strip(" \t:#.")
        heading = re.sub(r"\s+", " ", heading)
        if heading.casefold() in SECTION_NAMES:
            return heading
    return "Unknown"


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str, str]]:
    try:
        reader = PdfReader(str(pdf_path))
        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            text = clean_text(page_text)
            if text:
                pages.append((page_number, infer_section(page_text), text))
        return pages
    except (PdfReadError, OSError, ValueError) as exc:
        raise PdfParseError(str(exc)) from exc


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def upsert_chunks(collection, model, chunks: list[dict]) -> tuple[int, int]:
    added = 0
    updated = 0

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        ids = [item["id"] for item in batch]
        existing_ids = set(collection.get(ids=ids, include=["metadatas"])["ids"])
        embeddings = model.encode(
            [item["text"] for item in batch],
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        ).tolist()

        collection.upsert(
            ids=ids,
            documents=[item["text"] for item in batch],
            embeddings=embeddings,
            metadatas=[item["metadata"] for item in batch],
        )
        added += sum(chunk_id not in existing_ids for chunk_id in ids)
        updated += sum(chunk_id in existing_ids for chunk_id in ids)

    return added, updated


def main(argv=None) -> None:
    args = parse_args(argv)
    RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    arxiv_client = arxiv.Client(
        page_size=min(args.max_results, 100),
        delay_seconds=args.delay,
        num_retries=3,
    )
    downloader = PolitePdfDownloader(args.delay)
    model = None
    seen_ids = set()
    stats = {
        "fetched": 0,
        "duplicates_skipped": 0,
        "no_text_skipped": 0,
        "failed_downloads": 0,
        "parse_failures": 0,
        "abstract_fallbacks": 0,
        "papers_indexed": 0,
        "chunks_added": 0,
        "chunks_updated": 0,
        "pdfs_reused": 0,
    }

    for category in args.categories:
        print(f"\nSearching {category}: {CATEGORY_QUERIES[category]}")
        search = arxiv.Search(
            query=CATEGORY_QUERIES[category],
            max_results=args.max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        for paper in arxiv_client.results(search):
            stats["fetched"] += 1
            arxiv_id = canonical_arxiv_id(paper)
            if arxiv_id in seen_ids:
                stats["duplicates_skipped"] += 1
                continue
            seen_ids.add(arxiv_id)

            title = str(paper.title or "").strip()
            safe_id = safe_filename_part(arxiv_id, 80)
            safe_title = safe_filename_part(title, 100)
            category_dir = RAW_PDF_DIR / category
            category_dir.mkdir(parents=True, exist_ok=True)
            existing_pdfs = sorted(
                path for path in category_dir.glob("*.pdf")
                if path.name.startswith(f"{safe_id}_")
            )
            pdf_path = existing_pdfs[0] if existing_pdfs else (
                category_dir / f"{safe_id}_{safe_title}.pdf"
            )

            if existing_pdfs:
                stats["pdfs_reused"] += 1
            else:
                try:
                    downloader.download(str(paper.pdf_url or ""), pdf_path)
                except DownloadError as exc:
                    stats["failed_downloads"] += 1
                    print(f"PDF download failed for {arxiv_id}: {exc}")

            parse_failure_recorded = False
            try:
                page_records = extract_pdf_pages(pdf_path) if pdf_path.exists() else []
            except PdfParseError as exc:
                stats["parse_failures"] += 1
                parse_failure_recorded = True
                page_records = []
                print(f"PDF parse failed for {arxiv_id}: {exc}")

            using_abstract_fallback = False
            if not page_records:
                if pdf_path.exists() and not parse_failure_recorded:
                    stats["parse_failures"] += 1
                    print(f"PDF contained no extractable text for {arxiv_id}.")
                abstract = clean_text(str(paper.summary or ""))
                if abstract:
                    page_records = [(1, "Abstract", abstract)]
                    stats["abstract_fallbacks"] += 1
                    using_abstract_fallback = True
                else:
                    stats["no_text_skipped"] += 1
                    print(f"Skipped {arxiv_id}: no PDF text or abstract was available.")
                    continue

            paper_chunks = []
            chunk_index = 0
            for page_number, section, page_text in page_records:
                for text in chunk_text(page_text, args.chunk_size, args.chunk_overlap):
                    published = paper.published.strftime("%Y-%m-%d") if paper.published else ""
                    paper_chunks.append({
                        "id": f"{arxiv_id}_{chunk_index}",
                        "text": text,
                        "metadata": {
                            "arxiv_id": arxiv_id,
                            "title": title,
                            "category": category,
                            "published": published,
                            "pdf_url": str(paper.pdf_url or ""),
                            "chunk_index": chunk_index,
                            "source_file": (
                                f"arXiv:{arxiv_id} abstract"
                                if using_abstract_fallback
                                else pdf_path.name
                            ),
                            "page": page_number,
                            "section": section,
                        },
                    })
                    chunk_index += 1

            if not paper_chunks:
                stats["no_text_skipped"] += 1
                continue

            if model is None:
                print(f"Loading embedding model '{MODEL_NAME}'...")
                model = SentenceTransformer(MODEL_NAME)

            added, updated = upsert_chunks(collection, model, paper_chunks)
            stats["chunks_added"] += added
            stats["chunks_updated"] += updated
            stats["papers_indexed"] += 1
            print(f"Indexed {arxiv_id}: {len(paper_chunks)} chunks ({category}).")

    print("\nIngestion summary")
    print(f"Paper search results fetched: {stats['fetched']}")
    print(f"Papers indexed: {stats['papers_indexed']}")
    print(
        "Papers skipped: "
        f"{stats['duplicates_skipped'] + stats['no_text_skipped']} "
        f"(duplicate results: {stats['duplicates_skipped']}, no usable text: {stats['no_text_skipped']})"
    )
    print(f"Failed PDF downloads: {stats['failed_downloads']}")
    print(f"PDF parse failures: {stats['parse_failures']}")
    print(f"Abstract fallbacks used: {stats['abstract_fallbacks']}")
    print(f"Existing PDFs reused: {stats['pdfs_reused']}")
    print(f"Chunks added: {stats['chunks_added']}")
    print(f"Chunks updated: {stats['chunks_updated']}")
    print(f"Total collection count: {collection.count()}")
    print(f"Collection: {COLLECTION_NAME} ({CHROMA_DIR})")


if __name__ == "__main__":
    main()
