import time
import urllib.request
import arxiv
import csv
import re
import shutil
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
PAPERS_DIR = BASE_DIR / "data" / "research_papers"
METADATA_DIR = BASE_DIR / "metadata"
METADATA_DIR.mkdir(parents=True, exist_ok=True)

# 1. Specific foundational papers by arXiv ID (mapped to your folders)
foundational_papers = {
    "nlp": ["1706.03762", "2005.11401", "2106.09685"],  # Attention, RAG, LoRA
    "computer_vision": ["1512.03385", "1506.02640"],    # ResNet, YOLO
}

# 2. Keyword + Relevance searches for each category
relevance_searches = {
    "machine_learning": {
        "query": 'cat:cs.LG AND (ti:"supervised" OR abs:"reinforcement learning")',
        "max_results": 3,
    },
    "computer_vision": {
        "query": 'cat:cs.CV AND (ti:"vision transformer" OR abs:"object detection")',
        "max_results": 2,
    },
    "deep_learning": {
        "query": 'cat:cs.LG AND abs:"deep learning" AND (ti:"attention" OR ti:"neural")',
        "max_results": 4,
    },
    "nlp": {
        "query": 'cat:cs.CL AND (ti:"language model" OR abs:"retrieval-augmented")',
        "max_results": 2,
    },
    "artificial_intelligence": {
        "query": 'cat:cs.AI AND (ti:"agent" OR abs:"reasoning")',
        "max_results": 4,
    },
}

client = arxiv.Client(page_size=5, delay_seconds=3, num_retries=3)
metadata_file = METADATA_DIR / "papers.csv"
fields = ["paper_id", "title", "authors", "published", "category", "source_mode", "file_path", "summary"]
download_delay_seconds = 3
user_agent = "AI-Research-Assistant/1.0 (+https://arxiv.org/)"


def save_paper(paper, category: str, source_mode: str, writer: csv.DictWriter, seen_ids: set):
    paper_id = re.sub(r"v\d+$", "", paper.get_short_id()).replace("/", "_")
    if paper_id in seen_ids:
        return  # Avoid duplicates across ID list and keyword search

    category_dir = PAPERS_DIR / category
    category_dir.mkdir(parents=True, exist_ok=True)

    safe_title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", paper.title)[:60].strip(" .")
    if not safe_title:
        safe_title = "untitled"
    filename = f"{paper_id}_{safe_title}.pdf"
    file_path = category_dir / filename

    existing_pdfs = sorted(
        path for path in category_dir.glob(f"{paper_id}*.pdf")
        if re.match(rf"{re.escape(paper_id)}(?:v\d+)?_", path.name)
    )
    if existing_pdfs:
        file_path = existing_pdfs[0]
        print(f"Skipped (already exists): {file_path.name}")
    else:
        request = urllib.request.Request(
            paper.pdf_url,
            headers={"User-Agent": user_agent},
        )
        temporary_path = file_path.with_suffix(file_path.suffix + ".part")
        try:
            with urllib.request.urlopen(request) as response, temporary_path.open("wb") as output:
                shutil.copyfileobj(response, output)
            temporary_path.replace(file_path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
        finally:
            time.sleep(download_delay_seconds)
        print(f"Downloaded [{category} | {source_mode}]: {filename}")

    seen_ids.add(paper_id)
    writer.writerow({
        "paper_id": paper_id,
        "title": paper.title,
        "authors": ", ".join(a.name for a in paper.authors),
        "published": paper.published.strftime("%Y-%m-%d"),
        "category": category,
        "source_mode": source_mode,
        "file_path": str(file_path),
        "summary": re.sub(r"\s+", " ", paper.summary).strip(),
    })


def main():
    seen_ids = set()

    with open(metadata_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        # Pass 1: Download specific foundational papers by arXiv ID
        for category, id_list in foundational_papers.items():
            print(f"\nFetching foundational IDs for {category}...")
            search = arxiv.Search(id_list=id_list)
            for paper in client.results(search):
                save_paper(paper, category, "id_list", writer, seen_ids)

        # Pass 2: Download relevant papers using title/abstract keyword filters
        for category, cfg in relevance_searches.items():
            print(f"\nSearching relevant papers for {category}...")
            search = arxiv.Search(
                query=cfg["query"],
                max_results=cfg["max_results"],
                sort_by=arxiv.SortCriterion.Relevance,
            )
            for paper in client.results(search):
                save_paper(paper, category, "relevance_search", writer, seen_ids)

    print(f"\nDone! Total unique papers recorded: {len(seen_ids)}")
    print(f"Metadata saved to: {metadata_file}")


if __name__ == "__main__":
    main()