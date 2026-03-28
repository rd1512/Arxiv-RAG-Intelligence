import arxiv
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "arxiv_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def fetch_by_topic(query: str, max_results: int = 5) -> list[dict]:
    """
    Search ArXiv, download PDFs deterministically,
    and return structured metadata.
    """
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []

    for result in client.results(search):

        paper_id = result.entry_id.split("/")[-1]

        pdf_path = CACHE_DIR / f"{paper_id}.pdf"

        if not pdf_path.exists():
            try:
                result.download_pdf(
                    dirpath=str(CACHE_DIR),
                    filename=f"{paper_id}.pdf"  # force correct naming
                )
            except Exception as e:
                print(f"[DOWNLOAD ERROR] {paper_id}: {e}")
                continue  # skip bad downloads

        if not pdf_path.exists():
            print(f"[DATA ERROR] Missing PDF after download: {pdf_path}")
            continue

        papers.append({
            "title": result.title,
            "authors": [a.name for a in result.authors],
            "summary": result.summary,
            "pdf_path": str(pdf_path),  # absolute path
            "arxiv_id": paper_id,
            "published": str(result.published.date()),
            "categories": result.categories
        })

    return papers