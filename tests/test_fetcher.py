from arxiv_rag.arxiv_fetcher import fetch_by_topic

papers = fetch_by_topic("transformers", max_results=2)
print(papers[0]["title"])