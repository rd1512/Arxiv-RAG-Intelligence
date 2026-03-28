from arxiv_rag.arxiv_fetcher import fetch_by_topic
from arxiv_rag.utils import load_and_chunk
from arxiv_rag.rag_pipeline import build_vectorstore
from langchain_ollama import ChatOllama


def run_rag_pipeline():
    papers = fetch_by_topic("transformers", max_results=1)
    assert len(papers) > 0, "No papers fetched"

    pdf_path = papers[0]["pdf_path"]

    chunks = load_and_chunk(pdf_path, papers[0])
    assert len(chunks) > 0, "Chunking failed"

    vectorstore = build_vectorstore(chunks)

    query = "What is this paper about?"

    results = vectorstore.max_marginal_relevance_search(
        query,
        k=4,
        fetch_k=10
    )

    seen = set()
    unique_results = []
    for doc in results:
        if doc.page_content not in seen:
            unique_results.append(doc)
            seen.add(doc.page_content)

    results = unique_results[:2]
    assert len(results) > 0, "Retrieval failed"

    for i, doc in enumerate(results):
        print(f"\n--- Result {i + 1} ---")
        print(doc.page_content[:500])

    # ✅ Add citations
    context = "\n\n".join([
        f"[Source {i+1}]: {doc.page_content}"
        for i, doc in enumerate(results)
    ])

    llm = ChatOllama(
        model="llama3",
        temperature=0
    )

    # ✅ Improved prompt
    prompt = f"""
    You are a research assistant.

    Instructions:
    - Use ONLY the provided context
    - Give a direct answer
    - Do NOT hedge or guess

    Answer in 2-3 sentences.

    Context:
    {context}

    Question: {query}
    """

    try:
        response = llm.invoke(prompt)

        print("\nFINAL ANSWER\n")
        print(response.content)

    except Exception as e:
        print("\nLLM failed, showing retrieved context instead:\n")
        print(context[:1000])


if __name__ == "__main__":
    run_rag_pipeline()