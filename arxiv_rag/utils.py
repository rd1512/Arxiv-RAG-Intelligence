from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def _normalize_metadata(metadata: dict) -> dict:
    normalized = {}
    for k, v in metadata.items():
        if isinstance(v, list):
            normalized[k] = ", ".join(map(str, v))
        elif isinstance(v, (str, int, float, bool)):
            normalized[k] = v
        else:
            normalized[k] = str(v)
    return normalized

def load_and_chunk(pdf_path: str, metadata: dict,
                   chunk_size=800, chunk_overlap=150) -> list:
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(pages)

    clean_metadata = _normalize_metadata(metadata)

    for i, chunk in enumerate(chunks):
        chunk.metadata = {
            **chunk.metadata,
            **clean_metadata,
            "chunk_index": i,
            "total_chunks": len(chunks)
        }

    return chunks