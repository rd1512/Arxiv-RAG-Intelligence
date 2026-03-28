from unittest.mock import patch, MagicMock
from arxiv_rag.utils import load_and_chunk

def test_load_and_chunk():
    mock_docs = [MagicMock(page_content="Sample text", metadata={})]

    with patch("arxiv_rag.utils.PyPDFLoader") as MockLoader:
        instance = MockLoader.return_value
        instance.load.return_value = mock_docs

        chunks = load_and_chunk("dummy.pdf", {"source": "test"})

        assert len(chunks) > 0