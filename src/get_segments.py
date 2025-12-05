from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def extract_document_segments(document, chunk_size=1000, chunk_overlap=200):
    """
    Split documents into smaller segments/sentences for agentic chunking.
    """
    document_text = document["text"]
    document_metadata = document["metadata"]
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    segments = []

    splits = text_splitter.split_text(document_text)
    for doc_chunk in splits:
        if doc_chunk.strip():
            doc = Document(page_content=doc_chunk, metadata=document_metadata)
            segments.append(doc)

    return segments


