import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import PDF_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def load_and_split_pdfs():
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    for filename in os.listdir(PDF_DIR):
        if not filename.endswith(".pdf"):
            continue

        filepath = os.path.join(PDF_DIR, filename)
        loader = PyPDFLoader(filepath)
        pages = loader.load()

        for page in pages:
            page.metadata["source_file"] = filename
            page.metadata["page_number"] = page.metadata.get("page", 0) + 1

        chunks = splitter.split_documents(pages)
        all_chunks.extend(chunks)

    print(f"Loaded {len(all_chunks)} chunks from {PDF_DIR}")
    return all_chunks


if __name__ == "__main__":
    load_and_split_pdfs()