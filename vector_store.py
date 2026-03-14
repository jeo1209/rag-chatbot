from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from document_loader import load_and_split_pdfs
from config import EMBEDDING_MODEL, VECTOR_DB_DIR


def build_vector_store():
    chunks = load_and_split_pdfs()

    if not chunks:
        print("No chunks found. Add PDFs to data/pdfs/")
        return None

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cuda"}
    )

    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(VECTOR_DB_DIR)
    print(f"Vector store saved with {len(chunks)} chunks")
    return vector_store


def load_vector_store():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cuda"}
    )
    return FAISS.load_local(
        VECTOR_DB_DIR, embeddings, allow_dangerous_deserialization=True
    )


if __name__ == "__main__":
    build_vector_store()