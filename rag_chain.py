from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from vector_store import load_vector_store
from config import GROQ_API_KEY, LLM_MODEL


PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
1. Answer ONLY from the context below. Do NOT use external knowledge.
2. For each claim, cite using the ACTUAL source filename and page number from the metadata. Example: [s41598-025-94449-5.pdf, p.3]. Never write [filename, p.X] literally.
3. At the end, write "Confidence: X/100" based on how well the context supports your answer.
4. If the context does not contain enough information, say "I don't have enough information in the provided documents to answer this question." and set confidence to 0.

Context:
{context}

Question: {question}

Answer:"""
)


def build_rag_chain():
    vector_store = load_vector_store()
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    llm = ChatGroq(
        model_name=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0
    )

    doc_chain = create_stuff_documents_chain(llm, PROMPT)

    return retriever, doc_chain


def ask(question):
    retriever, doc_chain = build_rag_chain()
    docs = retriever.invoke(question)

    answer = doc_chain.invoke({
        "question": question,
        "context": docs
    })

    sources = []
    for doc in docs:
        source = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page_number", "?")
        sources.append(f"[{source}, p.{page}]")

    return answer, list(set(sources))


if __name__ == "__main__":
    question = "What are the main image restoration techniques?"
    answer, sources = ask(question)
    print(f"\nAnswer:\n{answer}")
    print(f"\nSources: {', '.join(sources)}")