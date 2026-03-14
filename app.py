import streamlit as st
from rag_chain import ask, build_rag_chain
from vector_store import build_vector_store
import os

st.set_page_config(page_title="RAG Chatbot", page_icon="📄", layout="wide")
st.title("📄 RAG Chatbot with Smart Citations")
st.caption("Ask questions about your PDFs — get answers with page references and confidence scores")

with st.sidebar:
    st.header("📁 Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs", type="pdf", accept_multiple_files=True
    )

    if uploaded_files:
        for file in uploaded_files:
            path = os.path.join("data", "pdfs", file.name)
            with open(path, "wb") as f:
                f.write(file.getbuffer())

        if st.button("🔄 Build Vector Store"):
            with st.spinner("Building embeddings..."):
                build_vector_store()
                st.success("Vector store built!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your PDFs...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer, sources = ask(question)

                full_response = f"{answer}\n\n---\n📌 **Sources:** {', '.join(sources)}"
                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error(f"Error: {e}")