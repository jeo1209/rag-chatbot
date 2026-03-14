# 📄 RAG Chatbot with Smart Citations & Hallucination Guard

A Retrieval-Augmented Generation chatbot that reads PDF documents and answers questions with **exact page citations** and **confidence scores** — ensuring trustworthy, grounded responses.

## 📸 Screenshots

### Empty Interface
![UI](ui_empty.png)

### Thinking State
![Thinking](demo_thinking.png)

### Answer with Smart Citations (Confidence: 80/100)
![Answer](demo_answer.png)

### Hallucination Guard — Refuses to answer outside context
![Hallucination Guard](demo_hallucination.png)

## 🎯 What Makes This Different?

Unlike typical RAG chatbots, this project includes two key features:

- **Smart Citation:** Every answer references the exact source file and page number
- **Hallucination Guard:** Each response includes a confidence score (0-100). If the answer isn't in the documents, the bot says "I don't have enough information" instead of making things up

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | LangChain |
| Vector DB | FAISS (GPU-accelerated) |
| Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| LLM | Llama 3.1 8B via Groq API |
| Frontend | Streamlit |

## 📁 Project Structure
```
rag-chatbot/
├── data/pdfs/          # Place your PDF files here
├── vector_db/          # Auto-generated FAISS index
├── config.py           # Settings and API configuration
├── document_loader.py  # PDF reading and chunking
├── vector_store.py     # Embedding generation and storage
├── rag_chain.py        # RAG pipeline with citations
├── app.py              # Streamlit web interface
├── requirements.txt
└── .env                # API key (not tracked by git)
```

## 🚀 Setup

1. **Clone the repo:**
```bash
git clone https://github.com/jeo1209/rag-chatbot.git
cd rag-chatbot
```

2. **Create environment:**
```bash
conda create -n rag python=3.11 -y
conda activate rag
```

3. **Install dependencies:**
```bash
conda install -c conda-forge faiss-gpu -y
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

4. **Set up API key:**

Get a free API key from [Groq Console](https://console.groq.com/keys) and create `.env`:
```
GROQ_API_KEY=your_key_here
```

5. **Add PDFs and build index:**
```bash
python vector_store.py
```

6. **Launch the app:**
```bash
streamlit run app.py
```

## 💡 How It Works

1. **Load:** PDFs are read and split into small chunks with metadata (filename + page number)
2. **Embed:** Chunks are converted to vectors using Sentence-Transformers on GPU
3. **Store:** Vectors are indexed in FAISS for fast similarity search
4. **Retrieve:** User's question is matched against stored vectors to find relevant chunks
5. **Generate:** Retrieved chunks are sent to Llama 3.1 via Groq API to generate a cited answer
6. **Guard:** The LLM rates its confidence — if insufficient context, it declines to answer

## 👤 Author

[Yousif Milad](https://github.com/jeo1209) — ML Engineer & Computer Vision Specialist