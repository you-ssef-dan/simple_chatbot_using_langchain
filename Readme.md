# 📚 RAG - Retrieval Augmented Generation

A RAG (Retrieval Augmented Generation) pipeline built with LangChain, Google Gemini Embeddings, and ChromaDB.

## 🗂️ Project Structure

```
RAG/
├── data/               # Input documents (PDF files)
│   └── resume.pdf
├── store/              # ChromaDB vector store (auto-generated)
├── venv/               # Python virtual environment
├── .env                # API keys (not committed)
├── .env.example        # Example environment variables
├── .gitignore
├── main.ipynb          # Notebook for experimentation
└── main.py             # Main pipeline script
```

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/you-ssef-dan/simple_chatbot_using_langchain.git
cd RAG
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
Copy `.env.example` to `.env` and fill in your API key:
```bash
cp .env.example .env
```

`.env` file:
```
GOOGLE_API_KEY=your_google_api_key_here
```

> 🔑 Get your free API key at [aistudio.google.com](https://aistudio.google.com)

## 🚀 Usage

Run the main script:
```bash
streamlit run main.py
```

Or explore step by step in `main.ipynb`.

## 🧠 How it Works

1. **Load** PDF documents from the `data/` folder
2. **Split** documents into chunks
3. **Embed** chunks using Google Gemini (`embedding-001`)
4. **Store** embeddings in ChromaDB (persisted in `store/`)
5. **Retrieve** relevant chunks based on user question
6. **Generate** an answer using an LLM grounded in the retrieved context

## 🛠️ Tech Stack

| Tool | Role |
|------|------|
| LangChain | Pipeline orchestration |
| Google Gemini | Embeddings (`embedding-001`) |
| ChromaDB | Vector store |
| Python-dotenv | Environment variable management |

## 📄 License

MIT