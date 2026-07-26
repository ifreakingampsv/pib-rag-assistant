# 🏥 India Health Transformation RAG Q&A Assistant

A production-grade Retrieval-Augmented Generation (RAG) system built with **Python**, **LangChain**, **Google Gemini API**, **ChromaDB**, and **Streamlit**. Grounded strictly in official PIB (Press Information Bureau) datasets regarding India's 12-year health system transformation.

---

## 📐 System Architecture & Pipeline

```
┌─────────────────────────┐
│   PIB Article Ingest    │ (requests + BeautifulSoup4)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Recursive Chunking    │ (~300 words / 1500 chars, 200 overlap)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Vector Embeddings     │ (Google Gemini: gemini-embedding-2, 3072-dim)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   ChromaDB Persistence  │ (Local persistent vector store: ./chroma_db)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Streamlit RAG App UI   │ (Query -> Vector Search -> Gemini 3.6 Flash -> Grounded Answer)
└─────────────────────────┘
```

---

## 🧩 Component Breakdown

### 1. `step_1_ingest.py`
- **Document Fetching**: Retrieves raw HTML from PIB press releases using `requests` with standard browser `User-Agent` headers (includes local cached document fallback).
- **Text Extraction**: Uses `BeautifulSoup` to strip non-content elements (`<script>`, `<style>`, `<header>`, `<footer>`, `<nav>`) and extract clean article text.
- **Recursive Chunking**: Splits article text using `RecursiveCharacterTextSplitter` logic targeting ~300 words (approx 1,500 characters) with a 200-character sentence-boundary overlap.

### 2. `step_2_vectorstore.py`
- **Embedding Generation**: Calls Google Gemini's `gemini-embedding-2` API to compute high-density 3,072-dimensional vector representations.
- **ChromaDB Persistence**: Stores document chunks, vector embeddings, and metadata (`chunk_index`, `source`, `word_count`) in a persistent local database at `./chroma_db`.
- **Similarity Verification**: Executes sample vector searches (e.g., query `"Ayushman Arogya Mandirs"`) and validates top-3 similarity context retrieval.

### 3. `app.py`
- **Interactive UI**: Clean, responsive Streamlit dashboard featuring custom headers, preset query buttons, query text input, and theme-adaptive rendering (light & dark mode support).
- **RAG Generation Engine**: Computes real-time query embeddings, retrieves top-3 matching chunks from ChromaDB, and prompts `gemini-3.6-flash` with strict anti-hallucination constraints.
- **Source Context Transparency**: Includes collapsible `st.expander` containers displaying exact retrieved context snippets and metadata used to generate each answer.
- **Resilient Error Handling**: Auto-reindexes vector collections on model dimension changes and displays clear error feedback (`st.error()`) for API or quota issues.

---

## ⚙️ Prerequisites & Setup

### Prerequisites
- Python 3.10+
- A valid Google Gemini API Key ([Get Key Here](https://aistudio.google.com/))

### Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/ifreakingampsv/pib-rag-assistant.git
   cd pib-rag-assistant
   ```

2. **Set Up Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```

---

## 🚀 Running the Application

### Step 1: Run Ingestion & Verification
```bash
python3 step_1_ingest.py
```

### Step 2: Build Vector Store
```bash
python3 step_2_vectorstore.py
```

### Step 3: Launch Streamlit Web UI
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Verification & Query Examples

- *"What is AB-PMJAY and what insurance coverage is provided?"*
- *"What are Ayushman Arogya Mandirs and what services do they offer?"*
- *"What is Tele-MANAS mental health service?"*
- *"What is PM-ABHIM and what is its total outlay?"*
