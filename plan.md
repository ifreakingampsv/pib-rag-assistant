# Architectural Plan: PIB Health Transformation RAG Q&A Assistant

## System Architecture Overview
- Environment: Python 3.10+ on Linux Mint.
- Configuration: Environment variables loaded via `python-dotenv` from `.env` (`GEMINI_API_KEY`).
- Pipeline: 
  1. Data Ingestion: Scrape HTML from PIB source URL -> Parse text via `BeautifulSoup4`.
  2. Text Chunking: Split into 200–500 word chunks via `langchain-text-splitters` (`RecursiveCharacterTextSplitter`).
  3. Vector Store & Embeddings: Store in local `chroma_db/` directory using Gemini Embeddings (`models/text-embedding-004` or equivalent Google Gemini embedding model).
  4. RAG & UI: Streamlit frontend (`app.py`) retrieving top-k vector chunks from ChromaDB, injecting context into Google Gemini LLM prompt, and displaying answer with source snippet expanders.

---

## Phase 1: Ingestion & Chunking Script
### Objective
Create a standalone script `step_1_ingest.py` to download, parse, and chunk the PIB document.

### Technical Requirements
1. Target URL: `https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&req=48&lang=2`
2. Fetch page using `requests` (include a standard browser `User-Agent` header).
3. Extract clean main body text using `beautifulsoup4` (strip out scripts, styles, navigation headers/footers).
4. Chunk text using LangChain's `RecursiveCharacterTextSplitter`:
   - Target chunk size: ~300 words (approx 1200–1800 characters).
   - Overlap: ~200 characters.
5. Verification Output:
   - Print total character count of extracted document text.
   - Print total number of chunks generated.
   - Print content and word count of the first 2 chunks.

### Verification Command
Run in terminal: `python3 step_1_ingest.py`
Expected: Clean text printed in terminal without HTML tags, broken into logical sections of 200-500 words.

### Phase Completion Criteria
STOP execution after `step_1_ingest.py` is written and verified working. Do not create the vector store yet.

---

## Phase 2: Embeddings & Vector Store Population
### Objective
Update `step_1_ingest.py` (or extend it) to compute vector embeddings using Google Gemini API and persist them into ChromaDB.

### Technical Requirements
1. Import `google-generativeai` and `langchain-google-genai` (or `chromadb` natively).
2. Load `GEMINI_API_KEY` securely from `.env` using `dotenv.load_dotenv()`.
3. Initialize local persistent ChromaDB collection at path `./chroma_db` named `pib_health`.
4. Embed chunks using Google Gemini embedding API (`models/text-embedding-004`).
5. Insert chunks, embeddings, and basic metadata (e.g., chunk index) into ChromaDB.
6. Add an inline test search at the bottom of the script:
   - Perform a vector similarity search for: `"Ayushman Arogya Mandirs"`
   - Retrieve top 3 chunks and print them to the terminal.

### Verification Command
Run in terminal: `python3 step_1_ingest.py`
Expected: Successful embedding creation, persistent database folder `./chroma_db` created, and top 3 relevant chunks printed for the test query.

### Phase Completion Criteria
STOP execution once vector store generation and search test are confirmed working.

---

## Phase 3: RAG Core & Streamlit UI
### Objective
Build the interactive user interface in `app.py`.

### Technical Requirements
1. Create `app.py` using `streamlit`.
2. Connect to existing persistent ChromaDB store at `./chroma_db`.
3. Build Streamlit layout:
   - Title: "India Health Transformation Q&A Assistant (RAG)"
   - Text Input field for user question.
   - Search button.
4. RAG Logic:
   - Embed user query via Gemini Embedding.
   - Retrieve top-3 most similar text chunks from ChromaDB.
   - Construct prompt template:
     ```
     You are a helpful Q&A assistant grounded strictly in official government data.
     Answer the user question using ONLY the provided context snippets.
     If the answer cannot be determined from the context, state "Information not available in source document."
     
     Context:
     {retrieved_chunks}
     
     Question: {user_question}
     ```
   - Generate response using Gemini LLM (`gemini-1.5-flash` or `gemini-2.0-flash`).
5. UI Display:
   - Render generated answer clearly.
   - Add a Streamlit `st.expander("Show Retrieved Context Chunks")` displaying the raw text snippets used to generate the answer.

### Verification Command
Run in terminal: `streamlit run app.py`
Expected: Web interface opens on Localhost. Typing a question like "What is AB-PMJAY?" returns an accurate answer based strictly on the document, with collapsible source chunks below.

### Phase Completion Criteria
STOP execution once Streamlit UI is fully functional.

---

## Phase 4: Project Documentation
### Objective
Generate assignment deliverables: `README.md` and `IMPLEMENTATION_NOTE.md`.

### Technical Requirements
1. Create `README.md`:
   - Project summary and architecture pipeline diagram/explanation.
   - Setup instructions (venv setup, pip install, `.env` configuration).
   - How ingestion, chunking, and embedding storage work.
   - How to run the application (`streamlit run app.py`).
2. Create `IMPLEMENTATION_NOTE.md` (1-2 pages formatted):
   - Model Choices: Explain why Gemini API (fast, robust, cloud-hosted) and ChromaDB (lightweight, zero-config local storage) were chosen.
   - Chunking Strategy: Explanation of `RecursiveCharacterTextSplitter` choices (200-500 words).
   - Prompt Engineering & Anti-Hallucination constraints.
   - Limitations and future improvements with 2 more days (e.g., hybrid search, metadata filtering across multiple documents, reranking).

### Phase Completion Criteria
All code, UI, and documentation complete.