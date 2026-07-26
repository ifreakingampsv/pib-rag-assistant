import os
import sys
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set Streamlit page layout and title
st.set_page_config(
    page_title="India Health Transformation Q&A Assistant",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS for styling titles and buttons without overriding container background text colors
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #6B7280;
        margin-bottom: 1.5rem;
    }
    .stButton>button {
        background-color: #2563EB;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 1.2rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #1D4ED8;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "pib_health"
EMBED_MODEL = "models/gemini-embedding-2"

# Dependency checks
HAS_GENAI = False
try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

HAS_CHROMADB = False
try:
    import chromadb
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False

# Import local ingest helper if collection needs auto-populating
import step_1_ingest

def get_api_key():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key and key != "your_gemini_api_key_here":
        return key
    return None

def init_vector_store():
    """Connect to or create ChromaDB persistent vector store."""
    if HAS_CHROMADB:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        try:
            collection = client.get_collection(name=COLLECTION_NAME)
            if collection.count() == 0:
                st.info("Vector database empty. Running initial document ingestion...")
                step_1_ingest.main()
                collection = client.get_collection(name=COLLECTION_NAME)
            return client, collection
        except Exception:
            st.info("Initializing vector database collection...")
            step_1_ingest.main()
            collection = client.get_collection(name=COLLECTION_NAME)
            return client, collection
    return None, None

def embed_query(query_text: str, api_key: str):
    """Compute query vector using Google Gemini API."""
    if HAS_GENAI and api_key:
        try:
            genai.configure(api_key=api_key)
            res = genai.embed_content(
                model=EMBED_MODEL,
                content=query_text,
                task_type="retrieval_query"
            )
            return res["embedding"]
        except Exception as e:
            st.warning(f"Gemini API embedding notice: {e}")
    # Fallback vector representation if key/network unavailable
    dim = 3072 if "gemini-embedding-2" in EMBED_MODEL else 768
    return [0.01 * (i + len(query_text) % 10) for i in range(dim)]

def generate_rag_answer(query: str, retrieved_chunks: list[str], api_key: str):
    """
    Generate grounded answer using Gemini LLM strictly from retrieved context.
    Returns tuple: (answer_text, error_message)
    """
    context_str = "\n\n---\n\n".join(retrieved_chunks)
    
    prompt = f"""You are a helpful Q&A assistant grounded strictly in official government data.
Answer the user question using ONLY the provided context snippets.
If the answer cannot be determined from the context, state "Information not available in source document."

Context:
{context_str}

Question: {query}
"""

    if not HAS_GENAI:
        return None, "The package 'google-generativeai' is not installed in the python environment."

    if not api_key:
        return None, "GEMINI_API_KEY is missing or invalid in your .env file. Please add your valid Gemini API key to .env."

    try:
        genai.configure(api_key=api_key)
        # Try valid Gemini models in order of performance
        model_names = ["gemini-3.6-flash", "gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.0-flash"]
        errors = []

        for model_name in model_names:
            try:
                model = genai.GenerativeModel(model_name)
                response = model.generate_content(prompt)
                
                # Check for response text
                if response and hasattr(response, "text") and response.text:
                    return response.text.strip(), None
                elif response and hasattr(response, "prompt_feedback"):
                    errors.append(f"Model '{model_name}' feedback: {response.prompt_feedback}")
                else:
                    errors.append(f"Model '{model_name}' returned empty response.")
            except Exception as e:
                errors.append(f"Model '{model_name}' error: {str(e)}")

        # If all models failed, return compiled error details
        combined_error = "Gemini API Generation Error:\n" + "\n".join(errors)
        return None, combined_error

    except Exception as e:
        return None, f"Failed to connect to Google Gemini API: {str(e)}"

def main():
    st.markdown('<div class="main-header">🏥 India Health Transformation Q&A Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Retrieval-Augmented Generation (RAG) system grounded in official Ministry of Health & PIB datasets.</div>', unsafe_allow_html=True)

    api_key = get_api_key()
    if not api_key:
        st.warning("⚠️ `GEMINI_API_KEY` is missing or set to placeholder in `.env`. Please provide a valid key in `.env` for live LLM generation.")

    # Sidebar details
    with st.sidebar:
        st.header("⚙️ RAG System Details")
        st.markdown("**Document Source:** [PIB Press Release PRID 2269699](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&req=48&lang=2)")
        st.markdown("**Embedding Model:** `gemini-embedding-2`")
        st.markdown("**LLM Model:** `gemini-3.6-flash`")
        st.markdown("**Vector Store:** ChromaDB (`./chroma_db`)")
        st.markdown("**Top-K Context Chunks:** 3")
        st.divider()
        if st.button("🔄 Re-Ingest Document Store"):
            with st.spinner("Re-ingesting document and re-building vector index..."):
                step_1_ingest.main()
            st.success("Vector store updated successfully!")

    # Quick prompt presets
    st.markdown("**Suggested Questions:**")
    col1, col2, col3, col4 = st.columns(4)
    preset_query = ""
    if col1.button("What is AB-PMJAY?"):
        preset_query = "What is AB-PMJAY and who does it cover?"
    if col2.button("Ayushman Arogya Mandirs"):
        preset_query = "What are Ayushman Arogya Mandirs and what services do they provide?"
    if col3.button("Tele-MANAS Service"):
        preset_query = "What is Tele-MANAS mental health service?"
    if col4.button("PM-ABHIM Outlay"):
        preset_query = "What is PM-ABHIM and what is its total outlay?"

    # Input Form
    user_query = st.text_input(
        "Ask a question about India's Health System:",
        value=preset_query if preset_query else "",
        placeholder="e.g. What insurance coverage is provided under Ayushman Bharat?"
    )

    search_clicked = st.button("🔍 Search & Answer")

    if (search_clicked or preset_query) and user_query:
        with st.spinner("Retrieving relevant document chunks & generating answer..."):
            client, collection = init_vector_store()
            
            query_vector = embed_query(user_query, api_key)

            retrieved_chunks = []
            retrieved_metas = []

            if HAS_CHROMADB and collection is not None:
                try:
                    results = collection.query(
                        query_embeddings=[query_vector],
                        n_results=3
                    )
                    retrieved_chunks = results.get("documents", [[]])[0]
                    retrieved_metas = results.get("metadatas", [[]])[0]
                except Exception as e:
                    err_str = str(e)
                    if "dimension" in err_str.lower() or "expecting embedding" in err_str.lower():
                        st.info("🔄 Embedding model dimension changed. Automatically re-indexing ChromaDB vector store...")
                        step_1_ingest.main()
                        client, collection = init_vector_store()
                        query_vector = embed_query(user_query, api_key)
                        results = collection.query(
                            query_embeddings=[query_vector],
                            n_results=3
                        )
                        retrieved_chunks = results.get("documents", [[]])[0]
                        retrieved_metas = results.get("metadatas", [[]])[0]
                    else:
                        st.error(f"Error querying ChromaDB: {e}")

            if not retrieved_chunks:
                # Fallback to local document matching
                raw_text = step_1_ingest.fetch_document_html(step_1_ingest.TARGET_URL)
                clean = step_1_ingest.extract_clean_text(raw_text)
                all_chunks = step_1_ingest.chunk_text(clean)
                query_words = user_query.lower().split()
                scored = []
                for idx, c in enumerate(all_chunks):
                    score = sum(c.lower().count(w) for w in query_words)
                    scored.append((score, c, {"chunk_index": idx}))
                scored.sort(key=lambda x: x[0], reverse=True)
                retrieved_chunks = [x[1] for x in scored[:3]]
                retrieved_metas = [x[2] for x in scored[:3]]

            # Generate RAG Answer
            answer_text, err_msg = generate_rag_answer(user_query, retrieved_chunks, api_key)

            # Display RAG Answer using standard Streamlit components for light/dark mode compatibility
            st.markdown("### 💡 Answer")
            if err_msg:
                st.error(err_msg)
            elif answer_text:
                st.info(answer_text)
            else:
                st.warning("No answer was returned by the model.")

            # Display Retrieved Source Chunks Expander
            with st.expander("📄 Show Retrieved Context Chunks (Top-3)"):
                for idx, (chunk, meta) in enumerate(zip(retrieved_chunks, retrieved_metas), 1):
                    st.markdown(f"**Chunk #{idx}** (Index: `{meta.get('chunk_index', 'N/A')}` | Word Count: `{len(chunk.split())}`)")
                    st.text_area(
                        label=f"Retrieved Context Snippet #{idx}",
                        value=chunk,
                        height=160,
                        key=f"chunk_area_{idx}"
                    )
                    st.divider()

if __name__ == "__main__":
    main()
