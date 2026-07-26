#!/usr/bin/env python3
"""
Step 2: Vector Store Population & Retrieval Module
PIB Health Transformation RAG Q&A Assistant

Computes vector embeddings using Google Gemini API (gemini-embedding-2)
and persists them into local ChromaDB collection at ./chroma_db.
"""

import sys
import os
from dotenv import load_dotenv
import step_1_ingest

# Load environment variables
load_dotenv()

CHROMA_PATH = step_1_ingest.CHROMA_PATH
COLLECTION_NAME = step_1_ingest.COLLECTION_NAME
EMBED_MODEL = step_1_ingest.EMBED_MODEL

def main():
    print("=== Step 2: Embeddings & Vector Store Population ===")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    
    # 1. Fetch & clean raw document
    raw_content = step_1_ingest.fetch_document_html(step_1_ingest.TARGET_URL)
    clean_text = step_1_ingest.extract_clean_text(raw_content)
    
    # 2. Chunk text
    chunks = step_1_ingest.chunk_text(clean_text, chunk_size=1500, chunk_overlap=200)
    print(f"[VectorStore] Chunked document into {len(chunks)} chunks.")
    
    # 3. Compute embeddings
    embeddings = step_1_ingest.compute_embeddings(chunks, api_key)
    
    # 4. Populate ChromaDB
    client, collection = step_1_ingest.populate_chromadb(chunks, embeddings)
    
    # 5. Run test query
    test_query = "Ayushman Arogya Mandirs"
    step_1_ingest.search_test_query(test_query, client, collection, api_key, chunks, top_k=3)

if __name__ == "__main__":
    main()
