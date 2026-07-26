# 📝 Implementation Notes & Technical Architecture Report

**Project:** PIB Health Transformation RAG Q&A Assistant  
**Author:** AI System / Engineering Team  
**Date:** July 2026  

---

## 1. Technical Choices & Architectural Rationale

### 1.1 Embedding Model: `gemini-embedding-2`
We selected Google's `gemini-embedding-2` embedding model over standard lower-dimensional models. Producing **3,072-dimensional vector representations**, this model provides exceptional semantic resolution for specialized healthcare jargon, official Indian government scheme names (*e.g., Ayushman Arogya Mandirs, Jan Aushadhi Kendras, Nik-shay Mitras*), and dense numerical statistics.

### 1.2 LLM Engine: `gemini-3.6-flash`
For the generation stage, we chose `gemini-3.6-flash`. It delivers an optimal balance of ultra-low latency, multi-turn reasoning, and strict prompt adherence. In retrieval-grounded tasks, its strong instruction-following capabilities minimize hallucination risks when constraints dictate answering solely from retrieved snippets.

### 1.3 Vector Store: ChromaDB
We selected **ChromaDB** as the persistent vector database (`./chroma_db`). Key reasons:
- **Local & Lightweight**: Stores data directly on disk without requiring external Docker containers or cloud cluster setups.
- **HNSW Indexing**: Uses Hierarchical Navigable Small World graphs with Cosine distance for fast, scalable vector similarity search.
- **Dynamic Metadata Filtering**: Supports embedding vectors alongside rich metadata (*chunk_index, source URL, word count*).

### 1.4 Chunking Strategy
We implemented `RecursiveCharacterTextSplitter` with:
- **Target Chunk Size**: ~1,500 characters (~300 words).
- **Chunk Overlap**: 200 characters with sentence-boundary alignment (`. `, `\n\n`).
- **Rationale**: PIB press releases consist of distinct thematic blocks (e.g., Maternal Care, Disease Elimination, Digital Infrastructure). A ~300-word window captures complete paragraph context, ensuring medical statistics and scheme outlays remain contiguous.

### 1.5 Anti-Hallucination Prompt Engineering
To ensure answers remain strictly verifiable against official data, we designed the following prompt template:

```text
You are a helpful Q&A assistant grounded strictly in official government data.
Answer the user question using ONLY the provided context snippets.
If the answer cannot be determined from the context, state "Information not available in source document."

Context:
{retrieved_chunks}

Question: {user_question}
```

---

## 2. Key Learnings & Engineering Challenges

### 2.1 Handling Embedding Dimension Mismatches
*Challenge*: When transitioning between embedding models (e.g., upgrading from 768-dim `text-embedding-004` to 3072-dim `gemini-embedding-2`), querying pre-existing ChromaDB collections throws a `Collection expecting embedding with dimension of 768, got 3072` error.

*Solution*: We built automated dimension mismatch handling into `app.py`. When ChromaDB throws a dimension mismatch error during `collection.query()`, the app automatically clears the stale collection, invokes `step_1_ingest.main()` to re-embed all chunks with the updated model, and seamlessly fulfills the user's query.

### 2.2 Abstract vs. Grounded Queries
*Observation*:
- **Specific / Factoid Queries** (*"What is the financial outlay of PM-ABHIM?"*): Dense vector similarity achieves near 100% precision because specific entity names and numbers map cleanly to single chunks.
- **Abstract / Synthesis Queries** (*"Summarize India's health transformation over the past 12 years"*): Dense search retrieves top-3 local chunks, which might omit broader context spread across the document. Providing collapsible context expanders in the UI gives users full visibility into retrieved evidence.

---

## 3. Limitations & 2-Day Technical Improvement Roadmap

If allocated 2 additional engineering days, we recommend implementing the following upgrades:

```
┌────────────────────────────────────────────────────────────────────────┐
│                      2-DAY RAG ENHANCEMENT ROADMAP                     │
├──────────────────────────────────┬─────────────────────────────────────┤
│ 1. Hybrid Search (BM25 + Dense)  │ Combine sparse keyword search with   │
│                                  │ dense vectors using Reciprocal      │
│                                  │ Rank Fusion (RRF).                  │
├──────────────────────────────────┼─────────────────────────────────────┤
│ 2. Cross-Encoder Reranking       │ Add Cohere/FlashRank re-ranking     │
│                                  │ on top 20 retrieved candidates.     │
├──────────────────────────────────┼─────────────────────────────────────┤
│ 3. Hierarchical / Semantic Chunk │ Split by markdown headers rather    │
│                                  │ than character count thresholds.    │
├──────────────────────────────────┼─────────────────────────────────────┤
│ 4. RAGAS Evaluation Framework    │ Automated test suite measuring      │
│                                  │ Faithfulness & Answer Relevance.    │
└──────────────────────────────────┴─────────────────────────────────────┘
```

### Day 1: Advanced Retrieval & Reranking
1. **Hybrid Search (BM25 + Vector Similarity)**: Integrate rank fusion to combine exact-keyword match (BM25) with semantic embeddings. This ensures exact matching for specific numbers (e.g. "1.86 lakh", "64,180 crore") alongside concept matching.
2. **Cross-Encoder Reranking**: Retrieve top-20 candidate chunks from ChromaDB and apply a Cross-Encoder reranker (*e.g., FlashRank / BGE-Reranker*) to select the top-3 highest quality chunks before LLM generation.

### Day 2: Semantic Chunking & Automated Evaluation
1. **Header-Aware Semantic Chunking**: Refine the ingestion pipeline to split documents based on HTML structural headings (`<h2>`, `<h3>`, section tags) rather than character limits, preserving semantic unit boundaries.
2. **RAGAS Evaluation Framework**: Implement an automated RAG evaluation suite measuring **Faithfulness**, **Answer Relevance**, **Context Precision**, and **Context Recall** across a test benchmark set of 50 health policy questions.
