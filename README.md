# Semantic Resume Retrieval System

A chunk-based semantic retrieval pipeline that matches resumes to job descriptions using sentence-transformer embeddings and FAISS vector search, benchmarked across three embedding models and two retrieval strategies.

## Overview

Keyword-based ATS systems miss qualified candidates simply because their resume uses different wording than the job posting ("NLP" vs "Natural Language Processing"). This project fixes that by converting resumes and job descriptions into dense vector embeddings and ranking candidates by semantic similarity instead of exact word overlap.

The pipeline chunks resumes into 200-word segments, embeds them with a sentence-transformer model, indexes them in FAISS and aggregates chunk-level matches back into a ranked list of resumes. It is benchmarked across three embedding models and two retrieval strategies on 2,483 resumes spanning 24 job categories.

## Architecture

![Two-stage retrieval pipeline](images/architecture.jpeg)

Retrieval happens in two stages. Stage A queries the FAISS index with the job description embedding and retrieves the top N most similar chunks. Stage B groups those chunks by their parent resume and aggregates their scores, producing a final ranking of the top 5 resumes.

## Chunking

![Chunking process](images/chunking.jpeg)

Resumes average 811 words and can exceed 5,000, well past what a transformer model can process at once. Instead of truncating and losing later sections like Skills, each resume is split into 200-word, non-overlapping chunks, each carrying the parent resume's ID and category as metadata. Across the dataset, this produces 11,357 chunks (about 4.6 per resume, max 26).

## Models and Retrieval Strategies

| Model | Dimensions | Parameters | Type |
|---|---|---|---|
| MiniLM (all-MiniLM-L6-v2) | 384 | ~22M | Distilled, general purpose |
| MPNet (all-mpnet-base-v2) | 768 | ~109M | General purpose |
| BGE (BAAI/bge-base-en-v1.5) | 768 | ~109M | Retrieval-tuned |

| Strategy | Description |
|---|---|
| Cosine similarity | Ranks resumes purely on embedding similarity via FAISS |
| Hybrid | Combines semantic similarity (70%) with keyword overlap (30%), both min-max normalized |

## Dataset

2,483 resumes across 24 occupational categories (IT, Healthcare, Finance, Engineering, Sales and others), sourced from a public Kaggle dataset originally built from LiveCareer.com resume examples. Category labels serve as the relevance ground truth.

## Key Results

| Strategy | Model | Precision@5 | MRR | NDCG@5 |
|---|---|---|---|---|
| Cosine | MiniLM | 0.717 | 0.824 | 0.877 |
| Cosine | MPNet | 0.683 | 0.776 | 0.788 |
| Cosine | BGE | 0.667 | 0.788 | 0.804 |
| Hybrid | MiniLM | 0.742 | 0.823 | 0.871 |
| Hybrid | MPNet | 0.683 | 0.774 | 0.787 |
| Hybrid | BGE | 0.725 | 0.774 | 0.807 |

MiniLM, the smallest model, consistently outperforms the larger MPNet and BGE models while running about 8x faster on CPU. The hybrid strategy gives BGE a meaningful boost but leaves MPNet unchanged, showing that retrieval difficulty depends more on category vocabulary than on model size.

## Repository Structure

| Folder | Contents |
|---|---|
| `chunking/` | Resume text splitting into 200-word metadata-tagged chunks |
| `embedding/` | Embedding generation using MiniLM, MPNet, and BGE |
| `retrieval/` | FAISS indexing and the two-stage cosine/hybrid retrieval logic |
| `job_descriptions/` | Category-specific job descriptions used as queries |
| `evaluation/` | Precision@5, Recall@5, MRR, and NDCG@5 scoring |
| `paper/` | Paper draft and related assets |

## Authors

Dev Pathak, Poojan Brahmbhatt, Jayneel Brahmbhatt, Parth Goel