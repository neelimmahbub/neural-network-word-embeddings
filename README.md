# Neural Network Word Embeddings

Custom Word2Vec Skip-gram model built from scratch with PyTorch, with vector storage and retrieval via ChromaDB.

## Overview

Implements the Word2Vec Skip-gram architecture in PyTorch to learn dense word representations from a text corpus. Trained embeddings are stored in ChromaDB for semantic similarity search and evaluated using dot products and vector projections to measure directional similarity between words.

## Tech Stack

| Tool | Role |
|------|------|
| **PyTorch** | Custom Skip-gram neural network |
| **ChromaDB** | Vector store for embedding storage and retrieval |
| **NumPy** | Numerical operations and vector math |
| **Python 3.10+** | Runtime |

## What It Does

1. Trains a Word2Vec Skip-gram model on a text corpus — given a center word, predicts surrounding context words
2. Extracts the learned embedding matrix from the trained model
3. Stores word embeddings in ChromaDB for fast nearest-neighbor lookup
4. Evaluates semantic similarity between words using:
   - **Dot products** — measures raw vector alignment
   - **Vector projections** — decomposes one embedding along another to quantify directional similarity

## Getting Started

### Install Dependencies

```bash
pip install torch chromadb numpy
```

### Run

Open `embedding.ipynb` in Jupyter and run all cells:

```bash
jupyter notebook embedding.ipynb
```

## Key Concepts

| Concept | Description |
|---------|-------------|
| **Skip-gram** | Predicts surrounding context words given a center word |
| **Embedding matrix** | Learned weight matrix mapping word indices → dense vectors |
| **Dot product similarity** | `a · b = \|a\| \|b\| cos(θ)` — higher = more similar |
| **Vector projection** | Projects vector `a` onto `b` to measure directional alignment |
| **ChromaDB** | Persists embeddings for ANN (approximate nearest-neighbor) search |
