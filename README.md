# GraphRAG Pipeline

A **Graph Retrieval-Augmented Generation (GraphRAG)** system that combines **Knowledge Graphs** (Neo4j) with **Vector Embeddings** to provide context-aware answers from unstructured text.

This project demonstrates how to:
1.  **Ingest** text documents into a Neo4j Knowledge Graph using an LLM to extract entities and relationships.
2.  **Embed** nodes using a local HuggingFace model for vector search.
3.  **Perform Hybrid Retrieval**: Combining vector similarity search to find "Anchor Nodes" and then traversing the graph (1-hop expansion) to gather rich relational context.
4.  **Answer Questions**: Using OpenAI (GPT-3.5/4) to synthesize the retrieved graph context into a natural language answer.

## Features

-   **Neo4j Graph Database**: Stores entities and relationships.
-   **Hybrid Search**: Vectors for semantic similarity + Graph Traversal for structural context.
-   **LangChain Integration**: Uses `langchain-neo4j`, `langchain-openai`, and `langchain-huggingface`.
-   **Dockerized Database**: Easy setup with Docker Compose.

## Prerequisites

-   **Python 3.10+**
-   **Docker & Docker Compose** (for Neo4j)
-   **OpenAI API Key**

## Installation & Setup

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/rishi0129/graph-rag-pipeline.git
    cd graph-rag-pipeline
    ```

2.  **Create Virtual Environment**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Environment Setup**:
    Copy the example environment file and configure your keys:
    ```bash
    cp .env.example .env
    ```
    
    Edit `.env`:
    ```ini
    # OpenAI Configuration
    OPENAI_API_KEY=sk-proj-your-key-here
    OPENAI_MODEL=gpt-3.5-turbo

    # Neo4j Configuration (Default)
    NEO4J_URI=bolt://localhost:7687
    NEO4J_USERNAME=neo4j
    NEO4J_PASSWORD=password
    ```

5.  **Start Neo4j**:
    ```bash
    docker-compose up -d
    ```
    *Wait ~30 seconds for specific initialization.*

## Usage

Run the main CLI script:

```bash
python main.py
```

### 1. Ingestion Mode
Select **Option 1**. You can enter a path to a `.txt` file or type `sample` to use the built-in example (Elon Musk/SpaceX data).
*   **What happens:** The LLM extracts nodes (Entities) and relationships from the text, stores them in Neo4j, and calculates vector embeddings for each node.

### 2. Retrieval Mode (Q&A)
Select **Option 2** and enter a question (e.g., *"What company invests in OpenAI?"*).
*   **What happens:**
    1.  Your question is embedded into a vector.
    2.  Hybrid Search finds the most similar nodes in the graph.
    3.  It expands to finding connected neighbors.
    4.  The LLM generates an answer based on this sub-graph context.

## Example Output

**Question:** "What does SpaceX do?"

**Retrieved Context:**
```text
Node: Spacex (Relevance: 0.90)
 - Spacex --[LAUNCHES_FROM]--> Florida
 - Spacex --[FOUNDER]--> Elon Musk
Node: Microsoft (Relevance: 0.65) ...
```

**Answer:**
> SpaceX is a company that launches rockets from Florida and was founded by Elon Musk.

## Project Structure

-   `ingestion/pipeline.py`: Logic for extracting graph data and updating embeddings.
-   `retrieval/engine.py`: Logic for hybrid search (Vector + Graph Traversal).
-   `config/settings.py`: Centralized configuration.
-   `data/`: Neo4j persistent data (mounted by Docker).
