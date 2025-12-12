import os
from langchain_core.documents import Document
from langchain_neo4j import Neo4jGraph
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from config.settings import settings

class GraphIngestionPipeline:
    def __init__(self):
        # Initialize Neo4j Connection
        self.graph = Neo4jGraph(
            url=settings.NEO4J_URI,
            username=settings.NEO4J_USERNAME,
            password=settings.NEO4J_PASSWORD
        )
        
        # Initialize LLM (OpenAI)
        self.llm = ChatOpenAI(
            api_key=settings.OPENAI_API_KEY,
            model=settings.OPENAI_MODEL,
            temperature=0
        )
        
        # Initialize LLMGraphTransformer
        self.llm_transformer = LLMGraphTransformer(llm=self.llm)
        
        # Initialize Embeddings (Local HuggingFace)
        print(f"Loading embedding model: {settings.EMBEDDING_MODEL}...")
        self.embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)

    def ingest_document(self, text: str):
        """
        Ingests unstructured text into Neo4j as a knowledge graph with vector embeddings.
        """
        print("Starting graph extraction...")
        documents = [Document(page_content=text)]
        
        # 1. Extract Graph Data (Nodes & Relationships)
        # 1. Extract Graph Data (Nodes & Relationships)
        try:
            print(f"Using model: {settings.OPENAI_MODEL}")
            graph_documents = self.llm_transformer.convert_to_graph_documents(documents)
        except Exception as e:
            print(f"\nError during LLM extraction: {e}")
            return
        
        # 2. Store in Neo4j
        print(f"Storing {len(graph_documents[0].nodes)} nodes and {len(graph_documents[0].relationships)} relationships...")
        self.graph.add_graph_documents(graph_documents)
        
        # FIX: Ensure all nodes have the __Entity__ label for vector search
        self.graph.query("MATCH (n) WHERE NOT n:__Entity__ SET n:__Entity__")
        
        # 3. Add Vector Embeddings to Nodes
        # We need to embed the text ID/description of the nodes for vector search.
        # This implementation assumes the node 'id' contains the text we want to embed.
        # A more robust approach might be to embed specific properties, but 'id' is standard for LLMGraphTransformer.
        
        print("Detailed embedding process starting...")
        
        # Create a vector index if it doesn't exist (using raw cipher or Neo4jVector)
        # We'll do it manually for control
        self.graph.query(
            "CREATE VECTOR INDEX node_embedding_index IF NOT EXISTS FOR (n:__Entity__) ON (n.embedding) OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}}"
        )
        # Note: 384 is dimension for all-MiniLM-L6-v2. Adjust if model changes.
        
        # Iterate and update embeddings
        # Fetch all nodes without embeddings
        nodes = self.graph.query("MATCH (n:__Entity__) WHERE n.embedding IS NULL RETURN n.id AS id, labels(n) AS labels")
        
        print(f"Found {len(nodes)} nodes to embed.")
        
        for node in nodes:
            node_id = node['id']
            # Generate embedding
            embedding = self.embeddings.embed_query(node_id)
            
            # Update node in Neo4j
            self.graph.query(
                "MATCH (n:__Entity__ {id: $id}) SET n.embedding = $embedding",
                params={"id": node_id, "embedding": embedding}
            )
            
        print("Ingestion complete.")

if __name__ == "__main__":
    # Test run
    pipeline = GraphIngestionPipeline()
    sample_text = "Elon Musk is the CEO of Tesla. Tesla is located in Austin, Texas."
    pipeline.ingest_document(sample_text)
