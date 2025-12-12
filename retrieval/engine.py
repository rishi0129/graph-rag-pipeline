from langchain_neo4j import Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from config.settings import settings

class GraphRAGEngine:
    def __init__(self):
        self.graph = Neo4jGraph(
            url=settings.NEO4J_URI,
            username=settings.NEO4J_USERNAME,
            password=settings.NEO4J_PASSWORD
        )
        self.llm = ChatOpenAI(
            api_key=settings.OPENAI_API_KEY,
            model=settings.OPENAI_MODEL,
            temperature=0
        )
        self.embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)

    def hybrid_search(self, query: str, top_k: int = 3):
        """
        Performs hybrid search: Vector Search -> Anchor Nodes -> 1-Hop Expansion -> Answer.
        """
        print(f"Searching for: {query}")
        
        # 1. Generate Embedding for Query
        query_embedding = self.embeddings.embed_query(query)
        
        # 2. Vector Search to find Anchor Nodes
        # We manually query the index we created in ingestion
        vector_query = """
        CALL db.index.vector.queryNodes('node_embedding_index', $k, $embedding)
        YIELD node, score
        RETURN node.id AS id, labels(node) AS labels, score
        """
        
        print("Executing vector search...")
        anchors = self.graph.query(
            vector_query, 
            params={"k": top_k, "embedding": query_embedding}
        )
        
        context_nodes = []
        
        # 3. Graph Traversal (1-Hop Expansion) for each Anchor
        print("Expanding graph context...")
        for anchor in anchors:
            anchor_id = anchor['id']
            # Get neighbors
            # (Anchor)-[r]-(Neighbor)
            cypher_query = """
            MATCH (n:__Entity__ {id: $id})-[r]-(m:__Entity__)
            RETURN n.id AS anchor, type(r) AS relationship, m.id AS neighbor
            LIMIT 10
            """
            neighbors = self.graph.query(cypher_query, params={"id": anchor_id})
            
            # Add Anchor itself
            context_nodes.append(f"Node: {anchor_id} (Relevance: {anchor['score']:.2f})")
            
            # Add Neighbors
            for neighbor in neighbors:
                context_nodes.append(
                    f" - {neighbor['anchor']} --[{neighbor['relationship']}]--> {neighbor['neighbor']}"
                )
        
        # 4. Synthesize Context
        context_text = "\n".join(context_nodes)
        print(f"Retrieved Context:\n{context_text[:500]}...") # Preview
        
        # 5. Generate Answer
        system_prompt = f"""You are a helpful assistant answering questions based on the provided Knowledge Graph context.
        context:
        {context_text}
        
        If the answer is not in the context, say you don't know.
        """
        
        print("Generating answer with LLM...")
        messages = [
            ("system", system_prompt),
            ("user", query)
        ]
        
        response = self.llm.invoke(messages)
        return response.content
