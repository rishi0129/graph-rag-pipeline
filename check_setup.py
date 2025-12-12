import os
import sys
from dotenv import load_dotenv

print(f"Python Executable: {sys.executable}")
print(f"Python Version: {sys.version}")

try:
    from langchain_neo4j import Neo4jGraph
    print("SUCCESS: 'langchain_neo4j' module found.")
except ImportError as e:
    print(f"ERROR: Could not import 'langchain_neo4j'. {e}")
    print("Try running: pip install langchain-neo4j")
    sys.exit(1)

load_dotenv()

uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
user = os.getenv("NEO4J_USERNAME", "neo4j")
pwd = os.getenv("NEO4J_PASSWORD", "password")

print(f"Testing Neo4j connection to {uri}...")

try:
    graph = Neo4jGraph(url=uri, username=user, password=pwd)
    graph.query("RETURN 1")
    print("SUCCESS: Connected to Neo4j!")
except Exception as e:
    print(f"ERROR: Could not connect to Neo4j. {e}")
    print("Ensure Docker container is running: 'docker-compose up -d'")
    print("Ensure credentials in .env match docker-compose.yml")
