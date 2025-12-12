import sys
import os

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ingestion.pipeline import GraphIngestionPipeline
from retrieval.engine import GraphRAGEngine

def main():
    print("=== GraphRAG Pipeline ===")
    print("1. Ingest Document")
    print("2. Ask Question")
    
    choice = input("Select mode (1/2): ")
    
    if choice == "1":
        file_path = input("Enter path to text file (or type 'sample' for default text): ")
        text = ""
        if file_path.lower() == 'sample':
            text = """
            Elon Musk is the CEO of Tesla. Tesla is headquartered in Austin, Texas.
            Elon Musk also founded SpaceX. SpaceX launches rockets from Florida.
            Sam Altman was the CEO of OpenAI. Microsoft is a major investor in OpenAI.
            """
        else:
            try:
                with open(file_path, 'r') as f:
                    text = f.read()
            except FileNotFoundError:
                print("File not found.")
                return

        print("Initializing Ingestion Pipeline...")
        pipeline = GraphIngestionPipeline()
        pipeline.ingest_document(text)
        print("Ingestion Done!")

    elif choice == "2":
        query = input("Enter your question: ")
        print("Initializing Retrieval Engine...")
        engine = GraphRAGEngine()
        answer = engine.hybrid_search(query)
        print("\n=== ANSWER ===")
        print(answer)
    
    else:
        print("Invalid choice.")

if __name__ == "__main__":
    main()
