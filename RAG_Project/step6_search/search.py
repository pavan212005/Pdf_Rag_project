
from pathlib import Path
import sys
import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from sentence_transformers import SentenceTransformer


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Connect to existing ChromaDB
storage_folder = PROJECT_ROOT / "vector_store" / "chroma_db"

client = chromadb.PersistentClient(
    path=str(storage_folder)
)

collection = client.get_collection(
    name="global_warming"
)


def semantic_search(question, top_k=3):

    # Step 1: Convert question into embedding
    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Step 2: Search ChromaDB
    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    # Step 3: Prepare search results
    output = []

    for i in range(len(results["ids"][0])):

        distance = results["distances"][0][i]

        output.append({
            "chunk_id": results["metadatas"][0][i]["chunk_id"],
            "page": results["metadatas"][0][i]["page"],
            "score": float(1 - distance),
            "text": results["documents"][0][i]
        })

    return output


if __name__ == "__main__":

    question = input("Ask a question about your PDF: ")

    results = semantic_search(question)

    print("\n===== CHROMADB SEARCH RESULTS =====")

    for result in results:

        print("\nChunk ID:", result["chunk_id"])
        print("Page:", result["page"])
        print("Similarity Score:", round(result["score"], 4))
        print("Text:", result["text"])
        print("-" * 60)
