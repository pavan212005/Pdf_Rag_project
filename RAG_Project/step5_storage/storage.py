
from pathlib import Path
import sys
import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from step3_chunking.chunker import create_chunks
from step4_embeddings.embeddings import generate_embeddings
from app.pdf_loader import extract_text_from_pdf


# Create persistent ChromaDB client
storage_folder = PROJECT_ROOT / "vector_store" / "chroma_db"
storage_folder.mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(
    path=str(storage_folder)
)

# Create or access collection
collection = client.get_or_create_collection(
    name="global_warming",
    metadata={"hnsw:space": "cosine"}
)


def save_embeddings(chunks, embeddings):

    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:

        ids.append(str(chunk["chunk_id"]))
        documents.append(chunk["text"])

        metadatas.append({
            "chunk_id": int(chunk["chunk_id"]),
            "page": int(chunk["page"])
        })

    # Insert records into ChromaDB
    collection.upsert(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=metadatas
    )

    print("Embeddings saved successfully in ChromaDB!")
    print("Documents saved successfully!")
    print("Total records:", collection.count())


if __name__ == "__main__":

    pdf_path = PROJECT_ROOT / "documents" / "globalWarming.pdf"

    # Step 1: Extract PDF text
    print("Extracting PDF text...")
    pages = extract_text_from_pdf(pdf_path)

    # Step 2: Create chunks
    print("Creating chunks...")
    chunks = create_chunks(pages)

    # Step 3: Generate embeddings
    print("Generating embeddings...")
    embeddings = generate_embeddings(chunks)

    # Step 4: Store in ChromaDB
    print("Saving data in ChromaDB...")
    save_embeddings(chunks, embeddings)
