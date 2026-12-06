
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.append(str(PROJECT_ROOT))

# Import PDF extraction function
from app.pdf_loader import extract_text_from_pdf


def create_chunks(pages, chunk_size=500, overlap=150):

    chunks = []

    for page_data in pages:

        text = page_data["text"]

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "chunk_id": len(chunks),
                    "page": page_data["page"],
                    "text": chunk_text
                })

            if end == len(text):
                break

            start = end - overlap

    return chunks


if __name__ == "__main__":

    pdf_path = PROJECT_ROOT / "documents" / "globalWarming.pdf"

    pages = extract_text_from_pdf(pdf_path)

    chunks = create_chunks(pages)

    for chunk in chunks:

        print("\nChunk ID:", chunk["chunk_id"])
        print("Page:", chunk["page"])
        print("Text:", chunk["text"])

    print("\nTotal chunks created:", len(chunks))
