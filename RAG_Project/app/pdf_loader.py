
import fitz
from pathlib import Path


def extract_text_from_pdf(pdf_path):

    pages = []

    # Open PDF document
    with fitz.open(pdf_path) as pdf:

        # Read each page
        for page_number, page in enumerate(pdf):

            # Extract text
            text = page.get_text("text")

            # Check if page contains text
            if text.strip():

                pages.append({
                    "page": page_number + 1,
                    "text": text.strip()
                })

    return pages


if __name__ == "__main__":

    pdf_path = Path("documents/globalWarming.pdf")

    extracted_pages = extract_text_from_pdf(pdf_path)

    # Display extracted text
    for page in extracted_pages:

        print("\nPage:", page["page"])

        print(page["text"])

    print("\nTotal pages extracted:", len(extracted_pages))
