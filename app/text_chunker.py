
def chunk_pages(pages, chunk_size=1000, overlap=150):

    # Validate chunking settings
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    chunks = []

    # Process each extracted PDF page
    for page in pages:

        text = page["text"].strip()
        page_number = page["page_number"]

        start = 0

        # Divide page text into smaller chunks
        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": len(chunks) + 1,
                    "page_number": page_number,
                    "text": chunk_text
                })

            # Stop when we reach the end of the page
            if end >= len(text):
                break

            # Move forward while keeping the overlap
            start = end - overlap

    return chunks
