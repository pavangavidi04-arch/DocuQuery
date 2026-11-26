
from pdf_processor import extract_text_from_pdf
from text_chunker import chunk_pages

# PDF location
pdf_path = "sample_documents/company_report.pdf"

# Step 1: Extract text from PDF
pages = extract_text_from_pdf(pdf_path)

# Step 2: Divide extracted text into chunks
chunks = chunk_pages(
    pages,
    chunk_size=1000,
    overlap=150
)

# Step 3: Display results
print("Total chunks created:", len(chunks))

for chunk in chunks:
    print("\n-----------------------------")
    print("Chunk ID:", chunk["chunk_id"])
    print("Page Number:", chunk["page_number"])
    print("Characters:", len(chunk["text"]))
    print("Text:")
    print(chunk["text"])
