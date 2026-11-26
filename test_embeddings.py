
from pdf_processor import extract_text_from_pdf
from text_chunker import chunk_pages
from embeddings import generate_embeddings


# Step 1: Extract text from PDF
pdf_path = "sample_documents/company_report.pdf"

pages = extract_text_from_pdf(pdf_path)


# Step 2: Create chunks
chunks = chunk_pages(
    pages,
    chunk_size=1000,
    overlap=150
)


# Step 3: Extract text from chunks
texts = [chunk["text"] for chunk in chunks]


# Step 4: Generate embeddings
embeddings = generate_embeddings(texts)


# Step 5: Display results
print("Total chunks:", len(chunks))
print("Embeddings shape:", embeddings.shape)

print("\nFirst chunk embedding:")
print(embeddings[0])

print("\nEmbedding dimensions:", len(embeddings[0]))
