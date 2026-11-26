
from pdf_processor import extract_text_from_pdf
from text_chunker import chunk_pages
from embeddings import generate_embeddings
from vector_store import create_vector_store, search_vector_store


# Step 1: Extract text from PDF
pages = extract_text_from_pdf(
    "sample_documents/company_report.pdf"
)


# Step 2: Create chunks
chunks = chunk_pages(pages)


# Step 3: Generate document embeddings
texts = [chunk["text"] for chunk in chunks]

embeddings = generate_embeddings(texts)


# Step 4: Create FAISS vector index
index = create_vector_store(embeddings)

print("Total vectors stored:", index.ntotal)


# Step 5: Enter a user query
question = "Which programming languages are mentioned in the resume?"


# Step 6: Generate query embedding
query_embedding = generate_embeddings([question])


# Step 7: Search for similar chunks
scores, indices = search_vector_store(
    index,
    query_embedding,
    top_k=3
)


# Step 8: Display retrieved chunks
print("\nRetrieved Results:")

for score, idx in zip(scores, indices):

    if idx == -1:
        continue

    chunk = chunks[idx]

    print("\n-----------------------------")
    print("Chunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Similarity Score:", round(float(score), 4))
    print("Text:")
    print(chunk["text"])
