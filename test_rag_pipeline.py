
from pdf_processor import extract_text_from_pdf
from text_chunker import chunk_pages
from embeddings import generate_embeddings
from vector_store import create_vector_store
from rag_pipeline import answer_question


# STEP 1: Extract PDF text
pages = extract_text_from_pdf(
    "sample_documents/company_report.pdf"
)

# STEP 2: Create chunks
chunks = chunk_pages(
    pages,
    chunk_size=1000,
    overlap=150
)

# STEP 3: Generate embeddings
texts = [chunk["text"] for chunk in chunks]
embeddings = generate_embeddings(texts)

# STEP 4: Create FAISS index
index = create_vector_store(embeddings)

# STEP 5: Ask a question
question = "Which programming languages does the candidate know?"

# STEP 6: Run RAG pipeline
result = answer_question(question, chunks, index)

# STEP 7: Display answer
print("\nUser Question:")
print(question)

print("\nGenerated Answer:")
print(result["answer"])

# STEP 8: Display retrieved sources
print("\nRetrieved Sources:")

for source in result["sources"]:

    print("\n-----------------------------")
    print("Chunk ID:", source["chunk_id"])
    print("Page Number:", source["page_number"])
    print("Similarity Score:", round(source["similarity_score"], 4))
    print("Retrieved Text:")
    print(source["text"])
