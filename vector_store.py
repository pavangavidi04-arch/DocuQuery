
import faiss
import numpy as np


def create_vector_store(embeddings):

    # Convert embeddings to float32 format
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Get the number of dimensions
    dimension = embeddings.shape[1]

    # Create a FAISS index using inner product
    index = faiss.IndexFlatIP(dimension)

    # Add document embeddings to the index
    index.add(embeddings)

    return index


def search_vector_store(index, query_embedding, top_k=3):

    # Convert query embedding to float32
    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Ensure query embedding is a 2D array
    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    # Validate embedding dimensions
    if query_embedding.shape[1] != index.d:
        raise ValueError("Query embedding dimension does not match index.")

    # Search for the most similar vectors
    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    return scores[0], indices[0]
