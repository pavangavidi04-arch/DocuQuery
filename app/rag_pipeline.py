
import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError

from embeddings import generate_embeddings
from vector_store import search_vector_store


# --------------------------------------------------
# INITIALIZATION
# --------------------------------------------------

# Load environment variables
load_dotenv()

# Get API key from local environment or Streamlit Cloud secrets
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing")

client = genai.Client(api_key=api_key)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# --------------------------------------------------
# 1. PDF DOCUMENT QUESTION ANSWERING
# --------------------------------------------------

def answer_question(question, chunks, index, top_k=3):

    # STEP 1: Generate query embedding
    query_embedding = generate_embeddings([question])

    # STEP 2: Retrieve relevant chunks from FAISS
    scores, indices = search_vector_store(
        index,
        query_embedding,
        top_k=top_k
    )

    # STEP 3: Collect retrieved sources
    sources = []
    context_parts = []

    for score, idx in zip(scores, indices):

        if idx == -1:
            continue

        chunk = chunks[idx]

        source = {
            "chunk_id": chunk["chunk_id"],
            "page_number": chunk["page_number"],
            "similarity_score": float(score),
            "text": chunk["text"]
        }

        sources.append(source)

        context_parts.append(
            f"[Source: Page {chunk['page_number']}, "
            f"Chunk {chunk['chunk_id']}]\n"
            f"{chunk['text']}"
        )

    # STEP 4: Check whether any sources were retrieved
    if not sources:
        return {
            "answer": "No relevant information found in the document.",
            "sources": []
        }

    # STEP 5: Construct context
    context = "\n\n".join(context_parts)

    # STEP 6: Construct prompt
    prompt = f"""
You are a document question-answering assistant.

Answer the user's question using ONLY the provided context.

Instructions:
1. Do not invent or assume information.
2. If the answer is unavailable, say that the document
   does not contain the answer.
3. Keep the answer clear and concise.
4. When possible, mention the supporting page number
   using the format [Page X].

Context:
{context}

User Question:
{question}

Answer:
"""

    # STEP 7: Generate answer using Gemini
    try:

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        answer = response.text or "Gemini returned an empty response."

    except ServerError as error:

        if error.code == 503:
            answer = (
                "Gemini is temporarily unavailable due to high demand. "
                "Retrieved sources are shown below."
            )
        else:
            raise

    # STEP 8: Return answer and source information
    return {
        "answer": answer,
        "sources": sources
    }


# --------------------------------------------------
# 2. CAREER GUIDANCE
# --------------------------------------------------

def generate_career_guidance(question, resume_text):

    """
    Generate career recommendations using the complete
    resume and Gemini's general knowledge.
    """

    if not resume_text or not resume_text.strip():
        return "Please upload and process a resume first."

    prompt = f"""
You are an experienced career guidance assistant.

Your task is to provide practical career advice based on
the candidate's resume and your general knowledge of
the job market and technology industry.

CANDIDATE RESUME:
{resume_text}

USER QUESTION:
{question}

INSTRUCTIONS:

1. Use the resume to understand the candidate's education,
   technical skills, projects and certifications.

2. You may use your general knowledge to provide career
   recommendations beyond information explicitly stated
   in the resume.

3. Clearly distinguish:
   - Facts mentioned in the resume.
   - Your professional recommendations.
   - Skills or qualifications the candidate still needs.

4. Suggest realistic entry-level roles when appropriate.

5. Explain why each recommended role is suitable.

6. Identify missing skills and suggest how to develop them.

7. Never claim that the candidate is guaranteed to qualify
   for or get a particular job.

8. Do not invent work experience, qualifications or achievements.

9. Use clear headings and bullet points.

10. Be specific, practical and honest. Avoid generic advice.

ANSWER:
"""

    try:

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        return response.text or "Gemini returned an empty response."

    except ServerError as error:

        if error.code == 503:
            return (
                "Gemini is temporarily unavailable due to "
                "high demand. Please try again."
            )

        raise


# --------------------------------------------------
# 3. GENERAL AI CHAT
# --------------------------------------------------

def generate_general_response(question):

    """
    Generate responses to general questions using Gemini.
    This mode does not require a PDF or resume.
    """

    prompt = f"""
You are DocuQuery, a helpful and knowledgeable AI assistant.

Answer the user's question directly and accurately.

INSTRUCTIONS:

1. Understand what the user is actually asking.
2. Provide relevant answers instead of generic responses.
3. Explain technical concepts in simple language when appropriate.
4. Use headings and bullet points when they improve readability.
5. If the question is unclear, ask for clarification.
6. Do not invent facts or claim certainty when uncertain.
7. Keep the response relevant to the user's question.
8. Provide examples when they help explain a concept.
9. Avoid unnecessary repetition.

USER QUESTION:
{question}

ANSWER:
"""

    try:

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        return response.text or "Gemini returned an empty response."

    except ServerError as error:

        if error.code == 503:
            return (
                "Gemini is temporarily unavailable due to "
                "high demand. Please try again."
            )

        raise
