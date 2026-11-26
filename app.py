
import streamlit as st
import tempfile
import os

from pdf_processor import extract_text_from_pdf
from text_chunker import chunk_pages
from embeddings import generate_embeddings
from vector_store import create_vector_store
from rag_pipeline import (
    answer_question,
    generate_career_guidance,
    generate_general_response
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DocuQuery",
    page_icon="📄",
    layout="wide"
)
# Initialize separate chat histories for each mode
if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {
        "PDF Document Q&A": [],
        "Career Guidance": [],
        "General AI Chat": []
    }

# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------

defaults = {
    "chunks": None,
    "index": None,
    "messages": [],
    "document_name": None,
    "total_pages": 0,
    "resume_text": None,
    "active_mode": "PDF Document Q&A"
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value
 

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("📄 DocuQuery")
    st.caption("Your intelligent AI assistant")

    st.divider()

    # MODE SELECTION

    st.subheader("Choose Assistant Mode")

    modes = [
        "PDF Document Q&A",
        "Career Guidance",
        "General AI Chat"
    ]

    selected_mode = st.radio(
        "Select a mode",
        modes,
        index=modes.index(st.session_state.active_mode),
        key="active_mode"
    )

    # Get conversation history for the selected mode
    chat_history = st.session_state.chat_histories[selected_mode]

    st.divider()

    # DOCUMENT UPLOAD

    st.subheader("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    process_button = st.button(
        "Process Document",
        disabled=uploaded_file is None,
        use_container_width=True
    )

    if process_button:

        temporary_path = None

        try:

            with st.spinner("Processing your document..."):

                # Save uploaded PDF temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temporary_file:

                    temporary_file.write(uploaded_file.getvalue())
                    temporary_path = temporary_file.name

                # STEP 1: Extract PDF text
                pages = extract_text_from_pdf(temporary_path)

                if not pages:
                    raise ValueError(
                        "No readable text found in the PDF."
                    )

                # STEP 2: Create text chunks
                chunks = chunk_pages(
                    pages,
                    chunk_size=1000,
                    overlap=150
                )

                if not chunks:
                    raise ValueError(
                        "No text chunks could be created."
                    )

                # STEP 3: Generate embeddings
                texts = [
                    chunk["text"] for chunk in chunks
                ]

                embeddings = generate_embeddings(texts)

                # STEP 4: Create FAISS index
                index = create_vector_store(embeddings)

                # Store processed document
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.document_name = uploaded_file.name
                st.session_state.total_pages = len(pages)
                
                # Store complete extracted resume text for career guidance
                st.session_state.resume_text = "\n\n".join(
                    page["text"] for page in pages
                )


                chat_history = []

            st.success("Document processed successfully!")

        except Exception as error:

            st.error(f"Document processing failed: {error}")

        finally:

            if temporary_path and os.path.exists(temporary_path):
                os.remove(temporary_path)

    st.divider()

    # DOCUMENT INFORMATION

    if st.session_state.index is not None:

        st.subheader("Document Information")

        st.write(f"📄 **File:** {st.session_state.document_name}")
        st.write(f"📑 **Pages:** {st.session_state.total_pages}")
        st.write(f"🔹 **Chunks:** {len(st.session_state.chunks)}")
        st.write(f"🔢 **Vectors:** {st.session_state.index.ntotal}")

    # CLEAR DOCUMENT AND CHAT

    if st.button(
        "Clear Document & Chat",
        use_container_width=True
    ):

        st.session_state.chunks = None
        st.session_state.index = None
        chat_history = []
        st.session_state.document_name = None
        st.session_state.total_pages = 0
        st.session_state.resume_text = None     
        st.rerun()


# --------------------------------------------------
# MAIN INTERFACE
# --------------------------------------------------

st.title("DocuQuery")

st.divider()


# ==================================================
# MODE 1: PDF DOCUMENT Q&A
# ==================================================

if st.session_state.active_mode == "PDF Document Q&A":

    st.caption("Ask questions about your uploaded PDF documents.")

    if st.session_state.index is None:

        st.info(
            "Upload a PDF from the sidebar and click "
            "'Process Document' to get started."
        )

        st.markdown(
            """
            ### What can DocuQuery do?

            - Extract text from PDF documents.
            - Split documents into smaller chunks.
            - Generate semantic embeddings.
            - Retrieve relevant information using FAISS.
            - Generate answers using Google's Gemini API.
            - Display retrieved sources and page references.
            """
        )

    else:

        # DISPLAY CHAT HISTORY

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message["role"] == "assistant":

                    sources = message.get("sources", [])

                    if sources:

                        with st.expander(
                            f"📚 View Retrieved Sources ({len(sources)})"
                        ):

                            for source in sources:

                                st.markdown(
                                    f"**Page {source['page_number']} "
                                    f"| Chunk {source['chunk_id']}**"
                                )

                                st.caption(
                                    "Similarity Score: "
                                    f"{source['similarity_score']:.4f}"
                                )

                                st.text(source["text"])
                                st.divider()

        # USER QUESTION

        question = st.chat_input(
            "Ask a question about your document..."
        )

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching document and generating answer..."
                ):

                    try:

                        result = answer_question(
                            question,
                            st.session_state.chunks,
                            st.session_state.index
                        )

                        response = result["answer"]
                        sources = result["sources"]

                    except Exception as error:

                        response = (
                            f"An error occurred while generating "
                            f"the answer: {error}"
                        )

                        sources = []

                st.markdown(response)

                if sources:

                    with st.expander(
                        f"📚 View Retrieved Sources ({len(sources)})"
                    ):

                        for source in sources:

                            st.markdown(
                                f"**Page {source['page_number']} "
                                f"| Chunk {source['chunk_id']}**"
                            )

                            st.caption(
                                "Similarity Score: "
                                f"{source['similarity_score']:.4f}"
                            )

                            st.text(source["text"])
                            st.divider()

            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "sources": sources
            })


# ==================================================
# MODE 2: CAREER GUIDANCE
# ==================================================

elif st.session_state.active_mode == "Career Guidance":

    st.caption("Get AI-powered career recommendations.")

    if not st.session_state.resume_text:

        st.warning(
            "Please upload and process a resume first "
            "using the sidebar."
        )

    else:

        # Display previous conversation
        for message in st.session_state.messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Career guidance question
        question = st.chat_input(
            "Ask for career advice, job roles or skill recommendations..."
        )

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("Analysing resume and generating advice..."):

                    try:

                        response = generate_career_guidance(
                            question,
                            st.session_state.resume_text
                        )

                    except Exception as error:

                        response = f"An error occurred: {error}"

                st.markdown(response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })


# ==================================================
# MODE 3: GENERAL AI CHAT
# ==================================================

elif st.session_state.active_mode == "General AI Chat":

    st.caption("Ask questions about any topic.")

    # Display previous conversation
    for message in chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Get user input
    question = st.chat_input("Ask me anything...")

    if question:

        # Save and display user message
        chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):
                try:
                    response = generate_general_response(question)

                except Exception as error:
                    response = f"An error occurred: {error}"

            st.markdown(response)

        # Save assistant response
        chat_history.append({
            "role": "assistant",
            "content": response
        })

