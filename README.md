
# DocuQuery - AI-Powered Document Assistant

DocuQuery is an AI-powered application built using Python and Streamlit. It allows users to interact with PDF documents, receive career guidance based on their resumes, and ask general questions using Google's Gemini AI.

# DocuQuery

🚀 **Live Demo:** https://docuquery-i4nudfljclex8vsy92sj9a.streamlit.app/

An AI-powered document question-answering application built using
Python, Streamlit, Gemini API, Sentence Transformers, and FAISS.

## Features

### 1. PDF Document Q&A
- Upload and process PDF documents.
- Extract text from PDF files.
- Split extracted text into smaller chunks.
- Generate embeddings using Sentence Transformers.
- Store and retrieve relevant chunks using FAISS.
- Generate context-aware answers using Gemini.

### 2. Career Guidance
- Analyze uploaded resumes.
- Identify technical skills and qualifications.
- Provide career recommendations.
- Suggest suitable entry-level job roles.
- Identify skills that need improvement.

### 3. General AI Chat
- Ask questions on different topics.
- Receive AI-generated responses using Gemini.
- Chat without uploading a PDF.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM | Google Gemini |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| PDF Processing | PyMuPDF |
| Environment Management | python-dotenv |

## Project Structure

```text
DocuQuery/
│
├── app/
│   ├── app.py
│   ├── rag_pipeline.py
│   ├── embeddings.py
│   ├── pdf_processor.py
│   ├── text_chunker.py
│   └── vector_store.py
│
├── tests/
│   ├── test_chunker.py
│   ├── test_embeddings.py
│   ├── test_gemini.py
│   ├── test_pdf.py
│   ├── test_rag_pipeline.py
│   └── test_vector_store.py
│
├── requirements.txt
├── README.md
├── .gitignore
└── .env
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/pavangavidi04-arch/DocuQuery.git
cd DocuQuery
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```powershell
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install streamlit python-dotenv google-genai sentence-transformers faiss-cpu pymupdf
```

### 5. Configure Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never upload your `.env` file or expose your API key.

### 6. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## Architecture

PDF Document Q&A follows a Retrieval-Augmented Generation (RAG) approach:

1. PDF text extraction using PyMuPDF.
2. Text chunking with overlap.
3. Embedding generation using Sentence Transformers.
4. Vector storage and similarity search using FAISS.
5. Context retrieval.
6. Answer generation using Google Gemini.

## Project Status

**Currently Under Development**

DocuQuery currently supports PDF-based question answering, resume-based career guidance, and general AI chat.

Further improvements are planned for conversational memory, response quality, and application deployment.

## Author

G Pavan Kumar |
pavangavidi04@gmail.com
