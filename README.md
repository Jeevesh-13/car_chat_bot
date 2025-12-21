# Car Manual Q&A Application

A sophisticated web application that allows users to ask questions about car manuals using natural language processing and vector search.

## Features

- 🚗 **Multi-Manual Support**: Currently supports MG Astor and Tata Tiago manuals
- 🔍 **Intelligent Search**: Uses FAISS vector store for semantic search
- 🤖 **Flexible LLM Integration**: Supports OpenAI, local models, and mock mode
- 📱 **Modern UI**: Clean, responsive Streamlit interface
- 📊 **Citation Support**: Shows source pages for answers
- ⚡ **Fast Processing**: Efficient document chunking and retrieval

## Design Considerations

This application addresses three key design considerations:

### 1. **Input Processing**
- ✅ **Text Extraction**: Page-by-page PDF parsing with pypdf
- ✅ **Chunking Strategy**: 1000 chars with 200 char overlap
- ✅ **Metadata Preservation**: Page numbers, car model, source tracking
- ✅ **Future-Ready**: Architecture supports table extraction

### 2. **Output Structure**
- ✅ **Structured Responses**: Consistent JSON format with status codes
- ✅ **Citation System**: Page-level attribution for all answers
- ✅ **Error Handling**: 5 distinct states (success, no_model, no_manual, no_results, error)
- ✅ **Confidence Scoring**: Quality indicators based on retrieval results

### 3. **Scalability**
- ✅ **Storage**: FAISS vector stores, ~5MB per manual
- ✅ **Processing**: Batch processing, ready for parallel execution
- ✅ **Search**: Lazy loading, caching, sub-linear search time
- ✅ **Growth Path**: Current: 50 manuals → Future: 500+ manuals
---

## Architecture

### 1. Input Processing
- **PDF Parsing**: Extracts text from PDF manuals using PyPDF2
- **Text Chunking**: Splits documents into manageable chunks (1000 chars with 200 char overlap)
- **Metadata Storage**: Preserves source information (car model, page numbers)

### 2. Vector Store & BM25
- **Embeddings**: Uses sentence-transformers for text embeddings
- **FAISS Index**: Efficient similarity search with FAISS
- **BM25 Index**: Fast text-based search
- **Persistence**: Saves processed manuals to disk for quick loading

### 3. LLM Integration
- **Multiple Providers**: 
  - OpenAI (GPT-3.5/GPT-4) for production
  - Mock mode for testing without API costs
  - Extensible for local models (Ollama, etc.)
- **Context-Aware**: Retrieves relevant chunks before answering

### 4. Output
- **Structured Responses**: Clear answer with citations
- **Source Attribution**: Shows which manual pages were used
- **Error Handling**: Graceful handling of missing manuals or unclear queries

## Installation

### Prerequisites
- Python 3.6 or above
- pip package manager

### Setup Instructions

1. **Clone/Extract the repository**
   ```bash
   cd car_chat_bot
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   
   setup environment variables in .env file

5. **Process the manuals** (first-time setup)
   ```bash
   python scripts/process_manuals.py
   ```
   This will create vector embeddings for the manuals (takes 1-2 minutes).

6. **Run the application**
   ```bash
   streamlit run app.py
   ```

7. **Access the application**
   Open your browser to `http://localhost:8501`

## Usage

### Example Questions

**MG Astor:**
- "How to turn on indicator in MG Astor?"
- "What is the engine capacity of MG Astor?"
- "How to adjust the mirrors in MG Astor?"

**Tata Tiago:**
- "Which engine oil to use in Tiago?"
- "What is the fuel tank capacity of Tiago?"
- "How to change gears in Tiago?"

### Response Format

The application provides:
1. **Direct Answer**: Clear, concise answer to your question
2. **Citations**: Source pages from the manual
3. **Confidence**: Indicates if the manual is available

## Design Considerations

### Scalability

1. **Storage**
   - Vector stores are persisted to disk
   - Incremental updates supported
   - Can scale to 100+ manuals with current architecture

2. **Processing**
   - Batch processing for initial setup
   - Lazy loading of vector stores
   - Configurable chunk sizes for memory optimization

3. **Search Optimization**
   - FAISS enables sub-linear search time
   - Top-k retrieval (default: 4 chunks)
   - Relevance scoring for answer quality

