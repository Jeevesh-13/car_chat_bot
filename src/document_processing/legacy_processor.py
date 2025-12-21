import os
from typing import List, Dict
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config.constants import CHUNK_SIZE, CHUNK_OVERLAP, TEXT_SEPARATORS


class DocumentProcessor:
    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP
    ):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Size of text chunks in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=TEXT_SEPARATORS
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict[str, any]]:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of dictionaries with page text and metadata
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        pages = []
        try:
            reader = PdfReader(pdf_path)
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text.strip():  # Only include pages with text
                    pages.append({
                        "text": text,
                        "page_number": page_num + 1,
                        "source": pdf_path
                    })
            print(f"Total pages: {len(pages)}")
            print(f"First page content: {pages[0].page_content[:100]}")
            print(f"Metadata: {pages[0].metadata}")
        except Exception as e:
            raise Exception(f"Error reading PDF {pdf_path}: {str(e)}")
        
        return pages
    
    def create_chunks(
        self,
        pages: List[Dict[str, any]],
        car_model: str
    ) -> List[Document]:
        """
        Create text chunks from extracted pages.
        
        Args:
            pages: List of page dictionaries from extract_text_from_pdf
            car_model: Name of the car model (for metadata)
            
        Returns:
            List of LangChain Document objects with chunks
        """
        documents = []
        
        for page in pages:
            # Split page text into chunks
            chunks = self.text_splitter.split_text(page["text"])
            
            # Create Document objects with metadata
            for chunk_idx, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "car_model": car_model,
                        "page": page["page_number"],
                        "source": page["source"],
                        "chunk": chunk_idx
                    }
                )
                documents.append(doc)
        
        return documents
    
    def process_manual(
        self,
        pdf_path: str,
        car_model: str
    ) -> List[Document]:
        """
        Process a car manual PDF into chunks.
        
        Args:
            pdf_path: Path to the PDF file
            car_model: Name of the car model
            
        Returns:
            List of Document chunks
        """
        pages = self.extract_text_from_pdf(pdf_path)
        chunks = self.create_chunks(pages, car_model)
        
        return chunks
    
    def get_document_stats(self, documents: List[Document]) -> Dict[str, any]:
        """
        Get statistics about processed documents.
        
        Args:
            documents: List of Document objects
            
        Returns:
            Dictionary with statistics
        """
        if not documents:
            return {
                "total_chunks": 0,
                "total_pages": 0,
                "avg_chunk_size": 0
            }
        
        total_chunks = len(documents)
        unique_pages = len(set(doc.metadata.get("page", 0) for doc in documents))
        avg_chunk_size = sum(len(doc.page_content) for doc in documents) / total_chunks
        
        return {
            "total_chunks": total_chunks,
            "total_pages": unique_pages,
            "avg_chunk_size": round(avg_chunk_size, 2)
        }
