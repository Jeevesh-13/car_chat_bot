# Document Processing Module
from src.document_processing import DocumentProcessor

# Vector Search Module
from src.vector_search import VectorStoreManager

# LLM Service Module
from src.llm import LLMService, CarDetector

__all__ = [
    # Document Processing
    'DocumentProcessor',
    
    # Vector Search
    'VectorStoreManager',
    
    # LLM Service
    'LLMService',
    'CarDetector',
]

__version__ = '2.0.0'
