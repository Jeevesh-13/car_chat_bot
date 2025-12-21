import os
from typing import List, Optional, Dict
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from src.config.constants import (
    EMBEDDING_MODEL, 
    EMBEDDING_DEVICE, 
    NORMALIZE_EMBEDDINGS, 
    VECTOR_STORE_DIR
)


class VectorStoreManager:
    def __init__(
        self,
        embedding_model: str = EMBEDDING_MODEL,
        store_dir: str = VECTOR_STORE_DIR
    ):
        """
        Initialize the vector store manager.
        
        Args:
            embedding_model: Name of the sentence-transformers model
            store_dir: Directory to store FAISS indices
        """
        self.embedding_model = embedding_model
        self.store_dir = store_dir
        self.embeddings = None
        self.vector_stores = {}
        os.makedirs(store_dir, exist_ok=True)
    
    def _get_embeddings(self):
        """Get or create embeddings model."""
        if self.embeddings is None:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                model_kwargs={'device': EMBEDDING_DEVICE},
                encode_kwargs={'normalize_embeddings': NORMALIZE_EMBEDDINGS}
            )
        return self.embeddings
    
    def create_vector_store(
        self,
        documents: List[Document],
        car_model: str
    ) -> FAISS:
        """
        Create a FAISS vector store from documents.
        
        Args:
            documents: List of Document objects
            car_model: Car model identifier (e.g., 'mg_astor')
            
        Returns:
            FAISS vector store
        """
        if not documents:
            raise ValueError("No documents provided")
        
        embeddings = self._get_embeddings()
        
        vector_store = FAISS.from_documents(
            documents=documents,
            embedding=embeddings
        )
        
        self.vector_stores[car_model] = vector_store
        
        return vector_store
    
    def save_vector_store(self, car_model: str) -> None:
        """
        Save a vector store to disk.
        
        Args:
            car_model: Car model identifier
        """
        if car_model not in self.vector_stores:
            raise ValueError(f"Vector store for {car_model} not found in memory")
        
        store_path = os.path.join(self.store_dir, car_model)
        
        self.vector_stores[car_model].save_local(store_path)
        
        print(f"✓ Saved vector store for {car_model} to {store_path}")
    
    def load_vector_store(self, car_model: str) -> Optional[FAISS]:
        """
        Load a vector store from disk.
        
        Args:
            car_model: Car model identifier
            
        Returns:
            FAISS vector store or None if not found
        """
        # Check if already in memory
        if car_model in self.vector_stores:
            return self.vector_stores[car_model]
        
        store_path = os.path.join(self.store_dir, car_model)
        
        # Check if store exists on disk
        if not os.path.exists(store_path):
            return None
        
        try:
            embeddings = self._get_embeddings()
            
            # Load FAISS index
            try:
                # Try with allow_dangerous_deserialization (older versions)
                vector_store = FAISS.load_local(
                    store_path,
                    embeddings,
                    allow_dangerous_deserialization=True
                )
            except TypeError:
                # Fallback for newer versions that don't have this parameter
                vector_store = FAISS.load_local(
                    store_path,
                    embeddings
                )
            
            # Cache in memory
            self.vector_stores[car_model] = vector_store
            
            return vector_store
        except Exception as e:
            print(f"Error loading vector store for {car_model}: {str(e)}")
            return None
    
    def search(
        self,
        car_model: str,
        query: str,
        k: int = 5
    ) -> List[Document]:
        """
        Search for relevant documents.
        
        Args:
            car_model: Car model identifier
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant Document objects
        """
        # Load vector store if not in memory
        vector_store = self.load_vector_store(car_model)
        
        if vector_store is None:
            raise ValueError(f"Vector store for {car_model} not found")
        
        # Perform similarity search
        results = vector_store.similarity_search(query, k=k)
        
        return results
    
    def search_with_scores(
        self,
        car_model: str,
        query: str,
        k: int = 5
    ) -> List[tuple]:
        """
        Search for relevant documents with similarity scores.
        
        Args:
            car_model: Car model identifier
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (Document, score) tuples
        """
        # Load vector store if not in memory
        vector_store = self.load_vector_store(car_model)
        
        if vector_store is None:
            raise ValueError(f"Vector store for {car_model} not found")
        
        # Perform similarity search with scores
        results = vector_store.similarity_search_with_score(query, k=k)
        
        return results
    
    def is_store_available(self, car_model: str) -> bool:
        """
        Check if a vector store is available.
        
        Args:
            car_model: Car model identifier
            
        Returns:
            True if store exists, False otherwise
        """
        # Check memory
        if car_model in self.vector_stores:
            return True
        
        # Check disk
        store_path = os.path.join(self.store_dir, car_model)
        return os.path.exists(store_path)
    
    def get_store_stats(self, car_model: str) -> Optional[Dict]:
        """
        Get statistics about a vector store.
        
        Args:
            car_model: Car model identifier
            
        Returns:
            Dictionary with statistics or None
        """
        vector_store = self.load_vector_store(car_model)
        
        if vector_store is None:
            return None
        
        # Get document count
        doc_count = vector_store.index.ntotal
        
        return {
            "car_model": car_model,
            "document_count": doc_count,
            "embedding_dimension": vector_store.index.d
        }
