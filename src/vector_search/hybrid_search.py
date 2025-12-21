import os
import pickle
from typing import List, Optional, Dict, Tuple
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from src.config.constants import (
    EMBEDDING_MODEL, 
    EMBEDDING_DEVICE, 
    NORMALIZE_EMBEDDINGS, 
    VECTOR_STORE_DIR
)


class HybridSearchManager:
    def __init__(
        self,
        embedding_model: str = EMBEDDING_MODEL,
        store_dir: str = VECTOR_STORE_DIR
    ):
        """
        Initialize hybrid search manager.
        
        Args:
            embedding_model: Name of the embedding model
            store_dir: Directory to store vector stores and BM25 indices
        """
        self.embedding_model = embedding_model
        self.store_dir = store_dir
        self.embeddings = None
        self.vector_stores = {}  # Cache for vector stores
        self.bm25_indices = {}   # Cache for BM25 indices
        
        self.BM25Okapi = BM25Okapi
    
    def _get_embeddings(self):
        """Get or create embeddings model."""
        if self.embeddings is None:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                model_kwargs={'device': EMBEDDING_DEVICE},
                encode_kwargs={'normalize_embeddings': NORMALIZE_EMBEDDINGS}
            )
        return self.embeddings
    
    def create_hybrid_index(
        self,
        documents: List[Document],
        car_model: str
    ) -> Tuple[FAISS, 'BM25Okapi']:
        """
        Create both FAISS and BM25 indices.
        
        Args:
            documents: List of documents
            car_model: Car model identifier
            
        Returns:
            Tuple of (FAISS vector store, BM25 index)
        """
        print(f"Creating hybrid index for {car_model}...")
        
        # Create FAISS vector store
        embeddings = self._get_embeddings()
        vector_store = FAISS.from_documents(documents, embeddings)
        self.vector_stores[car_model] = vector_store
        
        # Create BM25 index
        tokenized_docs = [doc.page_content.lower().split() for doc in documents]
        bm25_index = self.BM25Okapi(tokenized_docs)
        self.bm25_indices[car_model] = {
            'index': bm25_index,
            'documents': documents
        }
        
        print(f"✓ Created FAISS index with {len(documents)} documents")
        print(f"✓ Created BM25 index with {len(documents)} documents")
        
        return vector_store, bm25_index
    
    def save_hybrid_index(
        self,
        car_model: str,
        vector_store: FAISS,
        bm25_index: 'BM25Okapi',
        documents: List[Document]
    ):
        """
        Save both FAISS and BM25 indices to disk.
        
        Args:
            car_model: Car model identifier
            vector_store: FAISS vector store
            bm25_index: BM25 index
            documents: Original documents (needed for BM25)
        """
        store_path = os.path.join(self.store_dir, car_model)
        os.makedirs(store_path, exist_ok=True)
        
        # Save FAISS index
        vector_store.save_local(store_path)
        print(f"✓ Saved FAISS index to {store_path}")
        
        # Save BM25 index and documents
        bm25_path = os.path.join(store_path, "bm25_index.pkl")
        docs_path = os.path.join(store_path, "documents.pkl")
        
        with open(bm25_path, 'wb') as f:
            pickle.dump(bm25_index, f)
        
        with open(docs_path, 'wb') as f:
            pickle.dump(documents, f)
        
        print(f"✓ Saved BM25 index to {bm25_path}")
    
    def load_hybrid_index(
        self,
        car_model: str
    ) -> Tuple[Optional[FAISS], Optional['BM25Okapi'], Optional[List[Document]]]:
        """
        Load both FAISS and BM25 indices from disk.
        
        Args:
            car_model: Car model identifier
            
        Returns:
            Tuple of (FAISS vector store, BM25 index, documents)
        """
        # Check cache first
        if car_model in self.vector_stores and car_model in self.bm25_indices:
            return (
                self.vector_stores[car_model],
                self.bm25_indices[car_model]['index'],
                self.bm25_indices[car_model]['documents']
            )
        
        store_path = os.path.join(self.store_dir, car_model)
        
        if not os.path.exists(store_path):
            return None, None, None
        
        # Load FAISS index
        embeddings = self._get_embeddings()
        try:
            vector_store = FAISS.load_local(
                store_path,
                embeddings,
                allow_dangerous_deserialization=True
            )
        except TypeError:
            # Fallback for newer versions
            vector_store = FAISS.load_local(store_path, embeddings)
        
        # Load BM25 index and documents
        bm25_path = os.path.join(store_path, "bm25_index.pkl")
        docs_path = os.path.join(store_path, "documents.pkl")
        
        bm25_index = None
        documents = None
        
        if os.path.exists(bm25_path) and os.path.exists(docs_path):
            with open(bm25_path, 'rb') as f:
                bm25_index = pickle.load(f)
            
            with open(docs_path, 'rb') as f:
                documents = pickle.load(f)
        
        # Cache the indices
        self.vector_stores[car_model] = vector_store
        if bm25_index and documents:
            self.bm25_indices[car_model] = {
                'index': bm25_index,
                'documents': documents
            }
        
        return vector_store, bm25_index, documents
    
    def hybrid_search(
        self,
        car_model: str,
        query: str,
        k: int = 4,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3
    ) -> List[Document]:
        """
        Perform hybrid search combining semantic and keyword search.
        
        Args:
            car_model: Car model identifier
            query: Search query
            k: Number of results to return
            semantic_weight: Weight for semantic search (0-1)
            keyword_weight: Weight for keyword search (0-1)
            
        Returns:
            List of top-k documents
        """
        # Load indices
        vector_store, bm25_index, documents = self.load_hybrid_index(car_model)
        
        if vector_store is None:
            return []
        
        # Semantic search with FAISS
        semantic_results = vector_store.similarity_search_with_score(query, k=k*2)
        
        # Keyword search with BM25 (if available)
        keyword_results = []
        if bm25_index and documents:
            tokenized_query = query.lower().split()
            bm25_scores = bm25_index.get_scores(tokenized_query)
            
            # Get top k*2 results
            top_indices = sorted(
                range(len(bm25_scores)),
                key=lambda i: bm25_scores[i],
                reverse=True
            )[:k*2]
            
            keyword_results = [
                (documents[i], bm25_scores[i])
                for i in top_indices
            ]
        
        # Combine results using weighted scoring
        combined_scores = {}
        
        # Add semantic scores (normalize by inverting distance)
        max_semantic_distance = max([score for _, score in semantic_results]) if semantic_results else 1.0
        for doc, distance in semantic_results:
            # Convert distance to similarity (lower distance = higher similarity)
            similarity = 1.0 - (distance / (max_semantic_distance + 1e-6))
            doc_key = doc.page_content[:100]  # Use first 100 chars as key
            combined_scores[doc_key] = {
                'doc': doc,
                'score': semantic_weight * similarity
            }
        
        # Add keyword scores (normalize)
        if keyword_results:
            max_keyword_score = max([score for _, score in keyword_results])
            for doc, score in keyword_results:
                normalized_score = score / (max_keyword_score + 1e-6)
                doc_key = doc.page_content[:100]
                
                if doc_key in combined_scores:
                    combined_scores[doc_key]['score'] += keyword_weight * normalized_score
                else:
                    combined_scores[doc_key] = {
                        'doc': doc,
                        'score': keyword_weight * normalized_score
                    }
        
        # Sort by combined score and return top k
        sorted_results = sorted(
            combined_scores.values(),
            key=lambda x: x['score'],
            reverse=True
        )[:k]
        
        return [item['doc'] for item in sorted_results]
    
    def is_index_available(self, car_model: str) -> bool:
        """Check if hybrid index exists for a car model."""
        store_path = os.path.join(self.store_dir, car_model)
        return os.path.exists(store_path)
    
    def get_index_stats(self, car_model: str) -> Optional[Dict]:
        """Get statistics about the hybrid index."""
        vector_store, bm25_index, documents = self.load_hybrid_index(car_model)
        
        if vector_store is None:
            return None
        
        # Count documents
        doc_count = len(documents) if documents else 0
        
        # Extract topics if available
        topics = set()
        if documents:
            for doc in documents:
                topic = doc.metadata.get('topic')
                if topic:
                    topics.add(topic)
        
        return {
            'car_model': car_model,
            'document_count': doc_count,
            'unique_topics': len(topics),
            'embedding_dimension': vector_store.index.d,
            'has_bm25': bm25_index is not None,
            'has_faiss': vector_store is not None
        }


# Backward compatibility wrapper
class VectorStoreManager(HybridSearchManager):
    """Wrapper for backward compatibility."""
    
    def create_vector_store(self, documents: List[Document], car_model: str) -> FAISS:
        """Create hybrid index and return FAISS store."""
        vector_store, bm25_index = self.create_hybrid_index(documents, car_model)
        return vector_store
    
    def save_vector_store(self, car_model: str):
        """Save hybrid index."""
        print(self.vector_stores)
        if car_model in self.vector_stores:
            vector_store = self.vector_stores[car_model]
            bm25_data = self.bm25_indices.get(car_model, {})
            bm25_index = bm25_data.get('index')
            documents = bm25_data.get('documents')
            
            if bm25_index and documents:
                self.save_hybrid_index(car_model, vector_store, bm25_index, documents)
    
    def load_vector_store(self, car_model: str) -> Optional[FAISS]:
        """Load hybrid index and return FAISS store."""
        vector_store, _, _ = self.load_hybrid_index(car_model)
        return vector_store
    
    def search(self, car_model: str, query: str, k: int = 4) -> List[Document]:
        """Perform hybrid search."""
        return self.hybrid_search(car_model, query, k)
    
    def is_store_available(self, car_model: str) -> bool:
        """Check if index is available."""
        return self.is_index_available(car_model)
    
    def get_store_stats(self, car_model: str) -> Optional[Dict]:
        """Get statistics about the hybrid index."""
        return self.get_index_stats(car_model)
