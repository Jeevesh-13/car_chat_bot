import os
if os.getenv("VECTOR_SEARCH") == "hybrid":
    from src.vector_search.hybrid_search import VectorStoreManager
else:
    from src.vector_search.vector_store import VectorStoreManager

__all__ = [
    'VectorStoreManager'
]
