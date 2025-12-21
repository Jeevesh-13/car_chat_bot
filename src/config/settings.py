import os
from typing import Optional
from dotenv import load_dotenv
load_dotenv()


class Settings:
    def __init__(self):
        self.llm_provider: str = os.getenv("LLM_PROVIDER", "mock")
        
        # OpenAI Configuration
        self.openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
        self.openai_model: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
        
        # Anthropic Configuration
        self.anthropic_api_key: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
        self.anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-3-sonnet-20240229")
        
        # Google Configuration
        self.google_api_key: Optional[str] = os.getenv("GOOGLE_API_KEY")
        self.google_model: str = os.getenv("GOOGLE_MODEL", "gemini-pro")
        
        # Ollama Configuration
        self.ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.ollama_model: str = os.getenv("OLLAMA_MODEL", "llama2")
        
        # Embedding Configuration
        self.embedding_model: str = os.getenv(
            "EMBEDDING_MODEL", 
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Path Configuration
        self.vector_store_dir: str = os.getenv("VECTOR_STORE_DIR", "data/vector_stores")
        self.manuals_dir: str = os.getenv("MANUALS_DIR", "data/manuals")
        
        # Processing Configuration
        self.chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
        self.chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
        
        # Search Configuration
        self.top_k_results: int = int(os.getenv("TOP_K_RESULTS", "4"))
        
        # LLM Configuration
        self.temperature: float = float(os.getenv("TEMPERATURE", "0.0"))
        
        # Debug Mode
        self.debug: bool = os.getenv("DEBUG", "false").lower() == "true"
    
    def validate(self) -> bool:
        """
        Validate settings.
        
        Returns:
            True if settings are valid, False otherwise
        """
        # Validate API keys based on provider
        if self.llm_provider == "openai":
            if not self.openai_api_key or self.openai_api_key == "your_openai_api_key_here":
                return False
        elif self.llm_provider == "anthropic":
            if not self.anthropic_api_key or self.anthropic_api_key == "your_anthropic_api_key_here":
                return False
        elif self.llm_provider == "google":
            if not self.google_api_key or self.google_api_key == "your_google_api_key_here":
                return False
        elif self.llm_provider == "ollama":
            # Ollama doesn't require API key, just validate base URL
            if not self.ollama_base_url:
                return False
        
        if self.chunk_size <= 0 or self.chunk_overlap < 0:
            return False
        
        if self.chunk_overlap >= self.chunk_size:
            return False
        
        if self.top_k_results <= 0:
            return False
        
        if not (0.0 <= self.temperature <= 2.0):
            return False
        
        return True
    
    def get_llm_config(self) -> dict:
        """
        Get LLM configuration based on provider.
        
        Returns:
            Dictionary with LLM configuration
        """
        base_config = {
            "provider": self.llm_provider,
            "temperature": self.temperature
        }
        
        if self.llm_provider == "openai":
            base_config.update({
                "model": self.openai_model,
                "api_key": self.openai_api_key
            })
        elif self.llm_provider == "anthropic":
            base_config.update({
                "model": self.anthropic_model,
                "api_key": self.anthropic_api_key
            })
        elif self.llm_provider == "google":
            base_config.update({
                "model": self.google_model,
                "api_key": self.google_api_key
            })
        elif self.llm_provider == "ollama":
            base_config.update({
                "model": self.ollama_model,
                "base_url": self.ollama_base_url
            })
        else:  # mock
            base_config.update({
                "model": "mock"
            })
        
        return base_config
    
    def get_embedding_config(self) -> dict:
        """
        Get embedding configuration.
        
        Returns:
            Dictionary with embedding configuration
        """
        return {
            "model": self.embedding_model,
            "device": "cpu",
            "normalize": True
        }
    
    def get_processing_config(self) -> dict:
        """
        Get document processing configuration.
        
        Returns:
            Dictionary with processing configuration
        """
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap
        }
    
    def __repr__(self) -> str:
        """String representation of settings."""
        return (
            f"Settings(llm_provider='{self.llm_provider}', "
            f"openai_model='{self.openai_model}', "
            f"embedding_model='{self.embedding_model}', "
            f"chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap})"
        )


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """
    Get or create global settings instance.
    
    Returns:
        Settings instance
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """
    Reload settings from environment.
    
    Returns:
        New Settings instance
    """
    global _settings
    load_dotenv(override=True)
    _settings = Settings()
    return _settings
