# Document Processing Constants
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TEXT_SEPARATORS = ["\n\n", "\n", " ", ""]

# Embedding and Vector Store Constants
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"
NORMALIZE_EMBEDDINGS = True
VECTOR_STORE_DIR = "src/data/vector_stores"
MANUALS_DIR = "src/data/manuals"
RERANKER_FLAG = True
RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"

# Search Constants
TOP_K_RESULTS = 5
MIN_SIMILARITY_SCORE = 0.5

# LLM Constants
DEFAULT_TEMPERATURE = 0.0
DEFAULT_LLM_PROVIDER = "mock"

# LLM Provider Names
PROVIDER_OPENAI = "openai"
PROVIDER_ANTHROPIC = "anthropic"
PROVIDER_GOOGLE = "google"
PROVIDER_OLLAMA = "ollama"
PROVIDER_MOCK = "mock"

# Default Models for Each Provider
DEFAULT_OPENAI_MODEL = "gpt-3.5-turbo"
DEFAULT_ANTHROPIC_MODEL = "claude-3-sonnet-20240229"
DEFAULT_GOOGLE_MODEL = "gemini-pro"
DEFAULT_OLLAMA_MODEL = "llama2"

# Available Models by Provider
OPENAI_MODELS = [
    "gpt-4",
    "gpt-4-turbo-preview",
    "gpt-3.5-turbo",
    "gpt-3.5-turbo-16k"
]

ANTHROPIC_MODELS = [
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "claude-3-haiku-20240307",
    "claude-2.1",
    "claude-2.0"
]

GOOGLE_MODELS = [
    "gemini-pro",
    "gemini-pro-vision"
]

OLLAMA_MODELS = [
    "llama2",
    "mistral",
    "codellama",
    "neural-chat",
    "starling-lm"
]

# UI Constants
APP_TITLE = "Car Manual Q&A Assistant"
APP_ICON = "🚗"
PAGE_LAYOUT = "wide"
SIDEBAR_STATE = "expanded"

# Query Processing Constants
MIN_CHUNKS_FOR_HIGH_CONFIDENCE = 2
MIN_CHUNKS_FOR_MEDIUM_CONFIDENCE = 1

# File Extensions
PDF_EXTENSION = ".pdf"

# Status Messages
STATUS_SUCCESS = "success"
STATUS_NO_MODEL = "no_model"
STATUS_NO_MANUAL = "no_manual"
STATUS_NO_RESULTS = "no_results"
STATUS_ERROR = "error"

# Confidence Levels
CONFIDENCE_HIGH = "high"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_LOW = "low"
CONFIDENCE_ERROR = "error"

# Processing Constants
PROCESSING_BATCH_SIZE = 100
MAX_RETRIES = 3
RETRY_DELAY = 1  # seconds
