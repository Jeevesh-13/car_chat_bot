"""
Configuration Package
Contains all configuration, constants, and prompts for the application.
"""

from .constants import *
from .prompts import *
from .settings import *

__all__ = [
    # Constants
    'CHUNK_SIZE',
    'CHUNK_OVERLAP',
    'EMBEDDING_MODEL',
    'VECTOR_STORE_DIR',
    'MANUALS_DIR',
    'TOP_K_RESULTS',
    'DEFAULT_TEMPERATURE',
    
    # Prompts
    'QA_PROMPT_TEMPLATE',
    'SYSTEM_MESSAGE',
    
    # Settings
    'Settings',
    'get_settings',
]
