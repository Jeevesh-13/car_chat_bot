import os
from abc import ABC, abstractmethod
from typing import List
from langchain.schema import Document
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.llms import Ollama
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from src.config.constants import (
    DEFAULT_TEMPERATURE,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_OPENAI_MODEL,
    MIN_CHUNKS_FOR_HIGH_CONFIDENCE,
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
    CONFIDENCE_ERROR
)
from src.config.prompts import (
    MOCK_RESPONSE_TEMPLATE,
    SYSTEM_MESSAGE,
    USER_MESSAGE,
    ERROR_PROCESSING
)
from typing import List
    


class MockLLM:
    """Mock LLM for testing without API costs."""
    
    def __call__(self, messages):
        """Make the class callable."""
        return self.invoke(messages)
    
    def invoke(self, input_data, config=None):
        """Generate a mock response compatible with LangChain."""
        # Handle both string and message list inputs
        if isinstance(input_data, str):
            question = input_data
        elif isinstance(input_data, list):
            # Extract question from messages
            question = "the question"
            for msg in input_data:
                if hasattr(msg, 'content'):
                    content = msg.content
                    if "Question:" in content:
                        parts = content.split("Question:")
                        if len(parts) > 1:
                            question = parts[1].strip()
                            break
        else:
            question = str(input_data)
        
        return MOCK_RESPONSE_TEMPLATE.format(question=question)

class LLMService:
    """Service for interacting with Language Models."""
    
    def __init__(
        self,
        provider: str = DEFAULT_LLM_PROVIDER,
        model_name: str = DEFAULT_OPENAI_MODEL,
        temperature: float = DEFAULT_TEMPERATURE
    ):
        """
        Initialize the LLM service.
        
        Args:
            provider: LLM provider ('openai', 'local', 'mock')
            model_name: Name of the model to use
            temperature: Temperature for generation (0.0 = deterministic)
        """
        self.provider = provider
        self.model_name = model_name
        self.temperature = temperature
        self.llm = self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize the LLM based on provider."""
        
        if self.provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key or api_key == "your_openai_api_key_here":
                raise ValueError(
                    "OpenAI API key not configured. "
                    "Please set OPENAI_API_KEY in your .env file."
                )
            
            return ChatOpenAI(
                model_name=self.model_name,
                temperature=self.temperature,
                openai_api_key=api_key
            )
        
        elif self.provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key or api_key == "your_anthropic_api_key_here":
                raise ValueError(
                    "Anthropic API key not configured. "
                    "Please set ANTHROPIC_API_KEY in your .env file."
                )
            
            return ChatAnthropic(
                model=self.model_name,
                temperature=self.temperature,
                anthropic_api_key=api_key
            )
        
        elif self.provider == "google":
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key or api_key == "your_google_api_key_here":
                raise ValueError(
                    "Google API key not configured. "
                    "Please set GOOGLE_API_KEY in your .env file."
                )
            
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key or api_key == "your_google_api_key_here":
                raise ValueError(
                    "Google API key not configured. "
                    "Please set GOOGLE_API_KEY in your .env file."
                )
            
            return ChatGoogleGenerativeAI(
                model=self.model_name,
                temperature=self.temperature,
                google_api_key=api_key
            )
        
        elif self.provider == "ollama":
            api_key = os.getenv("OLLAMA_API_KEY")
            if not api_key or api_key == "your_ollama_api_key_here":
                raise ValueError(
                    "Ollama API key not configured. "
                    "Please set OLLAMA_API_KEY in your .env file."
                )
            
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            
            return Ollama(
                model=self.model_name,
                temperature=self.temperature,
                base_url=base_url
            )
        
        elif self.provider == "mock":
            return MockLLM()
        
        else:
            raise ValueError(
                f"Unknown provider: {self.provider}. "
                f"Supported providers: openai, anthropic, google, ollama, mock"
            )
    
    def create_qa_prompt(self) -> ChatPromptTemplate:
        """
        Create a prompt template for Q&A.
        
        Returns:
            ChatPromptTemplate for question answering
        """
        messages = [
            ("system", SYSTEM_MESSAGE),
            ("user", USER_MESSAGE)
        ]
        return ChatPromptTemplate.from_messages(messages)
    
    def format_documents(self, docs: List[Document]) -> str:
        """
        Format documents into a context string.
        
        Args:
            docs: List of Document objects
            
        Returns:
            Formatted context string
        """
        formatted = []
        for i, doc in enumerate(docs, 1):
            page = doc.metadata.get('page', 'Unknown')
            content = doc.page_content.strip()
            formatted.append(f"[Page {page}]\n{content}")
        
        return "\n\n".join(formatted)
    
    def answer_question(
        self,
        question: str,
        context_docs: List[Document]
    ) -> dict:
        """
        Answer a question using context documents.
        
        Args:
            question: User's question
            context_docs: Relevant document chunks
            
        Returns:
            Dictionary with answer and metadata
        """
        if not context_docs:
            return {
                "answer": "I couldn't find relevant information in the manual to answer this question.",
                "sources": [],
                "confidence": "low"
            }
        
        # Format context
        context = self.format_documents(context_docs)
        print(context)
        
        # Create prompt
        prompt = self.create_qa_prompt()
        
        # Create chain
        chain = (
            {
                "context": lambda x: context,
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        # Generate answer
        try:
            answer = chain.invoke(question)
            
            # Extract sources
            sources = []
            seen_pages = set()
            for doc in context_docs:
                page = doc.metadata.get('page')
                car_model = doc.metadata.get('car_model', 'Unknown')
                if page and page not in seen_pages:
                    sources.append({
                        "page": page,
                        "car_model": car_model
                    })
                    seen_pages.add(page)
            
            # Sort sources by page number
            sources.sort(key=lambda x: x['page'])
            
            return {
                "answer": answer,
                "sources": sources,
                "confidence": CONFIDENCE_HIGH if len(context_docs) >= MIN_CHUNKS_FOR_HIGH_CONFIDENCE else CONFIDENCE_MEDIUM
            }
        
        except Exception as e:
            return {
                "answer": ERROR_PROCESSING.format(error=str(e)),
                "sources": [],
                "confidence": CONFIDENCE_ERROR
            }
    
    def get_provider_info(self) -> dict:
        """
        Get information about the current LLM provider.
        
        Returns:
            Dictionary with provider information
        """
        return {
            "provider": self.provider,
            "model": self.model_name,
            "temperature": self.temperature
        }
