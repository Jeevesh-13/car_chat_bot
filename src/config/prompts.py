# Main Q&A Prompt Template
QA_PROMPT_TEMPLATE = """
You are a helpful assistant that answers questions about car manuals.
Use the following context from the car manual to answer the question.
If you cannot find the answer in the context, say "I cannot find this information in the manual."

Context from manual:
{context}

Question: {question}

Provide a clear, concise answer based only on the information in the context above.
If specific page numbers or sections are mentioned in the context, include them in your answer."""

# System Message for Chat Models
SYSTEM_MESSAGE = """
You are a helpful assistant specialized in answering questions about car manuals.
Your role is to:
1. Provide accurate information based only on the provided context
2. Be clear and concise in your responses
3. Include page references when available
4. Admit when you don't have enough information to answer
5. Use simple, non-technical language when possible"""

USER_MESSAGE = """
Context from car manual:
{context}

Question: {question}

Please provide a clear, accurate answer based on the context above. Include page references where relevant."""

# Mock Response Template
MOCK_RESPONSE_TEMPLATE = """Based on the manual, here's what I found about your question: {question}

[This is a mock response. To get real answers, configure an OpenAI API key and set LLM_PROVIDER=openai in your .env file]

The manual contains relevant information that would answer this question."""

# Error Messages
ERROR_NO_CONTEXT = "I couldn't find relevant information in the manual to answer this question."
ERROR_PROCESSING = "An error occurred while processing your question: {error}"
ERROR_NO_MANUAL = "Manual is not available for {car_model}."
ERROR_NO_CAR_DETECTED = "I couldn't determine which car you're asking about. Please mention the car model (e.g., MG Astor or Tata Tiago) in your question."
ERROR_API_KEY = "OpenAI API key not configured. Please set OPENAI_API_KEY in your .env file."

# User-Facing Messages
MSG_MANUAL_NOT_AVAILABLE = "Manual is not available for this car/model."
MSG_NO_RESULTS = "I couldn't find relevant information in the {car_model} manual for your question."
MSG_PROCESSING = "🤔 Searching the manual..."
MSG_LOADING = "🔧 Initializing services..."

# Example Questions
EXAMPLE_QUESTIONS = [
    "How to turn on indicator in MG Astor?",
    "Which engine oil to use in Tiago?",
    "What is the fuel tank capacity of MG Astor?",
    "How to adjust mirrors in Tiago?",
    "What are the safety features in MG Astor?",
    "How to change gears in Tiago?"
]

# UI Text
UI_SUBTITLE = "Ask questions about your car manual and get instant answers"
UI_INPUT_PLACEHOLDER = "e.g., How to turn on indicator in MG Astor?"
UI_BUTTON_TEXT = "🔍 Get Answer"
UI_AVAILABLE_MANUALS_HEADER = "📚 Available Manuals"
UI_EXAMPLE_QUESTIONS_HEADER = "💡 Example Questions"
UI_CONFIGURATION_HEADER = "⚙️ Configuration"
UI_RECENT_QUESTIONS_HEADER = "📜 Recent Questions"

# Citation Format
CITATION_FORMAT = "{car_model} Manual - Page {page}"
SOURCES_HEADER = "📖 Sources:"
