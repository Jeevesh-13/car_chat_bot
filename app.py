import os
import streamlit as st
from dotenv import load_dotenv
from src.llm import CarDetector, LLMService
from src.vector_search import VectorStoreManager
from src.config.constants import (
    APP_TITLE, APP_ICON, PAGE_LAYOUT, SIDEBAR_STATE,
    TOP_K_RESULTS, STATUS_SUCCESS, STATUS_NO_MODEL,
    STATUS_NO_MANUAL, STATUS_NO_RESULTS, STATUS_ERROR
)
from src.config.prompts import (
    EXAMPLE_QUESTIONS, UI_SUBTITLE, UI_INPUT_PLACEHOLDER,
    UI_BUTTON_TEXT, UI_AVAILABLE_MANUALS_HEADER,
    UI_EXAMPLE_QUESTIONS_HEADER, UI_CONFIGURATION_HEADER,
    UI_RECENT_QUESTIONS_HEADER, ERROR_NO_CAR_DETECTED,
    MSG_MANUAL_NOT_AVAILABLE, MSG_NO_RESULTS, MSG_PROCESSING,
    MSG_LOADING, CITATION_FORMAT, SOURCES_HEADER
)
from src.config.settings import get_settings

load_dotenv()
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=PAGE_LAYOUT,
    initial_sidebar_state=SIDEBAR_STATE
)

st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main container */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
    }
    
    /* Card styles */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Header styling */
    h1 {
        color: #ffffff;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .subtitle {
        text-align: center;
        color: #f0f0f0;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    /* Input box styling */
    .stTextInput > div > div > input {
        border: 2px solid rgba(255, 255, 255, 0.3);
        border-radius: 12px;
        padding: 1rem;
        font-size: 1.1rem;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 20px rgba(102, 126, 234, 0.4);
        transform: translateY(-2px);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 25px rgba(0,0,0,0.3);
    }
    
    /* Answer card */
    .answer-card {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 16px;
        padding: 2rem;
        margin: 1.5rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    
    .answer-header {
        color: #667eea;
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .answer-text {
        color: #2d3748;
        font-size: 1.05rem;
        line-height: 1.7;
        margin-bottom: 1.5rem;
    }
    
    .citation-section {
        background: linear-gradient(135deg, #f6f8fb 0%, #e9ecef 100%);
        border-radius: 12px;
        padding: 1rem;
        margin-top: 1rem;
    }
    
    .citation-header {
        color: #4a5568;
        font-size: 0.95rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .citation-item {
        color: #718096;
        font-size: 0.9rem;
        padding: 0.3rem 0;
    }
    
    /* Warning/Info boxes */
    .warning-box {
        background: rgba(255, 193, 7, 0.15);
        border-left: 4px solid #ffc107;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
        color: #2d3748;
    }
    
    .info-box {
        background: rgba(33, 150, 243, 0.15);
        border-left: 4px solid #2196f3;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
        color: #2d3748;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.95);
    }
    
    /* Example questions */
    .example-question {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        cursor: pointer;
        transition: all 0.3s ease;
        border: 1px solid rgba(102, 126, 234, 0.2);
    }
    
    .example-question:hover {
        background: rgba(102, 126, 234, 0.1);
        transform: translateX(5px);
        border-color: #667eea;
    }
    
    /* Loading animation */
    .stSpinner > div {
        border-color: #667eea !important;
    }
    
    /* Metrics */
    .metric-card {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #718096;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
if 'history' not in st.session_state:
    st.session_state.history = []

if 'vector_manager' not in st.session_state:
    st.session_state.vector_manager = None

if 'llm_service' not in st.session_state:
    st.session_state.llm_service = None

if 'car_detector' not in st.session_state:
    st.session_state.car_detector = CarDetector()

if 'example_question' not in st.session_state:
    st.session_state.example_question = None

if 'question_input' not in st.session_state:
    st.session_state.question_input = None

@st.cache_resource
def initialize_services():
    """Initialize services (cached)."""
    settings = get_settings()
    vector_manager = VectorStoreManager()
    
    # Get LLM configuration from settings
    llm_config = settings.get_llm_config()
    
    llm_service = LLMService(
        provider=llm_config['provider'],
        model_name=llm_config['model'],
        temperature=llm_config['temperature']
    )
    
    return vector_manager, llm_service


def display_header():
    """Display the application header."""
    st.markdown(f"# {APP_ICON} {APP_TITLE}")
    st.markdown(f'<p class="subtitle">{UI_SUBTITLE}</p>', 
                unsafe_allow_html=True)


def display_sidebar():
    """Display the sidebar with information and examples."""
    with st.sidebar:
        st.markdown(f"### {UI_AVAILABLE_MANUALS_HEADER}")
        
        car_detector = st.session_state.car_detector
        models = car_detector.get_all_models()
        
        for model in models:
            st.markdown(f"✓ {model}")
        
        st.markdown("---")
        
        st.markdown(f"### {UI_EXAMPLE_QUESTIONS_HEADER}")
        
        examples = EXAMPLE_QUESTIONS
        
        for example in examples:
            if st.button(example, key=f"example_{example}", use_container_width=True):
                st.session_state.example_question = example
                st.session_state.question_input = example
        
        st.markdown("---")
        
        # Display provider info
        if st.session_state.llm_service:
            provider_info = st.session_state.llm_service.get_provider_info()
            st.markdown(f"### {UI_CONFIGURATION_HEADER}")
            st.markdown(f"**Provider:** {provider_info['provider']}")
            if provider_info['provider'] == 'openai':
                st.markdown(f"**Model:** {provider_info['model']}")
            
            if provider_info['provider'] == 'mock':
                st.info("💡 Using mock mode. Configure OpenAI API key for better answers.")


def process_question(question: str):
    """Process a user question and return an answer."""
    
    # Detect car model
    car_detector = st.session_state.car_detector
    model_key = car_detector.detect_car_model(question)
    
    if not model_key:
        return {
            "status": STATUS_NO_MODEL,
            "message": ERROR_NO_CAR_DETECTED
        }
    
    model_info = car_detector.get_model_info(model_key)
    
    # Check if manual is available
    vector_manager = st.session_state.vector_manager
    if not vector_manager.is_store_available(model_key):
        return {
            "status": STATUS_NO_MANUAL,
            "model": model_info['name'],
            "message": f"Manual is not available for {model_info['name']}."
        }
    
    # Search for relevant information
    try:
        relevant_docs = vector_manager.search(
            car_model=model_key,
            query=question,
            k=TOP_K_RESULTS
        )
        
        if not relevant_docs:
            return {
                "status": STATUS_NO_RESULTS,
                "model": model_info['name'],
                "message": MSG_NO_RESULTS.format(car_model=model_info['name'])
            }
        
        # Generate answer using LLM
        llm_service = st.session_state.llm_service
        result = llm_service.answer_question(
            question=question,
            context_docs=relevant_docs
        )
        
        return {
            "status": STATUS_SUCCESS,
            "model": model_info['name'],
            "answer": result['answer'],
            "sources": result['sources'],
            "confidence": result['confidence']
        }
    
    except Exception as e:
        return {
            "status": STATUS_ERROR,
            "message": f"An error occurred: {str(e)}"
        }


def display_answer(result: dict):
    """Display the answer in a beautiful card."""
    
    if result['status'] == 'no_model':
        st.markdown(f"""
        <div class="answer-card">
            <div class="warning-box">
                <strong>⚠️ Car Model Not Detected</strong><br>
                {result['message']}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    elif result['status'] == 'no_manual':
        st.markdown(f"""
        <div class="answer-card">
            <div class="warning-box">
                <strong>📚 Manual Not Available</strong><br>
                {result['message']}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    elif result['status'] == 'no_results':
        st.markdown(f"""
        <div class="answer-card">
            <div class="info-box">
                <strong>🔍 No Results Found</strong><br>
                {result['message']}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    elif result['status'] == 'error':
        st.markdown(f"""
        <div class="answer-card">
            <div class="warning-box">
                <strong>❌ Error</strong><br>
                {result['message']}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    elif result['status'] == 'success':
        # Build citations HTML
        citations_html = ""
        if result['sources']:
            citations_html = '<div class="citation-section">'
            citations_html += f'<div class="citation-header">{SOURCES_HEADER}</div>'
            for source in result['sources']:
                citation_text = CITATION_FORMAT.format(
                    car_model=source["car_model"],
                    page=source["page"]
                )
                citations_html += f'<div class="citation-item">• {citation_text}</div>'
            citations_html += '</div>'
        
        st.markdown(f"""
        <div class="answer-card">
            <div class="answer-header">
                ✨ Answer for {result['model']}
            </div>
            <div class="answer-text">
                {result['answer']}
            </div>
            {citations_html}
        </div>
        """, unsafe_allow_html=True)


def main():
    """Main application function."""
    
    # Initialize services
    if st.session_state.vector_manager is None:
        with st.spinner(MSG_LOADING):
            vector_manager, llm_service = initialize_services()
            st.session_state.vector_manager = vector_manager
            st.session_state.llm_service = llm_service
    
    # Display UI
    display_header()
    display_sidebar()
    
    # Main content area
    col1, col2, col3 = st.columns([1, 3, 1])
    
    with col2:
        # Check if example question was clicked
        question = st.text_input(
            "Ask your question:",
            value=st.session_state.get('example_question', ''),
            placeholder=UI_INPUT_PLACEHOLDER,
            key="question_input",
            label_visibility="collapsed"
        )
        question = st.session_state.question_input
        
        # Clear example question after use
        if 'example_question' in st.session_state and not question:
            question = st.session_state.example_question
            del st.session_state.example_question
        
        if st.button(UI_BUTTON_TEXT, use_container_width=True):
            if question.strip():
                with st.spinner(MSG_PROCESSING):
                    result = process_question(question)
                    display_answer(result)
                    
                    # Add to history
                    st.session_state.history.append({
                        "question": question,
                        "result": result
                    })
            else:
                st.warning("Please enter a question.")
        
        # Display recent history
        if st.session_state.history:
            st.markdown("---")
            st.markdown(f"### {UI_RECENT_QUESTIONS_HEADER}")
            
            # Show last 3 questions
            for item in reversed(st.session_state.history[-3:]):
                with st.expander(f"❓ {item['question']}", expanded=False):
                    display_answer(item['result'])


if __name__ == "__main__":
    main()
