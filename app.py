import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import os
import json
from datetime import datetime

from src.embeddings_manager import load_vectorstore, create_vectorstore
from src.retrieval_system import create_rag_chatbot
from src.evaluator import RAGEvaluator, PEP_EVALUATION_DATASET
from src.readpdf import PDFReader
from src.get_data import get_data
from src.get_segments import extract_document_segments

# Page configuration
st.set_page_config(
    page_title="CBN AI Assistant",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-green: #006B3F;
        --dark-green: #004D2C;
        --light-green: #E8F5E9;
        --gold: #D4AF37;
        --dark-bg: #1E1E1E;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #006B3F 0%, #004D2C 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0, 107, 63, 0.3);
    }
    
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    .main-header p {
        color: rgba(255, 255, 255, 0.85);
        margin: 0.5rem 0 0 0;
        font-size: 1rem;
    }
    
    /* Chat container */
    .chat-container {
        background: #FAFAFA;
        border-radius: 12px;
        padding: 1rem;
        height: 500px;
        overflow-y: auto;
        border: 1px solid #E0E0E0;
    }
    
    /* Message bubbles */
    .user-message {
        background: linear-gradient(135deg, #006B3F 0%, #004D2C 100%);
        color: white;
        padding: 1rem 1.25rem;
        border-radius: 18px 18px 4px 18px;
        margin: 0.75rem 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 2px 8px rgba(0, 107, 63, 0.2);
    }
    
    .assistant-message {
        background: white;
        color: #1E1E1E;
        padding: 1rem 1.25rem;
        border-radius: 18px 18px 18px 4px;
        margin: 0.75rem 0;
        max-width: 80%;
        border: 1px solid #E0E0E0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
    
    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid #E0E0E0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #006B3F;
        line-height: 1;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #666;
        margin-top: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: #FAFAFA;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #006B3F 0%, #004D2C 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0, 107, 63, 0.3);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: #F5F5F5;
        border-radius: 8px 8px 0 0;
        padding: 0.75rem 1.5rem;
        font-weight: 500;
    }
    
    .stTabs [aria-selected="true"] {
        background: #006B3F;
        color: white;
    }
    
    /* Source expander */
    .source-card {
        background: #F8F9FA;
        border-left: 4px solid #006B3F;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
    }
    
    /* Progress styling */
    .stProgress > div > div {
        background: linear-gradient(90deg, #006B3F 0%, #00A86B 100%);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Constants
DB_NAME = "vector_db"
EVAL_RESULTS_FILE = "evaluation_results.json"


@st.cache_resource
def load_chatbot():
    """Load the vectorstore and create chatbot (cached)."""
    db_path = os.path.join(os.path.dirname(__file__), DB_NAME)
    
    if os.path.exists(db_path):
        vectorstore = load_vectorstore(db_name=DB_NAME)
    else:
        st.warning("⚠️ Vectorstore not found. Building from documents...")
        data = get_data()
        all_segments = []
        
        progress_bar = st.progress(0)
        for i, record in enumerate(data):
            reader = PDFReader(record)
            pdf_doc = reader.build_document()
            if pdf_doc["text"]:
                segments = extract_document_segments(pdf_doc)
                all_segments.extend(segments)
            progress_bar.progress((i + 1) / len(data))
        
        vectorstore = create_vectorstore(all_segments, db_name=DB_NAME, force_recreate=True)
    
    return create_rag_chatbot(vectorstore)


def create_chatbot_wrapper(chatbot):
    """Create wrapper for evaluation."""
    def chatbot_fn(question: str) -> tuple[str, str]:
        result = chatbot.ask(question)
        response = result["answer"]
        
        context_parts = []
        for doc in result.get("context", []):
            title = doc.metadata.get("title", "Untitled")
            content = doc.page_content[:500]
            context_parts.append(f"[{title}]: {content}")
        
        retrieved_context = "\n\n".join(context_parts) if context_parts else "No context retrieved"
        return response, retrieved_context
    
    return chatbot_fn


def render_header():
    """Render the main header."""
    st.markdown("""
    <div class="main-header">
        <h1>🏦 Central Bank of Nigeria AI Assistant</h1>
        <p>Your intelligent guide to CBN regulations, policies, and compliance guidelines</p>
    </div>
    """, unsafe_allow_html=True)


def render_chat_interface(chatbot):
    """Render the chat interface."""
    st.markdown("### 💬 Chat with the Assistant")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f'<div class="user-message">{message["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="assistant-message">{message["content"]}</div>', unsafe_allow_html=True)
                
                # Show sources if available
                if "sources" in message and message["sources"]:
                    with st.expander("📚 View Sources", expanded=False):
                        for i, source in enumerate(message["sources"], 1):
                            st.markdown(f"""
                            <div class="source-card">
                                <strong>Source {i}:</strong> {source.get('title', 'Untitled')}<br>
                                <small>{source.get('content', '')[:200]}...</small>
                            </div>
                            """, unsafe_allow_html=True)
    
    # Chat input
    st.markdown("---")
    col1, col2 = st.columns([6, 1])
    
    with col1:
        user_input = st.text_input(
            "Ask a question about CBN regulations...",
            key="chat_input",
            placeholder="e.g., What is a Politically Exposed Person (PEP)?",
            label_visibility="collapsed"
        )
    
    with col2:
        send_button = st.button("Send 📤", use_container_width=True)
    
    if send_button and user_input:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Get response
        with st.spinner("Thinking..."):
            result = chatbot.ask(user_input)
            response = result["answer"]
            
            # Extract sources
            sources = []
            for doc in result.get("context", []):
                sources.append({
                    "title": doc.metadata.get("title", "Untitled"),
                    "content": doc.page_content[:300]
                })
            
            # Add assistant message
            st.session_state.messages.append({
                "role": "assistant",
                "content": response,
                "sources": sources
            })
        
        st.rerun()
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        chatbot.clear_history()
        st.rerun()


def render_evaluation_interface(chatbot):
    """Render the evaluation interface."""
    st.markdown("### 🧪 Chatbot Evaluation")
    
    st.markdown("""
    Evaluate the chatbot's performance using a curated dataset of questions about 
    CBN's PEP (Politically Exposed Persons) guidelines.
    """)
    
    # Evaluation settings
    col1, col2, col3 = st.columns(3)
    
    with col1:
        num_questions = st.slider(
            "Number of Questions",
            min_value=1,
            max_value=len(PEP_EVALUATION_DATASET),
            value=min(5, len(PEP_EVALUATION_DATASET)),
            help="Select how many questions to evaluate"
        )
    
    with col2:
        st.metric("Total Available Questions", len(PEP_EVALUATION_DATASET))
    
    with col3:
        st.metric("Estimated Time", f"~{num_questions * 30}s")
    
    # Show test questions preview
    with st.expander("📋 Preview Test Questions", expanded=False):
        for i, tc in enumerate(PEP_EVALUATION_DATASET[:num_questions]):
            st.markdown(f"""
            **Q{i+1} ({tc['category']} - {tc['difficulty']}):** {tc['question']}
            """)
    
    st.markdown("---")
    
    # Run evaluation button
    if st.button("🚀 Run Evaluation", type="primary", use_container_width=True):
        run_evaluation_with_progress(chatbot, num_questions)
    
    # Display previous results if available
    if "eval_results" in st.session_state and st.session_state.eval_results:
        render_evaluation_results(st.session_state.eval_results)


def run_evaluation_with_progress(chatbot, num_questions):
    """Run evaluation with progress tracking."""
    st.markdown("---")
    st.markdown("### 📊 Evaluation in Progress...")
    
    evaluator = RAGEvaluator()
    chatbot_fn = create_chatbot_wrapper(chatbot)
    test_cases = PEP_EVALUATION_DATASET[:num_questions]
    
    results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, test_case in enumerate(test_cases):
        status_text.text(f"Evaluating question {i+1}/{len(test_cases)}: {test_case['id']}")
        
        # Get chatbot response
        response, context = chatbot_fn(test_case["question"])
        
        # Evaluate
        evaluation = evaluator.evaluate_single(
            question=test_case["question"],
            response=response,
            ground_truth=test_case["ground_truth"],
            retrieved_context=context,
        )
        
        results.append({
            "test_case": test_case,
            "response": response,
            "evaluation": evaluation.model_dump(),
        })
        
        progress_bar.progress((i + 1) / len(test_cases))
    
    # Calculate metrics
    metrics = evaluator._calculate_metrics(results)
    
    eval_results = {
        "results": results,
        "metrics": metrics,
        "timestamp": datetime.now().isoformat()
    }
    
    # Store in session state
    st.session_state.eval_results = eval_results
    
    # Save to file
    with open(EVAL_RESULTS_FILE, "w") as f:
        json.dump(eval_results, f, indent=2)
    
    status_text.text("✅ Evaluation complete!")
    st.success("Evaluation completed successfully!")
    st.rerun()


def render_evaluation_results(eval_results):
    """Render evaluation results with visualizations."""
    st.markdown("---")
    st.markdown("### 📈 Evaluation Results")
    
    metrics = eval_results["metrics"]
    results = eval_results["results"]
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['avg_overall_score']:.1f}</div>
            <div class="metric-label">Overall Score (0-10)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['avg_factual_accuracy']:.1f}</div>
            <div class="metric-label">Accuracy (1-5)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{metrics['avg_completeness']:.1f}</div>
            <div class="metric-label">Completeness (1-5)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        hallucination_pct = metrics['hallucination_rate'] * 100
        color = "#006B3F" if hallucination_pct < 20 else "#FF6B6B"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: {color}">{hallucination_pct:.0f}%</div>
            <div class="metric-label">Hallucination Rate</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Charts
    chart_col1, chart_col2 = st.columns(2)
    
    with chart_col1:
        # Relevance distribution pie chart
        relevance_data = metrics['relevance_distribution']
        fig_relevance = go.Figure(data=[go.Pie(
            labels=['Highly Relevant', 'Partially Relevant', 'Not Relevant'],
            values=[
                relevance_data['highly_relevant'],
                relevance_data['partially_relevant'],
                relevance_data['not_relevant']
            ],
            hole=0.4,
            marker_colors=['#006B3F', '#00A86B', '#FF6B6B']
        )])
        fig_relevance.update_layout(
            title="Response Relevance Distribution",
            font=dict(family="system-ui"),
            showlegend=True,
            height=350
        )
        st.plotly_chart(fig_relevance, use_container_width=True)
    
    with chart_col2:
        # Metrics radar chart
        categories = ['Accuracy', 'Completeness', 'Groundedness']
        values = [
            metrics['avg_factual_accuracy'],
            metrics['avg_completeness'],
            metrics['avg_groundedness']
        ]
        
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=values + [values[0]],  # Close the polygon
            theta=categories + [categories[0]],
            fill='toself',
            fillcolor='rgba(0, 107, 63, 0.3)',
            line_color='#006B3F',
            name='Score'
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 5])
            ),
            title="Quality Metrics (1-5 Scale)",
            font=dict(family="system-ui"),
            showlegend=False,
            height=350
        )
        st.plotly_chart(fig_radar, use_container_width=True)
    
    # Individual question scores bar chart
    st.markdown("#### 📊 Scores by Question")
    
    question_data = []
    for r in results:
        question_data.append({
            "Question ID": r["test_case"]["id"],
            "Category": r["test_case"]["category"],
            "Difficulty": r["test_case"]["difficulty"],
            "Overall Score": r["evaluation"]["overall_score"],
            "Accuracy": r["evaluation"]["factual_accuracy"],
            "Completeness": r["evaluation"]["completeness"],
            "Groundedness": r["evaluation"]["groundedness"],
            "Hallucination": "⚠️ Yes" if r["evaluation"]["hallucination_detected"] else "✅ No"
        })
    
    df = pd.DataFrame(question_data)
    
    fig_bar = px.bar(
        df,
        x="Question ID",
        y="Overall Score",
        color="Category",
        color_discrete_map={
            "definition": "#006B3F",
            "classification": "#00A86B",
            "compliance": "#4CAF50",
            "reporting": "#81C784",
            "governance": "#A5D6A7",
            "scenario": "#C8E6C9"
        },
        title="Overall Score by Question",
        hover_data=["Difficulty", "Hallucination"]
    )
    fig_bar.update_layout(
        font=dict(family="system-ui"),
        height=400,
        yaxis_range=[0, 10]
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    
    # Detailed results table
    st.markdown("#### 📋 Detailed Results")
    
    # Create expandable sections for each question
    for r in results:
        tc = r["test_case"]
        ev = r["evaluation"]
        
        with st.expander(
            f"**{tc['id']}** - Score: {ev['overall_score']}/10 | "
            f"{'⚠️ Hallucination' if ev['hallucination_detected'] else '✅ Clean'}"
        ):
            st.markdown(f"**Question:** {tc['question']}")
            st.markdown(f"**Category:** {tc['category']} | **Difficulty:** {tc['difficulty']}")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Chatbot Response:**")
                st.info(r["response"][:500] + "..." if len(r["response"]) > 500 else r["response"])
            
            with col2:
                st.markdown("**Ground Truth:**")
                st.success(tc["ground_truth"][:500] + "..." if len(tc["ground_truth"]) > 500 else tc["ground_truth"])
            
            st.markdown("**Evaluation Details:**")
            metrics_cols = st.columns(4)
            metrics_cols[0].metric("Relevance", ev["relevance"])
            metrics_cols[1].metric("Accuracy", f"{ev['factual_accuracy']}/5")
            metrics_cols[2].metric("Completeness", f"{ev['completeness']}/5")
            metrics_cols[3].metric("Groundedness", f"{ev['groundedness']}/5")
            
            if ev["hallucination_detected"]:
                st.warning(f"**Hallucination Details:** {ev['hallucination_details']}")
            
            st.markdown(f"**Improvement Suggestions:** {ev['improvement_suggestions']}")


def render_sidebar():
    """Render the sidebar."""
    with st.sidebar:
        st.markdown("## 🏦 CBN AI Assistant")
        st.markdown("---")
        
        st.markdown("### About")
        st.markdown("""
        This AI assistant helps you navigate Central Bank of Nigeria 
        regulations and guidelines, with a focus on:
        
        - 🔍 **PEP Guidelines** - Politically Exposed Persons
        - 📜 **Compliance** - AML/CFT regulations
        - 📊 **Policies** - Banking policies and circulars
        """)
        
        st.markdown("---")
        st.markdown("### Quick Tips")
        st.markdown("""
        💡 Ask specific questions for better answers
        
        💡 Use the evaluation tab to assess response quality
        
        💡 Check sources to verify information
        """)
        
        st.markdown("---")
        st.markdown("### System Status")
        
        db_path = os.path.join(os.path.dirname(__file__), DB_NAME)
        if os.path.exists(db_path):
            st.success("✅ Vectorstore loaded")
        else:
            st.warning("⚠️ Vectorstore not found")
        
        st.markdown("---")
        st.markdown(
            "<small>Built with ❤️ using LangChain & Streamlit</small>",
            unsafe_allow_html=True
        )


def main():
    """Main application entry point."""
    render_header()
    render_sidebar()
    
    # Load chatbot
    try:
        chatbot = load_chatbot()
    except Exception as e:
        st.error(f"Error loading chatbot: {str(e)}")
        st.stop()
    
    # Create tabs
    tab1, tab2 = st.tabs(["💬 Chat", "🧪 Evaluation"])
    
    with tab1:
        render_chat_interface(chatbot)
    
    with tab2:
        render_evaluation_interface(chatbot)


if __name__ == "__main__":
    main()

