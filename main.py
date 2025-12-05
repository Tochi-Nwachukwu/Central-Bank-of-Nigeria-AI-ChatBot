from src.embeddings_manager import create_vectorstore, load_vectorstore
from src.retrieval_system import create_rag_chatbot
from src.readpdf import PDFReader
from src.get_data import get_data
from src.get_segments import extract_document_segments
from src.evaluator import RAGEvaluator, PEP_EVALUATION_DATASET
import os

db_name = "vector_db"


def build_vectorstore(force_recreate=False):
    """Build or load the vectorstore."""
    db_path = os.path.join(os.path.dirname(__file__), db_name)
    
    # If vectorstore exists and we don't want to recreate, just load it
    if os.path.exists(db_path) and not force_recreate:
        print("📂 Loading existing vectorstore...")
        return load_vectorstore(db_name=db_name)
    
    # Otherwise, build from scratch
    print("🔨 Building vectorstore from documents...")
    data = get_data()
    all_segments = []
    
    for i, record in enumerate(data):
        print(f"  Processing document {i+1}/{len(data)}: {record.get('title', 'Untitled')[:50]}...")
        reader = PDFReader(record)
        pdf_doc = reader.build_document()
        if pdf_doc["text"]:
            segments = extract_document_segments(pdf_doc)
            all_segments.extend(segments)
    
    print(f"  Total segments: {len(all_segments)}")
    vectorstore = create_vectorstore(all_segments, db_name=db_name, force_recreate=force_recreate)
    return vectorstore


def create_chatbot_function(chatbot):
    """
    Create a wrapper function that adapts the chatbot to the evaluator's expected interface.
    
    Returns a function that takes a question and returns (response, retrieved_context).
    """
    def chatbot_fn(question: str) -> tuple[str, str]:
        result = chatbot.ask(question)
        response = result["answer"]
        
        # Format the retrieved context from documents
        context_parts = []
        for doc in result.get("context", []):
            title = doc.metadata.get("title", "Untitled")
            content = doc.page_content[:500]  # Limit context length
            context_parts.append(f"[{title}]: {content}")
        
        retrieved_context = "\n\n".join(context_parts) if context_parts else "No context retrieved"
        
        return response, retrieved_context
    
    return chatbot_fn


def run_evaluation(chatbot, num_questions=None):
    """
    Run evaluation on the chatbot using the PEP evaluation dataset.
    
    Args:
        chatbot: The RAG chatbot instance
        num_questions: Number of questions to evaluate (None = all)
    """
    print("\n" + "=" * 60)
    print("🧪 STARTING RAG CHATBOT EVALUATION")
    print("=" * 60)
    
    # Initialize evaluator
    evaluator = RAGEvaluator()
    
    # Create chatbot function wrapper
    chatbot_fn = create_chatbot_function(chatbot)
    
    # Select test cases
    test_cases = PEP_EVALUATION_DATASET
    if num_questions:
        test_cases = test_cases[:num_questions]
    
    print(f"\n📋 Evaluating {len(test_cases)} questions...\n")
    
    # Run evaluation
    results = evaluator.evaluate_batch(
        test_cases=test_cases,
        chatbot_fn=chatbot_fn,
        verbose=True
    )
    
    # Generate and print report
    report = evaluator.generate_report(results)
    print(report)
    
    # Save report to file
    report_path = "evaluation_report.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\n📄 Report saved to: {report_path}")
    
    return results


def main():
    print("Hello from central-bank-of-nigeria-ai-chatbot!")
    
    # Build or load vectorstore (set force_recreate=True to rebuild)
    vectorstore = build_vectorstore(force_recreate=False)
    
    # Create chatbot
    chatbot = create_rag_chatbot(vectorstore)
    
    # Run evaluation
    # Change num_questions to limit how many questions to evaluate (None = all 10)
    run_evaluation(chatbot, num_questions=None)


def chat_mode():
    """Run the chatbot in interactive chat mode."""
    print("Hello from central-bank-of-nigeria-ai-chatbot!")
    
    vectorstore = build_vectorstore(force_recreate=False)
    chatbot = create_rag_chatbot(vectorstore)
    
    # Test with a sample question
    test_question = "what are the customer identification and verification procedures for PEPs"
    print(f"\n🤔 Test Question: {test_question}")
    print("\n🤖 Answer:")
    result = chatbot.ask_with_sources(test_question)
    print(f"\n{result['answer']}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "chat":
        chat_mode()
    else:
        main()
