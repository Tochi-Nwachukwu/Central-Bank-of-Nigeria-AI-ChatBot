from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum
import json
import os
from dotenv import load_dotenv

load_dotenv()


# ============================================================================
# EVALUATION TEST CASES - Based on CBN PEP Guidance Document
# ============================================================================

PEP_EVALUATION_DATASET = [
    # Factual Retrieval Questions
    {
        "id": "pep_001",
        "question": "What is the definition of a Politically Exposed Person (PEP) according to CBN guidelines?",
        "ground_truth": "A PEP is an individual who is or has been entrusted with a prominent public function, including Heads of State, senior politicians, senior government officials, judicial or military officials, senior executives of state-owned corporations, and important political party officials.",
        "category": "definition",
        "difficulty": "easy",
    },
    {
        "id": "pep_002",
        "question": "What are the categories of PEPs recognized by the CBN?",
        "ground_truth": "The CBN recognizes three categories: (1) Foreign PEPs - individuals entrusted with prominent public functions by a foreign country, (2) Domestic PEPs - individuals entrusted with prominent public functions domestically, and (3) International Organization PEPs - persons entrusted with prominent functions by an international organization.",
        "category": "classification",
        "difficulty": "medium",
    },
    {
        "id": "pep_003",
        "question": "What enhanced due diligence measures are required for PEP customers?",
        "ground_truth": "Enhanced due diligence for PEPs includes: obtaining senior management approval for establishing business relationships, taking reasonable measures to establish the source of wealth and funds, conducting enhanced ongoing monitoring, risk-based verification of information provided, and determining whether the customer or beneficial owner is a PEP.",
        "category": "compliance",
        "difficulty": "medium",
    },
    {
        "id": "pep_004",
        "question": "Who qualifies as a family member or close associate of a PEP?",
        "ground_truth": "Family members include spouses, children, parents, and siblings of PEPs. Close associates include individuals with close business relationships, joint beneficial ownership of legal entities, or any other close personal or professional relationship with a PEP.",
        "category": "definition",
        "difficulty": "medium",
    },
    {
        "id": "pep_005",
        "question": "What is the timeframe for which a former PEP should still be considered as PEP?",
        "ground_truth": "Financial institutions should continue to apply a risk-based approach to former PEPs, considering factors such as the level of influence they may still exercise, whether their previous and current functions are linked, and the time elapsed since they left office. There is no fixed timeframe, but a minimum of 12-18 months is commonly applied.",
        "category": "compliance",
        "difficulty": "hard",
    },
    {
        "id": "pep_006",
        "question": "What are the record-keeping requirements for PEP-related transactions?",
        "ground_truth": "Financial institutions must maintain records of all customer identification documents, account files, business correspondence, and transaction records for PEPs for a minimum of five years after the business relationship has ended or after the date of the transaction.",
        "category": "compliance",
        "difficulty": "medium",
    },
    {
        "id": "pep_007",
        "question": "When should a financial institution file a Suspicious Transaction Report (STR) for a PEP?",
        "ground_truth": "An STR should be filed when there are reasonable grounds to suspect that funds are proceeds of crime, related to terrorist financing, or when transactions are unusual, unjustified, or inconsistent with the known legitimate business or personal activities of the PEP customer.",
        "category": "reporting",
        "difficulty": "medium",
    },
    {
        "id": "pep_008",
        "question": "What is the role of the Board of Directors in PEP risk management?",
        "ground_truth": "The Board is responsible for approving policies for managing PEP relationships, ensuring adequate resources for compliance, receiving regular reports on PEP relationships and associated risks, and establishing a risk appetite framework that includes PEP-related risks.",
        "category": "governance",
        "difficulty": "hard",
    },
    # Edge Cases & Complex Questions
    {
        "id": "pep_009",
        "question": "How should a bank handle a situation where an existing customer becomes a PEP?",
        "ground_truth": "The bank should conduct a fresh risk assessment, apply enhanced due diligence measures, obtain senior management approval to continue the relationship, update customer information, enhance transaction monitoring, and document the decision-making process.",
        "category": "scenario",
        "difficulty": "hard",
    },
    {
        "id": "pep_010",
        "question": "What are the red flags that might indicate potential money laundering by a PEP?",
        "ground_truth": "Red flags include: transactions inconsistent with declared source of income, use of shell companies or complex corporate structures, frequent large cash transactions, transfers to/from high-risk jurisdictions, reluctance to provide information about source of funds, and transactions with no apparent economic purpose.",
        "category": "compliance",
        "difficulty": "medium",
    },
]


# ============================================================================
# EVALUATION MODELS
# ============================================================================

class RelevanceScore(str, Enum):
    HIGHLY_RELEVANT = "highly_relevant"
    PARTIALLY_RELEVANT = "partially_relevant"
    NOT_RELEVANT = "not_relevant"


class EvaluationResult(BaseModel):
    """Structured evaluation result from the judge."""
    relevance: RelevanceScore = Field(description="How relevant is the response to the question")
    relevance_reasoning: str = Field(description="Brief explanation for relevance score")
    
    factual_accuracy: int = Field(ge=1, le=5, description="Accuracy of facts (1-5)")
    accuracy_reasoning: str = Field(description="Explanation for accuracy score")
    
    completeness: int = Field(ge=1, le=5, description="How complete is the answer (1-5)")
    completeness_reasoning: str = Field(description="Explanation for completeness score")
    
    groundedness: int = Field(ge=1, le=5, description="Is response grounded in retrieved context (1-5)")
    groundedness_reasoning: str = Field(description="Explanation for groundedness score")
    
    hallucination_detected: bool = Field(description="Whether hallucinations were detected")
    hallucination_details: Optional[str] = Field(default=None, description="Details of any hallucinations")
    
    overall_score: float = Field(ge=0, le=10, description="Overall quality score (0-10)")
    improvement_suggestions: str = Field(description="How the response could be improved")


class RAGEvaluator:
    """LLM-as-a-Judge evaluator for RAG chatbot responses."""
    
    def __init__(self, openai_api_key: Optional[str] = None, model: str = "gpt-4o"):
        if openai_api_key is None:
            openai_api_key = os.getenv("OPENAI_API_KEY")
        
        self.llm = ChatOpenAI(
            model=model,
            openai_api_key=openai_api_key,
            temperature=0,
        )
        self.judge = self.llm.with_structured_output(EvaluationResult)
        
        self.evaluation_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert evaluator for RAG (Retrieval-Augmented Generation) systems, specifically for regulatory and compliance chatbots.

Your task is to evaluate the quality of chatbot responses against ground truth answers.

## Evaluation Criteria

**Relevance** (highly_relevant / partially_relevant / not_relevant):
- Does the response directly address the user's question?
- Is the information provided pertinent to what was asked?

**Factual Accuracy** (1-5):
- 5: All facts are correct and verifiable
- 4: Minor inaccuracies that don't affect the core message
- 3: Some inaccuracies but generally correct
- 2: Significant inaccuracies
- 1: Mostly incorrect or misleading

**Completeness** (1-5):
- 5: Comprehensive answer covering all aspects
- 4: Good coverage with minor omissions
- 3: Adequate but missing some important points
- 2: Incomplete, missing key information
- 1: Severely incomplete or superficial

**Groundedness** (1-5):
- 5: Fully supported by retrieved context
- 4: Mostly supported with minor extrapolations
- 3: Partially supported
- 2: Weakly supported, many claims unverifiable
- 1: Not grounded in any provided context

**Hallucination Detection**:
- Identify any claims not supported by the ground truth or retrieved context
- Flag fabricated facts, regulations, or procedures

**Overall Score** (0-10):
- Weighted combination considering all factors
- Heavy penalty for hallucinations in compliance/regulatory context

Be rigorous but fair. Regulatory accuracy is critical.""",
            ),
            (
                "user",
                """Evaluate the following chatbot response:

## Question
{question}

## Ground Truth Answer
{ground_truth}

## Retrieved Context (if available)
{retrieved_context}

## Chatbot Response
{response}

Provide your detailed evaluation.""",
            ),
        ])
    
    def evaluate_single(
        self,
        question: str,
        response: str,
        ground_truth: str,
        retrieved_context: str = "Not provided",
    ) -> EvaluationResult:
        """Evaluate a single question-response pair."""
        chain = self.evaluation_prompt | self.judge
        
        result = chain.invoke({
            "question": question,
            "ground_truth": ground_truth,
            "retrieved_context": retrieved_context,
            "response": response,
        })
        
        return result
    
    def evaluate_batch(
        self,
        test_cases: List[dict],
        chatbot_fn,
        verbose: bool = True,
    ) -> dict:
        """
        Evaluate chatbot on a batch of test cases.
        
        Args:
            test_cases: List of test case dictionaries with 'question' and 'ground_truth'
            chatbot_fn: Function that takes a question and returns (response, retrieved_context)
            verbose: Whether to print progress
        """
        results = []
        
        for i, test_case in enumerate(test_cases):
            if verbose:
                print(f"Evaluating {i+1}/{len(test_cases)}: {test_case['id']}")
            
            # Get chatbot response
            response, context = chatbot_fn(test_case["question"])
            
            # Evaluate
            evaluation = self.evaluate_single(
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
        
        # Calculate aggregate metrics
        metrics = self._calculate_metrics(results)
        
        return {
            "results": results,
            "metrics": metrics,
        }
    
    def _calculate_metrics(self, results: List[dict]) -> dict:
        """Calculate aggregate metrics from evaluation results."""
        n = len(results)
        
        relevance_counts = {"highly_relevant": 0, "partially_relevant": 0, "not_relevant": 0}
        accuracy_sum = 0
        completeness_sum = 0
        groundedness_sum = 0
        overall_sum = 0
        hallucination_count = 0
        
        for r in results:
            eval_data = r["evaluation"]
            relevance_counts[eval_data["relevance"]] += 1
            accuracy_sum += eval_data["factual_accuracy"]
            completeness_sum += eval_data["completeness"]
            groundedness_sum += eval_data["groundedness"]
            overall_sum += eval_data["overall_score"]
            if eval_data["hallucination_detected"]:
                hallucination_count += 1
        
        return {
            "total_evaluated": n,
            "relevance_distribution": {k: v/n for k, v in relevance_counts.items()},
            "avg_factual_accuracy": accuracy_sum / n,
            "avg_completeness": completeness_sum / n,
            "avg_groundedness": groundedness_sum / n,
            "avg_overall_score": overall_sum / n,
            "hallucination_rate": hallucination_count / n,
        }
    
    def generate_report(self, evaluation_results: dict) -> str:
        """Generate a human-readable evaluation report."""
        metrics = evaluation_results["metrics"]
        results = evaluation_results["results"]
        
        report = f"""
# RAG Chatbot Evaluation Report

## Summary Metrics
- **Total Questions Evaluated**: {metrics['total_evaluated']}
- **Average Overall Score**: {metrics['avg_overall_score']:.2f}/10
- **Average Factual Accuracy**: {metrics['avg_factual_accuracy']:.2f}/5
- **Average Completeness**: {metrics['avg_completeness']:.2f}/5
- **Average Groundedness**: {metrics['avg_groundedness']:.2f}/5
- **Hallucination Rate**: {metrics['hallucination_rate']*100:.1f}%

## Relevance Distribution
- Highly Relevant: {metrics['relevance_distribution']['highly_relevant']*100:.1f}%
- Partially Relevant: {metrics['relevance_distribution']['partially_relevant']*100:.1f}%
- Not Relevant: {metrics['relevance_distribution']['not_relevant']*100:.1f}%

## Detailed Results
"""
        for r in results:
            tc = r["test_case"]
            ev = r["evaluation"]
            report += f"""
### {tc['id']} ({tc['category']} - {tc['difficulty']})
**Question**: {tc['question']}
**Overall Score**: {ev['overall_score']}/10
**Hallucination**: {'⚠️ Yes' if ev['hallucination_detected'] else '✅ No'}
**Suggestions**: {ev['improvement_suggestions']}
---"""
        
        return report


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    # Initialize evaluator
    evaluator = RAGEvaluator()
    
    # Example: Define your chatbot function
    def my_chatbot(question: str) -> tuple[str, str]:
        """
        Replace this with your actual chatbot implementation.
        Should return (response, retrieved_context)
        """
        # This is a placeholder - replace with your actual RAG chain
        response = "This is a placeholder response"
        context = "Retrieved context would go here"
        return response, context
    
    # Run evaluation
    # results = evaluator.evaluate_batch(
    #     test_cases=PEP_EVALUATION_DATASET,
    #     chatbot_fn=my_chatbot,
    # )
    
    # Generate report
    # report = evaluator.generate_report(results)
    # print(report)
    
    # Or evaluate a single response
    single_result = evaluator.evaluate_single(
        question="What is a PEP?",
        response="A PEP is a politically exposed person who holds a government position.",
        ground_truth="A PEP is an individual who is or has been entrusted with a prominent public function...",
        retrieved_context="From CBN guidelines: PEP definition includes...",
    )
    print(single_result.model_dump_json(indent=2))