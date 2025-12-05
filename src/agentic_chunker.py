from langchain_core.prompts import ChatPromptTemplate
import uuid
from langchain_openai import ChatOpenAI
import os
from typing import Optional, List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class ChunkAnalysis(BaseModel):
    """Structured output for chunk analysis."""

    title: str = Field(description="Brief 2-5 word title for the chunk")
    summary: str = Field(description="1-2 sentence summary of the chunk content")
    key_topics: List[str] = Field(description="3-5 key topics or entities mentioned")
    hypothetical_questions: List[str] = Field(
        description="2-3 questions this chunk would answer"
    )


class AgenticChunker:
    def __init__(self, openai_api_key: Optional[str] = None) -> None:
        self.chunks = []
        self.id_truncate_limit = 5

        if openai_api_key is None:
            openai_api_key = os.getenv("OPENAI_API_KEY")

        if openai_api_key is None:
            raise ValueError(
                "API key is not provided and not found in environment variables"
            )

        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            openai_api_key=openai_api_key,
            temperature=0,
        )
        self.structured_llm = self.llm.with_structured_output(ChunkAnalysis)

    def _analyze_chunk(self, text: str, metadata: dict) -> ChunkAnalysis:
        """Analyze a chunk and extract structured information for better retrieval."""

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an expert document analyst specializing in regulatory, legal, and financial documents.

                    Your task is to analyze a text segment and produce metadata that will optimize semantic search retrieval.

                    Guidelines:
                    - **Title**: Create a concise 2-5 word title. Generalize specific terms to broader categories when appropriate.
                    Examples: "PEP Definition" → "Customer Classification", "June 2023" → "Effective Dates"
                    - **Summary**: Write a dense, informative 1-2 sentence summary capturing the key information.
                    - **Key Topics**: Extract specific entities, concepts, regulations, or terms that someone might search for.
                    - **Hypothetical Questions**: Write 2-3 natural questions a user might ask that this chunk would answer.
                    These should be realistic queries, not just rephrased content.

                    Context about the source document:
                    - Document Title: {doc_title}
                    - Document Date: {doc_date}
                    - Keywords: {doc_keywords}
                    """,
                ),
                (
                    "user",
                    "Analyze this text segment:\n\n{chunk_text}",
                ),
            ]
        )

        runnable = prompt | self.structured_llm

        analysis = runnable.invoke(
            {
                "chunk_text": text,
                "doc_title": metadata.get("title", "Unknown"),
                "doc_date": metadata.get("document_date", "Unknown"),
                "doc_keywords": metadata.get("keywords", ""),
            }
        )

        return analysis

    def _create_new_chunk(self, doc_text: dict) -> dict:
        """Create a new chunk with rich metadata for retrieval."""
        chunk_id = str(uuid.uuid4())[: self.id_truncate_limit]
        text = doc_text["text"]
        metadata = doc_text["metadata"]

        analysis = self._analyze_chunk(text, metadata)

        chunk = {
            "id": chunk_id,
            "text": text,
            # Enhanced text for embedding (combines multiple representations)
            "embedding_text": self._create_embedding_text(text, analysis),
            # Structured metadata for filtering and display
            "metadata": {
                **metadata,  # Preserve original metadata
                "chunk_title": analysis.title,
                "chunk_summary": analysis.summary,
                "key_topics": analysis.key_topics,
                "hypothetical_questions": analysis.hypothetical_questions,
            },
        }

        self.chunks.append(chunk)
        return chunk

    def _create_embedding_text(
        self, original_text: str, analysis: ChunkAnalysis
    ) -> str:
        """
        Create enriched text for embedding that improves retrieval.
        This technique (sometimes called HyDE or contextual embedding) helps
        match user queries to relevant chunks.
        """
        questions_text = "\n".join(f"Q: {q}" for q in analysis.hypothetical_questions)
        topics_text = ", ".join(analysis.key_topics)

        return f"""Title: {analysis.title}
Summary: {analysis.summary}
Topics: {topics_text}
Related Questions:
{questions_text}

Content:
{original_text}"""

    def process_segments(self, segments: List[dict]) -> List[dict]:
        """Process multiple segments and return enriched chunks."""
        for segment in segments:
            self._create_new_chunk(segment)
        return self.chunks
