from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import uuid
from app.graph.workflow import agent_graph
from app.rag.engine import knowledge_engine

router = APIRouter()

class TaskRequest(BaseModel):
    query: str = Field(..., description="Enterprise user query or instruction")
    thread_id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()))

class TaskResponse(BaseModel):
    task_id: str
    user_query: str
    routed_domain: str
    evaluation_score: float
    is_grounded: bool
    final_output: str
    audit_trail: List[str]
    retrieved_citations: List[Dict[str, Any]]

class DocumentIngestRequest(BaseModel):
    doc_id: str
    title: str
    category: str
    content: str

@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Enterprise Multi-Agent AI Platform",
        "version": "1.0.0"
    }

@router.post("/api/v1/agent/run", response_model=TaskResponse)
def run_agent_pipeline(request: TaskRequest):
    """
    Executes the multi-agent cyclic graph: supervisor classification,
    domain specialist execution, Qdrant semantic retrieval, and reflection evaluation.
    """
    initial_state = {
        "task_id": request.thread_id,
        "user_query": request.query,
        "routed_domain": None,
        "extracted_entities": {},
        "retrieved_knowledge": [],
        "draft_response": None,
        "evaluation_score": 0.0,
        "evaluation_feedback": None,
        "revision_count": 0,
        "is_grounded": False,
        "final_output": None,
        "audit_trail": [f"Pipeline initialized with task ID: {request.thread_id}"]
    }

    try:
        final_state = agent_graph.invoke(initial_state)
        return TaskResponse(
            task_id=final_state["task_id"],
            user_query=final_state["user_query"],
            routed_domain=final_state.get("routed_domain", "operations"),
            evaluation_score=final_state.get("evaluation_score", 1.0),
            is_grounded=final_state.get("is_grounded", True),
            final_output=final_state.get("final_output") or final_state.get("draft_response") or "Task completed.",
            audit_trail=final_state.get("audit_trail", []),
            retrieved_citations=final_state.get("retrieved_knowledge", [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failure: {str(e)}")

@router.post("/api/v1/rag/ingest")
def ingest_knowledge(doc: DocumentIngestRequest):
    """Ingests a new enterprise SOP or policy document into the knowledge engine."""
    success = knowledge_engine.ingest_document(
        doc_id=doc.doc_id,
        title=doc.title,
        category=doc.category,
        content=doc.content
    )
    return {"status": "success", "doc_id": doc.doc_id, "indexed": success}

@router.get("/api/v1/rag/search")
def search_knowledge(q: str, category: Optional[str] = None, limit: int = 3):
    """Searches the vector knowledge corpus."""
    results = knowledge_engine.search(query=q, category=category, top_k=limit)
    return {"query": q, "count": len(results), "results": results}
