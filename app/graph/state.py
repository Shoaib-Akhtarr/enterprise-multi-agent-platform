from typing import List, Dict, Any, Optional, TypedDict, Annotated
import operator

class SourceCitation(TypedDict):
    title: str
    snippet: str
    relevance_score: float

class AgentState(TypedDict):
    """
    State contract managed across cyclic LangGraph execution.
    Maintains persistent memory, evaluation scores, and audit trails.
    """
    task_id: str
    user_query: str
    routed_domain: Optional[str]  # 'operations' | 'finance' | 'customer_support'
    extracted_entities: Dict[str, Any]
    retrieved_knowledge: List[SourceCitation]
    draft_response: Optional[str]
    evaluation_score: float
    evaluation_feedback: Optional[str]
    revision_count: int
    is_grounded: bool
    final_output: Optional[str]
    audit_trail: Annotated[List[str], operator.add]
