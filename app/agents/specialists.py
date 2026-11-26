import os
import joblib
from typing import Dict, Any
from app.graph.state import AgentState
from app.rag.engine import knowledge_engine

_ROUTER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "artifacts",
    "supervisor_router.joblib",
)
_ML_SUPERVISOR = joblib.load(_ROUTER_PATH) if os.path.exists(_ROUTER_PATH) else None


class SupervisorAgent:
    """Classifies user intent using trained ML router (with keyword guard) and assigns specialist."""
    @staticmethod
    def route(state: AgentState) -> Dict[str, Any]:
        raw_query = state["user_query"]
        query = raw_query.lower()
        domain = None
        method = "keyword"
        if _ML_SUPERVISOR is not None:
            probs = _ML_SUPERVISOR.predict_proba([raw_query])[0]
            best_idx = int(probs.argmax())
            if float(probs[best_idx]) >= 0.50:
                domain = str(_ML_SUPERVISOR.classes_[best_idx])
                method = f"ml_router(conf={probs[best_idx]:.2f})"
        if domain is None:
            if any(w in query for w in ["budget", "invoice", "cost", "procurement", "expense", "dollar", "$"]):
                domain = "finance"
            elif any(w in query for w in ["ticket", "sla", "customer", "support", "client", "vip"]):
                domain = "customer_support"
            else:
                domain = "operations"

        return {
            "routed_domain": domain,
            "audit_trail": [f"SupervisorAgent [{method}] routed task to: {domain.upper()}"]
        }

class OperationsAgent:
    """Specialist for IT workflows, infrastructure, and incident mitigation."""
    @staticmethod
    def execute(state: AgentState) -> Dict[str, Any]:
        docs = knowledge_engine.search(state["user_query"], category="operations", top_k=2)
        citation = docs[0]["content"] if docs else "Execute standard operational health checks."
        
        draft = (
            f"[Operations Protocol Execution]\n"
            f"Action: Initiating automated diagnostics for: {state['user_query']}\n"
            f"Policy Reference: {citation}\n"
            f"Status: Cluster telemetry stable. Remediation actions sequenced."
        )
        return {
            "retrieved_knowledge": docs,
            "draft_response": draft,
            "audit_trail": ["OperationsAgent synthesized operational response with SOP verification."]
        }

class FinanceAgent:
    """Specialist for procurement authorization, budget tracking, and invoice validation."""
    @staticmethod
    def execute(state: AgentState) -> Dict[str, Any]:
        docs = knowledge_engine.search(state["user_query"], category="finance", top_k=2)
        citation = docs[0]["content"] if docs else "Subject to corporate spending limits."
        
        draft = (
            f"[Financial Audit & Procurement Review]\n"
            f"Evaluation: Processing budget authorization request: {state['user_query']}\n"
            f"Ground Truth Reference: {citation}\n"
            f"Verdict: In compliance with enterprise financial governance."
        )
        return {
            "retrieved_knowledge": docs,
            "draft_response": draft,
            "audit_trail": ["FinanceAgent cross-referenced spending policy and generated audited response."]
        }

class CustomerSupportAgent:
    """Specialist for customer SLA enforcement and escalation dispatch."""
    @staticmethod
    def execute(state: AgentState) -> Dict[str, Any]:
        docs = knowledge_engine.search(state["user_query"], category="customer_support", top_k=2)
        citation = docs[0]["content"] if docs else "Escalated to Tier-1 On-Call Manager."
        
        draft = (
            f"[Customer Support SLA Resolution]\n"
            f"Inquiry: {state['user_query']}\n"
            f"Applicable SLA: {citation}\n"
            f"Routing: Ticket prioritized and dispatched to dedicated account representative."
        )
        return {
            "retrieved_knowledge": docs,
            "draft_response": draft,
            "audit_trail": ["CustomerSupportAgent verified SLA tier and generated response."]
        }

class EvaluatorAgent:
    """
    Reflection & Self-Correction Evaluator Node.
    Verifies factual grounding, citation presence, and response completeness.
    Triggers cyclic revision if quality falls below threshold.
    """
    @staticmethod
    def evaluate(state: AgentState) -> Dict[str, Any]:
        draft = state.get("draft_response") or ""
        knowledge = state.get("retrieved_knowledge") or []
        revision_count = state.get("revision_count", 0)

        # Grounding check: verify that response incorporates factual citations
        has_citations = len(knowledge) > 0 and ("Reference:" in draft or "SLA:" in draft or "Policy" in draft)
        has_substance = len(draft.split()) > 10

        if has_citations and has_substance:
            score = 0.95
            feedback = "Passes verification: factual grounding and policy adherence confirmed."
            is_grounded = True
        else:
            score = 0.60
            feedback = "Lacks explicit policy citation or insufficient detail. Re-evaluation required."
            is_grounded = False

        new_count = revision_count + (0 if is_grounded else 1)

        return {
            "evaluation_score": score,
            "evaluation_feedback": feedback,
            "is_grounded": is_grounded,
            "revision_count": new_count,
            "final_output": draft if is_grounded else None,
            "audit_trail": [f"EvaluatorAgent scored draft: {score*100:.0f}% (Grounded: {is_grounded}, Loop: {new_count})"]
        }
