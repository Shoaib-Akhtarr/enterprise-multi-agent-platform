import pytest
from app.graph.workflow import agent_graph

def test_supervisor_routes_to_operations():
    initial_state = {
        "task_id": "test-ops-01",
        "user_query": "The cluster latency in production is elevated and needs incident mitigation.",
        "routed_domain": None,
        "extracted_entities": {},
        "retrieved_knowledge": [],
        "draft_response": None,
        "evaluation_score": 0.0,
        "evaluation_feedback": None,
        "revision_count": 0,
        "is_grounded": False,
        "final_output": None,
        "audit_trail": []
    }
    result = agent_graph.invoke(initial_state)
    assert result["routed_domain"] == "operations"
    assert result["is_grounded"] is True
    assert result["evaluation_score"] >= 0.85
    assert len(result["audit_trail"]) >= 3

def test_supervisor_routes_to_finance():
    initial_state = {
        "task_id": "test-fin-01",
        "user_query": "We need to authorize an expense of $15,000 for cloud procurement budget.",
        "routed_domain": None,
        "extracted_entities": {},
        "retrieved_knowledge": [],
        "draft_response": None,
        "evaluation_score": 0.0,
        "evaluation_feedback": None,
        "revision_count": 0,
        "is_grounded": False,
        "final_output": None,
        "audit_trail": []
    }
    result = agent_graph.invoke(initial_state)
    assert result["routed_domain"] == "finance"
    assert result["is_grounded"] is True
    assert "Procurement" in result["final_output"] or "Financial" in result["final_output"]

def test_supervisor_routes_to_customer_support():
    initial_state = {
        "task_id": "test-sup-01",
        "user_query": "Escalate priority ticket for enterprise VIP client requesting SLA resolution.",
        "routed_domain": None,
        "extracted_entities": {},
        "retrieved_knowledge": [],
        "draft_response": None,
        "evaluation_score": 0.0,
        "evaluation_feedback": None,
        "revision_count": 0,
        "is_grounded": False,
        "final_output": None,
        "audit_trail": []
    }
    result = agent_graph.invoke(initial_state)
    assert result["routed_domain"] == "customer_support"
    assert result["is_grounded"] is True
    assert "SLA" in result["final_output"]
