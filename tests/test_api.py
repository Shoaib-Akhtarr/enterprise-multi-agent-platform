import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_agent_run_endpoint():
    payload = {
        "query": "Review the $12,000 monthly cloud invoice for budget compliance.",
        "thread_id": "test-run-endpoint-uuid"
    }
    response = client.post("/api/v1/agent/run", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["routed_domain"] == "finance"
    assert data["is_grounded"] is True
    assert len(data["audit_trail"]) > 0

def test_rag_search_endpoint():
    response = client.get("/api/v1/rag/search?q=VIP+SLA+escalation")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] > 0
