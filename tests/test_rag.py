import pytest
from app.rag.engine import EnterpriseKnowledgeEngine

def test_knowledge_engine_search():
    engine = EnterpriseKnowledgeEngine()
    results = engine.search("emergency incident cluster latency", category="operations")
    assert len(results) > 0
    assert results[0]["doc_id"] == "SOP-OPS-01"

def test_knowledge_engine_ingest():
    engine = EnterpriseKnowledgeEngine()
    ingested = engine.ingest_document(
        doc_id="CUSTOM-01",
        title="Custom Architecture Guideline",
        category="operations",
        content="Use gRPC for inter-service communication across microservices."
    )
    assert ingested is True
    found = engine.search("gRPC microservices inter-service")
    assert any(d["doc_id"] == "CUSTOM-01" for d in found)
