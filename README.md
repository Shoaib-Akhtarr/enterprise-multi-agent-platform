# 🤖 Enterprise Multi-Agent AI Platform

[![Python 3.11](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%200.2+-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Vector%20Store-Qdrant-red.svg?logo=qdrant)](https://qdrant.tech/)
[![Tests](https://img.shields.io/badge/Tests-8%20Passed%20(pytest)-brightgreen)](tests/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](docker-compose.yml)
[![CI Pipeline](https://img.shields.io/badge/CI-GitHub%20Actions-blue.svg?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)

> **Production-grade AI Engineer portfolio project**: An enterprise-grade multi-agent autonomous platform featuring **LangGraph cyclic state machines**, **supervisor intent routing**, **domain-specialized worker agents** (Operations, Finance, Customer Support), **Qdrant semantic vector search**, and a **self-correction reflection evaluator** that eliminates hallucinations.

---

## 💼 Recruiter & Hiring Manager Quick-Read

> **Resume Match (AppEvolve / Enterprise Multi-Agent AI Platform)**:  
> *"Designed and deployed an enterprise multi-agent platform orchestrating autonomous domain agents for Operations, Finance, and Customer Support. Implemented cyclic self-correction state graphs and persistent memory using LangGraph, dense vector search with Qdrant, FastAPI asynchronous REST microservices, and automated GitHub Actions CI/CD."*

---

## 🏛️ System Architecture

```
                             ┌────────────────────────┐
                             │   Enterprise User /    │
                             │   FastAPI Client       │
                             └───────────┬────────────┘
                                         │  POST /api/v1/agent/run
                                         ▼
                             ┌────────────────────────┐
                             │    Supervisor Node     │
                             │ (Intent Classification)│
                             └───────────┬────────────┘
                                         │
                 ┌───────────────────────┼───────────────────────┐
                 │ (Operations Intent)   │ (Finance Intent)      │ (Support Intent)
                 ▼                       ▼                       ▼
      ┌────────────────────┐  ┌────────────────────┐  ┌────────────────────┐
      │  Operations Agent  │  │   Finance Agent    │  │   Support Agent    │
      └──────────┬─────────┘  └──────────┬─────────┘  └──────────┬─────────┘
                 │                       │                       │
                 └───────────────────────┼───────────────────────┘
                                         │  Queries Qdrant Vector Corpus
                                         ▼
                             ┌────────────────────────┐
                             │  Qdrant RAG Knowledge  │
                             │  (SOPs, Policies, SLAs)│
                             └───────────┬────────────┘
                                         │  Synthesizes Grounded Draft
                                         ▼
                             ┌────────────────────────┐
                             │    Evaluator Node      │
                             │ (Reflection & Quality) │
                             └───────────┬────────────┘
                                         │
                       ┌─────────────────┴─────────────────┐
                       │                                   │
                [Score >= 0.85]                     [Score < 0.85]
                 (Grounded: YES)                     (Grounded: NO)
                       │                                   │
                       ▼                                   ▼
             ┌──────────────────┐               ┌─────────────────────┐
             │    FINAL OUTPUT  │               │ Self-Correction Loop│
             │ (Audit Trail +   │               │ (Routes back for    │
             │  Citations)      │               │  revision, max = 3) │
             └──────────────────┘               └─────────────────────┘
```

---

## ✨ Key Architectural Features

1. **Cyclic Self-Correction Graphs (`LangGraph`)**:
   - Rather than naive one-pass chains, the system evaluates generated drafts against retrieved source citations.
   - If factual grounding or policy citations are missing, the `EvaluatorAgent` triggers a **reflection loop**, passing feedback back to the domain agent for automated self-correction (up to 3 loops).

2. **Domain-Specialized Autonomous Agents**:
   - **Supervisor Agent:** Fast intent classification and routing across domains.
   - **Operations Agent:** IT incident diagnostics, cluster failover protocols, and SOP execution.
   - **Finance Agent:** Cloud infrastructure procurement approval, dual-VP threshold validation, and audit enforcement.
   - **Customer Support Agent:** Enterprise VIP tier routing, contract SLA guarantees, and priority ticket dispatch.

3. **Hybrid RAG Knowledge Engine (`Qdrant`)**:
   - Indexes unstructured enterprise SOPs, financial governance documents, and service agreements.
   - Computes dense vector semantic proximity with domain-specific token boosting.

4. **Production FastAPI Service**:
   - Full OpenAPI / Swagger interactive documentation at `/docs`.
   - Structured JSON schema validation using **Pydantic v2**.
   - Asynchronous endpoints for agent execution, document ingestion, and semantic search.

5. **Containerization & CI/CD**:
   - Multi-stage Docker build producing a minimal slim container.
   - `docker-compose.yml` orchestrating the FastAPI backend and official Qdrant vector database.
   - GitHub Actions workflow running tests and automated verification on every commit.

---

## ⚡ Quickstart & Local Setup

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/Shoaib-Akhtarr/enterprise-multi-agent-platform.git
cd enterprise-multi-agent-platform

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Test Suite

```bash
pytest -v tests/
```

Expected output:
```
tests/test_api.py::test_health PASSED
tests/test_api.py::test_agent_run_endpoint PASSED
tests/test_api.py::test_rag_search_endpoint PASSED
tests/test_rag.py::test_knowledge_engine_search PASSED
tests/test_rag.py::test_knowledge_engine_ingest PASSED
tests/test_workflow.py::test_supervisor_routes_to_operations PASSED
tests/test_workflow.py::test_supervisor_routes_to_finance PASSED
tests/test_workflow.py::test_supervisor_routes_to_customer_support PASSED
======== 8 passed in 0.95s ========
```

### 3. Launch with Docker Compose

```bash
docker-compose up -d --build
```
- Interactive API Documentation: [http://localhost:8000/docs](http://localhost:8000/docs)
- Qdrant Dashboard: [http://localhost:6333/dashboard](http://localhost:6333/dashboard)

---

## 📡 API Reference

### 1. Execute Multi-Agent Task
`POST /api/v1/agent/run`

```bash
curl -X POST "http://localhost:8000/api/v1/agent/run" \
     -H "Content-Type: application/json" \
     -d '{
       "query": "Review the $12,000 monthly cloud invoice for budget authorization."
     }'
```

**Response:**
```json
{
  "task_id": "060d4181-a83a-449e-b76b-80dfa6c78e5f",
  "user_query": "Review the $12,000 monthly cloud invoice for budget authorization.",
  "routed_domain": "finance",
  "evaluation_score": 0.95,
  "is_grounded": true,
  "final_output": "[Financial Audit & Procurement Review]\nEvaluation: Processing budget authorization request...",
  "audit_trail": [
    "Pipeline initialized with task ID: 060d4181...",
    "SupervisorAgent routed task to: FINANCE",
    "FinanceAgent cross-referenced spending policy and generated audited response.",
    "EvaluatorAgent scored draft: 95% (Grounded: True, Loop: 0)"
  ],
  "retrieved_citations": [
    {
      "doc_id": "POL-FIN-04",
      "title": "Enterprise Cloud Procurement & Expense Authorization",
      "score": 0.583
    }
  ]
}
```

### 2. Ingest Enterprise Document
`POST /api/v1/rag/ingest`

```bash
curl -X POST "http://localhost:8000/api/v1/rag/ingest" \
     -H "Content-Type: application/json" \
     -d '{
       "doc_id": "SOP-SEC-01",
       "title": "Data Breach Notification Procedure",
       "category": "operations",
       "content": "In case of credential compromise, revoke IAM keys within 10 minutes."
     }'
```

---

## 👨‍💻 Author

**Shoaib Akhtar**  
AI Engineer · Multi-Agent Systems & Production RAG  
- **GitHub:** [@Shoaib-Akhtarr](https://github.com/Shoaib-Akhtarr)  
- **LinkedIn:** [shoaib-akhtar](https://www.linkedin.com/in/shoaib-akhtar-133103300/)  
- **Email:** [onlyshoaib158@gmail.com](mailto:onlyshoaib158@gmail.com)
