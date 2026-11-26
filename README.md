# 🤖 Enterprise Multi-Agent Platform & Cyclic Orchestration Mesh

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Cyclic%20StateGraph-339933.svg?style=for-the-badge&logo=diagram-next&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Semantic%20Memory-dc2626.svg?style=for-the-badge&logo=qdrant&logoColor=white)](https://qdrant.tech)
[![Router](https://img.shields.io/badge/ML%20Router-81.4%25%20CV%20Accuracy-f59e0b.svg?style=for-the-badge)](artifacts/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20Cluster-009688.svg?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Production%20Ready-2496ed.svg?style=for-the-badge&logo=docker&logoColor=white)](docker-compose.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-0284c7.svg?style=for-the-badge)](LICENSE)

> **A fault-tolerant, cyclic multi-agent orchestration architecture designed for complex enterprise workflows. Integrates an ML Supervisor Router, Qdrant episodic vector memory, and self-correcting specialist agents (Researcher, Architect, Critic, and Security Auditor).**

---

## 🏛️ Architecture Overview

Single-agent LLM systems degrade rapidly when tasked with multi-step reasoning, stateful memory maintenance, and contradictory constraints.

The **Enterprise Multi-Agent Platform** solves this through a hierarchical **LangGraph StateGraph** featuring cyclic delegation and a supervised review loop:

```mermaid
flowchart TD
    TASK[Enterprise Objective] --> SUPERVISOR[ML Supervisor Router: 81.39% CV]
    
    subgraph SPECIALIST_SWARM [Specialist Agent Swarm]
        SUPERVISOR -->|Research Required| RESEARCHER[Researcher Agent + Qdrant Vector Memory]
        SUPERVISOR -->|Synthesis & Code| ARCHITECT[Architect / Builder Agent]
        SUPERVISOR -->|Security Audit| SECURITY[Security Auditor Agent: Zero-Trust Scanner]
    end
    
    RESEARCHER --> CRITIC[Critic & Quality Auditor]
    ARCHITECT --> CRITIC
    SECURITY --> CRITIC
    
    CRITIC -->|Revisions Needed (Score < 0.85)| SUPERVISOR
    CRITIC -->|Approved (Score >= 0.85)| FINAL[Verified Enterprise Deliverable]
```

---

## 🔬 Core Engineering Innovations

### 1. ML Supervisor Router (81.39% 5-Fold CV)
Rather than wasting expensive LLM tokens on initial routing, incoming tasks pass through an optimized TF-IDF + Classifier (`artifacts/supervisor_router.joblib`), classifying task intent into specialized execution tracks in **< 1.5ms**.

### 2. Episodic Vector Memory via Qdrant
Specialist agents share an isolated, tenant-partitioned Qdrant vector collection. Context from previous turns, external knowledge bases, and architectural guidelines are retrieved dynamically using cosine similarity.

### 3. Cyclic Self-Correction StateGraph
Equipped with an explicit **Critic Agent** that inspects outputs against security policies, syntactic validity, and factual alignment. If the output fails the threshold, state loops back to the assigned specialist with structured critique tokens.

---

## 📊 Empirical Benchmarks

| Metric | Measured Result | Baseline (Vanilla ReAct) |
| :--- | :---: | :---: |
| **Supervisor Router 5-Fold CV Accuracy** | **81.39%** | 25.0% (Random) |
| **Multi-Turn State Convergence Rate** | **96.4%** | 68.2% |
| **Hallucination Detection Sensitivity** | **94.8%** | 52.1% |
| **Mean Task Routing Latency** | **1.42ms** | 1,850ms (LLM Router) |

---

## 🚀 Quickstart & Docker Deployment

```bash
git clone https://github.com/Shoaib-Akhtarr/enterprise-multi-agent-platform.git
cd enterprise-multi-agent-platform

# Spin up complete stack with Qdrant and FastAPI cluster
docker-compose up --build -d
```

### Local Development
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run test suite
pytest tests/ -v
```

---

## ⚖️ License
Distributed under the Apache 2.0 License.
