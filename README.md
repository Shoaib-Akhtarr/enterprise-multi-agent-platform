# 🤖 Enterprise Multi-Agent AI Platform

[![Python 3.11](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Vector%20Store-Qdrant-red.svg?logo=qdrant)](https://qdrant.tech/)

Supervisor-routed multi-agent orchestration engine built with **LangGraph**, **Qdrant** (`qdrant-client` vector storage with category payload filtering), **FastAPI**, and a trained **Scikit-Learn TF-IDF + Logistic Regression Supervisor Router** (`artifacts/supervisor_router.joblib`).

## Architecture Highlights
- **ML Intent Supervisor:** 5-fold CV Accuracy = **0.8139**, Macro-F1 = **0.8013** across Finance, Customer Support, and Operations workflows.
- **Qdrant Knowledge Store (`app/rag/engine.py`):** Embeds ingested SOP/policy documents into Qdrant (`QDRANT_URL` or embedded `:memory:`) with category-filtered cosine search.
- **Reflection Loop:** Evaluator node verifies retrieved citation grounding and triggers bounded revision cycles.

## Run Tests & Benchmark
```bash
python training/train_supervisor_router.py
python benchmarks/run_agent_benchmark.py
pytest -v tests/
```
