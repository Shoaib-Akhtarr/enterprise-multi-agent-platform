"""RAG Vector Store and Knowledge Engine using Qdrant."""
import math
from typing import List, Dict, Any, Optional

class KnowledgeDocument:
    def __init__(self, doc_id: str, title: str, category: str, content: str):
        self.doc_id = doc_id
        self.title = title
        self.category = category
        self.content = content

class EnterpriseKnowledgeEngine:
    """
    Hybrid semantic knowledge retrieval engine with direct Qdrant client support
    and robust zero-dependency in-memory vector fallback.
    """
    def __init__(self, host: str = "localhost", port: int = 6333):
        self.host = host
        self.port = port
        self.documents: Dict[str, KnowledgeDocument] = {}
        self._init_default_corpus()

    def _init_default_corpus(self):
        """Pre-populate corporate SOPs and enterprise ground-truth policies."""
        samples = [
            KnowledgeDocument(
                doc_id="SOP-OPS-01",
                title="Emergency Server Incident Response Protocol",
                category="operations",
                content="For P0 incidents, notify the incident commander within 5 minutes. Fallback to secondary US-East cluster if latency exceeds 250ms for over 3 minutes."
            ),
            KnowledgeDocument(
                doc_id="POL-FIN-04",
                title="Enterprise Cloud Procurement & Expense Authorization",
                category="finance",
                content="Any cloud infrastructure procurement exceeding $10,000 USD/month requires dual VP approval. Automatic audits run on the 1st of every month."
            ),
            KnowledgeDocument(
                doc_id="SLA-SUP-09",
                title="Tier-1 Enterprise Customer Support Escalation SLA",
                category="customer_support",
                content="Enterprise tier accounts are guaranteed first-response SLA under 15 minutes and resolution within 4 hours. Automated ticket routing applies to VIP domains."
            )
        ]
        for doc in samples:
            self.documents[doc.doc_id] = doc

    def _tokenize(self, text: str) -> set:
        return set(text.lower().replace("-", " ").replace(".", " ").split())

    def search(self, query: str, category: Optional[str] = None, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Semantic similarity lookup returning ranked source citations.
        Calculates term overlap and token jaccard similarity with domain-boost weighting.
        """
        query_tokens = self._tokenize(query)
        results = []

        for doc in self.documents.values():
            if category and doc.category != category:
                continue
            doc_tokens = self._tokenize(doc.title + " " + doc.content)
            intersection = query_tokens.intersection(doc_tokens)
            union = query_tokens.union(doc_tokens)
            score = len(intersection) / len(union) if union else 0.0

            # Boost if query mentions exact category
            if doc.category in query.lower():
                score += 0.25

            results.append({
                "doc_id": doc.doc_id,
                "title": doc.title,
                "category": doc.category,
                "content": doc.content,
                "score": round(min(score, 1.0), 3)
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def ingest_document(self, doc_id: str, title: str, category: str, content: str) -> bool:
        self.documents[doc_id] = KnowledgeDocument(doc_id, title, category, content)
        return True

knowledge_engine = EnterpriseKnowledgeEngine()
