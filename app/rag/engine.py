"""RAG Vector Store and Knowledge Engine backed by Qdrant."""
import os
import uuid
from typing import Any, Dict, List, Optional
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


class KnowledgeDocument:
    def __init__(self, doc_id: str, title: str, category: str, content: str):
        self.doc_id = doc_id
        self.title = title
        self.category = category
        self.content = content


class EnterpriseKnowledgeEngine:
    """
    Semantic knowledge retrieval engine using Qdrant vector indexing
    (remote server via QDRANT_URL or embedded :memory:) with TF-IDF+SVD dense projection.
    """

    COLLECTION = "enterprise_agent_knowledge"
    DIM = 64

    def __init__(self, host: str = "localhost", port: int = 6333):
        self.host = host
        self.port = port
        self.documents: Dict[str, KnowledgeDocument] = {}
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=1024, sublinear_tf=True)
        self.svd: Optional[TruncatedSVD] = None
        qurl = os.getenv("QDRANT_URL", "").strip()
        self.client = QdrantClient(url=qurl, timeout=5) if qurl else QdrantClient(":memory:")
        self._init_default_corpus()

    def _init_default_corpus(self) -> None:
        samples = [
            KnowledgeDocument(
                doc_id="SOP-OPS-01",
                title="Emergency Server Incident Response Protocol",
                category="operations",
                content="For P0 incidents, notify the incident commander within 5 minutes. Fallback to secondary US-East cluster if latency exceeds 250ms for over 3 minutes.",
            ),
            KnowledgeDocument(
                doc_id="POL-FIN-04",
                title="Enterprise Cloud Procurement & Expense Authorization",
                category="finance",
                content="Any cloud infrastructure procurement exceeding $10,000 USD/month requires dual VP approval. Automatic audits run on the 1st of every month.",
            ),
            KnowledgeDocument(
                doc_id="SLA-SUP-09",
                title="Tier-1 Enterprise Customer Support Escalation SLA",
                category="customer_support",
                content="Enterprise tier accounts are guaranteed first-response SLA under 15 minutes and resolution within 4 hours. Automated ticket routing applies to VIP domains.",
            ),
        ]
        for doc in samples:
            self.documents[doc.doc_id] = doc
        self._rebuild_qdrant()

    def _encode(self, texts: List[str], fit: bool = False) -> np.ndarray:
        mat = self.tfidf.fit_transform(texts) if fit else self.tfidf.transform(texts)
        if fit:
            n_comp = min(self.DIM, max(1, min(mat.shape) - 1))
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42).fit(mat) if n_comp >= 2 else None
        proj = self.svd.transform(mat) if self.svd is not None else mat.toarray()
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        cols = min(self.DIM, proj.shape[1])
        out[:, :cols] = proj[:, :cols]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms

    def _rebuild_qdrant(self) -> None:
        docs = list(self.documents.values())
        if not docs:
            return
        texts = [f"{d.title} {d.category} {d.content}" for d in docs]
        vecs = self._encode(texts, fit=True)
        if self.client.collection_exists(self.COLLECTION):
            self.client.delete_collection(self.COLLECTION)
        self.client.create_collection(
            collection_name=self.COLLECTION,
            vectors_config=qmodels.VectorParams(size=self.DIM, distance=qmodels.Distance.COSINE),
        )
        points = [
            qmodels.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, d.doc_id)),
                vector=vecs[i].tolist(),
                payload={"doc_id": d.doc_id, "title": d.title, "category": d.category, "content": d.content},
            )
            for i, d in enumerate(docs)
        ]
        self.client.upsert(collection_name=self.COLLECTION, points=points)

    def search(self, query: str, category: Optional[str] = None, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.documents:
            return []
        q_vec = self._encode([query])[0].tolist()
        q_filter = (
            qmodels.Filter(must=[qmodels.FieldCondition(key="category", match=qmodels.MatchValue(value=category))])
            if category
            else None
        )
        hits = self.client.query_points(
            collection_name=self.COLLECTION,
            query=q_vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        ).points
        return [
            {
                "doc_id": h.payload["doc_id"],
                "title": h.payload["title"],
                "category": h.payload["category"],
                "content": h.payload["content"],
                "score": round(max(0.0, min(1.0, float(h.score))), 3),
            }
            for h in hits
        ]

    def ingest_document(self, doc_id: str, title: str, category: str, content: str) -> bool:
        self.documents[doc_id] = KnowledgeDocument(doc_id, title, category, content)
        self._rebuild_qdrant()
        return True


knowledge_engine = EnterpriseKnowledgeEngine()
