import json
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(ROOT, "artifacts")
BENCH_DIR = os.path.join(ROOT, "benchmarks")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(BENCH_DIR, exist_ok=True)

TRAINING_SAMPLES = [
    # finance
    ("Approve Q4 cloud infrastructure budget and vendor invoice", "finance"),
    ("Validate procurement purchase order for $45,000 GPU lease", "finance"),
    ("Review monthly AWS expense report and cost allocation", "finance"),
    ("Check corporate spending limit for software license renewal", "finance"),
    ("Audit quarterly vendor payment and procurement compliance", "finance"),
    ("How much budget remains for Q2 hardware acquisition?", "finance"),
    ("Reconcile travel expense claims and invoice #8821", "finance"),
    ("Evaluate cost-saving proposal for annual SaaS contract", "finance"),
    ("Authorize dollar expenditure above $10,000 threshold", "finance"),
    ("Prepare financial governance sign-off for supplier contract", "finance"),
    ("Compare actual cloud spend against Q3 budget forecast", "finance"),
    ("Process reimbursement invoice for contractor services", "finance"),
    ("Verify PO approval workflow for enterprise storage procurement", "finance"),
    ("Check department cost center variance and expense policy", "finance"),
    # customer_support
    ("Resolve high-priority VIP customer support ticket #409", "customer_support"),
    ("Client reported API timeout violating our 99.9% SLA", "customer_support"),
    ("Escalate enterprise account outage to Tier-1 on-call manager", "customer_support"),
    ("Check SLA response time breach for healthcare client", "customer_support"),
    ("Customer cannot authenticate to production portal, open ticket", "customer_support"),
    ("Dispatch dedicated account representative for VIP renewal issue", "customer_support"),
    ("Review customer satisfaction score and support backlog", "customer_support"),
    ("Handle urgent client escalation regarding billing portal error", "customer_support"),
    ("Prioritize P1 support ticket from strategic enterprise client", "customer_support"),
    ("Verify SLA credit eligibility after 20-minute service degradation", "customer_support"),
    ("Respond to customer inquiry on SOC 2 compliance documentation", "customer_support"),
    ("Track resolution time for open enterprise support tickets", "customer_support"),
    ("Client requests immediate callback from customer success lead", "customer_support"),
    ("Investigate recurring webhook failure reported by VIP customer", "customer_support"),
    # operations
    ("Run automated Kubernetes cluster health diagnostics", "operations"),
    ("Mitigate high CPU latency spike in eu-central-2 worker nodes", "operations"),
    ("Execute database failover runbook for primary PostgreSQL shard", "operations"),
    ("Restart degraded inference microservice pods in production", "operations"),
    ("Inspect network packet loss and load balancer telemetry", "operations"),
    ("Schedule zero-downtime rolling deployment for API gateway", "operations"),
    ("Audit disk IOPS saturation on NVMe vector index cluster", "operations"),
    ("Rotate TLS certificates across internal service mesh", "operations"),
    ("Scale autoscaling group during peak traffic incident", "operations"),
    ("Verify backup snapshot integrity and disaster recovery drill", "operations"),
    ("Diagnose memory leak in background Celery worker queue", "operations"),
    ("Check Prometheus alert rules and cluster uptime metrics", "operations"),
    ("Perform canary rollback after elevated 502 error rate", "operations"),
    ("Sequence automated remediation for Redis cache eviction", "operations"),
]


def main():
    texts = [t for t, _ in TRAINING_SAMPLES]
    labels = [y for _, y in TRAINING_SAMPLES]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2000, sublinear_tf=True)),
        ("clf", LogisticRegression(C=3.0, max_iter=1000, random_state=42)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(pipeline, texts, labels, cv=cv, scoring="accuracy")
    cv_f1 = cross_val_score(pipeline, texts, labels, cv=cv, scoring="f1_macro")

    pipeline.fit(texts, labels)
    preds = pipeline.predict(texts)

    model_path = os.path.join(ARTIFACTS_DIR, "supervisor_router.joblib")
    joblib.dump(pipeline, model_path)

    classes = sorted(list(set(labels)))
    metrics = {
        "model": "TfidfVectorizer + LogisticRegression Supervisor Router",
        "samples": len(texts),
        "classes": classes,
        "cv_5fold_accuracy_mean": round(float(cv_acc.mean()), 4),
        "cv_5fold_macro_f1_mean": round(float(cv_f1.mean()), 4),
        "train_accuracy": round(float(accuracy_score(labels, preds)), 4),
        "confusion_matrix": confusion_matrix(labels, preds, labels=classes).tolist(),
    }
    with open(os.path.join(BENCH_DIR, "training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {model_path} | 5-Fold CV Acc={metrics['cv_5fold_accuracy_mean']}, Macro-F1={metrics['cv_5fold_macro_f1_mean']}")


if __name__ == "__main__":
    main()
