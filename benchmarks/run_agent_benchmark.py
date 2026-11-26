import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.graph.workflow import agent_graph


def main():
    cases = [
        ("Approve Q4 GPU infrastructure budget and vendor invoice", "finance"),
        ("VIP client reported API SLA breach, open urgent ticket", "customer_support"),
        ("Mitigate high CPU latency spike in production worker pods", "operations"),
    ]
    results = []
    correct = 0
    for idx, (q, expected) in enumerate(cases, 1):
        t0 = time.perf_counter()
        out = agent_graph.invoke({
            "task_id": f"bench-{idx}",
            "user_query": q,
            "routed_domain": None,
            "extracted_entities": {},
            "retrieved_knowledge": [],
            "draft_response": None,
            "evaluation_score": 0.0,
            "evaluation_feedback": None,
            "revision_count": 0,
            "is_grounded": False,
            "final_output": None,
            "audit_trail": [],
        })
        ms = round((time.perf_counter() - t0) * 1000, 2)
        ok = out["routed_domain"] == expected
        if ok:
            correct += 1
        results.append({
            "query": q,
            "expected_domain": expected,
            "routed_domain": out["routed_domain"],
            "is_grounded": out["is_grounded"],
            "evaluation_score": out["evaluation_score"],
            "latency_ms": ms,
        })

    train_metrics = json.load(open(os.path.join(ROOT, "benchmarks", "training_metrics.json"), "r", encoding="utf-8"))
    report = {
        "supervisor_cv_accuracy": train_metrics["cv_5fold_accuracy_mean"],
        "supervisor_cv_macro_f1": train_metrics["cv_5fold_macro_f1_mean"],
        "e2e_routing_accuracy": round(correct / len(cases), 4),
        "cases": results,
    }
    with open(os.path.join(ROOT, "benchmarks", "benchmark_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = (
        "# Enterprise Multi-Agent Platform Benchmark\n\n"
        f"- **Trained ML Supervisor Router (5-Fold CV):** Accuracy = **{report['supervisor_cv_accuracy']}**, Macro-F1 = **{report['supervisor_cv_macro_f1']}**\n"
        f"- **End-to-End Workflow Routing Accuracy:** **{report['e2e_routing_accuracy']*100:.1f}%**\n"
    )
    with open(os.path.join(ROOT, "benchmarks", "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
