# Note: Portions of this evaluation script were drafted with AI assistance
# in accordance with module assessment guidelines for documenting AI tool usage.

from pathlib import Path
import numpy as np
import pandas as pd

from .paths import DATA_DIR
from .rules import get_knowledge_base
from .inference import ForwardChainingEngine, BackwardChainingEngine


def row_to_facts(row: pd.Series) -> dict:
    """Extracts initial symbolic working-memory facts from a test record."""
    return {
        "AgeGroup": row["AgeGroup"],
        "WorkHours": row["WorkHours"],
        "CapitalStatus": row["CapitalStatus"],
        "education": row["education"],
        "marital.status": row["marital.status"],
        "occupation": row["occupation"],
        "workclass": row["workclass"],
        "native.country": row["native.country"],
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, checks: np.ndarray, latencies: np.ndarray) -> dict:
    """Computes confusion matrix counts, classification metrics, and efficiency stats."""
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    accuracy = (tp + tn) / len(y_true) * 100.0
    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "MeanChecks": float(np.mean(checks)),
        "MeanLatencyMs": float(np.mean(latencies)),
    }


TEST_DATA = DATA_DIR / "adult_test.csv"


def evaluate_test_data(test_path: str | Path = TEST_DATA) -> tuple[dict, pd.DataFrame]:
    """Run the holdout evaluation and return metrics and rule-attribution data."""
    kb = get_knowledge_base()
    test_df = pd.read_csv(test_path, keep_default_na=False)
    y_true = (test_df["income"].to_numpy() == ">50K").astype(int)
    records = [row_to_facts(row) for _, row in test_df.iterrows()]

    # Evaluate System A (Forward Chaining)
    fwd_engine = ForwardChainingEngine(kb)
    fwd_preds, fwd_checks, fwd_lats = [], [], []
    for facts in records:
        res = fwd_engine.infer(facts)
        fwd_preds.append(1 if res["prediction"] == ">50K" else 0)
        fwd_checks.append(res["checks"])
        fwd_lats.append(res["latency_ms"])

    results_summary = {
        "System A (Forward)": compute_metrics(
            y_true, np.array(fwd_preds), np.array(fwd_checks), np.array(fwd_lats)
        )
    }

    # Evaluate System B (Backward Chaining) across calibrated CF thresholds
    high_rule_ids = ["L2_HIGH_1", "L2_HIGH_2", "L2_HIGH_3", "L2_HIGH_4", "L2_HIGH_5"]
    rule_fires = {rid: 0 for rid in high_rule_ids}
    rule_tps = {rid: 0 for rid in high_rule_ids}

    for tau in [0.70, 0.75, 0.85, 0.90]:
        bwd_engine = BackwardChainingEngine(kb, threshold=tau)
        bwd_preds, bwd_checks, bwd_lats = [], [], []
        for idx, facts in enumerate(records):
            res = bwd_engine.infer(facts)
            bwd_preds.append(1 if res["prediction"] == ">50K" else 0)
            bwd_checks.append(res["checks"])
            bwd_lats.append(res["latency_ms"])
            if tau == 0.70:
                for rid in res["fired_l2"]:
                    rule_fires[rid] += 1
                    if y_true[idx] == 1:
                        rule_tps[rid] += 1

        results_summary[f"System B (Backward, tau={tau:.2f})"] = compute_metrics(
            y_true, np.array(bwd_preds), np.array(bwd_checks), np.array(bwd_lats)
        )

    rule_rows = []
    for rid in high_rule_ids:
        fires = rule_fires[rid]
        tps = rule_tps[rid]
        prec = (tps / fires * 100.0) if fires > 0 else 0.0
        rule_rows.append({"RuleID": rid, "Fires": fires, "TruePositives": tps, "PrecisionPct": prec})
    return results_summary, pd.DataFrame(rule_rows)


def main() -> None:
    results_summary, rule_stats_df = evaluate_test_data()
    summary_df = pd.DataFrame(results_summary).T
    first = next(iter(results_summary.values()))
    test_size = sum(first[key] for key in ("TP", "TN", "FP", "FN"))
    print(f"=== Test-Set Evaluation Summary (N = {test_size:,}) ===")
    print(summary_df.to_string())
    print("\n=== Layer 2 High-Income Rule Attribution ===")
    print(rule_stats_df.to_string(index=False))


if __name__ == "__main__":
    main()
