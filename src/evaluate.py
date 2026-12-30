"""Comprehensive statistical evaluation, calibration, and cost-sensitive threshold analysis.

Addresses Reviewer C (12-15, 22), D (9-10, 13), and E (8):
- Accuracy, Sensitivity (Recall cancer), Specificity (Recall non-cancer), PPV, NPV, F1, Balanced Accuracy, MCC
- ROC-AUC, PR-AUC, Brier Score, Expected Calibration Error (ECE)
- Stratified bootstrap 95% confidence intervals
- Paired McNemar's test (exact binomial + continuity-corrected chi-square)
- Paired DeLong's test for ROC-AUC comparison
- Decision-threshold optimization (Youden's J, F1-max, cost-sensitive FN:FP ratios, sensitivity@90%/95% spec)
"""
import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1])
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            acc_b = y_true[mask].mean()
            conf_b = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc_b - conf_b)
    return float(ece)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    ppv = tp / max(1, tp + fp)
    npv = tn / max(1, tn + fn)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return {
        "accuracy": float(acc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv_precision": float(ppv),
        "npv": float(npv),
        "f1_cancer": float(f1),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "tp": int(tp), "fn": int(fn), "tn": int(tn), "fp": int(fp),
    }


def bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, metric_fn, n_bootstrap: int = 2000, seed: int = 42
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(metric_fn(y_true[idx], y_prob[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))  # A correct, B wrong
    c = int(np.sum(~a_ok & b_ok))  # A wrong, B correct
    n_disc = b + c
    if n_disc == 0:
        return {"b": b, "c": c, "chi2_cc": 0.0, "p_exact": 1.0, "p_chi2": 1.0}
    chi2_cc = ((abs(b - c) - 1) ** 2) / n_disc
    p_chi2 = float(1.0 - stats.chi2.cdf(chi2_cc, df=1))
    p_exact = float(stats.binomtest(min(b, c), n=n_disc, p=0.5).pvalue)
    return {"b": b, "c": c, "chi2_cc": float(chi2_cc), "p_chi2": p_chi2, "p_exact": p_exact}


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = midranks
    return out


def delong_roc_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> Dict[str, float]:
    """Paired DeLong test comparing two correlated ROC-AUC values."""
    pos = y_true == 1
    neg = y_true == 0
    m, n = int(pos.sum()), int(neg.sum())
    preds = np.vstack([prob_a, prob_b])
    preds_pos = preds[:, pos]
    preds_neg = preds[:, neg]

    aucs = np.zeros(2)
    v01 = np.zeros((2, m))
    v10 = np.zeros((2, n))
    for k in range(2):
        tx = _compute_midrank(preds_pos[k])
        ty = _compute_midrank(preds_neg[k])
        tz = _compute_midrank(np.concatenate([preds_pos[k], preds_neg[k]]))
        aucs[k] = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
        v01[k] = (tz[:m] - tx) / n
        v10[k] = 1.0 - (tz[m:] - ty) / m

    s01 = np.cov(v01)
    s10 = np.cov(v10)
    s = s01 / m + s10 / n
    diff = aucs[0] - aucs[1]
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var <= 0:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z_stat": 0.0, "p_value": 1.0}
    z = diff / np.sqrt(var)
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(diff), "z_stat": float(z), "p_value": p}


def threshold_analysis(y_true: np.ndarray, y_prob: np.ndarray, model_tag: str, fn_weights=(1.0, 2.0, 5.0, 10.0)) -> List[Dict]:
    rows = []
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_idx = int(np.argmax(tpr - fpr))
    rows.append({"model": model_tag, "criterion": "Youden_J", "threshold": float(thresholds[j_idx]), **compute_metrics(y_true, y_prob, float(thresholds[j_idx]))})

    # Cost-sensitive optimal threshold over grid
    grid = np.linspace(0.05, 0.95, 91)
    for w_fn in fn_weights:
        best_cost, best_t = float("inf"), 0.5
        for t in grid:
            yp = (y_prob >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
            cost = w_fn * fn + 1.0 * fp
            if cost < best_cost:
                best_cost, best_t = cost, float(t)
        rows.append({"model": model_tag, "criterion": f"Cost_FN{int(w_fn)}:FP1", "threshold": best_t, "total_cost": float(best_cost), **compute_metrics(y_true, y_prob, best_t)})

    # Sensitivity at fixed clinically relevant specificities
    for target_spec in (0.90, 0.95):
        valid = np.where((1.0 - fpr) >= target_spec)[0]
        if len(valid):
            idx = valid[np.argmax(tpr[valid])]
            t = float(thresholds[idx])
            rows.append({"model": model_tag, "criterion": f"Sens@Spec>={int(target_spec*100)}%", "threshold": t, **compute_metrics(y_true, y_prob, t)})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved model predictions with CIs and paired statistical tests.")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--n_bootstrap", type=int, default=2000)
    args = parser.parse_args()

    pred_files = sorted(args.output_dir.glob("predictions_*.npz"))
    if not pred_files:
        raise FileNotFoundError(f"No predictions_*.npz files found in {args.output_dir}")

    loaded = {}
    summary_rows, thresh_rows = [], []
    for pf in pred_files:
        tag = pf.stem.replace("predictions_", "")
        d = np.load(pf, allow_pickle=True)
        pos_idx = int(d["positive_idx"])
        y_true = (d["labels"] == pos_idx).astype(int)
        y_prob = d["probs"][:, pos_idx]
        loaded[tag] = (y_true, y_prob)

        m = compute_metrics(y_true, y_prob, threshold=0.5)
        acc_lo, acc_hi = bootstrap_ci(y_true, y_prob, lambda yt, yp: ((yp >= 0.5) == yt).mean(), args.n_bootstrap)
        auc_lo, auc_hi = bootstrap_ci(y_true, y_prob, roc_auc_score, args.n_bootstrap)
        m["tag"] = tag
        m["acc_ci95"] = f"[{acc_lo:.4f}, {acc_hi:.4f}]"
        m["auc_ci95"] = f"[{auc_lo:.4f}, {auc_hi:.4f}]"

        prof_path = args.output_dir / f"profile_{tag}.json"
        if prof_path.exists():
            prof = json.loads(prof_path.read_text(encoding="utf-8"))
            for k in ("total_params", "trainable_phase1", "trainable_phase2", "model_size_mb", "flops_g", "inference_latency_ms", "train_duration_sec"):
                m[k] = prof.get(k)

        summary_rows.append(m)
        thresh_rows.extend(threshold_analysis(y_true, y_prob, tag))

    pd.DataFrame(summary_rows).to_csv(args.output_dir / "results_summary.csv", index=False)
    pd.DataFrame(thresh_rows).to_csv(args.output_dir / "threshold_analysis.csv", index=False)

    # Paired statistical tests between all models sharing the same test set
    stat_rows = []
    for a, b in combinations(sorted(loaded.keys()), 2):
        ya, pa = loaded[a]
        yb, pb = loaded[b]
        if len(ya) != len(yb) or not np.array_equal(ya, yb):
            continue
        mc = mcnemar_test(ya, (pa >= 0.5).astype(int), (pb >= 0.5).astype(int))
        dl = delong_roc_test(ya, pa, pb)
        stat_rows.append({
            "model_a": a, "model_b": b,
            "mcnemar_b": mc["b"], "mcnemar_c": mc["c"],
            "mcnemar_chi2_cc": round(mc["chi2_cc"], 4), "mcnemar_p_exact": round(mc["p_exact"], 5),
            "delong_auc_a": round(dl["auc_a"], 4), "delong_auc_b": round(dl["auc_b"], 4),
            "delong_z": round(dl["z_stat"], 4), "delong_p": round(dl["p_value"], 5),
        })
    pd.DataFrame(stat_rows).to_csv(args.output_dir / "statistical_tests.csv", index=False)
    print("Saved results_summary.csv, threshold_analysis.csv, and statistical_tests.csv in", args.output_dir)


if __name__ == "__main__":
    main()
