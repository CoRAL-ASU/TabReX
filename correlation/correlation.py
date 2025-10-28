#!/usr/bin/env python3
import argparse
import json
import math
import pickle as pkl
from pathlib import Path
from typing import Dict, List, Tuple
import time

# Optional scientific libs
try:
    from scipy.stats import spearmanr as _scipy_spearmanr, kendalltau as _scipy_kendalltau
    try:
        from scipy.stats import weightedtau as _scipy_weightedtau  # type: ignore
    except Exception:
        _scipy_weightedtau = None  # type: ignore
except Exception:
    _scipy_spearmanr = None
    _scipy_kendalltau = None
    _scipy_weightedtau = None

try:
    import rbo as _rbo_lib  # pip install rbo
except Exception:
    _rbo_lib = None


HUMAN_ORDER = ["GT", "easy0", "medium0", "hard0", "easy1", "medium1", "hard1"]


def load_human7(pkl_path: Path) -> List[List[float]]:
    with pkl_path.open("rb") as f:
        return pkl.load(f)


def load_meta(meta_path: Path) -> Tuple[bool, float]:
    """Read 'higher_is_better' and 'gt_value' metadata if available."""
    hib = True
    gt = 1.0
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip().lower()
                v = v.strip()
                if k == "higher_is_better":
                    hib = v.lower() in {"1", "true"}
                elif k == "gt_value":
                    try:
                        gt = float(v)
                    except Exception:
                        pass
    except Exception:
        pass
    return hib, gt


def tie_ratio(values: List[float]) -> float:
    """Compute normalized tie ratio: (num_tied / (n - 1)).
    0 = all distinct, 1 = all identical.
    """
    n = len(values)
    if n <= 1:
        return 0.0
    unique = len(set(values))
    num_tied = n - unique
    return num_tied / (n - 1)


def strict_ranks(values: List[float], higher_is_better: bool) -> List[float]:
    """Deterministic ranking with strict tie-breaks (rank 1 is best).
    Order-sensitive: if two values are tied, earlier index wins.
    """
    n = len(values)
    idx = list(range(n))
    if higher_is_better:
        order = sorted(idx, key=lambda i: (values[i], -i), reverse=True)
    else:
        order = sorted(idx, key=lambda i: (values[i], i), reverse=False)
    ranks = [0.0] * n
    for pos, i in enumerate(order):
        ranks[i] = float(pos + 1)
    return ranks


def average_ranks(values: List[float], higher_is_better: bool) -> List[float]:
    """Assign average ranks for ties (rank 1 is best).
    Example: values tied at positions 2 and 3 both get 2.5.
    """
    n = len(values)
    if n == 0:
        return []

    # Map value -> list of indices with that value
    groups: Dict[float, List[int]] = {}
    for i, v in enumerate(values):
        groups.setdefault(v, []).append(i)

    # Sort unique values by desirability
    uniq_vals = sorted(groups.keys(), reverse=higher_is_better)

    ranks = [0.0] * n
    pos = 0  # 0-based position in ranking
    for v in uniq_vals:
        g = groups[v]
        k = len(g)
        start = pos + 1
        end = pos + k
        avg_rank = (start + end) / 2.0
        for i in g:
            ranks[i] = avg_rank
        pos += k
    return ranks


def kendall_tau_b(x: List[float], y: List[float]) -> float:
    """Manual Kendall's tau-b with tie adjustment."""
    n = len(x)
    C = D = 0
    ties_x = 0
    ties_y = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            else:
                s = dx * dy
                if s > 0:
                    C += 1
                elif s < 0:
                    D += 1
    n0 = n * (n - 1) // 2
    denom = math.sqrt((n0 - ties_x) * (n0 - ties_y))
    if denom == 0:
        return 0.0
    return (C - D) / denom


def rbo(l1: List[int], l2: List[int], p: float = 0.9) -> float:
    """Finite Ranked-Biased Overlap (RBO) between two ranked lists."""
    n = min(len(l1), len(l2))
    if n == 0:
        return 0.0
    seen1, seen2 = set(), set()
    summation = 0.0
    for d in range(1, n + 1):
        seen1.add(l1[d - 1])
        seen2.add(l2[d - 1])
        overlap = len(seen1.intersection(seen2))
        A_d = overlap / d
        summation += A_d * (p ** (d - 1))
    return (1 - p) * summation


def footrule_similarity(r1: List[float], r2: List[float]) -> Tuple[float, float]:
    """Compute footrule distance and normalized similarity."""
    n = len(r1)
    fr = sum(abs(r1[i] - r2[i]) for i in range(n))
    fmax = (n * n) // 2
    return fr, (fr / fmax)


def compute_all_for_entry(values: List[float], higher_is_better: bool, p_rbo: float = 0.9, use_average_ranks: bool = False) -> Dict[str, float]:
    """Compute all correlation metrics for one GT+perturbation set."""
    if use_average_ranks:
        ranks_metric = average_ranks(values, higher_is_better=higher_is_better)
    else:
        ranks_metric = strict_ranks(values, higher_is_better=higher_is_better)
    ranks_human = [i + 1 for i in range(len(values))]

    # Spearman
    sr = _scipy_spearmanr(ranks_metric, ranks_human)
    spearman_rho = float(getattr(sr, "statistic", getattr(sr, "correlation", sr[0])))

    # Kendall tau-b
    kt = _scipy_kendalltau(ranks_metric, ranks_human)
    kendall_b = float(getattr(kt, "statistic", getattr(kt, "correlation", kt[0])))

    # Weighted Kendall
    wt = _scipy_weightedtau(ranks_metric, ranks_human)
    w_kendall = float(getattr(wt, "statistic", getattr(wt, "correlation", wt[0])))

    # RBO
    idx = list(range(len(values)))
    if higher_is_better:
        order_metric = sorted(idx, key=lambda i: (values[i], -i), reverse=True)
    else:
        order_metric = sorted(idx, key=lambda i: (values[i], i), reverse=False)
    order_human = list(range(len(values)))
    rbo_v = float(_rbo_lib.RankingSimilarity(order_metric, order_human).rbo(p=p_rbo))

    # Footrule
    fr, fr_sim = footrule_similarity(ranks_metric, ranks_human)

    # Tie ratio
    tie_r = tie_ratio(values)

    return {
        "spearman_rho": spearman_rho,
        "kendall_tau_b": kendall_b,
        "weighted_kendall": w_kendall,
        "rbo": rbo_v,
        "footrule": fr,
        "footrule_sim": fr_sim,
        "tie_ratio": tie_r,
    }


def main():
    ap = argparse.ArgumentParser(description="Compute human vs metric correlations (strict order + tie ratio).")
    ap.add_argument("--in-dir", default=None, help="Directory with *_human7_final710.pkl or *_7scores.pkl")
    ap.add_argument("--out", default=None, help="Optional summary JSON path")
    ap.add_argument("--p", type=float, default=0.9, help="RBO persistence parameter (default=0.9)")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    in_dir = Path(args.in_dir) if args.in_dir else (script_dir / "human_corr")
    if not in_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {in_dir}")

    dump_dir = in_dir / time.strftime("%Y%m%d-%H%M%S")
    dump_dir.mkdir(parents=True, exist_ok=True)

    metrics: Dict[str, Dict[str, float]] = {}
    details_all: Dict[str, List[Dict[str, float]]] = {}

    pkl_files = list(sorted(in_dir.glob("*_human7_final710.pkl"))) or list(sorted(in_dir.glob("*_7scores.pkl")))
    if not pkl_files:
        raise FileNotFoundError(f"No input PKLs found in {in_dir}.")

    for pkl_file in pkl_files:
        metric = pkl_file.stem.replace("_human7_final710", "").replace("_7scores", "")
        meta = in_dir / f"{metric}_7scores.txt"
        higher_is_better, _ = load_meta(meta)
        data = load_human7(pkl_file)

        # EM only: use average-rank tie handling
        metric_key = metric.strip().lower()
        use_avg = metric_key in {"em", "exactmatch", "exact_match"}

        per_entry = [
            compute_all_for_entry(row, higher_is_better, args.p, use_average_ranks=use_avg)
            for row in data
        ]
        keys = per_entry[0].keys()
        agg = {k: float(sum(d[k] for d in per_entry) / len(per_entry)) for k in keys}

        metrics[metric] = agg
        details_all[metric] = per_entry

        # Save per-metric details and summary
        with (dump_dir / f"{metric}_corr_details.pkl").open("wb") as f:
            pkl.dump(per_entry, f)
        with (dump_dir / f"{metric}_corr_summary.json").open("w", encoding="utf-8") as f:
            json.dump(agg, f, indent=2, ensure_ascii=False)

    # Write summary.json
    out_all = dump_dir / "summary.json"
    with out_all.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    if args.out:
        out_copy = Path(args.out)
        out_copy.parent.mkdir(parents=True, exist_ok=True)
        with out_copy.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

    # Markdown summary table
    cols = ["spearman_rho", "kendall_tau_b", "weighted_kendall", "rbo", "footrule_sim", "tie_ratio"]
    maxima = {c: max((metrics[m].get(c, float("-inf")) for m in metrics), default=float("-inf")) for c in cols if c != "tie_ratio"}
    lines = ["| metric | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for metric in sorted(metrics.keys()):
        row = [metric]
        for c in cols:
            v = metrics[metric].get(c, None)
            if isinstance(v, (int, float)):
                s = f"{v:.4f}"
                if c != "tie_ratio":
                    mv = maxima.get(c, float("-inf"))
                    if mv != float("-inf") and abs(v - mv) <= 1e-12:
                        s = f"{s}"
            else:
                s = "-"
            row.append(s)
        lines.append("| " + " | ".join(row) + " |")

    table_path = dump_dir / "summary_table.md"
    with table_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"✅ Summary written to {out_all}\n📊 Table: {table_path}")


if __name__ == "__main__":
    main()
