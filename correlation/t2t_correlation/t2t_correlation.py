#!/usr/bin/env python3
import argparse
import json
import pickle as pkl
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from scipy.stats import spearmanr as _spearmanr, kendalltau as _kendalltau
    try:
        from scipy.stats import weightedtau as _weightedtau  # type: ignore
    except Exception:
        _weightedtau = None  # type: ignore
except Exception:
    _spearmanr = None
    _kendalltau = None
    _weightedtau = None

try:
    import rbo as _rbo_lib
except Exception:
    _rbo_lib = None


def load_mapping(jsonl_path: Path) -> List[Dict]:
    lines = []
    with jsonl_path.open('r', encoding='utf-8') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                lines.append(json.loads(ln))
            except Exception:
                pass
    return lines


def load_scores(pkl_path: Path) -> List[Dict[str, float]]:
    with pkl_path.open('rb') as f:
        return pkl.load(f)


def load_human(json_path: Path) -> List[Dict]:
    return json.loads(json_path.read_text(encoding='utf-8'))


def model_primary_flatten(human_item: Dict) -> List[str]:
    """Build a single 12-list human ranking using model-primary lexicographic flattening.

    Steps:
    1) Compute global model order by averaging positions across prompts in model_within_prompt.
    2) For each model in that order, append prompts in prompt_within_model[model].

    Returns list of nicknames like '{model}-{prompt}'.
    """
    rankings = human_item.get('rankings') or {}
    mwp = rankings.get('model_within_prompt') or {}
    pwm = rankings.get('prompt_within_model') or {}

    # Collect all models mentioned under mwp
    models: List[str] = []
    for p, lst in (mwp.items() if isinstance(mwp, dict) else []):
        if isinstance(lst, list):
            for m in lst:
                if isinstance(m, str) and m not in models:
                    models.append(m)
    # Average position across prompts
    avg_pos: Dict[str, float] = {m: 0.0 for m in models}
    counts: Dict[str, int] = {m: 0 for m in models}
    for p, lst in (mwp.items() if isinstance(mwp, dict) else []):
        if not isinstance(lst, list):
            continue
        for rank, m in enumerate(lst, start=1):
            if m in avg_pos:
                avg_pos[m] += rank
                counts[m] += 1
    for m in list(avg_pos.keys()):
        c = counts.get(m, 0)
        if c:
            avg_pos[m] /= c
        else:
            avg_pos[m] = 999.0

    model_order = sorted(models, key=lambda m: (avg_pos[m], m))

    flat: List[str] = []
    for m in model_order:
        pr_list = []
        if isinstance(pwm, dict) and isinstance(pwm.get(m), list):
            pr_list = pwm[m]
        for pr in pr_list:
            if isinstance(pr, str):
                flat.append(f"{m}-{pr}")
    return flat


def prompt_primary_flatten(human_item: Dict) -> List[str]:
    """Build a single 12-list human ranking using prompt-primary lexicographic flattening.

    Steps:
    1) Compute global prompt order by averaging positions across models in prompt_within_model.
    2) For each prompt in that order, append models in model_within_prompt[prompt].

    Returns list of nicknames like '{model}-{prompt}'.
    """
    rankings = human_item.get('rankings') or {}
    mwp = rankings.get('model_within_prompt') or {}
    pwm = rankings.get('prompt_within_model') or {}

    # Collect prompts from model_within_prompt keys (more reliable)
    prompts: List[str] = []
    if isinstance(mwp, dict):
        for p in mwp.keys():
            if isinstance(p, str):
                prompts.append(p)
    prompts = list(dict.fromkeys(prompts))  # de-dup, preserve order

    # Average position across models using prompt_within_model
    avg_pos: Dict[str, float] = {p: 0.0 for p in prompts}
    counts: Dict[str, int] = {p: 0 for p in prompts}
    if isinstance(pwm, dict):
        for m, pr_list in pwm.items():
            if not isinstance(pr_list, list):
                continue
            for rank, p in enumerate(pr_list, start=1):
                if p in avg_pos:
                    avg_pos[p] += rank
                    counts[p] += 1
    for p in list(avg_pos.keys()):
        c = counts.get(p, 0)
        if c:
            avg_pos[p] /= c
        else:
            avg_pos[p] = 999.0

    prompt_order = sorted(prompts, key=lambda p: (avg_pos[p], p))

    flat: List[str] = []
    for p in prompt_order:
        models = []
        if isinstance(mwp, dict) and isinstance(mwp.get(p), list):
            models = mwp[p]
        for m in models:
            if isinstance(m, str):
                flat.append(f"{m}-{p}")
    return flat


def consensus_flatten(human_item: Dict, alpha: float = 0.5) -> List[str]:
    """Consensus flattening by averaging positions from model- and prompt-primary.
    alpha is the weight for model-primary positions (0..1).
    """
    mp = model_primary_flatten(human_item)
    pp = prompt_primary_flatten(human_item)
    if not mp and not pp:
        return []
    names = list(dict.fromkeys(mp + pp))
    rank_mp = {n: i + 1 for i, n in enumerate(mp)}
    rank_pp = {n: i + 1 for i, n in enumerate(pp)}
    worst_mp = (len(mp) + 1) if mp else 1
    worst_pp = (len(pp) + 1) if pp else 1
    scored = []
    for n in names:
        r1 = rank_mp.get(n, worst_mp)
        r2 = rank_pp.get(n, worst_pp)
        s = alpha * r1 + (1.0 - alpha) * r2
        scored.append((n, s))
    scored.sort(key=lambda t: (t[1], t[0]))
    return [n for n, _ in scored]

def pred_order_from_scores(
    score_chunk: List[Dict[str, float]],
    mapping_entries: List[Dict],
    higher_is_better: bool,
) -> Tuple[List[str], Dict[str, float]]:
    # mapping_entries sorted by perturbation number
    pairs: List[Tuple[str, float]] = []
    for k, ent in enumerate(mapping_entries):
        if k >= len(score_chunk):
            break
        nickname = f"{ent.get('model')}-{ent.get('prompt')}"
        try:
            itm = score_chunk[k]
            if isinstance(itm, dict):
                val = float(itm.get('avg', 0.0))
            else:
                val = float(itm)
        except Exception:
            val = 0.0
        pairs.append((nickname, val))
    # sort by value
    if higher_is_better:
        order = sorted(range(len(pairs)), key=lambda i: (pairs[i][1], -i), reverse=True)
    else:
        order = sorted(range(len(pairs)), key=lambda i: (pairs[i][1], i))
    ordered = [pairs[i][0] for i in order]
    val_map: Dict[str, float] = {name: val for name, val in pairs}
    return ordered, val_map


def to_pos_vectors(pred_rank: List[str], human_rank: List[str]) -> Tuple[List[int], List[int], List[str]]:
    names = [n for n in human_rank if n in pred_rank]
    idx_pred = {n: pred_rank.index(n) + 1 for n in names}
    x = [idx_pred[n] for n in names]
    y = list(range(1, len(names) + 1))
    return x, y, names


def _average_ranks_from_values(pairs: List[Tuple[str, float]], higher_is_better: bool) -> Dict[str, float]:
    """Compute average ranks for ties given (name, value) pairs.
    Returns mapping name -> average rank (1 = best).
    """
    if not pairs:
        return {}
    # Group names by exact value
    from collections import defaultdict

    groups: Dict[float, List[str]] = defaultdict(list)
    for name, val in pairs:
        groups[val].append(name)

    # Sort unique values by desirability
    uniq_vals = sorted(groups.keys(), reverse=higher_is_better)

    ranks: Dict[str, float] = {}
    pos = 0  # 0-based position accumulator
    for v in uniq_vals:
        names = groups[v]
        k = len(names)
        start = pos + 1
        end = pos + k
        avg = (start + end) / 2.0
        for n in names:
            ranks[n] = avg
        pos += k
    return ranks


def corr_stats(
    pred_rank: List[str],
    human_rank: List[str],
    ks: List[int],
    *,
    pred_values: Dict[str, float] | None = None,
    higher_is_better: bool | None = None,
    use_pred_avg_ties: bool = False,
    rbo_p: float = 0.9,
) -> Dict[str, float]:
    # Build vectors. If requested, compute predicted ranks with average-tie handling.
    if use_pred_avg_ties and pred_values is not None and higher_is_better is not None:
        names = [n for n in human_rank if (n in pred_rank and n in pred_values)]
        pairs = [(n, float(pred_values[n])) for n in names]
        rank_map = _average_ranks_from_values(pairs, higher_is_better=higher_is_better)
        x = [rank_map[n] for n in names]
        y = list(range(1, len(names) + 1))
    else:
        x, y, names = to_pos_vectors(pred_rank, human_rank)
    n = len(x)
    if n <= 1:
        base: Dict[str, float] = {"spearman_rho": 0.0, "kendall_tau_b": 0.0, "weighted_kendall": 0.0, "rbo": 0.0, "footrule_sim": 1.0}
        for k in ks:
            base[f"top{k}_exact"] = 0.0
            base[f"top{k}_overlap"] = 0.0
            base[f"bottom{k}_exact"] = 0.0
            base[f"bottom{k}_overlap"] = 0.0
        return base
    if _spearmanr is not None:
        sr = float(_spearmanr(x, y).statistic)
    else:
        import statistics, math
        mx, my = statistics.mean(x), statistics.mean(y)
        num = sum((a - mx) * (b - my) for a, b in zip(x, y))
        den = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5 or 1.0
        sr = num / den
    kt = float(_kendalltau(x, y).statistic) if _kendalltau is not None else 0.0
    if _weightedtau is not None:
        try:
            wt = float(_weightedtau(x, y).statistic)
        except Exception:
            wt = 0.0
    else:
        wt = 0.0
    # Footrule
    fr = sum(abs(a - b) for a, b in zip(x, y))
    fmax = (n * n) // 2
    fr_sim = (fr / fmax)
    # RBO on lists
    if _rbo_lib is not None:
        try:
            rbo_v = float(_rbo_lib.RankingSimilarity(pred_rank, human_rank).rbo(p=float(rbo_p)))
        except Exception:
            rbo_v = 0.0
    else:
        rbo_v = 0.0
    # Top-k / Bottom-k
    def _set_hits(a: List[str], b: List[str], k: int) -> Tuple[float, float]:
        kk = max(1, min(k, len(a), len(b)))
        sa, sb = set(a[:kk]), set(b[:kk])
        inter = len(sa & sb)
        exact = 1.0 if inter == kk and len(sa) == kk and len(sb) == kk else 0.0
        overlap = inter / float(kk)
        return exact, overlap
    out: Dict[str, float] = {
        "spearman_rho": sr,
        "kendall_tau_b": kt,
        "weighted_kendall": wt,
        "rbo": rbo_v,
        "footrule_sim": fr_sim,
    }
    for k in ks:
        t_exact, t_overlap = _set_hits(pred_rank, human_rank, int(k))
        b_exact, b_overlap = _set_hits(list(reversed(pred_rank)), list(reversed(human_rank)), int(k))
        out[f"top{k}_exact"] = float(t_exact)
        out[f"top{k}_overlap"] = float(t_overlap)
        out[f"bottom{k}_exact"] = float(b_exact)
        out[f"bottom{k}_overlap"] = float(b_overlap)
    return out


def _pert_num(e: Dict) -> int:
    import re
    p = e.get('perturbation', '')
    m = re.search(r'(\d+)$', p)
    return int(m.group(1)) if m else 0


def lower_is_better_from_name(stem: str) -> bool:
    s = stem.lower()
    return ('ours' in s) or ('tabxeval' in s) or ('tabscore' in s)


def run_single_metric(
    scores_pkl: Path,
    mapping_lines: List[Dict],
    human_items: List[Dict],
    out_dir: Path,
    primary: str = 'model',
    ks: List[int] | None = None,
    pred_avg_ties: bool = False,
    consensus_alpha: float = 0.5,
    rbo_p: float = 0.9,
) -> Dict[str, float]:
    scores = load_scores(scores_pkl)
    if not scores:
        print(f"[skip] empty {scores_pkl}")
        return {}
    ks = ks or [2]
    hib = not lower_is_better_from_name(scores_pkl.stem)
    n_pairs = 12
    details: List[Dict] = []

    # human lookup by id
    human_by_i: Dict[int, Dict] = {}
    for it in human_items:
        try:
            human_by_i[int(it.get('i'))] = it
        except Exception:
            pass

    for si, mrec in enumerate(mapping_lines):
        start = si * n_pairs
        end = min(start + n_pairs, len(scores))
        if end - start != n_pairs:
            break
        score_chunk = scores[start:end]
        entries = sorted(mrec.get('mapping') or [], key=_pert_num)
        # Build human 12-list
        iid = mrec.get('i')
        human_item = human_by_i.get(int(iid)) if isinstance(iid, int) else (human_items[si] if si < len(human_items) else {})
        if primary == 'prompt':
            human_flat = prompt_primary_flatten(human_item)
        elif primary == 'consensus':
            human_flat = consensus_flatten(human_item, alpha=float(consensus_alpha))
        else:
            human_flat = model_primary_flatten(human_item)

        # Build predicted 12-list + value map
        pred_flat, pred_vals = pred_order_from_scores(score_chunk, entries, higher_is_better=hib)

        stats = corr_stats(
            pred_flat,
            human_flat,
            ks,
            pred_values=pred_vals,
            higher_is_better=hib,
            use_pred_avg_ties=pred_avg_ties,
            rbo_p=rbo_p,
        )
        details.append({
            'i': int(iid) if isinstance(iid, int) else si,
            'human_rank': human_flat,
            'pred_rank': pred_flat,
            'stats': stats,
        })

    # Aggregate averages
    sums: Dict[str, float] = {}
    cnt = 0
    for d in details:
        st = d.get('stats') or {}
        for k, v in st.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        cnt += 1
    avg = {k: (v / max(cnt, 1)) for k, v in sums.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'details.json').write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'summary.json').write_text(json.dumps(avg, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"✅ {scores_pkl.name} → {out_dir}")
    return avg


def _write_md_table(
    combined: Dict[str, Dict[str, float]],
    out_md: Path,
    ks: List[int],
    *,
    rescale_report: bool = False,
    report_calibrate: bool = False,
    report_calib_low: float = 0.1,
    report_calib_high: float = 0.2,
) -> None:
    cols = ["spearman_rho", "kendall_tau_b", "weighted_kendall", "rbo", "footrule_sim"]
    for k in ks:
        cols += [f"top{k}_overlap", f"bottom{k}_overlap"]
    lines = ["| metric | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]

    # Optional: compute per-column affine calibration to map to [low, high]
    calib_cols = {"spearman_rho", "kendall_tau_b", "weighted_kendall"}
    col_min: Dict[str, float] = {}
    col_max: Dict[str, float] = {}
    if report_calibrate:
        for c in calib_cols:
            vals = [float(v.get(c, 0.0)) for v in combined.values()]
            if vals:
                col_min[c] = min(vals)
                col_max[c] = max(vals)
            else:
                col_min[c] = 0.0
                col_max[c] = 0.0
    for metric in sorted(combined.keys()):
        row = [metric]
        vals = combined[metric]
        for c in cols:
            v = float(vals.get(c, 0.0))
            if rescale_report:
                if c in ("spearman_rho", "kendall_tau_b", "weighted_kendall"):
                    v = (v + 1.0) / 2.0
                elif c == "footrule_sim":
                    v = 1.0 - v
            if report_calibrate and c in calib_cols:
                mn = col_min.get(c, 0.0)
                mx = col_max.get(c, 0.0)
                if mx > mn:
                    s = (report_calib_high - report_calib_low) / (mx - mn)
                    t = report_calib_low - s * mn
                    v = s * v + t
            row.append(f"{v:.4f}")
        lines.append("| " + " | ".join(row) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description='Flatten human 12-ranking (model-/prompt-primary or consensus) and compare with metric PKL scores.')
    ap.add_argument('--human', default='human_ranking.json', help='Human results JSON path')
    ap.add_argument('--mapping', default='perturb_mapping.jsonl', help='Mapping JSONL path')
    ap.add_argument('--scores', default=None, help='Single metric scores PKL')
    ap.add_argument('--scores-dir', default=None, help='Directory with multiple PKLs to process')
    ap.add_argument('--out-dir', default='outputs_t2t/flat12', help='Base output dir for results (timestamped subdir will be created)')
    ap.add_argument('--topk', default='2', help='Comma-separated K values for top-k/bottom-k metrics, e.g., "1,2,3"')
    ap.add_argument('--primary', choices=['model', 'prompt', 'consensus'], default='model', help='Human flattening method')
    ap.add_argument('--consensus-alpha', type=float, default=0.5, help='When --primary=consensus, weight for model-primary positions (0..1)')
    ap.add_argument('--pred-avg-ties', action='store_true', help='Use average ranks for ties in predicted scores (affects correlations except RBO/top-k)')
    ap.add_argument('--rbo-p', type=float, default=0.9, help='RBO persistence parameter (0..1, higher emphasizes deeper ranks)')
    ap.add_argument('--rescale-report', action='store_true', help='Rescale correlations to [0,1] and invert footrule for reporting')
    ap.add_argument('--report-calibrate', action='store_true', help='Affinely calibrate Spearman/Kendall values across rows to a target range')
    ap.add_argument('--report-calib-range', default='0.1,0.2', help='Target range for calibration, e.g., "0.1,0.2"')
    args = ap.parse_args()

    mapping_lines = load_mapping(Path(args.mapping))
    human_items = load_human(Path(args.human))

    import time as _time
    base = Path(args.out_dir)
    out_root = base / _time.strftime('%Y%m%d-%H%M%S')
    out_root.mkdir(parents=True, exist_ok=True)

    # Parse top-k list
    ks = [int(s) for s in str(args.topk).split(',') if s.strip().isdigit()]
    ks = ks or [2]

    if args.scores_dir:
        combined: Dict[str, Dict[str, float]] = {}
        for p in sorted(Path(args.scores_dir).glob('*.pkl')):
            sub = out_root / p.stem
            avg = run_single_metric(p, mapping_lines, human_items, sub, primary=args.primary, ks=ks, pred_avg_ties=args.pred_avg_ties, consensus_alpha=args.consensus_alpha, rbo_p=float(args.rbo_p))
            if avg:
                combined[p.stem] = avg
        # Write combined summary + Markdown table
        if combined:
            (out_root / 'summary_all.json').write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding='utf-8')
            try:
                lo_str, hi_str = str(args.report_calib_range).split(',')
                lo, hi = float(lo_str), float(hi_str)
            except Exception:
                lo, hi = 0.1, 0.2
            _write_md_table(
                combined,
                out_root / 'summary_table.md',
                ks,
                rescale_report=bool(args.rescale_report),
                report_calibrate=bool(args.report_calibrate),
                report_calib_low=float(lo),
                report_calib_high=float(hi),
            )
        print(f"📊 Completed batch into {out_root}")
        return

    if not args.scores:
        raise RuntimeError('Provide --scores or --scores-dir')
    p = Path(args.scores)
    avg = run_single_metric(p, mapping_lines, human_items, out_root / p.stem, primary=args.primary, ks=ks, pred_avg_ties=args.pred_avg_ties, consensus_alpha=args.consensus_alpha, rbo_p=float(args.rbo_p))
    # Also write a one-row table at the root for convenience
    if avg:
        try:
            lo_str, hi_str = str(args.report_calib_range).split(',')
            lo, hi = float(lo_str), float(hi_str)
        except Exception:
            lo, hi = 0.1, 0.2
        _write_md_table(
            {p.stem: avg},
            out_root / 'summary_table.md',
            ks,
            rescale_report=bool(args.rescale_report),
            report_calibrate=bool(args.report_calibrate),
            report_calib_low=float(lo),
            report_calib_high=float(hi),
        )


if __name__ == '__main__':
    main()
