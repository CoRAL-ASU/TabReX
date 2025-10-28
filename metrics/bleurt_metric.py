import json
import os
import re
from pathlib import Path
from typing import List, Dict, Any

import tensorflow as tf
from evaluate import load as load_metric
 
# Optional progress bar
try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    def tqdm(it, *args, **kwargs):  # type: ignore
        return it


PERT_COUNT = 12
DEFAULT_INPUT = 'final_710_tbl.json'
# BLEURT manual batch size (pairs per compute); can override via BLEURT_BATCH env
DEFAULT_BATCH = int(os.getenv('BLEURT_BATCH', '512'))


def _tf_configure_memory():
    try:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
    except Exception:
        pass


_bleurt_metric = None


def _get_bleurt_metric():
    global _bleurt_metric
    if _bleurt_metric is None:
        _tf_configure_memory()
        _bleurt_metric = load_metric("bleurt", "bleurt-20")
    return _bleurt_metric


def load_data(input_path: str | Path = DEFAULT_INPUT) -> List[Dict[str, Any]]:
    """Load dataset in simple shape: {'original': str, 'perturbation1': str, ...}."""
    input_path = Path(input_path)
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _table_to_triplets(markdown: str):
    lines = [l.strip() for l in (markdown or "").strip().split('\n') if l.strip()]
    if len(lines) < 2:
        return []
    header = lines[0]
    start_idx = 1
    if start_idx < len(lines) and re.fullmatch(r'\|?\s*[-:|]+\s*\|?', lines[1]):
        start_idx = 2
    headers = [h.strip() for h in header.strip('|').split('|')][1:]
    triplets = []
    for row in lines[start_idx:]:
        cells = [c.strip() for c in row.strip('|').split('|')]
        if not cells:
            continue
        row_hdr = cells[0] if len(cells) > 0 else ''
        data_cells = cells[1:]
        for col_hdr, cell_val in zip(headers, data_cells):
            if not cell_val:
                continue
            triplets.append((col_hdr, row_hdr, cell_val))
    seen = set()
    unique = []
    for t in triplets:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


def _prepare_text_from_md(markdown: str, mode: str) -> str:
    rels = _table_to_triplets(markdown)
    if not rels:
        return ""
    if mode == "cells":
        return " ".join(" ".join(t) for t in rels)
    if mode == "rows":
        seen, ordered = set(), []
        for _, row_hdr, _ in rels:
            if row_hdr not in seen:
                seen.add(row_hdr)
                ordered.append(row_hdr)
        return " ".join(ordered)
    if mode == "cols":
        seen, ordered = set(), []
        for col_hdr, _, _ in rels:
            if col_hdr not in seen:
                seen.add(col_hdr)
                ordered.append(col_hdr)
        return " ".join(ordered)
    return ""


def bleurt_score(candidate_md: str, reference_md: str) -> float:
    """Per-pair BLEURT (kept for compatibility); now superseded by batched run."""
    metric = _get_bleurt_metric()
    modes = ["cells", "rows", "cols"]
    scores: List[float] = []
    for m in modes:
        ctext = _prepare_text_from_md(candidate_md, m)
        rtext = _prepare_text_from_md(reference_md, m)
        if not ctext and not rtext:
            scores.append(0.0)
            continue
        result = metric.compute(predictions=[ctext], references=[rtext])
        scores.append(float(result['scores'][0]))
    return sum(scores) / len(scores) if scores else 0.0


def run_on_dataset(input_path: str | Path = DEFAULT_INPUT,
                   out_dir: str | Path = './outputs',
                   prefix: str = 'final',
                   batch_size: int = DEFAULT_BATCH) -> Path:
    """Chunked BLEURT over all pairs (manual chunking).

    - Preserve input order (record → perturbation 1..PERT_COUNT)
    - Prepare mode-wise texts and call BLEURT in batches of size `batch_size`
    - Adjust batch size via `BLEURT_BATCH` env for memory/perf tradeoffs
    """
    dataset = load_data(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build ordered pairs (pert, gt)
    pairs: List[tuple[str, str]] = []
    for item in dataset:
        gt = item.get('original')
        if not gt:
            continue
        for j in range(1, PERT_COUNT + 1):
            key = f'perturbation{j}'
            if key in item and isinstance(item[key], str):
                pairs.append((item[key], gt))

    if not pairs:
        # Nothing to do
        import pickle as pkl
        out_path = out_dir / f"bleurt_{prefix}.pkl"
        with open(out_path, 'wb') as f:
            pkl.dump([], f)
        return out_path

    # Prepare mode-wise texts in the same order
    preds_cells: List[str] = []
    refs_cells: List[str] = []
    preds_rows: List[str] = []
    refs_rows: List[str] = []
    preds_cols: List[str] = []
    refs_cols: List[str] = []
    empty_mask_cells: List[bool] = []
    empty_mask_rows: List[bool] = []
    empty_mask_cols: List[bool] = []

    for cand, ref in pairs:
        # cells
        c_cells = _prepare_text_from_md(cand, 'cells')
        r_cells = _prepare_text_from_md(ref, 'cells')
        preds_cells.append(c_cells)
        refs_cells.append(r_cells)
        empty_mask_cells.append(not c_cells and not r_cells)
        # rows
        c_rows = _prepare_text_from_md(cand, 'rows')
        r_rows = _prepare_text_from_md(ref, 'rows')
        preds_rows.append(c_rows)
        refs_rows.append(r_rows)
        empty_mask_rows.append(not c_rows and not r_rows)
        # cols
        c_cols = _prepare_text_from_md(cand, 'cols')
        r_cols = _prepare_text_from_md(ref, 'cols')
        preds_cols.append(c_cols)
        refs_cols.append(r_cols)
        empty_mask_cols.append(not c_cols and not r_cols)

    metric = _get_bleurt_metric()

    def compute_mode_chunked(preds: List[str], refs: List[str], mask: List[bool], label: str) -> List[float]:
        n = len(preds)
        scores: List[float] = [0.0] * n
        for start in tqdm(range(0, n, batch_size), desc=f"BLEURT {label} (batch={batch_size})"):
            end = min(start + batch_size, n)
            preds_chunk = preds[start:end]
            refs_chunk = refs[start:end]
            try:
                out = metric.compute(predictions=preds_chunk, references=refs_chunk)
                chunk_scores = [float(s) for s in out['scores']]
            except Exception as e:
                print(f"[bleurt] chunk {label} {start}:{end} failed: {e}")
                chunk_scores = [0.0] * (end - start)
            # apply mask on this slice
            for i, m in enumerate(mask[start:end]):
                if m:
                    chunk_scores[i] = 0.0
            scores[start:end] = chunk_scores
        return scores

    cells_scores = compute_mode_chunked(preds_cells, refs_cells, empty_mask_cells, 'cells')
    rows_scores = compute_mode_chunked(preds_rows, refs_rows, empty_mask_rows, 'rows')
    cols_scores = compute_mode_chunked(preds_cols, refs_cols, empty_mask_cols, 'cols')

    # Average per pair in original order
    results: List[Dict[str, float]] = []
    for i in range(len(pairs)):
        avg = (cells_scores[i] + rows_scores[i] + cols_scores[i]) / 3.0
        results.append({'avg': float(avg)})

    import pickle as pkl
    out_path = out_dir / f"bleurt_{prefix}.pkl"
    with open(out_path, 'wb') as f:
        pkl.dump(results, f)
    return out_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run BLEURT on dataset or a single pair.')
    parser.add_argument('--input', type=str, default=DEFAULT_INPUT, help='Path to dataset JSON')
    parser.add_argument('--out_dir', type=str, default='./outputs', help='Output directory for PKL')
    parser.add_argument('--prefix', type=str, default='final', help='Output filename prefix')
    parser.add_argument('--candidate', type=str, help='Candidate markdown (if provided with --reference, computes single score)')
    parser.add_argument('--reference', type=str, help='Reference markdown (used with --candidate)')
    args = parser.parse_args()

    if args.candidate is not None and args.reference is not None:
        print(json.dumps({'avg': bleurt_score(args.candidate, args.reference)}, ensure_ascii=False))
    else:
        out_path = run_on_dataset(args.input, args.out_dir, args.prefix)
        print(str(out_path))
