import os
import json
import subprocess
import pickle as pkl
from pathlib import Path
from typing import List, Dict, Any, Tuple

import pandas as pd

# Local score calculator
import sys
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
# Ensure local metrics directory is importable when running from repo root
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
from tabxeval import score_calc


PERT_COUNT = 12
DEFAULT_INPUT = 'data/TabReX_Bench.json'

# Setup TabXEval pipeline imports (TabXEval is expected as a sibling folder here)
TABX_ROOT = BASE_DIR / 'TabXEval'
sys.path.append(str(TABX_ROOT / 'evaluation_pipeline'))
from eval import ask_chatgpt  # type: ignore
from fuzzy_table_matching import merge_tables_fuzzy  # type: ignore
from comparison_utils import *  # type: ignore

# Optional progress bar
try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    def tqdm(it, *args, **kwargs):  # type: ignore
        return it

# -----------------------------------------------------------------------------
# Simple JSONL checkpoint cache
# -----------------------------------------------------------------------------

def _pair_key(gt_md: str, pert_md: str) -> str:
    """Stable key for a (gt, pert) pair. Uses SHA1 to avoid huge keys."""
    import hashlib
    h = hashlib.sha1()
    h.update(b"\x01gt\x01"); h.update(gt_md.encode('utf-8', 'ignore'))
    h.update(b"\x02pt\x02"); h.update(pert_md.encode('utf-8', 'ignore'))
    return h.hexdigest()


def _load_ckpt(path: str | Path) -> dict[str, float]:
    """Load JSONL checkpoint: lines with {"key": str, "tabscore": float}."""
    out: dict[str, float] = {}
    p = Path(path)
    if not p.exists():
        return out
    try:
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    k = rec.get('key')
                    v = rec.get('tabscore')
                    if isinstance(k, str) and isinstance(v, (int, float)):
                        out[k] = float(v)
                except Exception:
                    continue
    except Exception as e:
        print(f"[tabscore] checkpoint load failed: {e}")
    return out


def _append_ckpt(path: str | Path, key: str, score: float, meta: dict | None = None) -> None:
    """Append one record to JSONL checkpoint, flush immediately."""
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = {"key": key, "tabscore": float(score)}
        if meta:
            rec.update(meta)
        with p.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    except Exception as e:
        print(f"[tabscore] checkpoint append failed: {e}")


def load_data(input_path: str | Path = DEFAULT_INPUT) -> List[Dict[str, Any]]:
    """Load dataset in simple shape: {'original': str, 'perturbation1': str, ...}."""
    input_path = Path(input_path)
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def make_tabxeval_json(reference: str, candidate: str, path: str | Path, pair_id: str):
    data = {pair_id: [reference, candidate]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_tabxeval_direct(input_tables_path: str | Path,
                        align_prompt: str | Path,
                        compare_prompt: str | Path,
                        item_idx: int,
                        pert_idx: int) -> float:
    """Directly call TabXEval pipeline functions and compute TabScore."""
    # Load input
    with open(input_tables_path, 'r', encoding='utf-8') as f:
        input_tables = json.load(f)

    gpt_alignments = []
    for unique_id in input_tables:
        table1 = input_tables[unique_id][0]
        table2 = input_tables[unique_id][1]
        partial_alignment = merge_tables_fuzzy(table1, table2)[0]
        prompt = f"Align the following tables:\n\n{table1}\n\n{table2}\n\n"
        if partial_alignment is not None:
            prompt += f"Partially Aligned Table:{partial_alignment}"
        alignment = ask_chatgpt(prompt, str(align_prompt))
        gpt_alignments.append({
            "unique_id": unique_id,
            "alignment": alignment,
            "partial_alignment": partial_alignment,
            "table1": table1,
            "table2": table2
        })

    # Step 1: parse alignments
    gpt_alignments_parsed = []
    for alignment in gpt_alignments:
        aligned_table = alignment["alignment"]
        df_replaced, df_compare, df_wo_em = compare(aligned_table)
        gpt_alignments_parsed.append(
            {**alignment, "df_replaced": df_replaced, "df_compare": df_compare, "df_wo_em": df_wo_em})

    # Step 2: get comparison tuples via LLM
    for idx, tables in enumerate(gpt_alignments_parsed):
        table = tables['df_wo_em'].to_markdown(index=False)
        try:
            comparison_tuples = ask_chatgpt(table, str(compare_prompt))
        except Exception:
            comparison_tuples = []
        gpt_alignments_parsed[idx]['comparison_tuples'] = comparison_tuples

    # Step 3: parse tuples and compute statistics
    gpt_alignments_parsed = gpt_alignments_parsed
    for idx, tables in enumerate(gpt_alignments_parsed):
        compare_tuples_list = table_to_dict_list_comparison(tables['comparison_tuples'])
        table_list_updated = []
        for row in compare_tuples_list:
            row_updated = {}
            for key, value in row.items():
                if value is None:
                    row_updated[key] = None
                    continue
                row_updated[key] = parse_string(value)
            table_list_updated.append(row_updated)
        gpt_alignments_parsed[idx]['comparison_tuples_parsed'] = table_list_updated

    allowed_data_types = ["Numerical", "String", "Bool", "Date", "List", "Time", "Others"]
    gpt_alignment_parsed = get_partial_cells_stats(gpt_alignments_parsed, allowed_data_types)

    for idx, tables in enumerate(gpt_alignment_parsed):
        type_counts = tables['type_counts']
        delta = tables['delta']
        delta_stats = make_delta_stats_table(delta, type_counts)
        gpt_alignment_parsed[idx]['partial_cell_delta_stats'] = delta_stats
        ei_mi_table = pd.DataFrame(tables['ei_mi_table'])
        dfs = get_row_col_statistics(ei_mi_table, tables['df_compare'], allowed_data_types)
        gpt_alignment_parsed[idx]['ei_mi_column_types'] = dfs[1]
        gpt_alignment_parsed[idx]['row_col_statistics'] = get_row_column_statistics(ei_mi_table, tables['df_compare'])
        gpt_alignment_parsed[idx]['cell_stats'] = create_summary_table_from_df(
            ei_mi_table, allowed_data_types, default_categories=['EI', 'MI', 'Partial'], partial=tables['empty_cells']['Partial'])

    # Save temporary and compute score via score_calc
    output_file = f"output/tabscore_item_{item_idx}_pert_{pert_idx}.pkl"
    os.makedirs(Path(output_file).parent, exist_ok=True)
    with open(output_file, 'wb') as f:
        pkl.dump(gpt_alignment_parsed, f)
    score = score_calc(output_file)

    # Cleanup
    try:
        os.remove(output_file)
    except Exception:
        pass
    for suffix in ("step1", "step2"):
        p = Path(f"output/tabscore_item_{item_idx}_pert_{pert_idx}.pkl{suffix}")
        try:
            if p.exists():
                p.unlink()
        except Exception:
            pass
    return float(score)


def run_tabxeval_subprocess(input_tables_path: str | Path,
                            align_prompt: str | Path,
                            compare_prompt: str | Path,
                            item_idx: int,
                            pert_idx: int) -> float:
    output_file = f"output/tabscore_item_{item_idx}_pert_{pert_idx}.pkl"
    os.makedirs(Path(output_file).parent, exist_ok=True)
    eval_py = str(TABX_ROOT / 'evaluation_pipeline' / 'eval.py')
    cmd = [
        "python", eval_py,
        "--align_prompt", str(align_prompt),
        "--compare_prompt", str(compare_prompt),
        "--input_tables", str(input_tables_path),
        "--output_path", output_file,
    ]
    subprocess.run(cmd, check=True)
    score = score_calc(output_file)
    try:
        os.remove(output_file)
    except Exception:
        pass
    for suffix in ("step1", "step2"):
        p = Path(f"output/tabscore_item_{item_idx}_pert_{pert_idx}.pkl{suffix}")
        try:
            if p.exists():
                p.unlink()
        except Exception:
            pass
    return float(score)


def compute_tabscore(gt_md: str, pert_md: str, item_idx: int = 0, pert_idx: int = 1) -> float:
    temp_file = Path(f"input_tables_{item_idx}_{pert_idx}.json")
    make_tabxeval_json(gt_md, pert_md, temp_file, f"pair_{item_idx}_{pert_idx}")
    try:
        align_prompt = TABX_ROOT / "prompts" / "prompt_with_decomposition_tactics.txt"
        compare_prompt = TABX_ROOT / "prompts" / "table_comparison_prompt_v2.txt"
        try:
            score = run_tabxeval_direct(temp_file, align_prompt, compare_prompt, item_idx, pert_idx)
        except Exception as e:
            print(f"[tabscore] direct pipeline failed, fallback to subprocess: {e}")
            score = run_tabxeval_subprocess(temp_file, align_prompt, compare_prompt, item_idx, pert_idx)
        return float(score)
    finally:
        try:
            if temp_file.exists():
                temp_file.unlink()
        except Exception:
            pass


def run_on_dataset(input_path: str | Path = DEFAULT_INPUT,
                   out_dir: str | Path = './outputs',
                   prefix: str = 'final',
                   workers: int = 8,
                   idx_start: int = 0,
                   idx_end: int | None = None,
                   checkpoint: str | Path | None = './outputs/tabscore_ckpt.jsonl') -> Path:
    """Run TabScore with parallelism + checkpointing.

    - Builds all (i,j,gt,pert) pairs in order, applies slice [idx_start:idx_end].
    - Skips pairs already present in checkpoint JSONL.
    - Processes remaining pairs with ThreadPoolExecutor(max_workers=workers).
    - Appends each finished result to checkpoint and updates progress bar.
    - Writes final ordered PKL for the slice.
    """
    dataset = load_data(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build ordered pairs
    # For each item i: add (j=-1, original, original) first, then (j=0.., original, perturbation_j)
    pairs: List[Tuple[int, int, str, str]] = []  # (i, j, gt, pert)
    for i, item in enumerate(dataset):
        gt = item.get('original')
        if not gt:
            continue
        # Prepend original-original
        pairs.append((i, -1, gt, gt))
        # Then perturbations, accepting both 'perturbation' and common typo 'pertubation'
        for j in range(0, PERT_COUNT):
            key_ok = f'perturbation{j}'
            key_typo = f'pertubation{j}'
            cand = None
            if key_ok in item and isinstance(item[key_ok], str):
                cand = item[key_ok]
            elif key_typo in item and isinstance(item[key_typo], str):
                cand = item[key_typo]
            if cand is not None:
                pairs.append((i, j, gt, cand))

    total = len(pairs)
    if idx_end is None:
        idx_end = total
    idx_start = max(0, idx_start)
    idx_end = min(idx_end, total)
    slice_pairs = pairs[idx_start:idx_end]

    # Load checkpoint
    ckpt_map: dict[str, float] = {}
    if checkpoint:
        ckpt_map = _load_ckpt(checkpoint)

    # Prepare tasks, skipping cached
    results_map: dict[Tuple[int, int], float] = {}
    tasks: List[Tuple[int, int, str, str, str]] = []
    for i, j, gt, pert in slice_pairs:
        k = _pair_key(gt, pert)
        if k in ckpt_map:
            results_map[(i, j)] = ckpt_map[k]
        else:
            tasks.append((i, j, gt, pert, k))

    # Worker
    def _worker(task: Tuple[int, int, str, str, str]) -> Tuple[int, int, str, float]:
        i, j, gt, pert, key = task
        try:
            ts = compute_tabscore(gt, pert, item_idx=i, pert_idx=j)
        except Exception as e:
            print(f"[tabscore] ({i},{j}) failed: {e}")
            ts = 0.0
        return (i, j, key, float(ts))

    # Run with progress bar
    pbar = tqdm(total=len(tasks), desc="TabScore", leave=True)
    if tasks:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = [ex.submit(_worker, t) for t in tasks]
            for fut in as_completed(futs):
                i, j, key, score = fut.result()
                results_map[(i, j)] = score
                if checkpoint:
                    _append_ckpt(checkpoint, key, score, meta={"i": i, "j": j})
                pbar.update(1)
    try:
        pbar.close()
    except Exception:
        pass

    # Build ordered results for the slice
    ordered: List[Dict[str, float]] = []
    for i, j, gt, pert in slice_pairs:
        ordered.append({'avg': float(results_map.get((i, j), 0.0))})

    out_path = out_dir / f"tabscore_{prefix}.pkl"
    with open(out_path, 'wb') as f:
        pkl.dump(ordered, f)
    return out_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run TabScore (TabXEval) on dataset or a single pair.')
    parser.add_argument('--input', type=str, default=DEFAULT_INPUT, help='Path to dataset JSON')
    parser.add_argument('--out_dir', type=str, default='./outputs', help='Output directory for PKL')
    parser.add_argument('--prefix', type=str, default='t2t', help='Output filename prefix')
    parser.add_argument('--workers', type=int, default=25, help='Parallel workers for pairs (>=1)')
    parser.add_argument('--idx-start', type=int, default=0, help='Start index (inclusive) over flattened pairs')
    parser.add_argument('--idx-end', type=int, default=None, help='End index (exclusive) over flattened pairs')
    parser.add_argument('--checkpoint', type=str, default='./outputs/tabscore_ckpt.jsonl', help='JSONL checkpoint path')
    parser.add_argument('--candidate', type=str, help='Candidate markdown (if provided with --reference, computes single score)')
    parser.add_argument('--reference', type=str, help='Reference markdown (used with --candidate)')
    args = parser.parse_args()

    if args.candidate is not None and args.reference is not None:
        print(json.dumps({'avg': compute_tabscore(args.reference, args.candidate)}, ensure_ascii=False))
    else:
        out_path = run_on_dataset(args.input, args.out_dir, args.prefix,
                                  workers=args.workers,
                                  idx_start=args.idx_start,
                                  idx_end=args.idx_end,
                                  checkpoint=args.checkpoint)
        print(str(out_path))
