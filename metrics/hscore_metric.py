import json
import re
import difflib
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Optional progress bar
try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    def tqdm(it, *args, **kwargs):
        return it

from Levenshtein import distance as lev_dist


PERT_COUNT = 12
DEFAULT_INPUT = 'data/TabReX_Bench.json'


def load_data(input_path: str | Path = DEFAULT_INPUT) -> List[Dict[str, Any]]:
    """Load dataset in simple shape: {'original': str, 'perturbation1': str, ...}."""
    input_path = Path(input_path)
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def levenshtein_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return 1 - lev_dist(a, b) / (2 * max(len(a), len(b)))


def difflib_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def parse_md(table: str):
    lines = [l.strip() for l in (table or '').strip().split('\n') if l.strip()]
    if not lines:
        return 0, 0, '', ''
    if len(lines) >= 2 and re.fullmatch(r'\|?\s*[-:|]+\s*\|?', lines[1]):
        header, *body = lines
    else:
        header, body = lines[0], lines[1:]
    cols = [c.strip() for c in header.strip('|').split('|')]
    rows = [[c.strip() for c in r.strip('|').split('|')] for r in body]
    all_cells = ' '.join(sum(rows, []))
    return len(cols), len(rows), ' '.join(cols), all_cells


def hscore(candidate_md: str, reference_md: str) -> Dict[str, float]:
    lc, lr, col_p, cells_p = parse_md((candidate_md or '').replace('\\n', '\n'))
    tc, tr, col_r, cells_r = parse_md((reference_md or '').replace('\\n', '\n'))

    fmt_parts = [
        1.0 if lc == tc else 0.0,
        1.0 if lr == tr else 0.0,
        levenshtein_sim(col_p, col_r),
        difflib_sim(col_p, col_r),
    ]
    format_h = sum(fmt_parts) / len(fmt_parts)

    cont_parts = [
        levenshtein_sim(cells_p, cells_r),
        difflib_sim(cells_p, cells_r),
    ]
    content_h = sum(cont_parts) / len(cont_parts)

    return {
        'content_h': round(float(content_h), 4),
        'format_h': round(float(format_h), 4),
        'avg': round(float((content_h + format_h) / 2.0), 4),
    }


def run_on_dataset(input_path: str | Path = DEFAULT_INPUT,
                   out_dir: str | Path = './outputs',
                   prefix: str = 'final') -> Path:
    dataset = load_data(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Build pairs in order
    pairs: List[Tuple[str, str]] = []
    for item in dataset:
        gt = item.get('original')
        if not gt:
            continue
        for j in range(1, PERT_COUNT + 1):
            key = f'perturbation{j}'
            if key in item and isinstance(item[key], str):
                pairs.append((item[key], gt))

    results: List[Dict[str, float]] = []
    for cand, ref in tqdm(pairs, total=len(pairs), desc="HScore"):
        try:
            hs = hscore(cand, ref)
            results.append({'avg': hs['avg'], 'content_h': hs['content_h'], 'format_h': hs['format_h']})
        except Exception as e:
            print(f"[hscore] error: {e}")
            results.append({'avg': 0.0})

    import pickle as pkl
    out_path = Path(out_dir) / f"hscore_{prefix}.pkl"
    with open(out_path, 'wb') as f:
        pkl.dump(results, f)
    return out_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run H-score on dataset or a single pair.')
    parser.add_argument('--input', type=str, default=DEFAULT_INPUT, help='Path to dataset JSON')
    parser.add_argument('--out_dir', type=str, default='./outputs_t2t', help='Output directory for PKL')
    parser.add_argument('--prefix', type=str, default='t2t', help='Output filename prefix')
    parser.add_argument('--candidate', type=str, help='Candidate markdown (if provided with --reference, computes single score)')
    parser.add_argument('--reference', type=str, help='Reference markdown (used with --candidate)')
    args = parser.parse_args()

    if args.candidate is not None and args.reference is not None:
        print(json.dumps(hscore(args.candidate, args.reference), ensure_ascii=False))
    else:
        out_path = run_on_dataset(args.input, args.out_dir, args.prefix)
        print(str(out_path))
