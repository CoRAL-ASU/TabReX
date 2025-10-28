import json
import os
from pathlib import Path
from typing import List, Dict, Any
import re
from concurrent.futures import ThreadPoolExecutor

# Optional progress bar
try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    def tqdm(it, *args, **kwargs):  # type: ignore
        return it

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
from transformers import pipeline


PERT_COUNT = 12
DEFAULT_INPUT = 'data/TabReX_Bench.json'


def load_data(input_path: str | Path = DEFAULT_INPUT) -> List[Dict[str, Any]]:
    """Load dataset in simple shape: {'original': str, 'perturbation1': str, ...}."""
    input_path = Path(input_path)
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_client() -> OpenAI:
    load_dotenv(find_dotenv())
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set in environment.")
    return OpenAI(api_key=api_key)


def tabunroll(table_md: str, client: OpenAI | None = None, model: str = "gpt-5-nano") -> List[str]:
    if client is None:
        client = get_client()
    prompt = f"""
You are a helpful AI assistant to help infer useful information from table structures. 
You are given a table in markdown format. Your goal is to write all the details conveyed in the table in the form of natural language statements. 
A statement is an atomic unit of information from the table. Following the below instructions to do so:

1. Identify the column headers in the table.
2. Identify the various rows in the table.
3. From each row, identify meaningful and atomic pieces of information that cannot be broken down further.
4. First, identify columns as primary key(s). A primary key is the column or columns that contain values that uniquely identify each row in a table.
5. If there is only one primary key identified, use it and add information from each of the other columns one-by-one to form meaningful statements.
6. If there are more than one primary key identified, use them and add information from each of the other columns one-by-one to form meaningful statements.
7. If no primary key is detected, then form the statements by picking two columns at a time that make the most sense in a meaningful manner.
8. In each of the above three cases, add information from other columns (beyond the primary key column(s) or the identified two columns in the absence of a primary key) only if it is necessary to differentiate repeating entities.
9. Write all such statements in natural language.
10. Do not exclude any detail that is present in the given table.
11. Give the supporting rows for each atomic statement. 

**Return ONLY the JSON array of statements. Do NOT output anything else.**
CRITICAL OUTPUT FORMAT:
- The output MUST be a JSON array of strings only (e.g., ["...", "..."]).
- Do NOT include any objects/dicts, keys, or metadata such as primary_keys/supporting_rows.

### EXAMPLE

Table:
| col1 | col2 |
|---|---|
| land improvements | 20 |
| buildings | 39 - 40 |
| furniture fixtures and equipment | 3 - 10 |

Good Statements (JSON array of strings):
["Land improvements have a value of 20.",
 "Buildings have a value of 39 - 40.",
 "Furniture fixtures and equipment have a value of 3 - 10."]

Table:

```markdown
{table_md}
```
"""
    response = client.responses.create(
        model=model,
        input=[{"role": "user", "content": prompt}],
    )
    text = response.output_text
    json_start = text.find('[')
    json_end = text.rfind(']') + 1
    if json_start != -1 and json_end > json_start:
        json_str = text[json_start:json_end]
        return json.loads(json_str)
    return []

# Simple in-memory cache for GT unroll results
_unroll_cache: Dict[str, List[str]] = {}

def tabunroll_cached(table_md: str, client: OpenAI | None = None, model: str = "gpt-5-nano") -> List[str]:
    """Return cached unrolled statements for a GT table if available; compute otherwise.

    Cache key is the exact markdown string. This assumes the same model is used
    throughout a run; if you change model between calls, clear the cache.
    """
    if table_md in _unroll_cache:
        return _unroll_cache[table_md]
    stmts = tabunroll(table_md, client=client, model=model)
    _unroll_cache[table_md] = stmts
    return stmts


_nli = None


def get_nli_pipeline():
    """Lazily create a fast NLI pipeline.

    - Model can be overridden via env: TABEVAL_NLI_MODEL (default roberta-large-mnli)
    - Device auto-detects CUDA; override via TABEVAL_DEVICE (e.g., -1 for CPU, 0 for GPU 0)
    - top_k=1 to reduce post-processing overhead
    """
    global _nli
    if _nli is None:
        # Use roberta-large-mnli by default because it is widely available
        # and likely cached already on many systems. Override via TABEVAL_NLI_MODEL
        model_name = os.getenv("TABEVAL_NLI_MODEL", "roberta-large-mnli")
        # Resolve device preference
        device_env = os.getenv("TABEVAL_DEVICE")
        if device_env is not None:
            try:
                device = int(device_env)
            except ValueError:
                device = -1
        else:
            try:
                import torch  # type: ignore
                device = 0 if torch.cuda.is_available() else -1
            except Exception:
                device = -1
        _nli = pipeline(
            "text-classification",
            model=model_name,
            top_k=1,
            framework="pt",
            device=device,
        )
    return _nli

def _token_set(s: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9%\.]+", s.lower()))


def max_entail_scores(candidate: List[str], reference: List[str]) -> List[float]:
    if not reference or not candidate:
        return []
    # Prefilter: keep Top-K candidates per reference by lexical Jaccard (default K=64)
    try:
        topk = int(os.getenv("TABEVAL_PREFILTER_TOPK", "64"))
    except Exception:
        topk = 64

    cand_token_sets = None
    if topk and topk > 0:
        cand_token_sets = [_token_set(t) for t in candidate]

    all_pairs: List[str] = []
    pair_to_ref_idx: List[int] = []
    for ref_idx, s in enumerate(reference):
        if topk and topk > 0:
            s_tokens = _token_set(s)
            sims: List[tuple[float, int]] = []
            for ci, t_tokens in enumerate(cand_token_sets or []):
                if not s_tokens and not t_tokens:
                    sims.append((0.0, ci))
                else:
                    inter = len(s_tokens & t_tokens)
                    union = len(s_tokens | t_tokens) or 1
                    sims.append((inter / union, ci))
            sims.sort(key=lambda x: x[0], reverse=True)
            target_indices = [idx for _, idx in sims[: max(1, min(topk, len(candidate))) ]]
        else:
            target_indices = range(len(candidate))
        for ci in target_indices:
            all_pairs.append(f"{s} </s></s> {candidate[ci]}")
            pair_to_ref_idx.append(ref_idx)
    if not all_pairs:
        return [0.0] * len(reference)
    # Tuneable batch size (number of pair strings per forward pass)
    # Default conservative size keeps GPU VRAM and CPU RAM usage in check.
    try:
        env_bs = int(os.getenv("TABEVAL_NLI_BATCH", "4096"))
    except Exception:
        env_bs = 64
    chunk_size = max(1, min(env_bs, len(all_pairs)))
    nli = get_nli_pipeline()
    all_probs: List[float] = []
    for i in range(0, len(all_pairs), chunk_size):
        batch_pairs = all_pairs[i:i + chunk_size]
        batch_results = nli(batch_pairs, batch_size=chunk_size, truncation=True)
        # HuggingFace pipeline returns:
        # - list[dict] when top_k==1
        # - list[list[dict]] when top_k>1
        # Normalize to a single float score per item
        batch_probs = []
        for x in batch_results:
            if isinstance(x, list):
                # top_k>1 -> take best (first)
                batch_probs.append(float(x[0]['score']))
            elif isinstance(x, dict):
                batch_probs.append(float(x.get('score', 0.0)))
            else:
                # Fallback
                try:
                    batch_probs.append(float(x[0]['score']))
                except Exception:
                    batch_probs.append(0.0)
        all_probs.extend(batch_probs)
    scores: List[float] = []
    for ref_idx in range(len(reference)):
        ref_probs = [all_probs[i] for i, pair_ref_idx in enumerate(pair_to_ref_idx) if pair_ref_idx == ref_idx]
        scores.append(max(ref_probs) if ref_probs else 0.0)
    return scores


def tabeval(candidate_md: str, reference_md: str, client: OpenAI | None = None) -> Dict[str, float]:
    # Unroll candidate each time; reuse cached unroll for the GT/reference
    cand = tabunroll(candidate_md, client=client)
    ref = tabunroll_cached(reference_md, client=client)
    precision = sum(max_entail_scores(cand, ref)) / (len(cand) or 1)
    recall = sum(max_entail_scores(ref, cand)) / (len(ref) or 1)
    f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
    return {
        'precision': round(float(precision), 4),
        'recall': round(float(recall), 4),
        'f1': round(float(f1), 4),
        'avg': round(float(f1), 4),
    }


def _unroll_worker(args: tuple[str, OpenAI]) -> tuple[str, List[str]]:
    """Worker to unroll a single table string.

    Returns (table_md, statements). On failure, returns empty list as statements.
    """
    table_md, client = args
    try:
        stmts = tabunroll(table_md, client=client)
    except Exception as e:
        print(f"[tabunroll-worker] failed: {e}")
        stmts = []
    return table_md, stmts


def _load_unroll_cache(cache_path: str | Path) -> int:
    """Load persistent unroll cache (JSONL) into _unroll_cache. Returns count loaded."""
    path = Path(cache_path)
    if not path.exists():
        return 0
    loaded = 0
    try:
        with path.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    md = rec.get('md')
                    stmts = rec.get('stmts')
                    if isinstance(md, str) and isinstance(stmts, list):
                        _unroll_cache[md] = stmts
                        loaded += 1
                except Exception:
                    continue
    except Exception as e:
        print(f"[TabEval] Failed to load cache {cache_path}: {e}")
    return loaded


def run_on_dataset(input_path: str | Path = DEFAULT_INPUT,
                   out_dir: str | Path = './outputs',
                   prefix: str = 'final',
                   cache_path: str | Path | None = './outputs/tabeval_unroll_cache.jsonl') -> Path:
    dataset = load_data(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = get_client()

    # Phase 1: collect all unique table markdown strings (GT + candidates)
    unique_tables: Dict[str, None] = {}
    pair_indices: List[tuple[str, str]] = []  # (cand_md, gt_md) in order
    for item in dataset:
        gt = item.get('original')
        if not gt:
            continue
        unique_tables.setdefault(gt, None)
        for j in range(1, PERT_COUNT + 1):
            key = f'perturbation{j}'
            if key in item and isinstance(item[key], str):
                cand = item[key]
                unique_tables.setdefault(cand, None)
                pair_indices.append((cand, gt))

    # Load existing cache
    if cache_path:
        loaded = _load_unroll_cache(cache_path)
        if loaded:
            print(f"[TabEval] Loaded {loaded} cached unrolls from {cache_path}")

    # Unroll all unique tables in parallel (LLM API), skipping cached ones
    workers = int(os.getenv('TABEVAL_UNROLL_WORKERS', '100'))
    tables_list = list(unique_tables.keys())
    to_unroll = [t for t in tables_list if t not in _unroll_cache]
    print(f"[TabEval] Unrolling {len(to_unroll)} / {len(tables_list)} unique tables with {workers} workers ...")

    cache_fh = None
    try:
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            cache_fh = open(cache_path, 'a', encoding='utf-8')
    except Exception as e:
        print(f"[TabEval] Cannot open cache file for append: {e}")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for table_md, stmts in tqdm(ex.map(_unroll_worker, [(t, client) for t in to_unroll]),
                                    total=len(to_unroll), desc="Unroll", leave=True):
            _unroll_cache[table_md] = stmts
            if cache_fh is not None and stmts:
                try:
                    cache_fh.write(json.dumps({'md': table_md, 'stmts': stmts}, ensure_ascii=False) + "\n")
                    cache_fh.flush()
                except Exception:
                    pass
    if cache_fh is not None:
        try:
            cache_fh.close()
        except Exception:
            pass

    # Phase 2: compute TabEval scores using cached unrolls; show progress
    # Incremental checkpointing: append per-pair results to JSONL and flush.
    # On restart, load processed indices and skip them.
    total_pairs = len(pair_indices)
    results: List[Dict[str, float] | None] = [None] * total_pairs

    # Load existing incremental results if present
    results_jsonl = out_dir / "results.jsonl"
    processed_indices: set[int] = set()
    if results_jsonl.exists():
        try:
            with open(results_jsonl, 'r', encoding='utf-8') as rf:
                for line in rf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    idx = rec.get('idx') if isinstance(rec, dict) else None
                    tv = rec.get('tv') if isinstance(rec, dict) else None
                    if isinstance(idx, int) and isinstance(tv, dict) and 0 <= idx < total_pairs:
                        results[idx] = tv
                        processed_indices.add(idx)
            if processed_indices:
                print(f"[TabEval] Resuming: loaded {len(processed_indices)} existing results from {results_jsonl}")
        except Exception as e:
            print(f"[TabEval] Failed to load results JSONL {results_jsonl}: {e}")

    # Open JSONL for appending
    res_fh = None
    try:
        res_fh = open(results_jsonl, 'a', encoding='utf-8')
    except Exception as e:
        print(f"[TabEval] Cannot open results JSONL for append: {e}")

    # Progress bar accounts for pre-processed items
    pbar = tqdm(total=total_pairs, initial=len(processed_indices), desc="TabEval", leave=True)
    for i, (cand_md, gt_md) in enumerate(pair_indices):
        if i in processed_indices:
            continue
        try:
            cand = _unroll_cache.get(cand_md) or []
            ref = _unroll_cache.get(gt_md) or []
            precision = sum(max_entail_scores(cand, ref)) / (len(cand) or 1)
            recall = sum(max_entail_scores(ref, cand)) / (len(ref) or 1)
            f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
            tv = {'avg': float(f1), 'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}
        except Exception as e:
            print(f"[tabeval] compute failed (idx={i}): {e}")
            tv = {'avg': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        results[i] = tv
        # Append to JSONL with immediate flush
        if res_fh is not None:
            try:
                res_fh.write(json.dumps({'idx': i, 'tv': tv}, ensure_ascii=False) + "\n")
                res_fh.flush()
            except Exception:
                pass
        pbar.update(1)
    try:
        pbar.close()
    except Exception:
        pass
    if res_fh is not None:
        try:
            res_fh.close()
        except Exception:
            pass

    # Final PKL with all results (fill any missing with zeros for safety)
    import pickle as pkl
    out_path = out_dir / f"tabeval_{prefix}.pkl"
    finalized: List[Dict[str, float]] = []
    for r in results:
        if isinstance(r, dict):
            finalized.append(r)  # type: ignore[arg-type]
        else:
            finalized.append({'avg': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0})
    with open(out_path, 'wb') as f:
        pkl.dump(finalized, f)
    return out_path


if __name__ == '__main__':
    import os
    import argparse
    parser = argparse.ArgumentParser(description='Run TabEval on dataset or a single pair.')
    parser.add_argument('--input', type=str, default=DEFAULT_INPUT, help='Path to dataset JSON')
    parser.add_argument('--out_dir', type=str, default='./outputs', help='Output directory for PKL')
    parser.add_argument('--prefix', type=str, default='t2t', help='Output filename prefix')
    parser.add_argument('--cache', type=str, default='./outputs/tabeval_unroll_cache.jsonl', help='Path to persistent unroll cache JSONL')
    parser.add_argument('--candidate', type=str, help='Candidate markdown (if provided with --reference, computes single score)')
    parser.add_argument('--reference', type=str, help='Reference markdown (used with --candidate)')
    args = parser.parse_args()

    if args.candidate is not None and args.reference is not None:
        print(json.dumps(tabeval(args.candidate, args.reference), ensure_ascii=False))
    else:
        out_path = run_on_dataset(args.input, args.out_dir, args.prefix, cache_path=args.cache)
        print(str(out_path))
