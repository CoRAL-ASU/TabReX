import os
import json
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Optional progress bar
try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    def tqdm(it, *args, **kwargs):
        return it

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field


# Default dataset and perturbation settings
PERT_COUNT = 12
DEFAULT_INPUT = 'data/TabReX_Bench.json'


class PScoreResponse(BaseModel):
    content_similarity: float = Field(description="Content similarity score between 0 and 10")
    structural_similarity: float = Field(description="Structural similarity score between 0 and 10")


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


def pscore(candidate: str, reference: str, client: OpenAI | None = None, model: str = "gpt-5-nano") -> float:
    """Compute P-score (0–10) by prompting LLM in both directions.

    Returns the average of content and structural similarity across A->B and B->A.
    """
    if client is None:
        client = get_client()

    A_B_prompt = f"""
You are given two Markdown tables.

Table A:
```
{candidate}
```

Table B:
```
{reference}
```
Based on the above, we wanted to determine if the above tables are similar. Ideally, they should have identical content and structure. Score the "content similarity" and "structural similarity" between 0 and 10.
- Content similarity: 10 if the contents of the table cells are identical, 0 if they are entirely different. If about 50% of the cells have the same data, the score should be 5.
- Structural similarity: 10 if the tables have the same structure (e.g. same column and rows with identical ordering, same alignment, etc.) although text formatting differences can be ignored (e.g. colors, font).
Think carefully, and then provide the scores.
"""

    B_A_prompt = f"""
You are given two Markdown tables.

Table A:
```
{reference}
```

Table B:
```
{candidate}
```
Based on the above, we wanted to determine if the above tables are similar. Ideally, they should have identical content and structure. Score the "content similarity" and "structural similarity" between 0 and 10.
- Content similarity: 10 if the contents of the table cells are identical, 0 if they are entirely different. If about 50% of the cells have the same data, the score should be 5.
- Structural similarity: 10 if the tables have the same structure (e.g. same column and rows with identical ordering, same alignment, etc.) although text formatting differences can be ignored (e.g. colors, font).
Think carefully, and then provide the scores.
"""

    # Fallback values in case structured outputs fail
    json_parsed1 = {"content_similarity": 5.0, "structural_similarity": 5.0}
    json_parsed2 = {"content_similarity": 5.0, "structural_similarity": 5.0}

    try:
        resp1 = client.responses.parse(
            model=model,
            input=[{"role": "user", "content": A_B_prompt}],
            text_format=PScoreResponse,
        )
        json_parsed1 = {
            "content_similarity": float(resp1.output_parsed.content_similarity),
            "structural_similarity": float(resp1.output_parsed.structural_similarity),
        }
    except Exception as e:
        print(f"[pscore] Structured output failed A->B: {e}")

    try:
        resp2 = client.responses.parse(
            model=model,
            input=[{"role": "user", "content": B_A_prompt}],
            text_format=PScoreResponse,
        )
        json_parsed2 = {
            "content_similarity": float(resp2.output_parsed.content_similarity),
            "structural_similarity": float(resp2.output_parsed.structural_similarity),
        }
    except Exception as e:
        print(f"[pscore] Structured output failed B->A: {e}")

    content_p = statistics.mean([
        json_parsed1["content_similarity"], json_parsed2["content_similarity"]
    ])
    format_p = statistics.mean([
        json_parsed1["structural_similarity"], json_parsed2["structural_similarity"]
    ])
    return float((content_p + format_p) / 2.0)


# Thread-local client for safe multi-threaded use
_tls = threading.local()


def _get_thread_client() -> OpenAI:
    client = getattr(_tls, 'client', None)
    if client is None:
        client = get_client()
        _tls.client = client
    return client


def _pscore_worker(args: Tuple[str, str]) -> float:
    cand, ref = args
    try:
        client = _get_thread_client()
        return pscore(cand, ref, client=client)
    except Exception as e:
        print(f"[pscore-worker] error: {e}")
        return 0.0


def run_on_dataset(input_path: str | Path = DEFAULT_INPUT,
                   out_dir: str | Path = './outputs',
                   prefix: str = 'final',
                   workers: int = 4) -> Path:
    """Run P-score across the dataset using worker threads and write outputs.

    - Preserves pair order in the final results.
    - Output: outputs/pscore_{prefix}.pkl containing list of {'avg': float}
    """
    dataset = load_data(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build tasks in order (i, j) to preserve output order
    pairs: List[Tuple[str, str]] = []
    for i, item in enumerate(dataset):
        gt = item.get('original')
        if not gt:
            continue
        for j in range(1, PERT_COUNT + 1):
            key = f'perturbation{j}'
            if key in item and isinstance(item[key], str):
                pairs.append((item[key], gt))

    results: List[Dict[str, float]] = []
    if workers and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for score in tqdm(ex.map(_pscore_worker, pairs), total=len(pairs), desc=f"PScore x{workers}"):
                results.append({'avg': float(score)})
    else:
        # Fallback sequential with progress
        for cand, ref in tqdm(pairs, total=len(pairs), desc="PScore"):
            results.append({'avg': float(_pscore_worker((cand, ref)))})

    import pickle as pkl
    out_path = out_dir / f"pscore_{prefix}.pkl"
    with open(out_path, 'wb') as f:
        pkl.dump(results, f)
    return out_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run P-score on dataset or a single pair.')
    parser.add_argument('--input', type=str, default=DEFAULT_INPUT, help='Path to dataset JSON')
    parser.add_argument('--out_dir', type=str, default='./outputs_t2t', help='Output directory for PKL')
    parser.add_argument('--prefix', type=str, default='t2t', help='Output filename prefix')
    parser.add_argument('--workers', type=int, default=4, help='Number of worker threads (>=1)')
    parser.add_argument('--candidate', type=str, help='Candidate markdown (if provided with --reference, computes single score)')
    parser.add_argument('--reference', type=str, help='Reference markdown (used with --candidate)')
    args = parser.parse_args()

    if args.candidate is not None and args.reference is not None:
        score = pscore(args.candidate, args.reference)
        print(json.dumps({'avg': score}, ensure_ascii=False))
    else:
        out_path = run_on_dataset(args.input, args.out_dir, args.prefix, workers=args.workers)
        print(str(out_path))
