import os
import json
import pickle
from tqdm import tqdm
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

# Heavy metric libraries are imported lazily where needed
try:
    from rouge_score import rouge_scorer
except Exception:
    rouge_scorer = None
try:
    from nltk.translate.chrf_score import sentence_chrf
except Exception:
    sentence_chrf = None
try:
    from bert_score import BERTScorer
except Exception:
    BERTScorer = None

# --------------------------------------------------------------------
# Globals
# --------------------------------------------------------------------
TABLE_CACHE = {}      # id -> parsed table
TABLE_INDEX = {}      # markdown -> id
TABLE_COUNTER = 0


# --------------------------------------------------------------------
# Table parsing
# --------------------------------------------------------------------
def table_to_triplets(markdown: str):
    """Simple parser: returns triplets (row, col, val)."""
    lines = [l.strip() for l in markdown.strip().split("\n") if l.strip()]
    if len(lines) < 2:
        return {"relations": []}

    headers = [h.strip() for h in lines[0].strip("|").split("|")][1:]
    triplets = []
    for row in lines[2:]:  # skip header + separator
        cells = [c.strip() for c in row.strip("|").split("|")]
        row_header = cells[0]
        data_cells = cells[1:]
        for col_hdr, cell_val in zip(headers, data_cells):
            if not cell_val:
                continue
            triplets.append((col_hdr, row_header, cell_val))
    # Deduplicate relations while preserving first appearance order
    seen = set()
    unique_relations = []
    for t in triplets:
        if t not in seen:
            seen.add(t)
            unique_relations.append(t)
    return {"relations": unique_relations}


def get_parsed(markdown: str):
    global TABLE_COUNTER
    if markdown in TABLE_INDEX:
        tid = TABLE_INDEX[markdown]
        return TABLE_CACHE[tid]

    tid = f"table_{TABLE_COUNTER}"
    TABLE_COUNTER += 1
    parsed = table_to_triplets(markdown)
    # Precompute texts for speed (cells/rows/cols)
    rels = parsed.get("relations", [])
    # cells
    cells_text = " ".join(" ".join(r) for r in rels) if rels else ""
    # rows
    seen_rows, rows_ordered = set(), []
    for _, row_hdr, _ in rels:
        if row_hdr not in seen_rows:
            seen_rows.add(row_hdr)
            rows_ordered.append(row_hdr)
    rows_text = " ".join(rows_ordered)
    # cols
    seen_cols, cols_ordered = set(), []
    for col_hdr, _, _ in rels:
        if col_hdr not in seen_cols:
            seen_cols.add(col_hdr)
            cols_ordered.append(col_hdr)
    cols_text = " ".join(cols_ordered)
    parsed["texts"] = {"cells": cells_text, "rows": rows_text, "cols": cols_text}
    TABLE_INDEX[markdown] = tid
    TABLE_CACHE[tid] = parsed
    return parsed


# --------------------------------------------------------------------
# Text preparation per category
# --------------------------------------------------------------------
def prepare_text(table, mode="cells"):
    relations = table.get("relations", [])
    # Use precomputed text if available
    pre = table.get("texts")
    if isinstance(pre, dict) and mode in pre:
        return pre.get(mode, "")
    if mode == "cells":
        return " ".join(" ".join(r) for r in relations)
    elif mode == "rows":
        seen = set()
        ordered = []
        for _, row_hdr, _ in relations:
            if row_hdr not in seen:
                seen.add(row_hdr)
                ordered.append(row_hdr)
        return " ".join(ordered)
    elif mode == "cols":
        seen = set()
        ordered = []
        for col_hdr, _, _ in relations:
            if col_hdr not in seen:
                seen.add(col_hdr)
                ordered.append(col_hdr)
        return " ".join(ordered)
    return ""


# --------------------------------------------------------------------
# Non-BERT metrics (exact match, rougeL, chrf)
# --------------------------------------------------------------------
def evaluate_non_bert(gold, pert, only_exact=False):
    scores = defaultdict(dict)
    # Instantiate rouge scorer once per call if needed
    rouge = None
    if not only_exact:
        if rouge_scorer is None:
            raise ImportError("rouge_score is required unless only_exact=True")
        rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    for mode in ["cells", "rows", "cols"]:
        gtext, ptext = prepare_text(gold, mode), prepare_text(pert, mode)
        # exact match
        scores["exact_match"][mode] = float(gtext.strip() == ptext.strip())
        if not only_exact:
            # rougeL
            scores["rougeL"][mode] = rouge.score(gtext, ptext)["rougeL"].fmeasure
            # chrF
            if sentence_chrf is None:
                raise ImportError("nltk chrf is required unless only_exact=True")
            scores["chrf"][mode] = sentence_chrf([gtext], ptext)

    # add averages
    for metric in scores:
        vals = [scores[metric][m] for m in ["cells", "rows", "cols"]]
        scores[metric]["avg"] = sum(vals) / 3.0
    return scores


def _eval_nonbert_wrapper(args):
    g, p, only_exact = args
    return evaluate_non_bert(g, p, only_exact)


# --------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------
def preprocess_and_eval(dataset,
                        prefix="eval",
                        max_workers=8,
                        batch_size=32,
                        only_exact=False,
                        use_processes=True,
                        bert_model_type: str = "roberta-large",
                        bert_device: str | None = "cuda"):
    pairs = []

    # ---------------- Preprocess ----------------
    for rec in tqdm(dataset, desc="Preprocessing tables"):
        if "original" not in rec or not isinstance(rec.get("original"), str):
            continue
        gold = get_parsed(rec["original"])
        # Only accept perturbationN string fields
        for k, v in rec.items():
            if not (isinstance(k, str) and k.startswith("perturbation")):
                continue
            if not isinstance(v, str):
                continue
            pert = get_parsed(v)
            pairs.append((gold, pert))

    print(f"[Cache] Parsed {len(TABLE_CACHE)} unique tables")
    print(f"[Info] {len(pairs)} pairs to evaluate")

    # ---------------- Non-BERT metrics (parallel) ----------------
    nonbert_results = []
    Executor = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
    with Executor(max_workers=max_workers) as ex:
        iterator = ((g, p, only_exact) for g, p in pairs)
        for res in tqdm(ex.map(_eval_nonbert_wrapper, iterator), total=len(pairs), desc="Non-BERT metrics"):
            nonbert_results.append(res)

    # ---------------- BERTScore (batched) ----------------
    has_bert = False
    if not only_exact:
        bert_inputs = []
        for g, p in pairs:
            for mode in ["cells", "rows", "cols"]:
                bert_inputs.append((prepare_text(g, mode), prepare_text(p, mode), mode))

        golds, preds, modes = zip(*bert_inputs)

        if BERTScorer is None:
            raise ImportError("bert_score is required unless only_exact=True")

        F1 = None
        last_err = None
        # Try sequence: requested device -> CPU; also clear possibly bad HF tokens on retry
        for attempt, (dev, clear_tokens) in enumerate([
            (bert_device or "cuda", False),
            ("cpu", True),
        ], start=1):
            try:
                if clear_tokens:
                    # Clear possibly invalid tokens that can cause 401 on public models
                    for k in ("HUGGINGFACE_HUB_TOKEN", "HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
                        if k in os.environ:
                            os.environ.pop(k, None)
                scorer = BERTScorer(model_type=bert_model_type, lang="en",
                                    rescale_with_baseline=True, device=dev)
                _, _, F1_t = scorer.score(list(preds), list(golds), batch_size=batch_size)
                F1 = F1_t.tolist()
                last_err = None
                break
            except Exception as e:
                last_err = e
                continue

        if F1 is None:
            print(f"[WARN] BERTScore failed, skipping. Error: {last_err}")
            # Mark that we won't add bert results
            F1 = None
        else:
            expected = len(pairs) * 3
            if len(F1) != expected:
                print(f"[WARN] BERTScore length mismatch (got {len(F1)}, expected {expected}); skipping")
                F1 = None
            else:
                has_bert = True

    # ---------------- Merge results ----------------
    metrics_out = defaultdict(list)
    idx = 0
    for i in range(len(pairs)):
        res = nonbert_results[i]
        if has_bert:
            res["bert"] = {}
            vals = []
            for mode in ["cells", "rows", "cols"]:
                res["bert"][mode] = F1[idx]
                vals.append(F1[idx])
                idx += 1
            res["bert"]["avg"] = sum(vals) / 3.0

        # Collect metric-wise
        for metric, scores in res.items():
            metrics_out[metric].append(scores)

    # ---------------- Save caches ----------------
    with open("tables_cache.json", "w") as f:
        json.dump(TABLE_CACHE, f, indent=2)

    # ---------------- Save PKLs ----------------
    OUTPUT_DIR = "./outputs_t2t"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_files = {}
    for metric, vals in metrics_out.items():
        # Prepare per-mode lists
        cells_list = [v["cells"] for v in vals]
        rows_list  = [v["rows"] for v in vals]
        cols_list  = [v["cols"] for v in vals]
        avg_list   = [v["avg"] for v in vals]

        # Short alias for exact_match
        metric_key = "em" if metric == "exact_match" else metric

        paths = {
            "cells": f"{OUTPUT_DIR}/{metric_key}_cells_{prefix}.pkl",
            "rows":  f"{OUTPUT_DIR}/{metric_key}_rows_{prefix}.pkl",
            "cols":  f"{OUTPUT_DIR}/{metric_key}_cols_{prefix}.pkl",
            "avg":   f"{OUTPUT_DIR}/{metric_key}_avg_{prefix}.pkl",
        }

        with open(paths["cells"], "wb") as f:
            pickle.dump(cells_list, f)
        with open(paths["rows"], "wb") as f:
            pickle.dump(rows_list, f)
        with open(paths["cols"], "wb") as f:
            pickle.dump(cols_list, f)
        with open(paths["avg"], "wb") as f:
            pickle.dump(avg_list, f)

        out_files[metric] = paths

    print("Saved:", out_files)

    # ---------------- Print averages ----------------
    print("\nAverage Scores (macro):")
    for metric, vals in metrics_out.items():
        avg_cells = sum(v["cells"] for v in vals) / len(vals)
        avg_rows = sum(v["rows"] for v in vals) / len(vals)
        avg_cols = sum(v["cols"] for v in vals) / len(vals)
        avg_all = sum(v["avg"] for v in vals) / len(vals)
        print(
            f"{metric:12s}: "
            f"cells={avg_cells:.4f}, rows={avg_rows:.4f}, cols={avg_cols:.4f}, avg={avg_all:.4f}"
        )

def load_table_difficulty(indices, dataset):
    ret = []
    for data in dataset:
        z = dict()
        z['original'] = data['original']
        for idx in indices:
            key = f"perturbation{idx}"
            if key in data:
                z[key] = data[key]
        ret.append(z)
    return ret


# --------------------------------------------------------------------
# Entry
# --------------------------------------------------------------------
if __name__ == "__main__":
    with open("data/TabReX_Bench.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    # easy_idx = [1,2,7,8]
    # medium_idx = [3,4,9,10]
    # hard_idx = [5,6,11,12]

    # label0_idx = [1,2,3,4,5,6]
    # label1_idx = [7,8,9,10,11,12]

    # easy_dataset = load_table_difficulty(easy_idx, dataset)
    # medium_dataset = load_table_difficulty(medium_idx, dataset)
    # hard_dataset = load_table_difficulty(hard_idx, dataset)

    # label0_dataset = load_table_difficulty(label0_idx, dataset)
    # label1_dataset = load_table_difficulty(label1_idx, dataset)

    # preprocess_and_eval(easy_dataset, prefix="easy", max_workers=16, batch_size=32)
    # preprocess_and_eval(medium_dataset, prefix="medi", max_workers=16, batch_size=32)
    # preprocess_and_eval(hard_dataset, prefix="hard", max_workers=16, batch_size=32)

    # preprocess_and_eval(label0_dataset, prefix="test_5-label0", max_workers=16, batch_size=32)
    # preprocess_and_eval(label1_dataset, prefix="test_5-label1", max_workers=16, batch_size=32)
    # preprocess_and_eval(dataset, prefix="test_5-whole", max_workers=16, batch_size=32)

    # exact_match only run
    preprocess_and_eval(dataset, prefix="t2t", max_workers=16, batch_size=32, only_exact=False)
