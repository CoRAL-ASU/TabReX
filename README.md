# TabReX: Tabular Reference Benchmark and Evaluation

This repository contains the code, data, and analysis pipelines for TabReX, a benchmark and evaluation suite for table robustness and table-to-table similarity metrics. It includes:
- The TabReX benchmark (original tables + 12 perturbations per item)
- Implementations/wrappers for multiple metrics (EM/ROUGE/chrF/BERTScore, BLEURT, HScore, PScore, TabEval, TabXEval/TabScore, QuestEval)
- Human-correlation scripts (Spearman/Kendall/Weighted Kendall/RBO, top-k overlap)
- A table-to-graph pipeline for analysis and alignment

## Repository Structure

```
.
├── TabReX/                      # Core pipeline and table→graph converters
│   ├── TabRex.py               # Main driver for graph generation and scoring
│   ├── __init__.py
│   └── table_to_graph_modules/ # rule_md, rule_html, llm_html converters
├── metrics/                     # Metric wrappers and TabXEval integration
│   ├── em_chrf_rouge_bert.py   # EM/ROUGE-L/chrF/BERTScore
│   ├── bleurt_metric.py        # BLEURT (evaluate/TF)
│   ├── hscore_metric.py        # HScore (format/content similarity)
│   ├── pscore_metric.py        # PScore (LLM-based)
│   ├── tabeval_metric.py       # TabEval (unroll + NLI)
│   ├── TabXEval_metric.py      # TabScore via TabXEval pipeline
│   ├── questeval_metric.py     # QuestEval-style QA F1
│   ├── tabxeval.py             # Local TabXEval score_calc hook
│   └── TabXEval/               # Prompts, pipelines and examples
├── correlation/                 # Correlation analyses vs. human ranking
│   ├── correlation.py          # 7-way (GT/easy/medium/hard×2) correlation
│   └── t2t_correlation/        # Flat-12 text2table ranking correlation utilities
│       ├── human_ranking.json
│       ├── perturb_mapping.jsonl
│       └── t2t_correlation.py
├── perturbation/                # Perturbation planning utilities (optional)
│   └── perturbation_planning.py
├── data/                      # Datasets
│   ├── TabReX_Bench.json       # Default dataset (original + 12 perturbations)
│   └── original_710_tbl.json   # 710 original tables (JSON array)
├── TabReX.pdf                  # Research paper
├── requirements.txt            # Project dependencies
└── README.md                   # This file
```

## Setup

1) Clone and create a virtual environment
- `git clone https://github.com/whitecapp5435/TabRex.git`
- `cd TabReX`
- `python -m venv .venv && source .venv/bin/activate`

2) Install dependencies
- `pip install -r requirements.txt`
- (Optional, if you use TabXEval extras) `pip install -r metrics/TabXEval/requirements.txt`

3) Environment variables
- Create a `.env` in the repo root and set:
  - `OPENAI_API_KEY=...` (required for PScore/TabEval and some TabReX steps)
  - `GEMINI_API_KEY=...` (only if you plan to run Gemini-specific tools)
  - (Optional) `TELEGRAM_BOT_TOKEN=...`, `TELEGRAM_CHAT_ID=...` (only if you want notifications; otherwise ignored)

## Usage

### Datasets
- All metric wrappers default to `data/TabReX_Bench.json` unless otherwise noted.
- File shape: JSON array with keys `original`, and `perturbation1..perturbation12` (strings) or `{table: ..., metadata: ...}` objects.

### TabReX Pipeline (main)
- The core driver is `TabReX/TabRex.py`; it converts tables to knowledge graphs, aligns summary/table triplets, and computes TabReX scores.
- Minimal example (single index):
  - `python TabReX/TabRex.py --index 0 --table-converter rule_md --output TabRex_out.json --output-pkl TabRex_out.pkl`
- Notes:
  - The pipeline uses OpenAI APIs for certain steps; ensure `OPENAI_API_KEY` is set.
  - Derived-knowledge augmentation is not used in the paper and is not part of this flow.

### Optional Metrics
- HScore
  - `python metrics/hscore_metric.py --input data/TabReX_Bench.json --out_dir results/metrics --prefix tabrex`

- EM/ROUGE-L/chrF/BERTScore
  - Reads `data/TabReX_Bench.json` by default.
  - `python metrics/em_chrf_rouge_bert.py`

- BLEURT
  - `python metrics/bleurt_metric.py --input data/TabReX_Bench.json --out_dir results/metrics --prefix tabrex`

- PScore (requires OPENAI_API_KEY)
  - `python metrics/pscore_metric.py --input data/TabReX_Bench.json --out_dir results/metrics --prefix tabrex --workers 8`

- TabEval (OPENAI_API_KEY for unroll, Transformers for NLI)
  - `python metrics/tabeval_metric.py --input data/TabReX_Bench.json --out_dir results/metrics --prefix tabrex`
  - Env overrides:
    - `TABEVAL_NLI_MODEL` (default: roberta-large-mnli)
    - `TABEVAL_UNROLL_WORKERS` (default: 100)

- TabXEval/TabScore
  - `python metrics/TabXEval_metric.py --input data/TabReX_Bench.json --out_dir results/metrics --prefix tabrex --workers 16`
 
- QuestEval
  - `python metrics/questeval_metric.py` (uses defaults; requires `OPENAI_API_KEY`)

Metrics write outputs to `--out_dir` (recommended: `results/metrics`).

### Human Correlation
- 7-way correlation (EM/HScore/etc. PKLs vs. human ranking heuristics)
  - `python correlation/correlation.py --in-dir correlation/pkls --out results/correlation/summary.json`

- Flat-12 text2table correlation (model/prompt flattening)
  - `python correlation/t2t_correlation/t2t_correlation.py \
      --human correlation/t2t_correlation/human_ranking.json \
      --mapping correlation/t2t_correlation/perturb_mapping.jsonl \
      --scores-dir results/metrics \
      --out-dir results/correlation/flat12`


## Notes & Recommendations
- Outputs: Prefer a unified results layout, e.g., `results/metrics` and `results/correlation`.
- Models: Several scripts have a default model name; you can override via code/env if needed.
- Heavy deps: BLEURT/TF, Transformers/torch may be large; consider using a GPU environment (optional).

## Citation
If you use this repository in your research, please cite the accompanying paper (TabReX). A BibTeX entry will be added here when available.

## License
Please see the LICENSE file if provided. If absent, contact the authors for licensing information.

## Contributing
Contributions are welcome. Please open an issue or a pull request for fixes and improvements.
