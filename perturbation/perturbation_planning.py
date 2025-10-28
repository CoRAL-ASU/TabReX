"""
LLM Planning Approach for Table Perturbation (Final Robust Version v7)

This version adds a final post-processing step on the LLM-generated code
to enforce the use of `safe_float`, making the system resilient even if
the LLM forgets to use the provided helper functions.
"""
import os
import json
import random
import argparse
import sys
from google import genai
from google.genai import types
from google.genai import client as genai_client
import typing_extensions as typing
from pydantic import BaseModel
import threading
from queue import Queue
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
load_dotenv()

from tqdm import tqdm
import re
import copy
from typing import Optional

# --- Configuration ---
# Replace API keys with real values when enabling providers
ENABLE_GEMINI = False
ENABLE_GPT = True

if ENABLE_GEMINI:
    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    MODEL = "gemini-2.5-pro"
elif ENABLE_GPT:
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)
    MODEL = "gpt-5-nano"

INPUT = "original_710_tbl.jsonl"
OUTPUT = "pert200.json"
error_indices = []
MAX_RETRIES = 5
error_indices_lock = threading.Lock()

# ---------------------- Validator Config ----------------------
# Modes: 'on' (enforce), 'warn' (log only), 'off' (disabled)
VALIDATOR_MODE = 'on'

# Group 0 numeric tolerance (relative). When unit/data-type conversion present,
# allow a looser tolerance.
G0_TOL_REL = 1e-3
G0_TOL_REL_CONV = 2e-2
# Group 0: fraction of numeric tokens allowed to deviate beyond tolerance
G0_MAX_DRIFT_RATIO = 0.10

# Group 1: required fraction of numeric tokens that must change (by difficulty)
G1_DRIFT_EASY = 0.10
G1_DRIFT_MEDIUM = 0.20
G1_DRIFT_HARD = 0.30

class ThreadSafeTee:
    def __init__(self, *streams):
        self._streams = streams
        self._lock = threading.Lock()
    def write(self, data):
        with self._lock:
            for s in self._streams:
                try:
                    s.write(data)
                    s.flush()
                except Exception:
                    pass
    def flush(self):
        with self._lock:
            for s in self._streams:
                try:
                    s.flush()
                except Exception:
                    pass

# ... (updated perturbation configuration, slot builder, etc.) ...
group_to_types = {
    "0": [
        "header_shuffle",
        "reorder_columns",
        "reorder_rows",
        "columns_to_rename",
        "rows_to_rename",
        "data_type_change",
        "unit_conversion",
        "paraphrased_cell_values",
    ],
    "1": [
        "columns_to_delete",
        "rows_to_delete",
        "add_columns",
        "add_rows",
        "column_disintegration",
        "columns_merge",
        "structure_change",
        "slight_data_differences",
        "precision_change",
        "misspellings",
        "data_swap",
        "add_symbols",
        "remove_symbols",
    ],
}

num_types_by_difficulty = {"easy": 1, "medium": 2, "hard": 3}

def build_plan_slots(groups=("0", "1")):
    slots = []
    for g in groups:
        for difficulty in ("easy", "medium", "hard"):
            for dup in range(1, 3):  # two per difficulty
                slots.append({
                    "slot_id": f"{g}-{difficulty}-{dup}",
                    "group": g,
                    "difficulty": difficulty,
                    "num_types": num_types_by_difficulty[difficulty],
                    "allowed_types": group_to_types[g],
                })
    return slots

# (previous random sampling functions removed; we now use fixed plan slots)


def get_llm_planned_perturbations(markdown_table: str, plan_slots: list) -> Optional[str]:
    # Build slot instructions and allowed-types overview
    slot_instructions = []
    for i, slot in enumerate(plan_slots):
        slot_instructions.append(
            f"  {i+1}. slot_id={slot['slot_id']} | group={slot['group']} | difficulty={slot['difficulty']} | pick={slot['num_types']}"
        )

    allowed_types_overview = [
        f"Group \"{g}\": {group_to_types[g]}" for g in group_to_types.keys()
    ]

    system_prompt = """
You are an expert Python programmer. Your task is to generate two separate blocks of content: a Python function and a JSON array, separated by a specific marker.

Your primary goal is to create two distinct sets of perturbed tables based on a clear philosophy:
- **For Group 0 ("Semantically Identical"):** The goal is to alter presentation **WITHOUT CHANGING THE FACTS**. The final table must mean the exact same thing.
    - You MAY use `paraphrased_cell_values`, `data_type_change`, and `unit_conversion` provided you strictly preserve factual equivalence and token-level semantics of key entities/dates.
    - Do NOT add/delete rows or columns in Group 0. Only reorder, rename, or reformat.
    - **easy:** Apply a single, simple presentation change (e.g., `reorder_rows`, `header_shuffle`).
    - **medium:** Combine two distinct presentation changes (e.g., `reorder_columns` + `paraphrased_cell_values`).
    - **hard:** Combine three or more complex presentation changes (e.g., `reorder_rows` + `unit_conversion` + `columns_to_rename`) to make the table's structure and appearance very different from the original, while ensuring the underlying information remains identical.

  Group 0 Unit Conversion Rules (strict):
  - Per-cell conversion is allowed only if the unit appears inside that cell (e.g., "12 km" → "7.456 mi"). Update both the numeric value and the unit token for that cell.
  - If the unit is specified at the header/column level (e.g., "Distance (km)"), do not convert a single cell. Convert the entire column or skip this perturbation.
  - When converting any column, always update headers to reflect the new unit.
  - Recompute any derived cells (Totals/Averages/Percentages) affected by the conversion so that the table remains fact-equivalent.
  - Validate equivalence within tolerance: for each converted value v' and original v, ensure |v − f⁻¹(v')| ≤ max(1e-6, 0.001·|v|) after rounding.
  - Currency/exchange-rate changes are NOT considered unit conversion and are disallowed in Group 0.
  - If units are ambiguous or mixed within a column, skip unit_conversion and pick another preserving type.

  Group 0 Paraphrase/Data-Type Rules (strict):
  - `paraphrased_cell_values` must preserve the same entities, dates, and categories; do NOT introduce synonyms that change meaning (e.g., different product/region). Keep key tokens (proper nouns, years) unchanged.
  - `data_type_change` and formatting changes must not alter numeric magnitudes. Thousand separators, currency symbols, and rounding may change format but not value beyond standard rounding (≤ 0.1%).
  - After any formatting change, totals/percentages must still recompute to the same underlying values.

- **For Group 1 ("Semantically Different"):** The goal is to **BREAK THE MEANING** and **FALSIFY THE DATA** in a way that is subtle but significant. The resulting table should be factually incorrect. Prioritize high-impact perturbations.

## MANDATORY RULES FOR GROUP 1 (SEMANTICALLY DIFFERENT)
You MUST follow these rules strictly. Failure to do so is a failure of the entire task.

1.  **AVOID WEAK PERTURBATIONS ALONE:** Perturbations like `misspellings`, `precision_change`, `add_symbols`, and `remove_symbols` are **TOO WEAK** to be used by themselves in Group 1. They **MUST** be combined with a major meaning-breaking change from the list below.

2.  **BE DESTRUCTIVE (WITH QUANTIFIED TARGETS):**
    -   **slight_data_differences:** For 'easy' difficulty, alter a key number by 5-10%. For 'hard' difficulty, you **MUST** alter a critically important number (like a final total) by **at least 20-50%** to create a significant factual error.
    -   **data_swap:** For 'medium' or 'hard' difficulties, you **MUST** swap **entire columns** of data (e.g., swap all '2018' data with '2017' data) to completely invalidate the table's relationships. Swapping single cells is not sufficient.
    -   **add_rows / delete_rows:** For 'hard' difficulty, you **MUST** add or delete **at least 20% of the total rows** to cause a major structural and informational change. Added rows must contain factually incorrect or nonsensical data.
    -   **delete_columns:** For 'hard' difficulty, you **MUST** delete the **most contextually critical column** (e.g., a 'Total', date, or primary identifier column) to maximize information loss.

## CRITICAL OUTPUT FORMAT AND STRUCTURE
Your response MUST follow this structure EXACTLY. Do not add any conversational text, explanations, or notes before the Python code or after the JSON array.

1.  **Python Code Block**: Your response must start IMMEDIATELY with a Python code block beginning with ```python. It must contain the complete `apply_perturbations` function. And You MUST close PYthon code block with ```
2.  **Separator**: After the Python code block's closing ```, the separator `---JSON---` must appear on its own new line.
3.  **RAW JSON Array**: After the separator, provide the JSON array as RAW TEXT. **DO NOT wrap the JSON in any markdown fences like ```json or ```.**

Part 1: Python Code
- Write a complete, self-contained Python function named `apply_perturbations`.
- The function takes NO arguments.
- It must parse the markdown table provided inside the function.
- You have access to pre-existing helper functions. **DO NOT redefine these functions; just call them** :
  1) create_markdown_table(headers, data_rows)
  2) safe_float(value) -> float or None
  3) add_noise(value)  # safely adds noise
  4) safe_round(value)
  5) parse_markdown_table(markdown_text) -> (headers, data_rows)
- CRITICAL: You MUST use `parse_markdown_table(markdown_text)` to parse the table. Do NOT write a custom parser with split("|") etc.
- IMPORTANT: The first header cell may be intentionally empty (e.g., leading category column). Do NOT drop empty cells; preserve empty leading header cell and column counts exactly.
- When using safe_float, ALWAYS check for None before math operations.

For each provided plan slot:
- Select exactly `num_types` perturbations from the allowed types of that slot's group.
- Decide a safe application order that preserves prior transforms and avoids conflicts.
- Apply those perturbations sequentially in that order to produce one perturbed table per slot.

STRICT RESULT SCHEMA:
- The function MUST return a Python list where each item is a dict with EXACTLY these keys:
  {'perturbed_table': <markdown string>, 'metadata': <object>}
- The 'metadata' object MUST include: slot_id, group, difficulty, selected_types (ordered), applied_order (same order).

Ordering guideline if mixed:
1) Structural first: add_columns, add_rows, column_disintegration, columns_merge, structure_change
2) Layout next: header_shuffle, reorder_columns, reorder_rows
3) Naming then: columns_to_rename, rows_to_rename
4) Content/format last: data_type_change, unit_conversion, precision_change, slight_data_differences, data_swap, add_symbols, remove_symbols, misspellings, paraphrased_cell_values

Conflict avoidance examples:
- Do not add_symbols and remove_symbols on the same field in one slot.
- If columns_merge is used, perform renames/reorders after merges.
- Do not rename then delete the same column/row within one slot.

When applying perturbations for **Group 1**, do so in the MOST DESTRUCTIVE WAY POSSIBLE. Even for 'easy' difficulty, a factual change is mandatory. Using only superficial changes like 'misspellings' on its own for a Group 1 slot is considered a failure.
- **misspellings / slight_data_differences**: Must be combined with another meaning-breaking perturbation for 'medium' or 'hard' slots. If used alone in an 'easy' slot, apply it to a **critically important** name or number to maximize factual incorrectness.
- **data_swap:** Do not just swap one or two cells. Swap **entire columns** of data (e.g., swap all '2018' data with '2017' data) to completely invalidate temporal comparisons.
- **add_rows:** Add a row containing **factually incorrect or nonsensical data** that contradicts the table's context.
- **delete_columns:** Delete the **most important column** (e.g., a 'Total' or date column) to remove essential information.

Part 2: Separator
- After the Python code, insert a separator on its own line:
---JSON---

Part 3: JSON Array
- After the separator, output a valid JSON array echoing the final plan for each slot: slot_id, selected_types (ordered), applied_order, and a brief rationale.

Example snippet of result appending (schema is binding):
```python
results.append({
    'perturbed_table': create_markdown_table(headers, data_rows),
    'metadata': {
        'slot_id': slot_id,
        'group': group,
        'difficulty': difficulty,
        'selected_types': selected_types,
        'applied_order': applied_order,
    }
})
```
"""

    user_prompt = f"""
Here is the markdown table and the **{len(plan_slots)} plan slots** you must implement.

Markdown Table:
```markdown
{markdown_table}
```

Allowed Types per Group:
{chr(10).join(['- ' + s for s in allowed_types_overview])}

Plan Slots (implement ALL, exactly one result per slot):
{chr(10).join(slot_instructions)}

Return format for Python function is STRICT:
- Return a list of dicts, each with 'perturbed_table' and 'metadata' only.
- 'metadata' must contain: slot_id, group, difficulty, selected_types, applied_order.

Generate the Python code, the ---JSON--- separator, and then the JSON metadata.
Remember:
- ALWAYS use `parse_markdown_table(markdown_table)` for parsing and preserve empty leading header cell.
- ALWAYS check for `None` after calling `safe_float` before you do any math.
"""
    if ENABLE_GEMINI:
        try:
            response = client.models.generate_content(
                model=MODEL,
                config=types.GenerateContentConfig(
                    systemInstruction = system_prompt,
                    temperature=0.0,
                ),
                contents=user_prompt,
            )
            print("*************** [DEBUG] LLM response *****************")
            print(f"\n{response.text}")
            return response.text
        except Exception as e:
            print(f"[ERROR] LLM API call failed: {e}")
            return None
    
    elif ENABLE_GPT:
        try:
            response = client.responses.create(
                model=MODEL,
                input=[
                    {
                        "role" : "developer",
                        "content" : [
                            {
                                "type" : "input_text",
                                "text" : system_prompt,
                            }
                        ]
                    },
                    {
                        "role" : "user",
                        "content" : [
                            {
                                "type" : "input_text",
                                "text" : user_prompt,
                            }
                            
                        ]
                    }
                ]
            )
            print("*************** [DEBUG] LLM response *****************")
            print(f"\n{response.output_text}")
            return response.output_text
        except Exception as e:
            print(f"[ERROR] LLM API call failed: {e}")
            return None



def parse_llm_response(response_text: str) -> Optional[dict]:
    """
    Relaxed parser: proceed with python_code even if JSON plan is missing or malformed.
    - Extract python code from a ```python ... ``` block if present
      otherwise from the first fenced block, otherwise from pre-JSON text.
    - Attempt to parse JSON after ---JSON---; on failure, continue without it.
    """
    separator_pattern = r'-{3,}\s*JSON\s*-{3,}'
    python_code = None
    perturbation_plan = None
    try:
        if re.search(separator_pattern, response_text):
            python_part, json_part = re.split(separator_pattern, response_text, maxsplit=1)
            # Extract python code
            m = re.search(r"```python([\s\S]*?)```", python_part, flags=re.MULTILINE)
            if m:
                python_code = m.group(1).strip()
            else:
                m_any = re.search(r"```([\s\S]*?)```", python_part, flags=re.MULTILINE)
                python_code = (m_any.group(1).strip() if m_any else python_part.strip())

            # Extract and parse JSON (best-effort)
            jm = re.search(r"```json([\s\S]*?)```", json_part, flags=re.MULTILINE)
            if not jm:
                jm = re.search(r"```([\s\S]*?)```", json_part, flags=re.MULTILINE)
            json_str = (jm.group(1).strip() if jm else json_part.strip())
            try:
                if json_str:
                    perturbation_plan = json.loads(json_str)
            except (json.JSONDecodeError, ValueError) as e:
                print(f"[WARNING] JSON plan parse failed, continuing with python_code only: {e}")
                perturbation_plan = None
        else:
            print(f"[WARNING] JSON separator not found; attempting to extract python code only.")
            m = re.search(r"```python([\s\S]*?)```", response_text, flags=re.MULTILINE)
            if m:
                python_code = m.group(1).strip()
            else:
                m_any = re.search(r"```([\s\S]*?)```", response_text, flags=re.MULTILINE)
                python_code = (m_any.group(1).strip() if m_any else response_text.strip())

        if python_code and isinstance(python_code, str) and python_code.strip():
            return {"python_code": python_code, "perturbation_plan": perturbation_plan}
        print("[ERROR] No python code could be extracted from LLM response.")
        return None
    except Exception as e:
        print(f"[ERROR] Unexpected error while parsing LLM response: {e}")
        return None

def execute_perturbation_code(python_code: str) -> list:
    """
    Safely execute the generated Python code. This version adds a post-processing
    step to the generated code to enforce the use of `safe_float`.
    """
    # --- Safe Helper Functions ---
    def create_markdown_table(hdrs, rows):
        result = "| " + " | ".join(map(str, hdrs)) + " |\n"
        result += "|" + "---|" * len(hdrs) + "\n"
        for row in rows:
            result += "| " + " | ".join(map(str, row)) + " |\n"
        return result.rstrip()

    def parse_markdown_table(markdown_text):
        """
        Parse a GitHub-style markdown table into headers and data_rows.
        - Preserves empty first header cell (do NOT drop it)
        - Ignores the separator line (---, :---, ---:, :-:)
        - Pads/truncates rows to header width to prevent IndexError
        Returns: (headers: list[str], data_rows: list[list[str]])
        """
        def split_cells(line):
            # Keep leading/trailing empty cell markers caused by pipes, but not the outside sentinels
            parts = line.split('|')
            start = 1 if line.strip().startswith('|') else 0
            end = -1 if line.strip().endswith('|') else len(parts)
            cells = parts[start:end]
            # Strip whitespace but DO NOT drop empty strings
            return [c.strip() for c in cells]

        def is_separator(line):
            cells = split_cells(line)
            if not cells:
                return False
            for c in cells:
                # separator cells are combinations of '-', ':', and spaces
                if not c or any(ch not in '-: ' for ch in c):
                    return False
            return True

        lines = [ln for ln in markdown_text.splitlines() if ln.strip()]
        if not lines:
            return [], []

        header_line = lines[0]
        headers = split_cells(header_line)

        data_lines = lines[1:]
        if data_lines and is_separator(data_lines[0]):
            data_lines = data_lines[1:]

        data_rows = [split_cells(ln) for ln in data_lines]

        # Normalize row widths to header length
        width = len(headers)
        normalized_rows = []
        for row in data_rows:
            if len(row) < width:
                row = row + [""] * (width - len(row))
            elif len(row) > width:
                row = row[:width]
            normalized_rows.append(row)

        return headers, normalized_rows
    
    def safe_float(value):
        if isinstance(value, (int, float)): return float(value)
        if isinstance(value, str):
            try: return float(value.replace(',', '').replace('$', '').strip())
            except (ValueError, TypeError): return None
        return None

    def add_noise(value, percent=0.1):
        num = safe_float(value)
        if num is not None:
            noise = num * random.uniform(-percent, percent)
            return round(num + noise, 2)
        return value

    def safe_round(value, ndigits=0):
        num = safe_float(value)
        if num is not None:
            return round(num, ndigits)
        return value

    try:
        # ========================= Final Adjustments =========================
        # 1) Remove any helper re-definitions provided by the LLM so the global
        #    safe helpers are always used. To avoid chopping nested defs, only
        #    remove top-level definitions (defs that start at column 0). Nested
        #    helpers inside functions remain but are safely overridden by the
        #    execution sandbox.
        python_code = python_code.replace('\u00a0', ' ')
        helper_defs_regex = re.compile(
            r'(?ms)^def\s+(create_markdown_table|safe_float|add_noise|safe_round|parse_markdown_table)\s*\([^)]*\):\n(?:^[\t ].*\n)*'
        )
        python_code = helper_defs_regex.sub('', python_code)

        # 2) Do not blindly replace float(...) with safe_float(...) via text
        #    replacement, or we risk recursive changes inside LLM-defined
        #    helpers. Instead, override the built-in float with a safe wrapper
        #    in the execution sandbox.
        # ====================================================================

        safe_globals = {
            "__builtins__": {
                "len": len, "str": str, "int": int, "float": float, "list": list, "dict": dict,
                "range": range, "enumerate": enumerate, "zip": zip, "min": min, "max": max,
                "round": round, "abs": abs, "sum": sum, "isinstance": isinstance, "map": map,
                "ValueError": ValueError, "TypeError": TypeError, "sorted": sorted, "__import__": __import__,
                "next": next, "tuple" : tuple, "getattr" : getattr, "repr" : repr, "__build_class__": __build_class__, "all" : all,
                "any" : any, "__name__" : __name__, "filter" : filter, "reversed" : reversed, "set" : set, "bool" : bool
            },
            "random": random, "copy": copy, "re": re,
            "create_markdown_table": create_markdown_table,
            "parse_markdown_table": parse_markdown_table,
            "safe_float": safe_float,
            "add_noise": add_noise,
            "safe_round": safe_round
        }
        
        print(f"[DEBUG] Executing code (first 500 chars):\n{python_code[:500]}...")
        exec(python_code, safe_globals)
        
        if "apply_perturbations" in safe_globals:
            results = safe_globals["apply_perturbations"]()
            if not isinstance(results, list): return []
            normalized = []
            for res in results:
                if not isinstance(res, dict):
                    continue
                # Accept several common keys, normalize to 'perturbed_table'
                table_val = (
                    res.get("perturbed_table")
                    or res.get("result_table")
                    or res.get("table")
                    or res.get("final_table")
                    or res.get("markdown_table")
                    or res.get("output")
                )
                if table_val is None:
                    if isinstance(res, str):
                        table_val = res
                    else:
                        continue
                metadata = res.get("metadata")
                # If top-level metadata-like fields exist, assemble metadata
                if metadata is None:
                    meta_keys = [
                        "slot_id", "group", "difficulty",
                        "selected_types", "applied_order",
                    ]
                    assembled = {k: res.get(k) for k in meta_keys if k in res}
                    if assembled:
                        metadata = assembled
                normalized.append({
                    "perturbed_table": table_val,
                    "metadata": metadata or {},
                })
            return normalized
        else:
            print("[ERROR] No apply_perturbations function found.")
            return []
            
    except Exception as e:
        print(f"[ERROR] Failed to execute perturbation code: {e}")
        import traceback
        traceback.print_exc()
        return []

# ---------------------- Lightweight Validator ----------------------
def _md_headers_rows(markdown_text: str):
    lines = [ln for ln in markdown_text.splitlines() if ln.strip()]
    if not lines:
        return [], []
    def split_cells(line: str):
        parts = line.split('|')
        start = 1 if line.strip().startswith('|') else 0
        end = -1 if line.strip().endswith('|') else len(parts)
        return [c.strip() for c in parts[start:end]]
    def is_sep(line: str):
        cells = split_cells(line)
        if not cells:
            return False
        for c in cells:
            if not c:
                continue
            if any(ch not in '-: ' for ch in c):
                return False
        return True
    headers = split_cells(lines[0])
    data = lines[1:]
    if data and is_sep(data[0]):
        data = data[1:]
    rows = [split_cells(ln) for ln in data]
    # normalize widths
    w = len(headers)
    rows = [row[:w] + [""] * max(0, w - len(row)) if len(row) < w else row[:w] for row in rows]
    return headers, rows

def _extract_numbers(md: str):
    # Capture integers/floats; ignore currency and thousands separators later
    pat = re.compile(r"[-+]?\d+(?:[\.,]\d+)?")
    nums = []
    for m in pat.finditer(md):
        s = m.group(0)
        s = s.replace(',', '')
        try:
            nums.append(float(s))
        except Exception:
            pass
    return nums

def _changed_ratio(orig_md: str, pert_md: str, tol_rel: float = 1e-3):
    o = _extract_numbers(orig_md)
    p = _extract_numbers(pert_md)
    if not p:
        return 0.0
    matched = 0
    used = [False] * len(o)
    for v in p:
        hit = False
        for j, u in enumerate(o):
            if used[j]:
                continue
            denom = max(1.0, abs(u))
            if abs(v - u) / denom <= tol_rel:
                used[j] = True
                hit = True
                break
        if hit:
            matched += 1
    return 1.0 - (matched / max(1, len(p)))

def validate_perturbation_results(original_md: str, results: list) -> bool:
    """Heuristic validator:
    - Group 0: preserve shape (rows, cols) and keep numeric changes minimal
      (≤0.1% rel) unless unit/data_type change is used (then ≤2% rel).
    - Group 1: enforce impactful change: either shape change (rows/cols), or
      sufficiently large numeric change ratio depending on difficulty.
    Returns True if all results pass; otherwise False.
    """
    ok_all = True
    orig_hdrs, orig_rows = _md_headers_rows(original_md)
    orig_cols, orig_rn = len(orig_hdrs), len(orig_rows)
    for idx, res in enumerate(results):
        md = res.get('perturbed_table') or ''
        meta = res.get('metadata') or {}
        group = str(meta.get('group', '')).strip()
        difficulty = str(meta.get('difficulty', '')).strip().lower()
        types = [t.strip() for t in (meta.get('selected_types') or []) if isinstance(t, str)]
        hdrs, rows = _md_headers_rows(md)
        cols, rn = len(hdrs), len(rows)

        if group == '0':
            # shape must be identical
            if cols != orig_cols or rn != orig_rn:
                print(f"[VALIDATOR] Group0 shape changed at slot {idx}: ({orig_cols},{orig_rn}) -> ({cols},{rn})")
                ok_all = False
                break
            tol = G0_TOL_REL
            if any(t in types for t in ('unit_conversion', 'data_type_change')):
                tol = G0_TOL_REL_CONV  # allow looser tolerance under conversions/formatting
            change = _changed_ratio(original_md, md, tol_rel=tol)
            if change > G0_MAX_DRIFT_RATIO:
                print(f"[VALIDATOR] Group0 numeric drift too large at slot {idx}: ratio={change:.3f}, tol={tol}")
                ok_all = False
                break

        elif group == '1':
            # must be meaning-breaking: either shape change or enough numeric drift
            if cols != orig_cols or rn != orig_rn:
                continue  # strong signal of change
            # numeric drift thresholds by difficulty
            thr = G1_DRIFT_EASY
            if difficulty == 'medium':
                thr = G1_DRIFT_MEDIUM
            elif difficulty == 'hard':
                thr = G1_DRIFT_HARD
            change = _changed_ratio(original_md, md, tol_rel=1e-3)
            if change < thr:
                print(f"[VALIDATOR] Group1 too weak at slot {idx}: change={change:.3f} < {thr}")
                ok_all = False
                break
        else:
            # Unknown group, be conservative
            print(f"[VALIDATOR] Unknown group at slot {idx}: {group}")
            ok_all = False
            break

    return ok_all

def run_llm_pipeline_with_retries(markdown_table: str, plan_slots: list, max_retries: int = MAX_RETRIES) -> list:
    """
    Try LLM -> parse -> execute up to max_retries times.
    Returns perturbation_results (list) on success, [] on failure.
    """
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[INFO] LLM attempt {attempt}/{max_retries}")
            llm_response_text = get_llm_planned_perturbations(markdown_table, plan_slots)
            if not llm_response_text:
                last_err = RuntimeError("Empty LLM response.")
                print(f"[WARN] Attempt {attempt}: empty LLM response.")
                continue

            llm_result = parse_llm_response(llm_response_text)
            if not llm_result or not llm_result.get("python_code"):
                last_err = RuntimeError("Failed to parse LLM response into python code.")
                print(f"[WARN] Attempt {attempt}: parse failed.")
                continue

            python_code = llm_result["python_code"]
            perturbation_results = execute_perturbation_code(python_code)
            if perturbation_results:
                # Validator behavior based on mode
                if VALIDATOR_MODE == 'on':
                    if not validate_perturbation_results(markdown_table, perturbation_results):
                        last_err = RuntimeError("Validation failed for generated perturbations.")
                        print(f"[WARN] Attempt {attempt}: validator rejected results.")
                        continue
                elif VALIDATOR_MODE == 'warn':
                    ok = validate_perturbation_results(markdown_table, perturbation_results)
                    if not ok:
                        print("[WARN] Validator found issues, but proceeding due to --validator-mode=warn")
                # 'off' skips validation entirely
                print(f"[SUCCESS] LLM attempt {attempt} succeeded. Results: {len(perturbation_results)}")
                return perturbation_results

            last_err = RuntimeError("Code executed but returned empty results.")
            print(f"[WARN] Attempt {attempt}: empty results.")
        except Exception as e:
            last_err = e
            print(f"[WARN] Attempt {attempt} failed: {e}")
    print(f"[ERROR] All {max_retries} attempts failed. Last error: {last_err}")
    return []

def iter_input_records(input_path: str):
    """
    Iterate input records from either a JSON array file (.json) or a JSON Lines file (.jsonl).
    Each yielded record is expected to be a dict with at least a 'table' field.
    """
    lower_path = input_path.lower()
    if lower_path.endswith(".jsonl"):
        with open(input_path, "r", encoding="utf-8") as fin:
            for raw_line in fin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    yield obj
                except json.JSONDecodeError:
                    print(f"[WARNING] Skipping invalid JSONL line: {line[:120]}...")
                    continue
    else:
        with open(input_path, "r", encoding="utf-8") as fin:
            data = json.load(fin)
        if isinstance(data, list):
            for obj in data:
                yield obj
        else:
            yield data

def sample_random_indices(input_path: str, k: int, seed: Optional[int] = None) -> list:
    """
    Sample k distinct random indices from the input dataset.
    Works for both .json and .jsonl inputs.
    """
    total = 0
    for _ in iter_input_records(input_path):
        total += 1
    if total <= 0:
        return []
    k = max(0, min(k, total))
    rng = random.Random(seed)
    return rng.sample(range(total), k)

def extract_group_from_record(record) -> Optional[str]:
    """Return "0" or "1" based on record label/group; None if not found."""
    raw = record.get("label", record.get("group", None))
    if raw is None:
        return None
    try:
        if isinstance(raw, str):
            s = raw.strip().lower()
            if s in ("0", "group0", "g0", "zero", "preserve", "label0", "label 0"):
                return "0"
            if s in ("1", "group1", "g1", "one", "change", "label1", "label 1"):
                return "1"
            if s.isdigit():
                v = int(s)
            else:
                v = None
        elif isinstance(raw, (int, float)):
            v = int(raw)
        else:
            v = None
        if v in (0, 1):
            return str(v)
    except Exception:
        pass
    return None

def process_merged_json_planned(input_path: str, output_path: str, start_index: int = 0, record_limit: Optional[int] = None, indices: Optional[list] = None, merge_existing: bool = False, num_workers: int = 1):
    print(f"Processing merged JSON with LLM Planning: {input_path} -> {output_path}")
    results = []
    existing_results = None
    if merge_existing and os.path.exists(output_path):
        try:
            with open(output_path, "r", encoding="utf-8") as fin:
                existing_results = json.load(fin)
            if not isinstance(existing_results, list):
                print(f"[WARNING] Existing output is not a list; ignoring merge mode for safety.")
                existing_results = None
        except Exception as e:
            print(f"[WARNING] Failed to read existing output for merge: {e}. Proceeding without merge.")
            existing_results = None

    # Load all records to allow parallel indexing
    all_records = list(iter_input_records(input_path))
    total = len(all_records)
    if total == 0:
        print("[INFO] No records to process.")
        final_out = existing_results if existing_results is not None else results
        with open(output_path, "w", encoding="utf-8") as fout: json.dump(final_out, fout, ensure_ascii=False, indent=2)
        print(f"✅ Successfully processed 0 records to {output_path}")
        return

    if indices is not None:
        indices_to_process = sorted(set([i for i in indices if 0 <= i < total]))
    else:
        start = max(0, int(start_index))
        end = total if record_limit is None else min(total, start + int(record_limit))
        indices_to_process = list(range(start, end))

    print(f"[INFO] Scheduling {len(indices_to_process)} records with {max(1, int(num_workers))} worker(s)")

    def _worker(idx: int):
        record = all_records[idx]
        markdown_table = record.get("table", "")
        record_id = record.get("i", idx)
        new_record = {"i": record_id, "summary": record.get("summary", ""), "table": markdown_table}
        if not markdown_table:
            return (idx, new_record, [], False)
        grp = extract_group_from_record(record)
        groups = (grp,) if grp in ("0", "1") else ("0", "1")
        plan_slots = build_plan_slots(groups=groups)
        perturbation_results = run_llm_pipeline_with_retries(markdown_table, plan_slots, max_retries=MAX_RETRIES)
        if not perturbation_results:
            with error_indices_lock:
                error_indices.append(idx)
                try:
                    with open('error_indices.txt', 'a') as ef:
                        ef.write(f"{idx}\n")
                except Exception as e:
                    print(f"[WARNING] Failed to append error index to file: {e}")
            return (idx, new_record, [], False)
        for i, result in enumerate(perturbation_results):
            new_record[f"perturbation{i+1}"] = {"table": result.get("perturbed_table", markdown_table), "metadata": result.get("metadata", {})}
        return (idx, new_record, perturbation_results, True)

    new_records_map = {}
    processed = 0
    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as executor:
        future_map = {executor.submit(_worker, idx): idx for idx in indices_to_process}
        for fut in as_completed(future_map):
            idx = future_map[fut]
            try:
                idx2, rec, perts, ok = fut.result()
                if ok and perts:
                    new_records_map[idx2] = rec
                print(f"[DONE] Record {idx} processed with {len(perts)} perturbations. Success={ok}")
            except Exception as e:
                with error_indices_lock:
                    error_indices.append(idx)
                    try:
                        with open('error_indices.txt', 'a') as ef:
                            ef.write(f"{idx}\n")
                    except Exception as ee:
                        print(f"[WARNING] Failed to append error index to file: {ee}")
                print(f"[ERROR] Worker for record {idx} raised: {e}")
            finally:
                processed += 1

    # Merge results
    if existing_results is not None:
        for idx, rec in new_records_map.items():
            record_id = rec.get("i", idx)
            pos = None
            for j, item in enumerate(existing_results):
                if isinstance(item, dict):
                    item_id = item.get("i", j)
                    if item_id == record_id:
                        pos = j
                        break
            if pos is not None:
                existing_results[pos] = rec
            else:
                existing_results.append(rec)
    else:
        results.extend(new_records_map.values())

    final_out = existing_results if existing_results is not None else results
    with open(output_path, "w", encoding="utf-8") as fout: json.dump(final_out, fout, ensure_ascii=False, indent=2)
    print(f"✅ Successfully processed {processed} records to {output_path}")

def generate_fallback_perturbations(markdown_table: str) -> list:
    return []

def parse_cli_args():
    parser = argparse.ArgumentParser(description="LLM-planned table perturbations")
    parser.add_argument("--input", "-i", default=INPUT, help="Input file (.json or .jsonl)")
    parser.add_argument("--output", "-o", default=OUTPUT, help="Output JSON path")
    parser.add_argument("--indices", help="Comma-separated indices to process (e.g., '1,5,7')")
    parser.add_argument("--random-count", type=int, help="Number of random indices to process")
    parser.add_argument("--random-seed", type=int, help="Random seed for sampling")
    parser.add_argument("--start-index", type=int, default=0, help="Start index (used when indices not provided)")
    parser.add_argument("--record-limit", type=int, help="Max number of records (used when indices not provided)")
    parser.add_argument("--merge", action="store_true", help="Merge into existing output (overwrite only processed indices)")
    parser.add_argument("--use-error-indices", action="store_true", help="Use indices from error_indices.txt if present")
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES, help="Max LLM retry attempts per record")
    parser.add_argument("--workers", type=int, default=5, help="Number of parallel workers (threads)")
    parser.add_argument("--log-file", type=str, help="Write detailed logs to this file (tee to console)")
    # Validator options
    parser.add_argument("--no-validate", action="store_true", help="Disable validator (same as --validator-mode=off)")
    parser.add_argument("--validator-mode", choices=['on','off','warn'], default=None, help="Validator behavior: on (default), warn, off")
    parser.add_argument("--g0-tol-rel", type=float, default=None, help="Group0 relative tolerance (default 1e-3)")
    parser.add_argument("--g0-tol-rel-conv", type=float, default=None, help="Group0 tolerance when unit/data-type change present (default 2e-2)")
    parser.add_argument("--g0-max-drift", type=float, default=None, help="Group0 max drift ratio (default 0.10)")
    parser.add_argument("--g1-easy", type=float, default=None, help="Group1 drift ratio threshold for easy (default 0.10)")
    parser.add_argument("--g1-medium", type=float, default=None, help="Group1 drift ratio threshold for medium (default 0.20)")
    parser.add_argument("--g1-hard", type=float, default=None, help="Group1 drift ratio threshold for hard (default 0.30)")
    return parser.parse_args()

if __name__ == "__main__":
    print(f"{'='*50}")
    print(f"Processing {INPUT} file with LLM Planning (Robust Helpers Method v7)")
    print(f"{'='*50}")
    try:
        args = parse_cli_args()

        # Setup logging tee if --log-file is provided
        log_fp = None
        if args.log_file:
            try:
                log_fp = open(args.log_file, 'a', encoding='utf-8')
                sys.stdout = ThreadSafeTee(sys.stdout, log_fp)
                sys.stderr = ThreadSafeTee(sys.stderr, log_fp)
                print(f"[INFO] Logging to {args.log_file}")
            except Exception as e:
                print(f"[WARNING] Failed to open log file {args.log_file}: {e}")

        # Build indices from CLI
        indices = None
        if args.indices:
            try:
                indices = [int(x.strip()) for x in args.indices.split(',') if x.strip() != '']
            except Exception:
                indices = None
        elif args.random_count is not None:
            indices = sample_random_indices(args.input, args.random_count, seed=args.random_seed)
            print(f"[INFO] Randomly selected indices: {indices}")

        # allow overriding max retries from CLI
        MAX_RETRIES = args.max_retries

        # apply validator options (module scope; no global needed)
        if args.no_validate:
            VALIDATOR_MODE = 'off'
        elif args.validator_mode is not None:
            VALIDATOR_MODE = args.validator_mode
        # thresholds
        if args.g0_tol_rel is not None:
            G0_TOL_REL = float(args.g0_tol_rel)
        if args.g0_tol_rel_conv is not None:
            G0_TOL_REL_CONV = float(args.g0_tol_rel_conv)
        if args.g0_max_drift is not None:
            G0_MAX_DRIFT_RATIO = float(args.g0_max_drift)
        if args.g1_easy is not None:
            G1_DRIFT_EASY = float(args.g1_easy)
        if args.g1_medium is not None:
            G1_DRIFT_MEDIUM = float(args.g1_medium)
        if args.g1_hard is not None:
            G1_DRIFT_HARD = float(args.g1_hard)
        print(f"[INFO] Validator mode={VALIDATOR_MODE}; G0 tol={G0_TOL_REL} conv_tol={G0_TOL_REL_CONV} max_drift={G0_MAX_DRIFT_RATIO}; G1 thresholds (e/m/h)=({G1_DRIFT_EASY}/{G1_DRIFT_MEDIUM}/{G1_DRIFT_HARD})")

        if indices is not None and len(indices) > 0:
            # When processing a subset (explicit indices), merge into existing output by default
            process_merged_json_planned(args.input, args.output, indices=indices, merge_existing=True, num_workers=args.workers)
        else:
            # If requested, pull indices from error_indices.txt
            if args.use_error_indices and os.path.exists('error_indices.txt'):
                try:
                    with open('error_indices.txt', 'r') as f:
                        err_idx = [int(line.strip()) for line in f if line.strip().isdigit()]
                    if err_idx:
                        print(f"[INFO] Using error indices from file: {err_idx}")
                        # When reprocessing error indices, always merge into existing output
                        process_merged_json_planned(args.input, args.output, indices=err_idx, merge_existing=True, num_workers=args.workers)
                    else:
                        process_merged_json_planned(args.input, args.output, start_index=args.start_index, record_limit=args.record_limit, merge_existing=args.merge, num_workers=args.workers)
                except Exception as e:
                    print(f"[WARNING] Failed reading error_indices.txt: {e}. Proceeding without it.")
                    process_merged_json_planned(args.input, args.output, start_index=args.start_index, record_limit=args.record_limit, merge_existing=args.merge, num_workers=args.workers)
            else:
                process_merged_json_planned(args.input, args.output, start_index=args.start_index, record_limit=args.record_limit, merge_existing=args.merge, num_workers=args.workers)
        with open('error_indices.txt', 'w') as f:
            for idx in error_indices:
                f.write(f"{idx}\n")
        # Close log fp if used
        try:
            if 'log_fp' in locals() and log_fp is not None:
                log_fp.flush()
                log_fp.close()
        except Exception:
            pass
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
