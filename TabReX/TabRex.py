import json
import pickle as pkl
import os
from tqdm import tqdm
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator
from typing import List, Tuple, Annotated
import argparse
import re
import sys
import time
import random
# New imports for threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

sys.path.append('.')
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
from table_to_graph_modules.converter_factory import ConverterFactory
from derived_knowledge import FeedbackController
from dotenv import load_dotenv, find_dotenv

# --- Configuration for Parallel Processing ---
MAX_WORKERS = 30 # Adjust based on your system and API rate limits

# Global configuration (defaults; can be overridden by CLI flags)

INPUT = 'text2table.json'
OUTPUT = './t2t.json'
OUTPUT_PKL = './t2t.pkl'

def load_data(file_path: str) -> dict:
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)

load_dotenv(find_dotenv())
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("🚨 OPENAI_API_KEY environment variable is not set!")

client = OpenAI(api_key=api_key)
MODEL = "gpt-5-nano"

# Thread-local context for tracking current dataset index in workers
TLS = threading.local()

# Failed-call registry for targeted re-runs
_FAILED_LOCK = threading.Lock()
_FAILED_REGISTRY = {
    'summary_graph': set(),  # indices where summary graph build exhausted retries
    'align_graph': set(),    # indices where alignment exhausted retries
}

def _record_failure(stage: str):
    """Record the current TLS index as failed for a given stage and persist to disk.
    Stage is one of {'summary_graph','align_graph'}.
    """
    try:
        idx = getattr(TLS, 'index', None)
        if idx is None:
            return
        if stage not in _FAILED_REGISTRY:
            return
        with _FAILED_LOCK:
            _FAILED_REGISTRY[stage].add(int(idx))
            # Persist to metrics/outputs/failed_indices.json
            out_dir = os.path.join(os.path.dirname(__file__), 'outputs')
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, 'failed_indices.json')
            serializable = {k: sorted(list(v)) for k, v in _FAILED_REGISTRY.items()}
            with open(out_path, 'w', encoding='utf-8') as f:
                json.dump(serializable, f, indent=2, ensure_ascii=False)
    except Exception:
        # Best-effort; do not crash workers if we can't persist
        pass

class KnowledgeGraph(BaseModel):
    triplets: List[List[str]] = Field(
        description="Array of [subject, predicate, object] triplets. Exactly 3 strings per triplet."
    )
    @field_validator('triplets')
    @classmethod
    def _validate_triplets(cls, v):
        if not isinstance(v, list):
            raise ValueError('triplets must be a list')
        out: List[List[str]] = []
        for t in v:
            if not (isinstance(t, (list, tuple)) and len(t) == 3 and all(isinstance(x, (str, int, float)) for x in t)):
                raise ValueError('each triplet must be exactly 3 strings [subject, predicate, object]')
            out.append([str(x) for x in t])
        return out

SlashPair = Annotated[str, Field(pattern=r"[^/]+/[^/]+")]
DiffStr = Annotated[str, Field(description="Numeric-only string for difference, or '-' when not applicable.", pattern=r"^-?\d+(?:\.\d+)?$|^-$")]

class CellComparisonMetadata(BaseModel):
    data_type: str = Field(description="Data type of the object values (e.g., 'Numerical/Numerical'). Use '-' for missing parts.")
    entity_type: str = Field(description="Entity type of the object values (e.g., 'Money/Money').")
    unit: str = Field(description="Units of the object values (e.g., 'None/USD').")
    difference: DiffStr
    missing_extra_info: str = Field(description="Label 'MI' if object is missing in Table 2, 'EI' if extra in Table 2, or 'None'.")

    @field_validator('difference')
    @classmethod
    def _difference_numeric(cls, v: str):
        if not isinstance(v, str):
            raise ValueError('difference must be a string')
        s = v.strip()
        import re as _re
        # Normalize common non-numeric placeholders to '-'
        if s.lower() in {'n/a', 'na', 'none', 'null', 'nan'}:
            s = '-'
        # Allow placeholder '-' or empty string for MI/EI or non-numeric cases
        if s in ('', '-'):
            return s
        if not _re.fullmatch(r"-?\d+(?:\.\d+)?", s):
            raise ValueError('difference must be a numeric-only string, e.g., "400000" or "3.8"')
        return s

    @field_validator('missing_extra_info')
    @classmethod
    def _mei_enum(cls, v: str):
        allowed = {'MI', 'EI', 'None'}
        if v not in allowed:
            raise ValueError(f"missing_extra_info must be one of {allowed}")
        return v

class AlignedFact(BaseModel):
    aligned_triplet: List[str] = Field(
        description="An aligned triplet in the format ['subject1/subject2', 'predicate1/predicate2', 'object1/object2']. Use '-' for missing parts."
    )
    object_metadata: CellComparisonMetadata

    @field_validator('aligned_triplet')
    @classmethod
    def _aligned_triplet_strict(cls, v):
        if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (str, int, float)) for x in v)):
            raise ValueError('aligned_triplet must be exactly 3 strings')
        import re as _re
        normalized = []
        for x in v:
            s = str(x).strip()
            # Trim stray leading/trailing slashes
            while s.startswith('/'):
                s = s[1:]
            while s.endswith('/'):
                s = s[:-1]
            # Coalesce multiple slashes: keep first/last segment
            parts = [p for p in s.split('/') if p != '']
            if len(parts) >= 2:
                s = f"{parts[0]}/{parts[-1]}"
            if _re.fullmatch(r"[^/]+/[^/]+", s) is None:
                raise ValueError('each aligned_triplet item must have exactly one "/" as lhs/rhs')
            normalized.append(s)
        return normalized

class FinalComparisonResult(BaseModel):
    aligned_facts: List[AlignedFact]


# --- Utility: simple retry with exponential backoff ---
def _with_retry(fn, *, max_retries: int = 5, base_delay: float = 1.0, max_delay: float = 10.0, desc: str = "call"):
    """
    Run `fn()` with retries and exponential backoff. Returns fn()'s return value
    or re-raises the last exception after exhausting retries.
    """
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:
            attempt += 1
            if attempt > max_retries:
                print(f"ERROR: {desc} failed after {max_retries} retries: {e}")
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            # small jitter to reduce thundering herd
            delay = delay * (0.8 + 0.4 * random.random())
            print(f"WARN: {desc} error on attempt {attempt}/{max_retries}: {e}. Retrying in {delay:.1f}s...")
            time.sleep(delay)

def normalize_table_units(table_str: str) -> str:
    """
    테이블 헤더/캡션에 적힌 전역 단위(예: "(values in millions)")나
    열별 단위(billion/million/thousand)를 감지해 숫자 셀에 명시적으로 붙여줍니다.

    - 헤더 어느 칸이라도 "in million(s)", "in billion(s)", "in thousand(s)"가 있으면 전역 단위로 간주
    - 열 헤더에 단위가 직접 들어있으면 그 열만 우선 적용
    - 숫자 열만 대상으로 하고, 이미 단위가 붙어있으면 중복 추가하지 않음
    - 퍼센트(%) 값은 제외
    """
    import re

    def detect_unit_token(s: str) -> str:
        s = s.lower()
        if re.search(r"\bbillions?\b", s):
            return " billion"
        if re.search(r"\bmillions?\b", s):
            return " million"
        if re.search(r"\bthousands?\b", s):
            return " thousand"
        return ""

    def has_explicit_unit(value: str) -> bool:
        v = value.lower()
        return any(tok in v for tok in ["billion", "million", "thousand"])  # 이미 단위 표기가 있으면 True

    def is_numeric_like(value: str) -> bool:
        if not value:
            return False
        v = value.strip()
        if '%' in v:
            return False
        v2 = re.sub(r"[\$€£¥₹₩₽¢\s,()\-]", "", v)
        if re.fullmatch(r"\d+(?:\.\d+)?", v2 or ""):
            return True
        return False

    lines = [line.strip() for line in table_str.strip().split('\n') if line.strip()]
    if not lines:
        return ""

    content_lines = [line for line in lines if line.startswith('|') and not re.match(r'^[|: -]+$', line)]
    separator_line = next((line for line in lines if re.match(r'^[|: -]+$', line)), None)

    if not content_lines:
        return table_str

    header_line = content_lines[0]
    data_rows = content_lines[1:]

    raw_header_cells = [cell.strip() for cell in header_line.strip('|').split('|')]
    header_cells = [c.lower() for c in raw_header_cells]

    # 전역 단위 감지
    global_unit = ""
    joined_header_text = " | ".join(header_cells)
    m = re.search(r"\b(?:values?\s+)?in\s+(billions?|millions?|thousands?)\b", joined_header_text)
    if m:
        global_unit = detect_unit_token(m.group(1))
    if not global_unit:
        for c in header_cells:
            for paren in re.findall(r"\(([^)]*)\)", c):
                ut = detect_unit_token(paren)
                if ut:
                    global_unit = ut
                    break
            if global_unit:
                break

    # 열별 단위 감지
    col_units: list[str] = []
    for h in header_cells:
        col_units.append(detect_unit_token(h))

    # 데이터 행 파싱
    parsed_rows = []
    max_cols = len(raw_header_cells)
    for row_str in data_rows:
        cells = [cell.strip() for cell in row_str.strip('|').split('|')]
        if len(cells) > max_cols:
            cells = cells[:max_cols]
        if len(cells) < max_cols:
            cells += [''] * (max_cols - len(cells))
        parsed_rows.append(cells)

    # 숫자열 판정(과반수)
    numeric_col_flags = [False] * max_cols
    for j in range(max_cols):
        non_empty = 0
        numeric_like = 0
        for r in parsed_rows:
            if r[j]:
                non_empty += 1
                if is_numeric_like(r[j]):
                    numeric_like += 1
        if non_empty > 0 and numeric_like >= max(1, non_empty // 2 + (non_empty % 2)):
            numeric_col_flags[j] = True

    # 단위 부착
    corrected_rows = []
    for r in parsed_rows:
        new_cells = []
        for j, cell in enumerate(r):
            cell_out = cell
            if numeric_col_flags[j] and cell and is_numeric_like(cell) and not has_explicit_unit(cell):
                unit_to_apply = col_units[j]
                if not unit_to_apply and global_unit:
                    unit_to_apply = global_unit
                if unit_to_apply:
                    cell_out = f"{cell}{unit_to_apply}"
            new_cells.append(cell_out)
        corrected_rows.append('| ' + ' | '.join(new_cells) + ' |')

    final_table_parts = [header_line]
    if separator_line:
        final_table_parts.append(separator_line)
    final_table_parts.extend(corrected_rows)
    return '\n'.join(final_table_parts)

def gen_table_graph(table_data: str, converter_type: str = 'rule_md') -> dict:
    """
    Convert table to knowledge graph using specified converter.
    
    Args:
        table_data: Table data (HTML string, markdown string, etc.)
        converter_type: Type of converter to use ('llm_html', 'rule_html', 'rule_md')
    
    Returns:
        Dictionary with 'triplets' key containing knowledge graph triplets
    """
    import re
    def get_cell_type(cell):
        s = str(cell).strip()
        if re.fullmatch(r'-?\d+(\.\d+)?', s):
            return 'numeric'
        currencies = "$€£¥₹₩₽¢"
        for currency in currencies:
            s = s.replace(currency, '')
        s = s.replace(' ', '').replace(',', '').replace('.', '').replace('(', '').replace(')', '').replace('-', '').replace('%', '')
        cleaned_s = re.sub(r'[a-zA-Z]', '', s)
        if cleaned_s and cleaned_s.isdigit():
            return 'numeric'
        return 'string'
    
    def is_likely_header(row1: list[str], row2: list[str]) -> bool:
        if not row1 or not row2 or len(row1) != len(row2):
            return False
        pattern1 = [get_cell_type(cell) for cell in row1]
        pattern2 = [get_cell_type(cell) for cell in row2]

        return pattern1 != pattern2
    
    # def preprocess_table_string(table_str: str) -> str:
    #     lines = [line.strip() for line in table_str.strip().split('\n') if line.strip()]
    #     if not lines:
    #         return ""
    #     data_lines = [line for line in lines if line.startswith('|') and not re.match(r'^[|: -]+$', line)]
    #     if not data_lines:
    #         return table_str
    #     if len(data_lines) < 2:
    #         return table_str 

    #     row1_cells = [cell.strip() for cell in data_lines[0].strip('|').split('|')]
    #     row2_cells = [cell.strip() for cell in data_lines[1].strip('|').split('|')]

    #     if not is_likely_header(row1_cells, row2_cells):
    #         num_columns = len(row1_cells)
    #         virtual_header = '| ' + ' | '.join([f'col_{i+1}' for i in range(num_columns)]) + ' |'
    #         separator = '| ' + ' | '.join(['---'] * num_columns) + ' |'
    #         return '\n'.join([virtual_header, separator] + data_lines)
    #     else:
    #         return table_str

    def preprocess_table_string(table_str: str) -> str:
        lines = [line.strip() for line in table_str.strip().split('\n') if line.strip()]
        if not lines:
            return ""

        content_lines = [line for line in lines if line.startswith('|') and not re.match(r'^[|: -]+$', line)]
        if len(content_lines) < 1:
            return table_str

        # # 1. 헤더 존재 여부 감지
        # header_exists = False
        # if len(content_lines) >= 2:
        #     row1_cells = [cell.strip() for cell in content_lines[0].strip('|').split('|')]
        #     row2_cells = [cell.strip() for cell in content_lines[1].strip('|').split('|')]
        #     if is_likely_header(row1_cells, row2_cells):
        #         header_exists = True

        # # 2. 헤더가 없으면 가상 헤더 추가
        # if not header_exists:
        #     print("INFO: Header not detected. Injecting a virtual header.")
        #     # 첫 데이터 행을 기준으로 가상 헤더의 열 개수 결정
        #     num_cols_for_virtual_header = len(content_lines[0].strip('|').split('|'))
        #     virtual_header = '| ' + ' | '.join([f'col_{i+1}' for i in range(num_cols_for_virtual_header)]) + ' |'
        #     # 내용 맨 앞에 가상 헤더 삽입
        #     content_lines.insert(0, virtual_header)

        # 3. 모든 행(가상 헤더 포함) 중에서 최대 열 개수 찾기
        max_columns = 0
        for line in content_lines:
            num_cells = len(line.strip().strip('|').split('|'))
            if num_cells > max_columns:
                max_columns = num_cells
        
        if max_columns == 0:
            return table_str

        # 4. 모든 행을 최대 열 개수에 맞게 확장(padding)
        corrected_content_lines = []
        for line in content_lines:
            cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
            if len(cells) < max_columns:
                cells.extend([''] * (max_columns - len(cells)))
            corrected_content_lines.append('| ' + ' | '.join(cells) + ' |')

        # 5. 구분선과 최종 테이블 재조립
        separator = '|' + '|'.join(['---' for _ in range(max_columns)]) + '|'
        final_table_parts = [corrected_content_lines[0]] + [separator] + corrected_content_lines[1:]
        
        return '\n'.join(final_table_parts)
    try:
        normalized_table = normalize_table_units(table_data)
        processed_table_data = preprocess_table_string(normalized_table)
        converter = ConverterFactory.create_converter(converter_type)
        return converter.convert(processed_table_data)
    except Exception as e:
        print(f"Error in gen_table_graph with converter {converter_type}")
        print(f"An error occurred: {e}")
        return {"triplets": []}

def gen_summary_graph(summary):
    system_prompt = """
You are a highly precise data structuring agent. Your mission is to convert information from any source (table or text) into a standardized knowledge graph of `[subject, property, value]` triplets.

**--- THE GOLDEN RULE: STANDARDIZED GRAMMAR ---**

You MUST follow this strict grammar for creating triplets. This is the most important rule.

**1. The `subject` is the PRIMARY SUBJECT:**
   - This should be the main entity the fact is about, like "aboriginal population", "non-aboriginal population", or "difference_aboriginal_vs_non_aboriginal".
   - **ENTITY-CENTRIC MODELING**: Prefer specific entities over general concepts. 
     - GOOD: Use specific years, items, categories as subjects (e.g., "2020", "product_a", "category_x")
     - AVOID: Using one central concept for everything (e.g., "company_data", "financial_info")
   - **For time-based data**: Use the time period as the subject (e.g., "2020", "q1_2021", "january")
   - **For categorical data**: Use the specific category as the subject (e.g., "electronics", "clothing", "services")

**2. The `predicate` is a NORMALIZED PROPERTY KEY:**
   - Create the predicate by combining the core concept and its conditions in a consistent `concept_condition` format.
   - Use underscores `_` as separators.
   - All text should be lowercase.
   - **CRITICAL CONSISTENCY RULE**: Within the same document, use IDENTICAL patterns for similar concepts. If you see predicates like "revenue_2020", "revenue_2019", then ALL revenue-related predicates must follow this EXACT pattern: `revenue_YEAR`. Do NOT add descriptive prefixes like "total_", "combined_", "gross_", etc.
   - **Example Construction:**
     - Core Concept: "participation rate"
     - Condition: "married or common-law"
     - **Resulting Relation:** `participation_rate_married_or_common_law`
   - **Another Example:**
     - Core Concept: "employment rate difference"
     - Condition: "single or previously married"
     - **Resulting Relation:** `employment_rate_difference_single_or_previously_married`

**3. The `object` is the CLEAN VALUE:**
   - This should be the most atomic data point, like "81.9%", "7.0 percentage points", etc.

**--- EXAMPLE OF APPLYING THE GRAMMAR ---**

- **Source Information:** "For the non-aboriginal population, the unemployment rate for those who are single or previously married was 8.2%."
- **Step 1 (Identify Subject):** "non-aboriginal population" -> This is the `subject`.
- **Step 2 (Identify Property):** The property is "unemployment rate" for "single or previously married".
  - Normalize it: `unemployment_rate_single_or_previously_married` -> This is the `predicate`.
- **Step 3 (Identify Value):** "8.2%" -> This is the `object`.
- **Final Correct Triple:** `["non-aboriginal population", "unemployment_rate_single_or_previously_married", "8.2%"]`


**--- ENTITY-CENTRIC MODELING EXAMPLES ---**

**GOOD - Time-based data modeled with years as entities:**
- ["2020", "debt_amount", "100000"]
- ["2021", "debt_amount", "120000"] 
- ["2022", "debt_amount", "95000"]

**BAD - Concept-centric modeling:**
- ["debt_data", "amount_2020", "100000"]
- ["debt_data", "amount_2021", "120000"]
- ["debt_data", "amount_2022", "95000"]

**GOOD - Category-based data modeled with categories as entities:**
- ["electronics", "sales_volume", "50000"]
- ["clothing", "sales_volume", "30000"]
- ["books", "sales_volume", "20000"]

**BAD - Concept-centric modeling:**
- ["product_sales", "electronics_volume", "50000"]
- ["product_sales", "clothing_volume", "30000"]
- ["product_sales", "books_volume", "20000"]

Apply this standardized grammar to ALL inputs to ensure the resulting graphs are perfectly aligned.

STRICT FORMAT CHECKLIST (MUST OBEY):
- Output ONLY JSON conforming to the KnowledgeGraph schema; no prose or explanations.
- Each triplet MUST be exactly length 3: [subject, predicate, object].
- VERBATIM LABEL RULE: Do NOT paraphrase, translate, stem, re‑case, or convert to snake_case. Copy subject and predicate labels exactly as they appear in the source. Preserve spaces, punctuation, and capitalization. If unknown/missing, use '-' explicitly.
- Do NOT invent values; include all available facts; when a component is missing, put '-' in that position.
- Examples:
  - GOOD: ["2014", "copenhagen_shipment_volume", "448.6 million"]
  - BAD: ["2014", "copenhagen_shipment_volume"] (missing object)
  - BAD: {"subject": "2014", "predicate": "...", "object": "..."} (wrong shape; must be array of 3 strings)
"""
    user_prompt = f"""
Follow the standardized grammar defined in the system prompt to convert the input into triplets.

**CRITICAL REMINDERS:**
1. Use ENTITY-CENTRIC modeling: Make specific time periods, categories, or items the subjects
2. For time-based data: Use years/periods as subjects (e.g., "2020", "q1_2021") 
3. For categorical data: Use specific categories as subjects (e.g., "electronics", "clothing")
4. AVOID using one central concept as subject for everything
5. Use consistent, simple predicates (e.g., "amount", "value", "count")

**Task Input:**
Input Summary:
{summary}
"""
    try:
        def _call_parse():
            return client.responses.parse(
                model=MODEL,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                text_format=KnowledgeGraph,
            )
        response = _with_retry(_call_parse, desc="OpenAI gen_summary_graph")
        return response.output_parsed.model_dump()
    except Exception as e:
        print(f"An error occurred while calling OpenAI API: {e}")
        _record_failure('summary_graph')
        return {"triplets": []}

def _extract_table_unit_hints(table_str: str) -> dict:
  """Extract simple global unit hints (thousand/million/billion) and currency from the header row.
  Looks at the first markdown table row and its parentheses for tokens.
  Returns a dict like {"global_unit":"million","scale":1000000,"currency":"$"} or {}.
  """
  try:
    import re as _re
    if not isinstance(table_str, str) or not table_str.strip():
      return {}
    lines = [ln.strip() for ln in table_str.split('\n') if ln.strip()]
    content = [ln for ln in lines if ln.startswith('|') and not _re.match(r'^[|: \-]+$', ln)]
    if not content:
      return {}
    header = content[0]
    header_cells = [c.strip() for c in header.strip('|').split('|')]
    header_text = ' | '.join(header_cells)
    low = header_text.lower()
    unit = ''
    if _re.search(r"\bbillions?\b", low):
      unit = 'billion'
    elif _re.search(r"\bmillions?\b", low):
      unit = 'million'
    elif _re.search(r"\bthousands?\b", low):
      unit = 'thousand'
    currency = ''
    if '$' in header_text:
      currency = '$'
    elif 'usd' in low:
      currency = 'USD'
    elif 'eur' in low:
      currency = 'EUR'
    hints = {}
    if unit:
      hints['global_unit'] = unit
      hints['scale'] = 1000 if unit == 'thousand' else (1_000_000 if unit == 'million' else (1_000_000_000 if unit == 'billion' else 1))
    if currency:
      hints['currency'] = currency
    return hints
  except Exception:
    return {}

def align_graphs(summary_graph, table_graph, unit_hints: dict | None = None):
  system_prompt = """
You are an advanced data comparison and analysis engine. Your task is to receive two knowledge graphs (T1: summary_graph, T2: table_graph) and produce a structured comparison, even if their underlying structures are different.

**Your mission is to align entire facts (triplets) and then provide deobjected metadata ONLY for the object (value) part of each aligned fact.**

**CRITICAL ALIGNMENT RULE: CONTENT-FIRST, NOT POSITION-FIRST**
You **MUST** align facts based on the semantic content of their subjects (e.g., "Product Alpha"), NOT their order of appearance in the lists.

- **Scenario:** T1 mentions "Product Alpha" first. T2's first row is "Product Beta".
- **BAD (Positional):** Aligning T1's "Product Alpha" with T2's "Product Beta" just because they are both first.
- **GOOD (Content-based):** You must find the "Product Alpha" fact in T2, wherever it is, and align it with T1's "Product Alpha" fact.

**Follow this precise 2-step algorithm:**

**Step 1: ALIGN a virtual table of facts.**
- First, identify corresponding facts (triplets) between T1 and T2 based on their core semantic meaning.
- Use semantic understanding to align the corresponding `subject`, `predicate`, and `object` components for each fact.
- If a fact from one graph has no corresponding fact in the other, it's still a fact to be reported.

**Step 2: CONSTRUCT the final output.**
- For each identified fact (whether it's aligned across both graphs or exists in only one), create an `AlignedFact` object.
- **`aligned_triplet`**:
  - Create the aligned triplet string: `["subject1/subject2", "predicate1/predicate2", "object1/object2"]`.
  - VERBATIM LABEL RULE (MANDATORY): Copy `subject1`, `predicate1`, and `object1` exactly as they appear in T1 triplets; copy `subject2`, `predicate2`, and `object2` exactly as they appear in T2 triplets. Do NOT paraphrase, normalize, translate, re‑case, or convert to snake_case. If an exact label is not present in T1 or T2 respectively, use '-' on that side.
  - **CRITICAL CROSS-COMPONENT ALIGNMENT RULE:** The two graphs may have different structures. A `subject` in one graph (e.g., `T2: "copenhagen"`) might be semantically contained within a `predicate` in the other graph (e.g., `T1: "copenhagen_shipment_volume"`). For MI/EI facts, you MUST perform this deep semantic check. If a component from an MI/EI fact semantically matches a component (or part of a component) in the other graph, you must show the alignment. For example, align T2's subject `"copenhagen"` with T1's concept `"copenhagen"` even if it's found in a predicate.
  - Use a dash `-` to represent any component that truly has no semantic match in the other graph.
- **`object_metadata`**:
  - This metadata is ONLY for the `object1/object2` part.
  - Analyze the `object1/object2` pair and generate the 5-element metadata (DataType, EntityType, Unit, Difference, Missing/Extra Info).
  - **`difference`**: Calculate or describe the difference between the object values.
     - ** CRITICAL NUMERIC RULE:** If the object values are numerical and contain units (e.g., million, billion, K, M), the 'difference' MUST be the full, calculated numerical value. For instance, if the values are '448.6 million' and '449 million', the difference is '0.4 million', which you must represent as the number `400000`.
     - **Good Example1:**
         - Input: `object1="23"`, `object2="19.2"`
         - Correct Output: `"difference": "3.8"`
     - **Good Example2:**
         - Input: `object1="448.6 million"`, `object2="449 million"`
         - Correct Output: `"difference": "400000"`
     - **Bad Examples:**
         - Incorrect Output 1: `"difference": "absolute difference: 0.4"`
         - Incorrect Output 2: `"difference": "0.4 million"`
  - If a object is missing (e.g., `value/-`), reflect this in the metadata (e.g., `DataType: 'Numerical/None'`, `Missing/Extra Info: 'MI'`).

Your final output MUST be a single JSON object conforming to the `FinalComparisonResult` schema.

CRITICAL OUTPUT FORMAT RULES (MUST OBEY):
- Output ONLY JSON conforming to FinalComparisonResult; no prose or explanations.
- Each `aligned_triplet` contains EXACTLY three strings and each string MUST contain exactly one slash `/`:
  - subject: "subject1/subject2"
  - predicate: "predicate1/predicate2"
  - object: "object1/object2"
- If one side is missing, use '-' for that side: "x/-" or "-/x". Do NOT omit the slash and do NOT output plain "x" without a slash.
- Verbatim enforcement: Use exact strings from the provided T1/T2 triplets. If the exact pair `(gt_subject, gt_predicate)` or `(ref_subject, ref_predicate)` does not exist in T1/T2 respectively, you MUST output '-' on that side.
- `object_metadata` fields are strings. `difference` MUST be a numeric-only string (e.g., "400000", "3.8", "0.0696").
- If units like million/billion are present, convert the absolute difference into the fully scaled number (e.g., 0.4 million -> "400000"). If percentage, represent as a decimal fraction (e.g., 6.96% vs 6.56% -> difference "0.004").
- If a numeric difference cannot be computed (non-numeric values or MI/EI), set `difference` to '-' (do NOT use 'N/A').
- Do NOT include any extra tokens in `difference` (no '?' , '~', '+/-', currency symbols, commas, or words). Only digits with an optional leading '-' and one decimal point are allowed.
- Do NOT output more or fewer than 3 items in `aligned_triplet`. If you have uncertainty, output '-' on the missing side but keep exactly 3 items.
- Before finalizing, self-check: Every aligned_triplet item has exactly one `/`; all 5 metadata fields are present; difference is numeric-only string.

BAD→GOOD EXAMPLES (FORMAT ENFORCEMENT):
- BAD: ["fall/fall", "2010 to 2014 % change.2010 to 2014 % change.2010 to 2014 % change", "-31.5/-31.5"]
  GOOD: ["fall/fall", "pct_change_2010_to_2014/pct_change_2010_to_2014", "-31.5/-31.5"]
- BAD: ["city/city", "shipment_2014", "448.6 million/449 million"]  (missing slash in predicate)
  GOOD: ["city/city", "shipment_2014/shipment_2014", "448.6 million/449 million"]

ALIGNMENT INTEGRITY RULES (STRICT):
- Verbatim Copy Rule: The 3 strings in `aligned_triplet` must be copied verbatim from the source triplets. No reformatting (no case/unit changes, no replacing "to" with "-").
- Pair Existence Check: The chosen `(gt_subject, gt_predicate)` and `(ref_subject, ref_predicate)` MUST exist in T1/T2 respectively. If either pair does not exist, do NOT align; report MI/EI and use '-'.
- No Cross-row Object Substitution: `object1` must be taken from T1's exact `(gt_subject, gt_predicate)`; `object2` must be from T2's exact `(ref_subject, ref_predicate)`. Never borrow from a different row/subject.
- One-to-One Usage: Each source triplet may be used at most once across `aligned_facts`.
- Dimension/Measure Guard: Do not align across incompatible predicates (e.g., `estimated_useful_life_years` vs `Depreciation Method`). Use MI/EI with '-'.
- Normalization is for reasoning only: You may normalize internally, but OUTPUT must be verbatim copy of the source strings.
- Ambiguity Rule: If unsure, prefer MI/EI with '-' over a wrong alignment.
- Generic Header Mapping: If T2 uses generic column names (e.g., 'col1', 'col2') but the object strongly matches a T1 predicate's values (e.g., years/ranges), align that generic column to the correct T1 predicate. Example: output "estimated_useful_life_years/col2" (not "-/col2").
- Single-Predicate Fallback: If a T1 subject has exactly one predicate, you MUST use that predicate when aligning (do not output '-' for the GT predicate).

- Fuzzy Matching (matching only): allow minor typos/spacing/synonyms for subject/predicate during matching (e.g., buildings≈bildings). Output strings must remain verbatim copies.
- Range/Single Difference: if one side is a range [a,b] and the other is a single value c, set difference=min(|c-a|,|c-b|) as a numeric-only string; if both are ranges, difference=0 when they overlap, else the minimum gap.

BAD→GOOD (COPY ENFORCEMENT):
- BAD (cross-row borrow): ["land_improvements/land improvements", "estimated_useful_life_years/col2", "20 years/20"]
  GOOD (verbatim):          ["land_improvements/land improvements", "estimated_useful_life_years/col2", "20 years/39 - 40"]
- BAD (dimension mismatch): ["furniture_fixtures_equipment/1 - 15", "estimated_useful_life_years/Depreciation Method", "3 to 10 years/Sum-of-years"]
  GOOD (report MI/EI):      ["furniture_fixtures_equipment/1 - 15", "-/Depreciation Method", "-/Sum-of-years"] (with appropriate MI/EI)
 - BAD (generic column ignored): ["land_improvements/land improvements", "-/col2", "-/39 - 40"]
   GOOD (generic→semantic):      ["land_improvements/land improvements", "estimated_useful_life_years/col2", "20 years/39 - 40"]
"""
  
  _unit_hints_json = json.dumps(unit_hints or {}, ensure_ascii=False, indent=2)
  user_prompt = f"""
Here is a deobjected, comprehensive example to guide your process. You must handle structurally different graphs as shown.

**--- COMPREHENSIVE EXAMPLE ---**

**Input Graph T1 (summary_graph) - 'Year' is the subject:**
{{
  "triplets": [
    ["2014", "copenhagen_shipment_volume", "448.6 million"]
  ]
}}
**Input Graph T2 (table_graph) - 'Product' is the subject:**
{{
  "triplets": [
    ["copenhagen", "shipment_volume_2014", "449 million"],
    ["copenhagen", "average_growth_rate", "6.96%"]
  ]
}}

**Correct Reasoning Process:**

1.  **Fact 1 (Full Alignment despite different structure):** T1's fact `["2014", "copenhagen_shipment_volume", ...]` and T2's fact `["copenhagen", "shipment_volume_2014", ...]` describe the same core information. I must align them by matching the semantic components: T1's subject `2014` matches part of T2's predicate `shipment_volume_2014`. T2's subject `copenhagen` matches part of T1's predicate `copenhagen_shipment_volume`.
2.  **Fact 2 (EI with Cross-Component Alignment):** The fact `["copenhagen", "average_growth_rate", ...]` from T2 is EI, as it has no corresponding fact in T1. However, I must apply the **Cross-Component Alignment Rule**. T2's subject `"copenhagen"` is semantically present within T1's predicate `"copenhagen_shipment_volume"`. Therefore, this node MUST be aligned.

**Expected Output (GOOD - This is the required format):**
{{
  "aligned_facts": [
    {{
      "aligned_triplet": [
        "2014/copenhagen",
        "copenhagen_shipment_volume/shipment_volume_2014",
        "448.6 million/449 million"
      ],
      "object_metadata": {{... "missing_extra_info": "None"}}
    }},
    {{
      "aligned_triplet": [
        "copenhagen/copenhagen", 
        "-/average_growth_rate",
        "-/6.96%"
      ],
      "object_metadata": {{... "missing_extra_info": "EI"}}
    }}
  ]
}}


**Task:**
Now, apply this comprehensive reasoning process to the following two graphs. Ensure your output includes aligned, missing (MI), and extra (EI) facts as demonstrated in the example, correctly handling any structural differences between the graphs.

**Input Graph T1 (summary_graph):**
{json.dumps(summary_graph, indent=2)}

**Input Graph T2 (table_graph):**
{json.dumps(table_graph, indent=2)}

**Your Output (must conform to the FinalComparisonResult schema and the structure of the comprehensive example):**

Unit Hints (from T2/table, if present):
{_unit_hints_json}

How to use Unit Hints:
- If `global_unit` is provided (e.g., 'thousand', 'million', 'billion'), internally scale T2 (table_graph) numeric objects by this magnitude before computing the numeric `difference`. Example: global_unit='thousand' => treat '1,837' in T2 as 1,837,000 for comparison.
- Do NOT alter the strings in `aligned_triplet`. Scaling only affects the numeric computation of `difference`.
- If `currency` is provided, use only for consistency checks; do not modify strings.

Additional mandatory instructions:
- Copy strings verbatim from the source triplets. Do not reformat or substitute from other rows.
- Verify `(gt_subject, gt_predicate)` exists in T1 and `(ref_subject, ref_predicate)` exists in T2 before aligning. If either is absent, output MI/EI with '-' on that side.
- Do not align across incompatible predicates (e.g., useful life vs depreciation method). Use MI/EI with '-'.
- Use each source triplet at most once across all alignments.
- Map generic T2 column names (e.g., 'col1', 'col2') to the correct T1 predicate when objects strongly correspond, and output "<t1_predicate>/colX".
- If a T1 subject has exactly one predicate, you must use that predicate (do not output '-' for the GT predicate).
 - Allow minor typos for matching only; outputs remain verbatim.
 - Compute difference numerically; handle range–single via nearest endpoint, and range–range via overlap(0)/gap.
"""

  try:
    def _call_parse():
      return client.responses.parse(
          model=MODEL,
          input=[
              {"role": "system", "content": system_prompt},
              {"role": "user", "content": user_prompt},
          ],
          text_format=FinalComparisonResult,
      )
    response = _with_retry(_call_parse, desc="OpenAI align_graphs")
    parsed = response.output_parsed.model_dump()
    def _collect_sets(g: dict):
      trips = g.get('triplets') or []
      subs = set(); preds = set();
      for t in trips:
        if isinstance(t, (list, tuple)) and len(t) >= 2:
          subs.add(str(t[0])); preds.add(str(t[1]))
      return subs, preds
    t1_subs, t1_preds = _collect_sets(summary_graph)
    t2_subs, t2_preds = _collect_sets(table_graph)
    af = []
    for f in parsed.get('aligned_facts', []):
      tri = f.get('aligned_triplet') if isinstance(f, dict) else None
      if not (isinstance(tri, list) and len(tri) == 3):
        continue
      try:
        s_lhs, s_rhs = str(tri[0]).split('/', 1)
        p_lhs, p_rhs = str(tri[1]).split('/', 1)
        o_lhs, o_rhs = str(tri[2]).split('/', 1)
      except Exception:
        continue
      if s_lhs != '-' and s_lhs not in t1_subs:
        tri[0] = f"-/" + s_rhs
      if s_rhs != '-' and s_rhs not in t2_subs:
        tri[0] = s_lhs + "/-"
      if p_lhs != '-' and p_lhs not in t1_preds:
        tri[1] = f"-/" + p_rhs
      if p_rhs != '-' and p_rhs not in t2_preds:
        tri[1] = p_lhs + "/-"
      f['aligned_triplet'] = tri
      af.append(f)
    parsed['aligned_facts'] = af
    return parsed
  except Exception as e:
    print(f"An error occurred while calling OpenAI API for graph alignment: {e}")
    _record_failure('align_graph')
    return {"aligned_facts": []}
  
def parse_numeric(value_str: str) -> float | None:
    if not isinstance(value_str, str):
        return None

    s = value_str.strip().lower()
    # Handle negative numbers in parentheses, e.g., (1,234)
    is_paren_negative = s.startswith('(') and s.endswith(')')
    if is_paren_negative:
        s = s[1:-1]

    # Remove common currency symbols and commas
    s = s.replace(",", "")
    for sym in ["$", "€", "£", "¥", "₹", "₩", "₽", "¢"]:
        s = s.replace(sym, "")

    # Detect percent anywhere in the string
    has_percent = "%" in s

    # Match number with optional tight/loose unit suffix
    # Examples matched: "12k", "12 k", "3.5 million", "7 bn", "1,200 thousand"
    unit_pattern = (
        r"(?P<num>[-+]?\d+(?:\.\d+)?)\s*(?P<unit>"
        r"k|m|mn|mio|b|bn|t|tn|thousand|thousands|million|millions|billion|billions|trillion|trillions"
        r")?\b"
    )

    m = re.search(unit_pattern, s)
    if not m:
        return None

    try:
        base = float(m.group("num"))
    except ValueError:
        return None

    unit = m.group("unit") or ""
    scale_map = {
        "k": 1_000,
        "thousand": 1_000,
        "thousands": 1_000,
        "m": 1_000_000,
        "mn": 1_000_000,
        "mio": 1_000_000,
        "million": 1_000_000,
        "millions": 1_000_000,
        "b": 1_000_000_000,
        "bn": 1_000_000_000,
        "billion": 1_000_000_000,
        "billions": 1_000_000_000,
        "t": 1_000_000_000_000,
        "tn": 1_000_000_000_000,
        "trillion": 1_000_000_000_000,
        "trillions": 1_000_000_000_000,
    }

    # Percent-first policy: if % is present, ignore magnitude units
    scale = 1.0 if has_percent else scale_map.get(unit, 1.0)
    value = base * scale
    if has_percent:
        value = value / 100.0

    if is_paren_negative:
        value = -value

    return value

def calculate_tabscore(gt_graph: dict, ref_graph: dict, alignment_data: dict) -> dict:
    weights = {
        'beta_mi': 1.0, 'beta_ei': 0.9, 'beta_partial': 0.8,
        'alpha_row': 0.9, 'alpha_col': 1.0, 'alpha_cell': 0.8,
        'omega_p' : 0.9
    }

    # Guard against malformed triplets (LLM can sometimes emit <3 fields)
    gt_triplets = [t for t in (gt_graph.get('triplets', []) or []) if isinstance(t, (list, tuple)) and len(t) >= 3]
    ref_triplets = [t for t in (ref_graph.get('triplets', []) or []) if isinstance(t, (list, tuple)) and len(t) >= 3]

    gt_subjects = {t[0] for t in gt_triplets}
    gt_predicates = {t[1] for t in gt_triplets}
    # Only count ref facts that have non-empty object strings (original intent)
    ref_subjects = {t[0] for t in ref_triplets if isinstance(t[2], str) and t[2].strip() != ''}
    ref_predicates = {t[1] for t in ref_triplets if isinstance(t[2], str) and t[2].strip() != ''}
    # Track ref objects to support cross-component alignment (subject aligned to object)
    ref_objects = {t[2] for t in ref_triplets if isinstance(t[2], str) and t[2].strip() != ''}
    
    N_row = len(gt_subjects)
    N_col = len(gt_predicates)

    paired_gt_subjects = set()
    paired_ref_subjects = set()
    paired_gt_predicates = set()
    paired_ref_predicates = set()

    for fact in alignment_data.get('aligned_facts', []):
        meta_rc = fact.get('object_metadata', {}) or {}
        aligned = fact.get('aligned_triplet', [])
        if not isinstance(aligned, list) or len(aligned) < 2:
            print(f"Skipping malformed alignment for row/col stats: {aligned}")
            continue
        try:
            gt_subject_align, ref_subject_align = str(aligned[0]).split('/', 1)
            gt_rel_align, ref_rel_align = str(aligned[1]).split('/', 1)
        except ValueError:
            print(f"Skipping malformed alignment for row/col stats: {aligned}")
            continue

        if gt_subject_align in gt_subjects:
            # If aligned as a valid fact (not MI/EI), accept row pairing regardless of REF component type
            if meta_rc.get('missing_extra_info') == 'None':
                paired_gt_subjects.add(gt_subject_align)
            # Traditional subject/subject or subject/predicate pairing
            if ref_subject_align in ref_subjects:
                paired_gt_subjects.add(gt_subject_align)
                paired_ref_subjects.add(ref_subject_align)
            elif ref_subject_align in ref_predicates:
                paired_gt_subjects.add(gt_subject_align)
                paired_ref_predicates.add(ref_subject_align)
            # Cross-component: REF subject alignment points to an object label (e.g., category lives in object)
            elif ref_subject_align in ref_objects:
                paired_gt_subjects.add(gt_subject_align)
                # Try to back-map object -> subject(s) in REF and mark them as paired
                try:
                    for _s, _p, _o in ref_triplets:
                        if isinstance(_o, str) and _o.strip() == ref_subject_align:
                            paired_ref_subjects.add(_s)
                except Exception:
                    pass
        
        # Fallback: if GT subject not yet paired but appears inside REF object (and not MI/EI), accept as paired
        if gt_subject_align not in paired_gt_subjects:
            try:
                if isinstance(aligned, list) and len(aligned) >= 3 and meta_rc.get('missing_extra_info') == 'None':
                    obj_pair = str(aligned[2])
                    if '/' in obj_pair:
                        _obj_ref = obj_pair.split('/', 1)[1]
                        if gt_subject_align and (gt_subject_align in _obj_ref):
                            paired_gt_subjects.add(gt_subject_align)
                            # If we paired via REF object, try to infer REF subject(s) owning that object
                            try:
                                for _s, _p, _o in ref_triplets:
                                    if isinstance(_o, str) and _o.strip() == _obj_ref.strip():
                                        paired_ref_subjects.add(_s)
                            except Exception:
                                pass
            except Exception:
                pass

        if gt_rel_align in gt_predicates:
            if ref_rel_align in ref_predicates:
                paired_gt_predicates.add(gt_rel_align)
                paired_ref_predicates.add(ref_rel_align)
            elif ref_rel_align in ref_subjects:
                paired_gt_predicates.add(gt_rel_align)
                paired_ref_subjects.add(ref_rel_align)

    EM_rows = len(paired_gt_subjects)
    MI_rows = len(gt_subjects - paired_gt_subjects)
    EI_rows = len(ref_subjects - paired_ref_subjects)
    
    EM_cols = len(paired_gt_predicates)
    MI_cols = len(gt_predicates - paired_gt_predicates)
    EI_cols = len(ref_predicates - paired_ref_predicates)

    table_stats = {
        'MI_rows': MI_rows, 'EI_rows': EI_rows, 'EM_rows': EM_rows, 'N_row': N_row,
        'MI_cols': MI_cols, 'EI_cols': EI_cols, 'EM_cols': EM_cols, 'N_col': N_col,
    }

    N_cell = len(gt_triplets)
    em_cells, mi_cells, ei_cells, partial_cells = 0, 0, 0, 0
    partial_gamma_values = []

    for fact in alignment_data.get('aligned_facts', []):
        meta = fact.get('object_metadata', {}) or {}
        
        if meta.get('missing_extra_info') == 'MI':
            mi_cells += 1
        elif meta.get('missing_extra_info') == 'EI':
            ei_cells += 1
        elif meta.get('missing_extra_info') == 'None':
            if meta.get('difference') in ('0', '-', 'None', 'N/A', None):
                em_cells += 1
            else:
                try:
                    aligned = fact.get('aligned_triplet', [])
                    if not isinstance(aligned, list) or len(aligned) < 3:
                        raise ValueError('aligned_triplet missing object pair')
                    gt_object_str, ref_object_str = str(aligned[2]).split('/', 1)
                    partial_cells += 1
                    gt_val = parse_numeric(gt_object_str)
                    ref_val = parse_numeric(ref_object_str)
                
                    if gt_val is not None and ref_val is not None and ref_val != 0:
                        gamma = abs(gt_val - ref_val) / abs(ref_val) * weights['omega_p']
                        partial_gamma_values.append(gamma)
                except Exception:
                    print(f"Skipping malformed alignment for cell stats: {fact.get('aligned_triplet')}")
                    continue
    
    cell_stats = {
        'EM_cells': em_cells, 'MI_cells': mi_cells, 'EI_cells': ei_cells,
        'Partial_cells': partial_cells, 'N_cell': N_cell
    }

    sum_of_gammas = sum(partial_gamma_values)

    table_error_score = (
        weights['beta_mi'] * (weights['alpha_row'] * (MI_rows / N_row if N_row > 0 else 0) + 
                             weights['alpha_col'] * (MI_cols / N_col if N_col > 0 else 0)) +
        weights['beta_ei'] * (weights['alpha_row'] * (EI_rows / N_row if N_row > 0 else 0) + 
                             weights['alpha_col'] * (EI_cols / N_col if N_col > 0 else 0))
    )

    mi_cell_score = weights['beta_mi'] * weights['alpha_cell'] * (mi_cells / N_cell if N_cell > 0 else 0)
    ei_cell_score = weights['beta_ei'] * weights['alpha_cell'] * (ei_cells / N_cell if N_cell > 0 else 0)
    partial_cell_score = weights['beta_partial'] * weights['alpha_cell'] * (1 / N_cell if N_cell > 0 else 0) * sum_of_gammas
    
    cell_error_score = mi_cell_score + ei_cell_score + partial_cell_score

    final_tabscore = table_error_score + cell_error_score
    
    return {
        "table_stats": table_stats,
        "cell_stats": cell_stats,
        "final_tabscore": final_tabscore
    }

# --- Resume helpers ---
def _is_item_complete(item: dict) -> bool:
    """Return True if all perturbations for this item have a computed score_with_summary."""
    if not isinstance(item, dict):
        return False
    pkeys = [k for k in item.keys() if isinstance(k, str) and k.startswith('perturbation')]
    if not pkeys:
        return False
    for pk in pkeys:
        pdata = item.get(pk)
        if not isinstance(pdata, dict):
            return False
        sws = pdata.get('score_with_summary') or {}
        if not isinstance(sws, dict):
            return False
        ts = sws.get('table_stats') or {}
        if not isinstance(ts, dict) or 'N_row' not in ts:
            return False
    return True

def _is_item_complete_for_range(item: dict, upto_perturb: int) -> bool:
    """Return True if this item has computed score_with_summary for perturbation1..upto_perturb.

    This is useful when running with --max-perturbation so we can skip indices
    whose early perturbations are already present in the existing output file.
    """
    if not isinstance(item, dict) or not isinstance(upto_perturb, int) or upto_perturb <= 0:
        return False
    for n in range(1, upto_perturb + 1):
        key = f'perturbation{n}'
        pdata = item.get(key)
        if not isinstance(pdata, dict):
            return False
        sws = pdata.get('score_with_summary') or {}
        if not (isinstance(sws, dict) and 'final_tabscore' in sws):
            return False
    return True

def _load_existing_results(path: str) -> dict[int, dict]:
    """
    Load existing results from OUTPUT file. Returns a dict mapping original index -> item.
    Prefers '__index' embedded per item. If absent, entries are ignored to avoid misalignment.
    """
    processed: dict[int, dict] = {}
    if not os.path.exists(path):
        return processed
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return processed
    if isinstance(data, list):
        for it in data:
            try:
                idx = it.get('__index') if isinstance(it, dict) else None
                if isinstance(idx, int):
                    processed[idx] = it
            except Exception:
                continue
    elif isinstance(data, dict):
        for k, it in data.items():
            try:
                idx = int(k)
                processed[idx] = it
            except Exception:
                continue
    return processed

class Tee(object):
    def __init__(self, *files):
        self.files = files
        self.lock = threading.Lock() # Add a lock for thread safety
    def write(self, obj):
        with self.lock: # Acquire lock before writing
            for f in self.files:
                f.write(obj)
                f.flush()
    def flush(self):
        with self.lock:
            for f in self.files:
                f.flush()

def run_single_augmented_evaluation(table_str: str, table_graph: dict, summary_graph: dict, alignment_data: dict, feedback_controller: FeedbackController, converter_type: str = 'rule_md') -> dict:
    """
    Generic function to perform augmented evaluation on a single table.
    Takes pre-computed graph and alignment data to avoid redundant API calls.
    """
    derivation_plan = feedback_controller.generate_augmentation_from_alignment(
        table_str, summary_graph, table_graph, alignment_data
    )
    augmented_table = feedback_controller.enrich_table(table_str, derivation_plan)
    augmented_table_graph = gen_table_graph(augmented_table, converter_type=converter_type)
    unit_hints = _extract_table_unit_hints(augmented_table)
    augmented_alignment = align_graphs(summary_graph, augmented_table_graph, unit_hints=unit_hints)
    score = calculate_tabscore(summary_graph, augmented_table_graph, augmented_alignment)
    
    return {
        'augmented_table': augmented_table,
        'score': score,
        'augmented_alignment': augmented_alignment
    }

# This new function encapsulates the work for a single data item
def process_entry(i, data_item, args):
    """
    Processes a single entry from the dataset. This function is designed to be
    run in a separate thread.
    
    Args:
        i (int): The index of the data item.
        data_item (dict): The data dictionary for the entry.
        args (Namespace): Parsed command-line arguments.
        
    Returns:
        A tuple containing the index and the processed data_item.
    """
    try:
        print(f"[{threading.current_thread().name}] Processing index {i}")
        TLS.index = i
        
        # embed original index for safe resume
        data_item['__index'] = i

        summary = data_item['summary']
        gt_table = data_item['table']
        
        # OUTER LOOP: Generate summary_graph and gt_table_graph ONCE (OpenAI only)
        summary_graph = data_item.get('summary_graph')
        if not summary_graph or not isinstance(summary_graph, dict) or not summary_graph.get('triplets'):
            summary_graph = gen_summary_graph(summary)
            data_item['summary_graph'] = summary_graph
        gt_table_graph = data_item.get('gt_table_graph')
        if not gt_table_graph or not isinstance(gt_table_graph, dict) or not gt_table_graph.get('triplets'):
            gt_table_graph = gen_table_graph(gt_table, converter_type=args.table_converter)
            data_item['gt_table_graph'] = gt_table_graph

        # STANDARD EVALUATION: Inner loop for perturbations
        # Ensure deterministic processing order: perturbation1..perturbation12
        perturbation_keys = [k for k in data_item.keys() if k.startswith('perturbation')]
        try:
            import re as _re
            perturbation_keys = sorted(
                perturbation_keys,
                key=lambda k: int(_re.search(r"(\d+)$", k).group(1)) if _re.search(r"(\d+)$", k) else 0
            )
        except Exception:
            perturbation_keys = sorted(perturbation_keys)
        # Optional cap: process only up to a maximum perturbation index if provided
        try:
            if getattr(args, 'max_perturbation', None) is not None:
                import re as _re
                max_p = int(args.max_perturbation)
                def _num_suffix(k: str) -> int:
                    m = _re.search(r"(\d+)$", k)
                    return int(m.group(1)) if m else -1
                perturbation_keys = [k for k in perturbation_keys if _num_suffix(k) != -1 and _num_suffix(k) <= max_p]
        except Exception:
            pass
        perturbation_graphs = {}
        perturbation_alignments = {}
        
        for perturbation_key in perturbation_keys:
            perturbation_data = data_item[perturbation_key]
            # Accept both legacy dict form and simple string form
            if isinstance(perturbation_data, str):
                perturbation_data = {'table': perturbation_data}
                data_item[perturbation_key] = perturbation_data
            perturb_table = perturbation_data['table']
            # Reuse cached perturb_graph if present; else generate
            perturb_graph = perturbation_data.get('perturb_graph')
            if not perturb_graph or not isinstance(perturb_graph, dict) or not perturb_graph.get('triplets'):
                perturb_graph = gen_table_graph(perturb_table, converter_type=args.table_converter)
                perturbation_data['perturb_graph'] = perturb_graph
            perturbation_graphs[perturbation_key] = perturb_graph
            # Cache perturb_graph for future resume
            perturbation_data['perturb_graph'] = perturb_graph
            
            unit_hints = _extract_table_unit_hints(perturb_table)
            summary_vs_perturb_alignment = align_graphs(summary_graph, perturb_graph, unit_hints=unit_hints)
            perturbation_alignments[perturbation_key] = summary_vs_perturb_alignment
            
            score_with_summary = calculate_tabscore(summary_graph, perturb_graph, summary_vs_perturb_alignment)
            perturbation_data['score_with_summary'] = score_with_summary
            perturbation_data['summary_vs_perturb_alignment'] = summary_vs_perturb_alignment

            gt_vs_perturb_alignment = align_graphs(gt_table_graph, perturb_graph, unit_hints=unit_hints)
            
            score_with_gt_table = calculate_tabscore(gt_table_graph, perturb_graph, gt_vs_perturb_alignment)
            perturbation_data['score_with_gt_table'] = score_with_gt_table
            perturbation_data['gt_vs_perturb_alignment'] = gt_vs_perturb_alignment
        # AUGMENTED EVALUATION: If feedback loop is enabled
        if args.enable_feedback_loop:
            feedback_controller = FeedbackController() # Create instance inside the worker
            gt_unit_hints = _extract_table_unit_hints(gt_table)
            summary_vs_gt_alignment = align_graphs(summary_graph, gt_table_graph, unit_hints=gt_unit_hints)
            
            gt_augmented_result = run_single_augmented_evaluation(
                gt_table, gt_table_graph, summary_graph, summary_vs_gt_alignment, 
                feedback_controller, args.table_converter
            )
            data_item['augmented_gt_table'] = gt_augmented_result['augmented_table']
            data_item['augmented_gt_score_with_summary'] = gt_augmented_result['score']
            data_item['augmented_gt_vs_summary_alignment'] = gt_augmented_result['augmented_alignment']
            for perturbation_key in perturbation_keys:
                perturbation_data = data_item[perturbation_key]
                if isinstance(perturbation_data, str):
                    perturbation_data = {'table': perturbation_data}
                    data_item[perturbation_key] = perturbation_data
                perturb_table = perturbation_data['table']
                perturb_graph = perturbation_graphs[perturbation_key]
                summary_vs_perturb_alignment = perturbation_alignments[perturbation_key]
                
                perturb_augmented_result = run_single_augmented_evaluation(
                    perturb_table, perturb_graph, summary_graph, summary_vs_perturb_alignment,
                    feedback_controller, args.table_converter
                )
                perturbation_data['augmented_table'] = perturb_augmented_result['augmented_table']
                perturbation_data['augmented_score_with_summary'] = perturb_augmented_result['score']
                perturbation_data['augmented_pt_vs_summmary'] = perturb_augmented_result['augmented_alignment']
        return i, data_item
    except Exception as e:
        print(f"‼️ ERROR processing entry #{i}: {e}", file=sys.stderr)
        return i, None


def main():
    import sys
    # Start with module defaults; allow CLI to override below
    input_path = INPUT
    output_path = OUTPUT
    output_pkl_path = OUTPUT_PKL
    data = load_data(input_path)
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, required=False, help='Index of the table to process')
    parser.add_argument('--table-converter', type=str, default='rule_md', 
                       choices=ConverterFactory.get_available_types(),
                       help='Type of converter to use for table processing')
    parser.add_argument('--enable-feedback-loop', action='store_true',
                       help='Enable derived knowledge feedback loop for enhanced evaluation')
    parser.add_argument('--max-perturbation', type=int, default=12,
                        help='Only process perturbation keys up to this numeric suffix (e.g., 12)')
    parser.add_argument('--input', type=str, default=None, help='Path to input JSON (overrides default)')
    parser.add_argument('--output', type=str, default=None, help='Path to output JSON (overrides default)')
    parser.add_argument('--output-pkl', type=str, default=None, help='Path to output PKL (overrides default)')
    parser.add_argument('--limit', type=int, default=None, help='Process only the first N entries of the dataset')
    parser.add_argument('--resume-failures', type=str, default='off', choices=['off', 'auto', 'summary', 'align'],
                        help='Resume only failed indices recorded in outputs/failed_indices.json.\n'
                             "- 'summary': only those that failed summary graph stage,\n"
                             "- 'align': only those that failed alignment stage,\n"
                             "- 'auto': union of both sets.")
    # Fine-tuned model options removed; always uses OpenAI for summary-to-graph
    args = parser.parse_args()
    
    # Apply CLI overrides into local variables
    if args.input:
        input_path = args.input
    if args.output:
        output_path = args.output
    if args.output_pkl:
        output_pkl_path = args.output_pkl

    # Reload data if input overridden
    if args.input:
        data = load_data(input_path)
    # Apply limit if requested
    if args.limit is not None and args.limit >= 0:
        data = data[: args.limit]

    save_lock = threading.Lock()
    processed_data: dict[int, dict] = {}
    if os.path.exists(output_path):
        print(f"INFO: Found existing output file at {output_path}. Loading previous results.")
        processed_data = _load_existing_results(output_path)
        if not processed_data:
            print("WARNING: Existing output file has no index metadata. Future runs will include '__index' for robust resume.")
    
    # 2. 처리할 작업 목록 생성 (유효한 결과가 없는 항목만)
    tasks = []
    failed_idx_set = None
    if args.resume_failures != 'off':
        try:
            failed_path = os.path.join(os.path.dirname(__file__), 'outputs', 'failed_indices.json')
            with open(failed_path, 'r', encoding='utf-8') as f:
                fi = json.load(f)
            if args.resume_failures == 'summary':
                failed_idx_set = set(fi.get('summary_graph', []) or [])
            elif args.resume_failures == 'align':
                failed_idx_set = set(fi.get('align_graph', []) or [])
            else:  # auto
                failed_idx_set = set((fi.get('summary_graph', []) or []) + (fi.get('align_graph', []) or []))
            print(f"INFO: Resume-failures mode '{args.resume_failures}' with {len(failed_idx_set)} indices.")
        except Exception as e:
            print(f"WARNING: failed to load failed indices for resume: {e}")
            failed_idx_set = set()

    for i, item in enumerate(data):
        if args.limit is not None and i >= args.limit:
            break
        if failed_idx_set is not None and i not in failed_idx_set:
            continue
        # 인덱스 'i'가 기존 결과에 있고, 이미 완료된 경우 건너뜀
        if i in processed_data:
            if args.max_perturbation is None:
                # 전체 1..12가 완료되었으면 스킵
                if _is_item_complete(processed_data[i]):
                    print(f"INFO: Skipping index {i}, already complete.")
                    continue
            else:
                # 1..max_perturbation까지 완료되었으면 스킵
                if _is_item_complete_for_range(processed_data[i], int(args.max_perturbation)):
                    print(f"INFO: Skipping index {i}, perturbations 1..{int(args.max_perturbation)} already complete.")
                    continue
        # If we have partial prior results, merge cached graphs into the fresh input item
        if i in processed_data and isinstance(processed_data[i], dict):
            prev = processed_data[i]
            # carry over cached graphs if available
            for k in ('summary_graph', 'gt_table_graph'):
                if k in prev and isinstance(prev[k], dict):
                    item[k] = prev[k]
            # merge perturbation-level cached graphs
            for pk, pval in prev.items():
                if isinstance(pk, str) and pk.startswith('perturbation') and isinstance(pval, dict):
                    try:
                        if 'perturb_graph' in pval and isinstance(pval['perturb_graph'], dict):
                            if pk in item and isinstance(item[pk], dict):
                                item[pk]['perturb_graph'] = pval['perturb_graph']
                    except Exception:
                        pass
        # 각 데이터 항목에 인덱스 정보를 추가하여 process_entry로 전달
        tasks.append((i, item, args))

    if not tasks:
        print("🎉 All entries have been processed successfully. Nothing to do.")
        return
        
    print(f"INFO: Found {len(tasks)} entries to process.")

    # Setup thread-safe logging
    log_file = open('output_parallel.txt', 'w', encoding='utf-8')
    original_stdout = sys.stdout
    sys.stdout = Tee(sys.__stdout__, log_file)
        
    if args.index is None:
        # --- PARALLEL PROCESSING BLOCK ---
        print(f"Processing {len(tasks)} entries in parallel with {MAX_WORKERS} workers...")
        #processed_results = [None] * len(data) # Pre-allocate list to store results in order
        with ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix='Worker') as executor:
            # Submit all tasks to the executor
            future_to_index = {executor.submit(process_entry, i, data_item, a): i for i, data_item, a in tasks}
            
            # Process results as they complete
            for future in tqdm(as_completed(future_to_index), total=len(tasks), desc="Evaluating Entries"):
                index = future_to_index[future]
                try:
                    _ , result_item = future.result()
                    if result_item:
                        processed_data[index] = result_item
                        with save_lock:
                            final_data = [processed_data[i] for i in sorted(processed_data.keys())]
                            with open(output_path, 'w', encoding='utf-8') as f:
                                json.dump(final_data, f, indent=2, ensure_ascii=False)
                except Exception as exc:
                    print(f'‼️ Entry {index} generated an exception: {exc}')

        # Filter out None results from failed tasks
        final_data = [processed_data[i] for i in sorted(processed_data.keys())]

    else:
        # --- SINGLE INDEX PROCESSING (Original Logic) ---
        print(f"Processing single index: {args.index}")
        # If already complete, do nothing
        if args.index in processed_data and _is_item_complete(processed_data[args.index]):
            print(f"INFO: Index {args.index} already complete. Skipping reprocessing.")
            final_data = [processed_data[i] for i in sorted(processed_data.keys())]
        else:
            index, final_data_item = process_entry(args.index, data[args.index], args)
            if final_data_item:
                processed_data[index] = final_data_item
            final_data = [processed_data[i] for i in sorted(processed_data.keys())]
        # To keep output format the same, we process one and save all

    # Restore stdout and close log file
    sys.stdout = original_stdout
    log_file.close()
    
    # Save the final results to JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)

    # Detect and persist indices with unusually large tabscore values for targeted reruns
    try:
        over_100 = set()
        over_1000 = set()
        details = {}
        def _sorted_perturbation_keys(d: dict) -> list:
            keys = [k for k in d.keys() if isinstance(k, str) and k.startswith('perturbation')]
            try:
                import re as _re
                return sorted(keys, key=lambda k: int(_re.search(r"(\d+)$", k).group(1)) if _re.search(r"(\d+)$", k) else 0)
            except Exception:
                return sorted(keys)

        for item in final_data:
            if not isinstance(item, dict):
                continue
            try:
                idx = int(item.get('__index')) if '__index' in item else None
            except Exception:
                idx = None
            if idx is None:
                continue
            bads = []
            for pkey in _sorted_perturbation_keys(item):
                pdata = item.get(pkey, {}) or {}
                sws = pdata.get('score_with_summary') or {}
                val = sws.get('final_tabscore')
                try:
                    v = float(val)
                except Exception:
                    continue
                if v > 100.0:
                    over_100.add(idx)
                if v > 1000.0:
                    over_1000.add(idx)
                if v > 100.0:
                    bads.append({'perturbation': pkey, 'final_tabscore': v})
            if bads:
                details[str(idx)] = bads

        out_dir = os.path.join(os.path.dirname(__file__), 'outputs')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, 'high_tabscore_indices.json')
        with open(out_path, 'w', encoding='utf-8') as hf:
            json.dump({
                'over_100': sorted(list(over_100)),
                'over_1000': sorted(list(over_1000)),
                'details': details,
            }, hf, indent=2, ensure_ascii=False)
        print(f"Saved high tabscore index report to {out_path} (over_100: {len(over_100)}, over_1000: {len(over_1000)})")
    except Exception as e:
        print(f"WARNING: failed to compute/save high tabscore report: {e}")

    # Also save flattened final_tabscore as [{'avg': float}] in PKL, in pair order (i asc, perturbation 1..12)
    def _sorted_perturbation_keys(d: dict) -> list:
        keys = [k for k in d.keys() if isinstance(k, str) and k.startswith('perturbation')]
        try:
            import re as _re
            return sorted(keys, key=lambda k: int(_re.search(r"(\d+)$", k).group(1)) if _re.search(r"(\d+)$", k) else 0)
        except Exception:
            return sorted(keys)

    flattened_scores = []
    for item in final_data:
        if not isinstance(item, dict):
            continue
        for pkey in _sorted_perturbation_keys(item):
            pdata = item.get(pkey, {}) or {}
            sws = pdata.get('score_with_summary') or {}
            val = sws.get('final_tabscore')
            try:
                flattened_scores.append({'avg': float(val) if val is not None else 0.0})
            except Exception:
                flattened_scores.append({'avg': 0.0})

    try:
        with open(output_pkl_path, 'wb') as pf:
            pkl.dump(flattened_scores, pf)
        print(f"Saved flattened final_tabscore PKL to {output_pkl_path} ({len(flattened_scores)} entries)")
    except Exception as e:
        print(f"WARNING: failed to save PKL '{output_pkl_path}': {e}")
    
    print(f"\n✅ Processing complete. Results saved to {output_path}")


if __name__ == "__main__":
    print("=" * 50)
    print("🚀 TabREval - Table Reasoning Evaluation Tool (Parallel)")
    print("=" * 50)
    main()
