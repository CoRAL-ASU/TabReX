import os
import json
import copy
import time
import logging
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
import requests
import pickle as pkl
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from typing import Dict, Optional
try:
    from pydantic import BaseModel
except Exception:  # pragma: no cover
    BaseModel = object  # type: ignore
try:
    from tqdm.auto import tqdm  # type: ignore
except Exception:  # pragma: no cover
    def tqdm(it=None, *args, **kwargs):  # type: ignore
        return it

# --- Configuration ---
INPUT = "data/TabReX_Bench.json"
OUTPUT = "QuestEval_t2t.json"
DETAILED_OUTPUT = "detailed_QuestEval_t2t.txt"
MODEL = "gpt-5-nano"
PERTURBATION_COUNT = 12

# --- Execution range and concurrency ---
# Tune the number of workers as needed (large values may hit API rate limits)
MAX_WORKERS = 25
# Select the start/end indices within the dataset (e.g., 0..460)
START_INDEX = 0
END_INDEX = 25  # Adjust based on dataset size

# -----------------

# Load .env for environment variables
load_dotenv(find_dotenv())
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("🚨 OPENAI_API_KEY environment variable is not set!")

client = OpenAI(api_key=api_key)

# --- Logging setup ---
# Configure thread-safe logging to both file and console
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(threadName)s - %(message)s',
    handlers=[
        logging.FileHandler(DETAILED_OUTPUT, mode='w', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

class QAPair(BaseModel):
    question: str
    answer: str

# NOTE: RootModel is not supported by the API structured outputs.
# We define list-based wrappers instead and convert to the desired dict shape.
class GenQABatch(BaseModel):
    pairs: list[QAPair]

class AnswerItem(BaseModel):
    id: str
    answer: str
    # The model may echo the question; not strictly required for scoring
    question: Optional[str] = None

class AnswerBatch(BaseModel):
    items: list[AnswerItem]

def _atomic_write_json(path: str, obj: dict):
    """Write JSON atomically to avoid partial files on crash.

    Writes to `path + .tmp` then replaces `path`.
    """
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=4)
            try:
                f.flush()
                os.fsync(f.fileno())
            except Exception:
                # Best-effort fsync; ignore on platforms/filesystems where unsupported
                pass
        os.replace(tmp_path, path)
    except Exception as e:
        logging.error(f"⚠️ Failed to atomically write JSON to {path}: {e}")

def _load_checkpoint(path: str):
    """Load an existing checkpoint JSON if present; return None if not loadable."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logging.warning(f"⚠️ Failed to load checkpoint from {path}: {e}")
        return None

def _preview(value, limit: int = 80) -> str:
    """Return a safe string preview for logging.

    - Converts non-strings (e.g., int, None) to string first
    - Truncates with ellipsis if longer than `limit`
    """
    s = "" if value is None else str(value)
    return (s[:limit] + "...") if len(s) > limit else s

def alert(message):
    """Send Telegram alert (env-based). No-op if token/channel is missing."""
    token = os.getenv('TELEGRAM_BOT_TOKEN')
    chat_id = os.getenv('TELEGRAM_CHAT_ID')
    if not token or not chat_id:
        return
    url = f'https://api.telegram.org/bot{token}/sendMessage'
    payload = {'chat_id': chat_id, 'text': message}
    try:
        requests.post(url, data=payload, timeout=10)
    except Exception as e:
        logging.error(f"Telegram send failed: {e}")

# ... (Helper functions such as generate_qa_from_table, generate_qa_from_summary, clean_json_string,
# get_ngrams, ngram_score, bert_score, rouge_1_score, rouge_2_score, rouge_l_score, calculate_all_scores,
# precision/precision_individual, recall/recall_individual are defined below.)
# Use logging.info(message) instead of custom write_log(message).

def write_log(message):
    """Deprecated: replaced by the standard logging module."""
    logging.info(message)


def load_json_file(file_path):
    """Load a JSON file and return its content."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    with open(file_path, 'r', encoding='utf-8') as file:
        return json.load(file)
    
def generate_qa_from_table(table):
    """Generate multiple QA pairs from table.

    Tries structured parsing via Responses API + Pydantic first; falls back to
    chat.completions JSON. Returns a Python dict mapping qa_* -> {question, answer}.
    """
    system_prompt_table = f"""
You are a helpful assistant that generates multiple question and answer pairs based on the provided table.

RETURN FORMAT (JSON only):
{{
    "qa_0" : {{
        "question": "Your question here",
        "answer": "Your answer here"
    }},
}}

"""
    # Structured output (list-based) prompt to use with Responses API
    system_prompt_table_struct = (
        "You are a helpful assistant that generates multiple question and answer pairs based on the provided table.\n\n"
        "Return ONLY JSON matching this schema: {\n"
        "  \"pairs\": [ { \"question\": string, \"answer\": string }, ... ]\n"
        "}"
    )
    prompt_table = f"""
Table: 
{table}

Based on the above table, generate as many diverse and meaningful question and answer pairs as needed to comprehensively cover the entire table content.

Guidelines:
1. Cover **all rows**: Ensure each row is used in at least one question.
2. Cover **all columns**: Ensure each column is referenced in at least one question.
3. Cover **all individual cells**: Directly or indirectly refer to every cell value across all questions.

In addition:
- Include a variety of question types, such as:
  - Questions about **specific numerical values**
  - **Comparisons** between rows, columns, or cells
  - **Trends** or **changes over time**
  - **Summations, averages, or ratios**
  - **Maximum/minimum values**
  - **Percentages or proportions**
  - **Time period-focused** questions
  - **Entity/category-specific** insights

Requirements:
- The total number of questions should be determined by the complexity and size of the table.
- Avoid redundancy—ensure each question is distinct.
- Each question must be clearly answerable using only the table data.
- Use natural language phrasing.
"""
    
    # Try structured parsing first (list-based model)
    if hasattr(client, 'responses'):
        try:
            r = client.responses.parse(
                model=MODEL,
                input=[
                    {"role": "system", "content": system_prompt_table_struct},
                    {"role": "user", "content": prompt_table}
                ],
                text_format=GenQABatch,
            )
            pairs = getattr(r.output_parsed, 'pairs', [])
            # Convert list -> {"qa_i": {question, answer}}
            return {f"qa_{i}": {"question": p.question, "answer": p.answer} for i, p in enumerate(pairs)}
        except Exception as e:
            logging.info(f"⚠️ Structured parse (table) failed; falling back to chat JSON: {e}")

    # Fallback to chat completions and JSON parsing
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt_table},
                {"role": "user", "content": prompt_table}
            ],
        )
        content = response.choices[0].message.content
        return json.loads(clean_json_string(content.strip()))
    except Exception as e:
        logging.info(f"⚠️ Failed to generate QA from table via chat JSON: {e}")
        return {}

def generate_qa_from_summary(summary):
    """Generate multiple QA pairs from summary.

    Tries structured parsing via Responses API + Pydantic first; falls back to
    chat.completions JSON. Returns a Python dict mapping qa_* -> {question, answer}.
    """
    system_prompt_summary = f"""
You are a helpful assistant that generates multiple question and answer pairs based on the provided summary.

RETURN FORMAT (JSON only):
{{
    "qa_0" : {{
        "question": "Your question here",
        "answer": "Your answer here"
    }},
}}

"""
    # Structured output (list-based) prompt to use with Responses API
    system_prompt_summary_struct = (
        "You are a helpful assistant that generates multiple question and answer pairs based on the provided summary.\n\n"
        "Return ONLY JSON matching this schema: {\n"
        "  \"pairs\": [ { \"question\": string, \"answer\": string }, ... ]\n"
        "}"
    )
    prompt_summary = f"""
Summary:
{summary}

Generate as many diverse and meaningful question and answer pairs as needed to **comprehensively cover every piece of information** in the above summary.

Guidelines:
1. Ensure that **every sentence, fact, number, comparison, or statement** in the summary is covered by at least one question.
2. Questions should span different types, such as:
   - Asking about **key facts or figures**
   - Focusing on **different entities or time periods**
   - Asking about **relationships or causal connections**
   - Requesting **specific details**
   - Asking about **numerical values or amounts**
   - Highlighting **changes or trends**
   - Comparing **items, events, or periods**
   - Referring to **specific years, dates, or timeframes**
   - Exploring **causes or consequences**
   - Covering **all distinct aspects** mentioned in the summary

Requirements:
- Do **not limit the number of questions to specific number** — generate as many as needed based on the length and complexity of the summary.
- Avoid redundant or overly similar questions.
- Each question must be clearly answerable using only the information in the summary.
- Use natural and clear language for both questions and answers.
"""
    # Try structured parsing first (list-based model)
    if hasattr(client, 'responses'):
        try:
            r = client.responses.parse(
                model=MODEL,
                input=[
                    {"role": "system", "content": system_prompt_summary_struct},
                    {"role": "user", "content": prompt_summary}
                ],
                text_format=GenQABatch,
            )
            pairs = getattr(r.output_parsed, 'pairs', [])
            return {f"qa_{i}": {"question": p.question, "answer": p.answer} for i, p in enumerate(pairs)}
        except Exception as e:
            logging.info(f"⚠️ Structured parse (summary) failed; falling back to chat JSON: {e}")

    # Fallback to chat completions and JSON parsing
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt_summary},
                {"role": "user", "content": prompt_summary}
            ],
        )
        content = response.choices[0].message.content
        return json.loads(clean_json_string(content.strip()))
    except Exception as e:
        logging.info(f"⚠️ Failed to generate QA from summary via chat JSON: {e}")
        return {}

def clean_json_string(json_string):
    """Clean the JSON string by removing unnecessary lines if it starts and ends with code block markers."""
    lines = json_string.strip().splitlines()
    if lines and lines[0].strip() == "```json" and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1])
    else:
        # logging.info("🚨 JSON cleaning debug - lines: " + str(lines))
        # raise ValueError("Input string does not start with '```json' or end with '```'.")
        return json_string

def get_ngrams(text, n=3):
    tokens = text.lower().split()
    return set([' '.join(tokens[i:i+n]) for i in range(len(tokens)-n+1)])

def ngram_score(candidate, reference, n=3):
    candidate_ngrams = get_ngrams(candidate, n)
    reference_ngrams = get_ngrams(reference, n)

    overlap = candidate_ngrams & reference_ngrams
    precision = len(overlap) / len(candidate_ngrams) if candidate_ngrams else 0
    recall = len(overlap) / len(reference_ngrams) if reference_ngrams else 0

    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

def _normalize_answer(s: str) -> list[str]:
    """SQuAD-style normalization: lowercase, remove punctuation/articles, trim spaces, tokenize."""
    import re
    import string
    if s is None:
        s = ''
    s = str(s).lower()
    s = ''.join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = ' '.join(s.split())
    return s.split()

def _token_f1(pred: str, gold: str) -> float:
    """Compute token-level F1 between prediction and gold (SQuAD style)."""
    pred_tokens = _normalize_answer(pred)
    gold_tokens = _normalize_answer(gold)
    if not pred_tokens and not gold_tokens:
        return 0.0
    common = {}
    for t in pred_tokens:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in gold_tokens:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens) if pred_tokens else 0.0
    recall = overlap / len(gold_tokens) if gold_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def calculate_all_scores(candidate, reference):
    """Compute SQuAD-style token F1 and return as single key."""
    f1 = _token_f1(candidate, reference)
    return {"f1": f1}

def precision(table, summary_qa_pairs):
    """Generate referenced answers for the table based on the summary QA pairs using batch processing."""
    start_time = time.time()
    system_prompt = "You are a helpful assistant that generates answers based on the provided table.\n\n"
    
    # Prepare all questions in a single batch
    questions_batch = []
    for i in range(len(summary_qa_pairs)):
        if f"qa_{i}" in summary_qa_pairs:
            questions_batch.append({
                "id": f"qa_{i}",
                "question": summary_qa_pairs[f"qa_{i}"]["question"]
            })
    
    # Create batch prompt with all questions
    # Build the JSON structure properly to avoid escaping issues
    json_structure = {}
    for q in questions_batch:
        json_structure[q["id"]] = {
            "question": q["question"],
            "answer": "Your answer here"
        }
    
    example_json = json.dumps(json_structure, ensure_ascii=False, indent=4)
    
    prompt = f"""
Table:
{table}

Please answer ALL of the following questions based on the table above. Return your response in JSON format with the exact structure shown below:

{example_json}

Replace "Your answer here" with the actual answers based on the table data."""
    # Structured-output prompt for Responses API (list of items with ids)
    struct_items = [
        {"id": q["id"], "question": q["question"], "answer": "Your answer here"}
        for q in questions_batch
    ]
    example_struct_json = json.dumps({"items": struct_items}, ensure_ascii=False, indent=4)
    struct_prompt = f"""
Table:
{table}

Please answer ALL of the following questions based on the table above. Return ONLY JSON with this exact structure:

{example_struct_json}

Do not omit any id. Replace "Your answer here" with the actual answers based on the table data.
"""
    
    # Try structured parsing first (Pydantic via Responses API)
    batch_answers = None
    if hasattr(client, 'responses'):
        try:
            resp = client.responses.parse(
                model=MODEL,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": struct_prompt}
                ],
                text_format=AnswerBatch,
            )
            items = getattr(resp.output_parsed, 'items', [])
            # Convert to mapping for downstream logic
            batch_answers = {it.id: {"answer": it.answer, "question": it.question} for it in items}
        except Exception as e:
            logging.info(f"⚠️ Structured parse failed, falling back to chat JSON: {e}")

    if batch_answers is None:
        # Single LLM call for all questions
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
        )
        # Parse batch response
        try:
            batch_answers = json.loads(clean_json_string(response.choices[0].message.content.strip()))
        except json.JSONDecodeError as e:
            logging.info(f"⚠️ JSON parsing error in batch response: {e}")
            # Fallback to individual calls if batch fails
            logging.info("🔄 Falling back to individual question processing...")
            return precision_individual(table, summary_qa_pairs)
    
    # Collect per-question F1 only
    f1_scores = []
    
    qa_pairs = copy.deepcopy(summary_qa_pairs)
    
    def _answer_single(table_str: str, question: str) -> str:
        sp = "You are a helpful assistant that generates answer based on the provided table.\n\n"
        pt = f"""
Table:
{table_str}

Question:
{question}

answer:
"""
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": sp},
                    {"role": "user", "content": pt}
                ],
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            logging.info(f"⚠️ Single-answer fallback failed: {e}")
            return ""

    # Process batch results
    for i in range(len(qa_pairs)):
        qa_key = f"qa_{i}"
        if qa_key in qa_pairs and qa_key in batch_answers:
            obj = batch_answers.get(qa_key)
            answer = None
            if isinstance(obj, dict):
                answer = obj.get("answer")
                if answer is None:
                    # Try common variants
                    for alt in ("ans", "generated_answer", "candidate_answer", "output"):
                        v = obj.get(alt)
                        if isinstance(v, str):
                            answer = v
                            break
            elif isinstance(obj, str):
                answer = obj
            if answer is None:
                logging.info(f"  ⚠️ Missing 'answer' for {qa_key}; falling back to single-question call")
                answer = _answer_single(table, qa_pairs[qa_key].get("question", ""))
            
            logging.info(f"  ┌─ 📝 Q&A Pair {i} ─────────────────────────────────")
            logging.info(f"  │ ❓ Question: {qa_pairs[qa_key]['question']}")
            logging.info(f"  │ 🤖 Generated: {_preview(answer)}")
            logging.info(f"  │ 📋 Reference: {_preview(qa_pairs[qa_key].get('answer', ''))}")
            
            qa_pairs[qa_key]["candidate_answer"] = answer
            
            # Calculate F1
            all_scores = calculate_all_scores(answer, qa_pairs[qa_key].get("answer", ""))
            qa_pairs[qa_key]["metrics"] = all_scores
            
            # Collect scores for averaging (per-question F1)
            f1_scores.append(all_scores["f1"])  # per-question F1
            
            logging.info(f"  │ 🔍 F1: {all_scores['f1']:.4f}")
            logging.info(f"  └─────────────────────────────────────────────────")
            logging.info("")
    
    # Average F1 only
    avg_scores = {"f1": (sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0}
    
    qa_pairs["average_scores"] = avg_scores
    
    logging.info(f"  🎯 [PRECISION] Average F1: {avg_scores['f1']:.4f}")
    
    # Log efficiency metrics
    elapsed_time = time.time() - start_time
    logging.info(f"  ⚡ [EFFICIENCY] Batch processing completed:")
    logging.info(f"     ⏱️ Time: {elapsed_time:.2f}s")
    logging.info(f"     🔄 LLM calls: 1 (vs {len(summary_qa_pairs)} individual calls)")
    logging.info(f"     📈 Efficiency gain: ~{len(summary_qa_pairs)}x faster")
    
    return qa_pairs

def precision_individual(table, summary_qa_pairs):
    """Fallback function for individual question processing (original implementation)."""
    system_prompt = "You are a helpful assistant that generates answer based on the provided table.\n\n"
    prompt_template = f"""
Table:
{table}

Question:
"""
    # Collect per-question F1 only
    f1_scores = []
    
    qa_pairs = copy.deepcopy(summary_qa_pairs)
    for i in range(len(qa_pairs)):
        question = qa_pairs[f"qa_{i}"].get("question", "")
        prompt = prompt_template + f"{question}\n" + "\nanswer:\n"
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
        )
        answer = response.choices[0].message.content.strip()
        logging.info(f"  ┌─ 📝 Q&A Pair {i} ─────────────────────────────────")
        logging.info(f"  │ ❓ Question: {qa_pairs[f'qa_{i}']['question']}")
        logging.info(f"  │ 🤖 Generated: {_preview(answer)}")
        logging.info(f"  │ 📋 Reference: {_preview(qa_pairs[f'qa_{i}'].get('answer', ''))}")
        
        qa_pairs[f"qa_{i}"]["candidate_answer"] = answer
        
        # Calculate F1
        all_scores = calculate_all_scores(answer, qa_pairs[f"qa_{i}"].get("answer", ""))
        qa_pairs[f"qa_{i}"]["metrics"] = all_scores
        
        # Collect scores for averaging
        f1_scores.append(all_scores["f1"])
        
        logging.info(f"  │ 🔍 F1: {all_scores['f1']:.4f}")
        logging.info(f"  └─────────────────────────────────────────────────")
        logging.info("")
    
    # Average F1 only
    avg_scores = {"f1": (sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0}
    
    qa_pairs["average_scores"] = avg_scores
    
    logging.info(f"  🎯 [PRECISION] Average F1: {avg_scores['f1']:.4f}")
    
    return qa_pairs

def recall(summary, table_qa_pairs):
    """Generate referenced answers for the summary based on the table QA pairs using batch processing."""
    start_time = time.time()
    system_prompt = "You are a helpful assistant that generates answers based on the provided summary.\n\n"
    
    # Prepare all questions in a single batch
    questions_batch = []
    for i in range(len(table_qa_pairs)):
        if f"qa_{i}" in table_qa_pairs:
            questions_batch.append({
                "id": f"qa_{i}",
                "question": table_qa_pairs[f"qa_{i}"]["question"]
            })
    
    # Create batch prompt with all questions
    # Build the JSON structure properly to avoid escaping issues
    json_structure = {}
    for q in questions_batch:
        json_structure[q["id"]] = {
            "question": q["question"],
            "answer": "Your answer here"
        }
    
    example_json = json.dumps(json_structure, ensure_ascii=False, indent=4)
    
    prompt = f"""
Summary:
{summary}

Please answer ALL of the following questions based on the summary above. Return your response in JSON format with the exact structure shown below:

{example_json}

Replace "Your answer here" with the actual answers based on the summary data."""
    # Structured-output prompt for Responses API (list of items with ids)
    struct_items = [
        {"id": q["id"], "question": q["question"], "answer": "Your answer here"}
        for q in questions_batch
    ]
    example_struct_json = json.dumps({"items": struct_items}, ensure_ascii=False, indent=4)
    struct_prompt = f"""
Summary:
{summary}

Please answer ALL of the following questions based on the summary above. Return ONLY JSON with this exact structure:

{example_struct_json}

Do not omit any id. Replace "Your answer here" with the actual answers based on the summary data.
"""
    
    # Try structured parsing first
    batch_answers = None
    if hasattr(client, 'responses'):
        try:
            resp = client.responses.parse(
                model=MODEL,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": struct_prompt}
                ],
                text_format=AnswerBatch,
            )
            items = getattr(resp.output_parsed, 'items', [])
            batch_answers = {it.id: {"answer": it.answer, "question": it.question} for it in items}
        except Exception as e:
            logging.info(f"⚠️ Structured parse failed, falling back to chat JSON: {e}")

    if batch_answers is None:
        # Single LLM call for all questions
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
        )
        
        # Parse batch response
        try:
            batch_answers = json.loads(clean_json_string(response.choices[0].message.content.strip()))
        except json.JSONDecodeError as e:
            logging.info(f"⚠️ JSON parsing error in batch response: {e}")
            # Fallback to individual calls if batch fails
            logging.info("🔄 Falling back to individual question processing...")
            return recall_individual(summary, table_qa_pairs)
    
    # Collect per-question F1 only
    f1_scores = []
    
    qa_pairs = copy.deepcopy(table_qa_pairs)
    
    def _answer_single(summary_str: str, question: str) -> str:
        sp = "You are a helpful assistant that generates answer based on the provided summary.\n\n"
        pt = f"""
Summary:
{summary_str}

Question:
{question}

answer:
"""
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": sp},
                    {"role": "user", "content": pt}
                ],
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            logging.info(f"⚠️ Single-answer fallback failed: {e}")
            return ""

    # Process batch results
    for i in range(len(qa_pairs)):
        qa_key = f"qa_{i}"
        if qa_key in qa_pairs and qa_key in batch_answers:
            obj = batch_answers.get(qa_key)
            answer = None
            if isinstance(obj, dict):
                answer = obj.get("answer")
                if answer is None:
                    for alt in ("ans", "generated_answer", "candidate_answer", "output"):
                        v = obj.get(alt)
                        if isinstance(v, str):
                            answer = v
                            break
            elif isinstance(obj, str):
                answer = obj
            if answer is None:
                logging.info(f"  ⚠️ Missing 'answer' for {qa_key}; falling back to single-question call")
                answer = _answer_single(summary, qa_pairs[qa_key].get("question", ""))
            
            logging.info(f"  ┌─ 📝 Q&A Pair {i} ─────────────────────────────────")
            logging.info(f"  │ ❓ Question: {qa_pairs[qa_key]['question']}")
            logging.info(f"  │ 🤖 Generated: {_preview(answer)}")
            logging.info(f"  │ 📋 Reference: {_preview(qa_pairs[qa_key].get('answer', ''))}")
            
            qa_pairs[qa_key]["candidate_answer"] = answer
            
            # Calculate F1
            all_scores = calculate_all_scores(answer, qa_pairs[qa_key].get("answer", ""))
            qa_pairs[qa_key]["metrics"] = all_scores
            
            # Collect scores for averaging
            f1_scores.append(all_scores["f1"])
            
            logging.info(f"  │ 🔍 F1: {all_scores['f1']:.4f}")
            logging.info(f"  └─────────────────────────────────────────────────")
            logging.info("")
    
    # Average F1 only
    avg_scores = {"f1": (sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0}
    
    qa_pairs["average_scores"] = avg_scores
    
    logging.info(f"  🎯 [RECALL] Average F1: {avg_scores['f1']:.4f}")
    
    # Log efficiency metrics
    elapsed_time = time.time() - start_time
    logging.info(f"  ⚡ [EFFICIENCY] Batch processing completed:")
    logging.info(f"     ⏱️ Time: {elapsed_time:.2f}s")
    logging.info(f"     🔄 LLM calls: 1 (vs {len(table_qa_pairs)} individual calls)")
    logging.info(f"     📈 Efficiency gain: ~{len(table_qa_pairs)}x faster")
    
    return qa_pairs

def recall_individual(summary, table_qa_pairs):
    """Fallback function for individual question processing (original implementation)."""
    system_prompt = "You are a helpful assistant that generates answer based on the provided summary.\n\n"
    prompt_template = f"""
Summary:
{summary}

Question:
"""
    # Collect per-question F1 only
    f1_scores = []
    
    for i in range(len(table_qa_pairs)):
        question = table_qa_pairs[f"qa_{i}"].get("question", "")
        prompt = prompt_template + f"{question}\n" + "\nanswer:\n"
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1024
        )
        answer = response.choices[0].message.content.strip()
        logging.info(f"  ┌─ 📝 Q&A Pair {i} ─────────────────────────────────")
        logging.info(f"  │ ❓ Question: {table_qa_pairs[f'qa_{i}']['question']}")
        logging.info(f"  │ 🤖 Generated: {_preview(answer)}")
        logging.info(f"  │ 📋 Reference: {_preview(table_qa_pairs[f'qa_{i}'].get('answer', ''))}")
        
        table_qa_pairs[f"qa_{i}"]["candidate_answer"] = answer
        
        # Calculate F1
        all_scores = calculate_all_scores(answer, table_qa_pairs[f"qa_{i}"].get("answer", ""))
        table_qa_pairs[f"qa_{i}"]["metrics"] = all_scores
        
        # Collect scores for averaging
        f1_scores.append(all_scores["f1"])
        
        logging.info(f"  │ 🔍 F1: {all_scores['f1']:.4f}")
        logging.info(f"  └─────────────────────────────────────────────────")
        logging.info("")
    
    # Average F1 only
    avg_scores = {"f1": (sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0}
    
    table_qa_pairs["average_scores"] = avg_scores
    
    logging.info(f"  🎯 [RECALL] Average F1: {avg_scores['f1']:.4f}")
    
    return table_qa_pairs


def process_entry(i, entry_data):
    """
    Run the full evaluation for a single dataset item (original + perturbations).
    This function is designed to run independently in a worker thread.
    """
    try:
        # Per-thread progress logging for the current item
        logging.info(f"🚀 STARTING EVALUATION FOR ENTRY #{i}")

        if not all(f"perturbation{j+1}" in entry_data for j in range(PERTURBATION_COUNT)):
            logging.warning(f"⚠️ Skipping entry #{i} due to missing perturbation data.")
            return i, None

        # Helper to normalize table field across datasets
        def _extract_table_field(v):
            # Supports two shapes:
            # 1) v is already a table string/list (e.g., markdown string)
            # 2) v is a dict holding the table under 'table' (or similar keys)
            if isinstance(v, dict):
                if "table" in v:
                    return v.get("table")
                # try a few common alternates seen across datasets
                for k in ("original", "markdown", "md", "table_markdown", "text"):
                    if k in v:
                        return v.get(k)
                return v
            return v

        # Some datasets use 'table', others use 'original' for the base table
        if "table" in entry_data:
            gt_table = _extract_table_field(entry_data.get("table"))
        else:
            gt_table = _extract_table_field(entry_data.get("original"))

        gt_summary = entry_data["summary"]
        
        # Generate QA pairs (dict), or parse if a raw string is returned
        def _ensure_qa_dict(obj):
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, str):
                try:
                    return json.loads(clean_json_string(obj))
                except Exception:
                    return {}
            return {}

        gt_table_qa_pairs = _ensure_qa_dict(generate_qa_from_table(gt_table))
        gt_summary_qa_pairs = _ensure_qa_dict(generate_qa_from_summary(gt_summary))

        # Compute Precision and Recall
        gt_summary_qa_pairs_with_score = precision(gt_table, gt_summary_qa_pairs)
        gt_table_qa_pairs_with_score = recall(gt_summary, gt_table_qa_pairs)
        
        # Compute single F1 for the original data
        precision_f1 = gt_summary_qa_pairs_with_score["average_scores"].get("f1", 0.0)
        recall_f1 = gt_table_qa_pairs_with_score["average_scores"].get("f1", 0.0)
        combined_f1 = 2 * (precision_f1 * recall_f1) / (precision_f1 + recall_f1) if (precision_f1 + recall_f1) > 0 else 0.0

        # Container for results
        entry_results = {
            "original": {
                "precision": precision_f1,
                "recall": recall_f1,
                "f1": combined_f1
            },
            "perturbations": {}
        }
        
        # Process perturbations
        for j in range(PERTURBATION_COUNT):
            pt_raw = entry_data[f"perturbation{j+1}"]
            # Accept both direct table (string) and nested {'table': ...}
            pt_table = _extract_table_field(pt_raw)
            
            pt_table_qa_pairs = _ensure_qa_dict(generate_qa_from_table(pt_table))
            
            gt_summary_qa_pairs_perturb = precision(pt_table, gt_summary_qa_pairs)
            pt_table_qa_pairs_perturb = recall(gt_summary, pt_table_qa_pairs)
            
            p_scores_pt = gt_summary_qa_pairs_perturb["average_scores"].get("f1", 0.0)
            r_scores_pt = pt_table_qa_pairs_perturb["average_scores"].get("f1", 0.0)
            f1_scores_pt = 2 * (p_scores_pt * r_scores_pt) / (p_scores_pt + r_scores_pt) if (p_scores_pt + r_scores_pt) > 0 else 0.0

            entry_results["perturbations"][f"perturbation_{j+1}"] = {
                "precision": p_scores_pt,
                "recall": r_scores_pt,
                "f1": f1_scores_pt
            }
        
        logging.info(f"✅ FINISHED EVALUATION FOR ENTRY #{i}")
        return i, entry_results

    except Exception as e:
        logging.error(f"‼️ ERROR processing entry #{i}: {e}", exc_info=True)
        return i, None

def main():
    """Main entry point"""
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    logging.info("🎯" + "="*70 + "🎯")
    logging.info("📊 TABULAR DATA EVALUATION SYSTEM - OPTIMIZED")
    logging.info("⚡ CONCURRENT PROCESSING ENABLED")
    logging.info("="*74)
    logging.info(f"📅 Evaluation Date: {timestamp}")
    logging.info(f"📥 Input file: {INPUT}")
    logging.info(f"📤 JSON Output: {OUTPUT}")
    logging.info(f"📄 Detailed Log: {DETAILED_OUTPUT}")
    logging.info(f"🤖 Model: {MODEL}")
    logging.info(f"🛠️ Max Workers: {MAX_WORKERS}")
    logging.info(f"🔢 Processing Range: Index {START_INDEX} to {END_INDEX-1}")
    logging.info("="*74)

    # Load dataset
    data = load_json_file(INPUT)
    logging.info(f"📋 Loaded {len(data)} data entries for evaluation.")

    # Load checkpoint (resume if present)
    results = _load_checkpoint(OUTPUT)
    if not isinstance(results, dict) or not isinstance(results.get("evaluations"), dict):
        results = {
            "metadata": {
                "model": MODEL,
                "input_file": INPUT,
                "total_entries_processed": 0,
                "processing_range": f"{START_INDEX}-{END_INDEX-1}"
            },
            "evaluations": {}
        }
        done_indices = set()
        logging.info("🆕 No checkpoint found. Starting fresh.")
    else:
        # Update metadata
        results["metadata"] = results.get("metadata", {})
        results["metadata"]["model"] = MODEL
        results["metadata"]["input_file"] = INPUT
        results["metadata"]["processing_range"] = f"{START_INDEX}-{END_INDEX-1}"
        # Identify completed entries
        done_indices = set()
        for k in list(results.get("evaluations", {}).keys()):
            try:
                done_indices.add(int(str(k).split('_')[-1]))
            except Exception:
                pass
        logging.info(f"♻️ Resuming from checkpoint: {len(done_indices)} entries already completed.")

    # Build overall range and backlog
    all_indices = list(range(START_INDEX, min(END_INDEX, len(data))))
    tasks = [(i, data[i]) for i in all_indices if i not in done_indices]

    # Progress metrics
    initial_completed = len(done_indices)
    total_overall = len(all_indices)
    total_tasks = len(tasks)
    completed_count = 0  # completed in this run

    if total_tasks == 0:
        logging.info("✅ Nothing to do. All entries in range already completed.")

    # Parallel processing via ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix='Worker') as executor:
        # Submit tasks to executor
        future_to_entry = {executor.submit(process_entry, i, entry): i for i, entry in tasks}

        # Consume results as tasks complete
        pbar = tqdm(total=total_tasks, desc="Eval", leave=True)
        for future in as_completed(future_to_entry):
            entry_index = future_to_entry[future]
            try:
                index, entry_result = future.result()
                if entry_result:
                    results["evaluations"][f"entry_{index}"] = entry_result
                    # Update metadata and persist checkpoint (per item)
                    results["metadata"]["total_entries_processed"] = len(results["evaluations"])
                    results["metadata"]["last_update"] = datetime.now().isoformat(timespec="seconds")
                    _atomic_write_json(OUTPUT, results)
                
                completed_count += 1
                overall_completed = initial_completed + completed_count
                overall_pct = (overall_completed / total_overall * 100.0) if total_overall else 100.0
                logging.info(f" PROGRESS: {overall_completed}/{total_overall} ({overall_pct:.2f}%) overall; this run {completed_count}/{total_tasks}")
                try:
                    pbar.update(1)
                except Exception:
                    pass

            except Exception as exc:
                logging.error(f"‼️ Entry #{entry_index} generated an exception: {exc}", exc_info=True)
                try:
                    pbar.update(1)
                except Exception:
                    pass
        try:
            pbar.close()
        except Exception:
            pass

    # Final save
    results["metadata"]["total_entries_processed"] = len(results["evaluations"])
    results["metadata"]["last_update"] = datetime.now().isoformat(timespec="seconds")
    logging.info("\n💾 [SAVING RESULTS]")
    logging.info("="*74)
    
    _atomic_write_json(OUTPUT, results)

    logging.info(f"📁 Evaluation results saved to: {OUTPUT}")
    logging.info(f"📄 Detailed log saved to: {DETAILED_OUTPUT}")
    logging.info(f"✅ Saved {len(results['evaluations'])} evaluations.")
    
    # Save flattened PKL with {'avg': f1} per (entry, perturbation) in order
    try:
        flattened = []
        def _get_f1(obj):
            if not isinstance(obj, dict):
                return 0.0
            if isinstance(obj.get('f1'), (int, float)):
                return float(obj['f1'])
            # legacy structure support: {'bert_score': {'f1': ...}}
            bs = obj.get('bert_score')
            if isinstance(bs, dict) and isinstance(bs.get('f1'), (int, float)):
                return float(bs['f1'])
            return 0.0

        # Iterate entries in ascending index order
        for k in sorted(results.get('evaluations', {}).keys(), key=lambda x: int(str(x).split('_')[-1])):
            entry = results['evaluations'][k]
            perts = entry.get('perturbations', {}) or {}
            # perturbation_1..N order by numeric suffix
            keys = sorted(perts.keys(), key=lambda x: int(str(x).split('_')[-1]) if str(x).split('_')[-1].isdigit() else 0)
            for pk in keys:
                flattened.append({'avg': _get_f1(perts.get(pk, {}))})

        os.makedirs('./outputs', exist_ok=True)
        pkl_path = './outputs/base1_f1.pkl'
        with open(pkl_path, 'wb') as pf:
            pkl.dump(flattened, pf)
        logging.info(f"📦 Flattened PKL saved to: {pkl_path} (len={len(flattened)})")
    except Exception as e:
        logging.error(f"⚠️ Failed to save flattened PKL: {e}")
    
    end_time = time.time()
    total_duration = end_time - start_time
    logging.info(f"🎉 Evaluation completed in {total_duration:.2f} seconds.")
    logging.info("="*74)
    
    alert(f"✅ Base1 Evaluation Done!\n\n- Processed: {completed_count}/{total_tasks} entries.\n- Duration: {total_duration/3600:.2f} hours.")


if __name__ == "__main__":
    main()
