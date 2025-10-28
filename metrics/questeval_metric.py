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

# --- 설정 변수 ---
INPUT = "data/TabReX_Bench.json"
OUTPUT = "QuestEval_t2t.json"
DETAILED_OUTPUT = "detailed_QuestEval_t2t.txt"
MODEL = "gpt-5-nano"
PERTURBATION_COUNT = 12

# --- 실행 범위 및 병렬 처리 설정 ---
# 원하는 만큼의 작업자(worker) 수를 설정하세요.
# 너무 높게 설정하면 OpenAI API의 Rate Limit에 걸릴 수 있습니다. (시작 추천: 10)
MAX_WORKERS = 25
# 처리할 데이터의 시작과 끝 인덱스를 설정하세요. (전체: 0, 460)
START_INDEX = 0
END_INDEX = 25 # 데이터셋 크기에 맞게 조절

# -----------------

# .env 파일에서 환경 변수 로드
load_dotenv(find_dotenv())
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("🚨 OPENAI_API_KEY environment variable is not set!")

client = OpenAI(api_key=api_key)

# --- 로깅 설정 ---
# 여러 스레드에서 안전하게 로그를 기록하기 위해 logging 모듈 사용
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
    """텔레그램 알림 전송 (환경변수 기반). 토큰/채널이 없으면 무시."""
    token = os.getenv('TELEGRAM_BOT_TOKEN')
    chat_id = os.getenv('TELEGRAM_CHAT_ID')
    if not token or not chat_id:
        # 안전을 위해 환경변수가 없으면 아무 작업도 하지 않음
        return
    url = f'https://api.telegram.org/bot{token}/sendMessage'
    payload = {'chat_id': chat_id, 'text': message}
    try:
        requests.post(url, data=payload, timeout=10)
    except Exception as e:
        logging.error(f"텔레그램 전송 실패: {e}")

# ... (generate_qa_from_table, generate_qa_from_summary, clean_json_string 등 기존 함수는 그대로 유지) ...
# ... (기존 평가 함수들은 여기에 위치합니다. 변경할 필요 없습니다.) ...
# 기존 코드의 generate_qa_from_table, generate_qa_from_summary, clean_json_string, 
# get_ngrams, ngram_score, bert_score, rouge_1_score, rouge_2_score, rouge_l_score,
# calculate_all_scores, precision, precision_individual, recall, recall_individual 함수들을
# 이 자리에 그대로 복사하여 붙여넣으세요.
# write_log(message) 대신 logging.info(message)를 사용하도록 수정해야 합니다.

def write_log(message):
    """(사용 중단) logging 모듈로 대체됨"""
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
    하나의 데이터 항목(original + perturbations)에 대한 전체 평가를 수행합니다.
    이 함수는 각 스레드에서 독립적으로 실행됩니다.
    """
    try:
        # 스레드별로 현재 처리 중인 항목 로그 남기기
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
        
        # QA 쌍 생성 (dict로 받거나 문자열이면 파싱)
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

        # Precision 및 Recall 계산
        gt_summary_qa_pairs_with_score = precision(gt_table, gt_summary_qa_pairs)
        gt_table_qa_pairs_with_score = recall(gt_summary, gt_table_qa_pairs)
        
        # 원본 데이터 점수 계산 (단일 F1)
        precision_f1 = gt_summary_qa_pairs_with_score["average_scores"].get("f1", 0.0)
        recall_f1 = gt_table_qa_pairs_with_score["average_scores"].get("f1", 0.0)
        combined_f1 = 2 * (precision_f1 * recall_f1) / (precision_f1 + recall_f1) if (precision_f1 + recall_f1) > 0 else 0.0

        # 결과 저장을 위한 딕셔너리
        entry_results = {
            "original": {
                "precision": precision_f1,
                "recall": recall_f1,
                "f1": combined_f1
            },
            "perturbations": {}
        }
        
        # Perturbation 데이터 처리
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
    """메인 실행 함수"""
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

    # 데이터 로드
    data = load_json_file(INPUT)
    logging.info(f"📋 Loaded {len(data)} data entries for evaluation.")

    # 체크포인트 로드 (있다면 재개)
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
        # 메타데이터 최신화
        results["metadata"] = results.get("metadata", {})
        results["metadata"]["model"] = MODEL
        results["metadata"]["input_file"] = INPUT
        results["metadata"]["processing_range"] = f"{START_INDEX}-{END_INDEX-1}"
        # 완료된 엔트리 파악
        done_indices = set()
        for k in list(results.get("evaluations", {}).keys()):
            try:
                done_indices.add(int(str(k).split('_')[-1]))
            except Exception:
                pass
        logging.info(f"♻️ Resuming from checkpoint: {len(done_indices)} entries already completed.")

    # 전체 범위 및 남은 작업 목록 생성
    all_indices = list(range(START_INDEX, min(END_INDEX, len(data))))
    tasks = [(i, data[i]) for i in all_indices if i not in done_indices]

    # 진행률 지표
    initial_completed = len(done_indices)
    total_overall = len(all_indices)
    total_tasks = len(tasks)
    completed_count = 0  # 이번 실행에서 완료된 수

    if total_tasks == 0:
        logging.info("✅ Nothing to do. All entries in range already completed.")

    # ThreadPoolExecutor를 사용하여 병렬 처리
    with ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix='Worker') as executor:
        # 작업을 executor에 제출
        future_to_entry = {executor.submit(process_entry, i, entry): i for i, entry in tasks}

        # 완료되는 작업부터 결과 처리
        pbar = tqdm(total=total_tasks, desc="Eval", leave=True)
        for future in as_completed(future_to_entry):
            entry_index = future_to_entry[future]
            try:
                index, entry_result = future.result()
                if entry_result:
                    results["evaluations"][f"entry_{index}"] = entry_result
                    # 메타데이터 업데이트 및 체크포인트 저장 (항목 단위)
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

    # 최종 결과 저장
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
