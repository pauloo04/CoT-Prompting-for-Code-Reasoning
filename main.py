import os
import re
import time
import json
import csv
from typing import Tuple

from openai import OpenAI
from google import genai
from google.genai import types as genai_types
import anthropic

from dotenv import load_dotenv
load_dotenv()

TRIALS = 1
TEST_CASES_FILE = "test_cases.json"
OUTPUT_CSV = "results.csv"

MODELS = [
    {"name": "GPT-6 Luna",         "provider": "openai",    "id": "gpt-6-luna"},
    {"name": "Gemini 4 Hydrogen",  "provider": "google",    "id": "gemini-4-hydrogen"},
    {"name": "Claude Sonnet 5.5",  "provider": "anthropic", "id": "claude-sonnet-5-5"},
    {"name": "Gemini 3.1 Flash-Lite",     "provider": "google",    "id": "models/gemini-3.1-flash-lite"},
]

FEW_SHOT_EXAMPLES = {
    "Python": """Example 1:
        Question: What is the output of `print(len({1, True, 1.0}))` in Python?
        Output: 1

        Example 2:
        Question: What is the output of `x = [1, 2]; y = x; y += [3]; print(x)` in Python?
        Output: [1, 2, 3]

        Example 3:
        Question: What is the output of the following Python code?
        ```python
        nums = [2, 4, 5, 6]
        for n in nums:
            if n % 2 == 0:
                nums.remove(n)
        print(nums)
        ```
        Output: [4, 5]
        """,
    "JavaScript": """Example 1:
        Question: What is the output of `console.log(typeof null)` in JavaScript?
        Output: object

        Example 2:
        Question: What is the output of `console.log([] == ![])` in JavaScript?
        Output: true

        Example 3:
        Question: What is the output of the following JavaScript code?
        ```javascript
        let s = "";
        for (let i = 0; i < 3; i++) {
          switch (i) {
            case 0: s += "a";
            case 1: s += "b"; break;
            default: s += "c";
          }
        }
        console.log(s);
        ```
        Output: abbc
        """,
    "SQL": """Example 1:
        Question: Given table T(a) with rows (1), (NULL), (2), what does `SELECT COUNT(a) FROM T;` return?
        Output: 2

        Example 2:
        Question: Given table T(a) with rows (1), (2), what does `SELECT SUM(a) FROM T WHERE a > 5;` return?
        Output: NULL

        Example 3:
        Question: Given tables Orders(id, amount) with rows (1, 10), (2, 20) and Items(order_id, sku) with rows (1, 'x'), (1, 'y'), (2, 'z'), what does `SELECT SUM(o.amount) FROM Orders o JOIN Items i ON i.order_id = o.id;` return?
        Output: 40
        """,
}

FEW_SHOT_COT_EXAMPLES = {
    "Python": """Example 1:
        Question: What is the output of `print(len({1, True, 1.0}))` in Python?
        Reasoning: In Python, `1 == True == 1.0` and they share the same hash value. A set only stores unique elements, so all three collapse into a single entry. The length is 1.
        Output: 1

        Example 2:
        Question: What is the output of `x = [1, 2]; y = x; y += [3]; print(x)` in Python?
        Reasoning: `y = x` binds `y` to the same list object as `x`. For lists, `+=` mutates the list in place rather than creating a new object, so appending `3` to `y` also modifies `x` to `[1, 2, 3]`.
        Output: [1, 2, 3]

        Example 3:
        Question: What is the output of the following Python code?
        ```python
        nums = [2, 4, 5, 6]
        for n in nums:
            if n % 2 == 0:
                nums.remove(n)
        print(nums)
        ```
        Reasoning: Removing an element while iterating over a list shifts the remaining elements to the left, but the loop's internal index keeps advancing. At index 0, `2` is removed and `4` moves to index 0, so it is skipped. Index 1 is now `5`, which is odd and stays. Index 2 is `6`, which is removed. The loop then ends, leaving `[4, 5]`.
        Output: [4, 5]
        """,
    "JavaScript": """Example 1:
        Question: What is the output of `console.log(typeof null)` in JavaScript?
        Reasoning: In JavaScript, `typeof null` is a historical quirk where the type tag for `null` is 0, matching the object type tag, so it returns "object".
        Output: object

        Example 2:
        Question: What is the output of `console.log([] == ![])` in JavaScript?
        Reasoning: `![]` evaluates to `false` because arrays are truthy. In `[] == false`, both sides coerce to numbers: `false` becomes `0`, and `[]` coerces to `""` and then `0`. Since `0 == 0`, the result is `true`.
        Output: true
        
        Example 3:
        Question: What is the output of the following JavaScript code?
        ```javascript
        let s = "";
        for (let i = 0; i < 3; i++) {
          switch (i) {
            case 0: s += "a";
            case 1: s += "b"; break;
            default: s += "c";
          }
        }
        console.log(s);
        ```
        Reasoning: In a `switch`, execution continues into the following cases until it reaches a `break`. For i = 0, case 0 appends "a" and falls through to case 1, which appends "b" and breaks. For i = 1, only "b" is appended. For i = 2, no case matches, so `default` appends "c". The result is "abbc".
        Output: abbc
        """,
    "SQL": """Example 1:
        Question: Given table T(a) with rows (1), (NULL), (2), what does `SELECT COUNT(a) FROM T;` return?
        Reasoning: Unlike `COUNT(*)`, `COUNT(a)` ignores `NULL` values in column `a`. There are two non-NULL values (1 and 2), so it returns 2.
        Output: 2

        Example 2:
        Question: Given table T(a) with rows (1), (2), what does `SELECT SUM(a) FROM T WHERE a > 5;` return?
        Reasoning: The `WHERE a > 5` filter matches zero rows. In SQL, `SUM()` over an empty set returns `NULL` rather than `0`.
        Output: NULL

        Example 3:
        Question: Given tables Orders(id, amount) with rows (1, 10), (2, 20) and Items(order_id, sku) with rows (1, 'x'), (1, 'y'), (2, 'z'), what does `SELECT SUM(o.amount) FROM Orders o JOIN Items i ON i.order_id = o.id;` return?
        Reasoning: The join produces one row per matching item, so order 1 (amount 10) appears twice, once for 'x' and once for 'y', and order 2 (amount 20) appears once. `SUM(o.amount)` therefore adds 10 + 10 + 20 = 40, not 30.
        Output: 40
        """,
}

STRUCTURED_COT_EXAMPLES = {
    "Python": """Example 1:
        Question: What is the output of `print(len({1, True, 1.0}))` in Python?
        Input: a set literal with three elements: 1 (int), True (bool), 1.0 (float)
        Trace:
        build the set, adding the elements one by one:
            add 1 -> set is empty, no duplicate -> {1}
            add True -> True == 1 and hash(True) == hash(1) -> duplicate, not added -> {1}
            add 1.0 -> 1.0 == 1 and hash(1.0) == hash(1) -> duplicate, not added -> {1}
        len({1}) -> 1
        print(1) -> prints 1
        Output: 1

        Example 2:
        Question: What is the output of `x = [1, 2]; y = x; y += [3]; print(x)` in Python?
        Input: no prior state; all values are created by the statements
        Trace:
        x = [1, 2] -> x refers to a new list object L = [1, 2]
        y = x -> y refers to the same object L (no copy is made)
        y += [3] -> is y a list (mutable)? True -> list.__iadd__ extends L in place -> L = [1, 2, 3]
        print(x) -> x still refers to L -> prints [1, 2, 3]
        Output: [1, 2, 3]

        Example 3:
        Question: What is the output of the following Python code?
        ```python
        nums = [2, 4, 5, 6]
        for n in nums:
            if n % 2 == 0:
                nums.remove(n)
        print(nums)
        ```
        Input: nums = [2, 4, 5, 6]
        Trace:
        for n in nums (the loop moves through positions 0, 1, 2, ... of the list while it changes):
            position 0: n = 2 -> 2 % 2 == 0 is True -> remove 2 -> nums = [4, 5, 6]
            position 1: n = 5 (4 moved to position 0 and is skipped) -> 5 % 2 == 0 is False -> no change
            position 2: n = 6 -> 6 % 2 == 0 is True -> remove 6 -> nums = [4, 5]
            position 3: past the end of the list -> loop stops
        print(nums) -> prints [4, 5]
        Output: [4, 5]
    """,
    "JavaScript": """Example 1:
        Question: What is the output of `console.log(typeof null)` in JavaScript?
        Input: the value null
        Trace:
        typeof null -> is the operand null? True -> returns "object" (a historical quirk: null shared the type tag of objects in early implementations)
        console.log("object") -> prints object (without quotes)
        Output: object

        Example 2:
        Question: What is the output of `console.log([] == ![])` in JavaScript?
        Input: left operand [] (empty array), right operand ![]
        Trace:
        evaluate ![] -> [] is an object, so it is truthy -> ![] = false
        evaluate [] == false (loose equality):
            is one operand a boolean? True -> convert false to a number -> [] == 0
            is one operand an object and the other a number? True -> convert [] to a primitive -> "" == 0
            is one operand a string and the other a number? True -> convert "" to a number -> 0 == 0
        0 == 0 -> true
        console.log(true) -> prints true
        Output: true

        Example 3:
        Question: What is the output of the following JavaScript code?
        ```javascript
        let s = "";
        for (let i = 0; i < 3; i++) {
            switch (i) {
                case 0: s += "a";
                case 1: s += "b"; break;
                default: s += "c";
            }
        }
        console.log(s);
        ```
        Input: s = "" (empty string); loop variable i starts at 0
        Trace:
        for (let i = 0; i < 3; i++):
            iteration 1: i = 0 -> matches case 0 -> s += "a" -> s = "a"; no break -> falls through to case 1 -> s += "b" -> s = "ab"; break
            iteration 2: i = 1 -> matches case 1 -> s += "b" -> s = "abb"; break
            iteration 3: i = 2 -> no case matches -> default -> s += "c" -> s = "abbc"
            i = 3 -> 3 < 3 is False -> loop stops
        console.log("abbc") -> prints abbc
        Output: abbc
        """,
    "SQL": """Example 1:
        Question: Given table T(a) with rows (1), (NULL), (2), what does `SELECT COUNT(a) FROM T;` return?
        Input: T(a) = (1), (NULL), (2)
        Trace:
        FROM T -> 3 rows: 1, NULL, 2
        SELECT COUNT(a) -> count only the rows where a is not NULL:
            row 1: a = 1 -> counted (1)
            row 2: a = NULL -> skipped
            row 3: a = 2 -> counted (2)
        result -> 2
        Output: 2

        Example 2:
        Question: Given table T(a) with rows (1), (2), what does `SELECT SUM(a) FROM T WHERE a > 5;` return?
        Input: T(a) = (1), (2)
        Trace:
        FROM T -> 2 rows: 1, 2
        WHERE a > 5 -> row 1: 1 > 5 False; row 2: 2 > 5 False -> 0 rows remain
        SELECT SUM(a) over 0 rows -> no values to add -> NULL (SUM of an empty set is NULL, not 0)
        Output: NULL

        Example 3:
        Question: Given tables Orders(id, amount) with rows (1, 10), (2, 20) and Items(order_id, sku) with rows (1, 'x'), (1, 'y'), (2, 'z'), what does `SELECT SUM(o.amount) FROM Orders o JOIN Items i ON i.order_id = o.id;` return?
        Input: Orders(id, amount) = (1, 10), (2, 20); Items(order_id, sku) = (1, 'x'), (1, 'y'), (2, 'z')
        Trace:
        FROM Orders o JOIN Items i ON i.order_id = o.id -> match each order with its items:
            order 1 -> items 'x', 'y' -> 2 rows: (1, 10, 'x'), (1, 10, 'y')
            order 2 -> item 'z' -> 1 row: (2, 20, 'z')
            -> 3 rows in total
        SELECT SUM(o.amount) -> 10 + 10 + 20 = 40 (order 1 is counted once per matching item)
        Output: 40
        """, 
}

def load_test_cases(filepath: str) -> list:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def build_prompt(variant: str, question: str, category: str) -> str:
    if variant == "direct":
        return (
            f"{question}\n\n"
            "Provide ONLY the final answer on a single line in the exact format:\n"
            "Output: <answer>"
        )
    elif variant == "few_shot":
        examples = FEW_SHOT_EXAMPLES[category]
        return (
            f"{examples}\n"
            f"Question: {question}\n"
            "Provide ONLY the final answer on a single line in the exact format:\n"
            "Output: <answer>"
        )
    elif variant == "zero_shot_cot":
        return (
            f"{question}\n\n"
            "Let's think step by step. After your reasoning, state the final answer on the last line in the exact format:\n"
            "Output: <answer>"
        )
    elif variant == "few_shot_cot":
        examples = FEW_SHOT_COT_EXAMPLES[category]
        return (
            f"{examples}\n"
            f"Question: {question}\n"
            "Reasoning:"
            "After your reasoning, state the final answer on the last line in the exact format:\n"
            "Output: <answer>"
        )
    elif variant == "structured_cot":
        examples = STRUCTURED_COT_EXAMPLES[category]
        if category in ["Python", "JavaScript"]:
            return (
                f"{examples}\n"
                f"Question: {question}\n"
                "Before answering, write a structured trace in the same format as the examples:\n"
                "Input: the initial values of all arguments, variables and data structures.\n"
                "Trace: follow the structure of the code. For each statement in sequence, record the state change. "
                "For each branch, state the condition, its value and which branch is taken. "
                "For each loop, trace every iteration separately.\n"
                "Give the final answer on the last line in the exact format:\n"
                "Output: <answer>"
            )
        elif category == "SQL":
            return (
                f"{examples}\n"
                f"Question: {question}\n"
                "Before answering, write a structured trace in the same format as the examples:\n"
                "Input: the contents of all tables used by the query.\n"
                "Trace: follow the logical evaluation order FROM/JOIN -> WHERE -> GROUP BY -> HAVING -> "
                "SELECT -> ORDER BY -> LIMIT, and give the intermediate result after each clause that is present.\n"
                "Give the final answer on the last line in the exact format:\n"
                "Output: <answer>"
            )
    raise ValueError(f"Unknown variant: {variant}")

PROMPT_VARIANTS = ["direct", "few_shot", "zero_shot_cot", "few_shot_cot", "structured_cot"]

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def call_model(provider: str, model_id: str, prompt: str) -> Tuple[str, int, int, int, str, float]:
    start = time.perf_counter()

    if provider == "openai":
        resp = openai_client.chat.completions.create(
            model=model_id,
            reasoning_effort="none",
            messages=[{"role": "user", "content": prompt}]
        )
        text = resp.choices[0].message.content or ""
        in_tok = resp.usage.prompt_tokens
        out_tok = resp.usage.completion_tokens
        details = getattr(resp.usage, "completion_tokens_details", None)
        reasoning_tok = (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
        finish = resp.choices[0].finish_reason or ""

    elif provider == "google":
        level = "LOW" if "gemini-4" in model_id else "MINIMAL"
        resp = gemini_client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                thinking_config=genai_types.ThinkingConfig(thinking_level=level),
            ),
        )
        text = resp.text or ""
        um = resp.usage_metadata
        in_tok = (um.prompt_token_count or 0) if um else 0
        reasoning_tok = (getattr(um, "thoughts_token_count", 0) or 0) if um else 0
        out_tok = ((um.candidates_token_count or 0) if um else 0) + reasoning_tok
        finish = str(resp.candidates[0].finish_reason) if resp.candidates else ""

    elif provider == "anthropic":
        resp = anthropic_client.messages.create(
            model=model_id,
            max_tokens=4096,
            thinking={"type": "between_tools"},
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        in_tok = resp.usage.input_tokens
        out_tok = resp.usage.output_tokens
        reasoning_tok = -1 if any(block.type == "thinking" for block in resp.content) else 0
        finish = resp.stop_reason or ""

    else:
        raise ValueError(f"Unknown provider: {provider}")

    latency = round(time.perf_counter() - start, 3)
    return text, in_tok, out_tok, reasoning_tok, finish, latency

MAX_RETRIES = 3

def call_with_retry(provider: str, model_id: str, prompt: str):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return call_model(provider, model_id, prompt)
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            print(f"  API error ({e}); retrying in {5 * attempt}s")
            time.sleep(5 * attempt)

def extract_strict(raw_text: str) -> str:
    matches = re.findall(r"Output:[ \t]*([^\n]+)", raw_text, flags=re.IGNORECASE)
    return matches[-1].strip() if matches else ""

def extract_lenient(raw_text: str) -> str:
    markers = list(re.finditer(r"output:", raw_text, flags=re.IGNORECASE))
    if markers:
        text = raw_text[markers[-1].end():]
    else:
        lines = [l for l in raw_text.strip().splitlines() if l.strip()]
        text = lines[-1] if lines else ""

    text = text.lstrip("*_ \t")
    fence_match = re.search(r"```(?:\w+)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        text = re.split(r"\n\s*\n", text.strip(), maxsplit=1)[0]

    return text.strip().strip("`*_").strip()

def normalize_lenient(s: str) -> str:
    s = s.strip().strip('"').strip("'").lower()
    s = re.sub(r"[\r\n,]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(".").strip()
    return s

def evaluate(raw_text: str, ground_truth: str):
    pred_strict = extract_strict(raw_text)
    is_strict = int(pred_strict == ground_truth.strip())

    pred_lenient = extract_lenient(raw_text)
    is_lenient = int(is_strict or normalize_lenient(pred_lenient) == normalize_lenient(ground_truth))

    return pred_strict, is_strict, pred_lenient, is_lenient

def main():
    test_cases = load_test_cases(TEST_CASES_FILE)

    fieldnames = [
        "test_id", "category", "model", "prompt_variant", "trial",
        "expected", "predicted_strict", "is_correct_strict",
        "predicted_lenient", "is_correct_lenient",
        "latency_sec", "input_tokens", "output_tokens", "reasoning_tokens",
        "finish_reason", "error", "raw_response"
    ]

    rows = []
    total_calls = len(test_cases) * len(PROMPT_VARIANTS) * len(MODELS) * TRIALS
    current = 0

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for tc in test_cases:
            for variant in PROMPT_VARIANTS:
                prompt = build_prompt(variant, tc["question"], tc["category"])
                for m in MODELS:
                    for trial in range(1, TRIALS + 1):
                        current += 1
                        print(f"[{current}/{total_calls}] {tc['id']} | {m['name']} | {variant} | trial {trial}")
                        try:
                            raw, in_tok, out_tok, reas_tok, finish, latency = call_with_retry(m["provider"], m["id"], prompt)
                            pred_strict, is_strict, pred_lenient, is_lenient = evaluate(raw, tc["ground_truth"])
                            error = 0
                        except Exception as e:
                            raw, in_tok, out_tok, reas_tok, finish, latency = f"ERROR: {e}", 0, 0, 0, "", 0.0
                            pred_strict, is_strict, pred_lenient, is_lenient = "ERROR", 0, "ERROR", 0
                            error = 1

                        row = {
                            "test_id": tc["id"],
                            "category": tc["category"],
                            "model": m["name"],
                            "prompt_variant": variant,
                            "trial": trial,
                            "expected": tc["ground_truth"],
                            "predicted_strict": pred_strict,
                            "is_correct_strict": is_strict,
                            "predicted_lenient": pred_lenient,
                            "is_correct_lenient": is_lenient,
                            "latency_sec": latency,
                            "input_tokens": in_tok,
                            "output_tokens": out_tok,
                            "reasoning_tokens": reas_tok,
                            "finish_reason": finish,
                            "error": error,
                            "raw_response": raw,
                        }
                        writer.writerow(row)
                        f.flush()
                        rows.append(row)

    import pandas as pd
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    df = pd.DataFrame(rows)
    n_errors = int(df["error"].sum())
    if n_errors:
        print(f"\n{n_errors} calls failed after {MAX_RETRIES} attempts and are excluded from the tables below.")
    df = df[df["error"] == 0]

    for col, label in [("is_correct_strict", "Strict"), ("is_correct_lenient", "Lenient")]:
        summary = df.pivot_table(
            index="model",
            columns="prompt_variant",
            values=col,
            aggfunc="mean"
        ) * 100
        print(f"\n=== {label} Accuracy (%) by Model and Prompt Variant ===")
        print(summary.round(1))
    print(f"\nFull results saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()