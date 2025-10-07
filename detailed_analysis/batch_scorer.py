"""
Batch scoring script for physics-llm-eval (v3)

This script:
- Discovers all model-generated response files and reference solution files.
- Parses responses and reference solutions into id-addressable dicts.
- Pairs generated and reference responses by problem id.
- Calls the scorer function on each pair (using the scorer.py module).
- Writes individual Markdown reports per problem/model in Summary_report/.
- Aggregates results for summary reporting.

Directory structure assumed (from project root):
- generated_responses/{model}/responses_{model}.json
- problems_solution/{problem_set}_reference_solution.json
- Summary_report/

Place this script in: detailed_analysis/batch_scorer.py

Requires:
- scorer.py with 'score_response' and 'write_markdown_report' in detailed_analysis/
"""

import os
import json
import re
from pathlib import Path
from typing import Dict, Any, List
from detailed_analysis.scorer import score_response, write_markdown_report

# ---- CONFIGURATION ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATED_RESPONSES_DIR = PROJECT_ROOT / "generated_responses"
PROBLEMS_SOLUTION_DIR = PROJECT_ROOT / "problems_solution"
SUMMARY_REPORT_DIR = PROJECT_ROOT / "Summary_report"
SUMMARY_CSV = SUMMARY_REPORT_DIR / "batch_summary.csv"


def discover_models(generated_dir: Path) -> List[str]:
    """Find all model subdirectories in generated_responses/"""
    return [d.name for d in generated_dir.iterdir() if d.is_dir()]


def discover_generated_files(generated_dir: Path, models: List[str]) -> Dict[str, Path]:
    """Find each model's generated response file."""
    files = {}
    for model in models:
        folder = generated_dir / model
        for fname in os.listdir(folder):
            if fname.startswith("responses_") or fname.startswith("response_"):
                if fname.endswith(".json"):
                    files[model] = folder / fname
                    break
    return files


def discover_reference_files(ref_dir: Path) -> Dict[str, Path]:
    """Find all *_reference_solution.json files. Maps problem set code (e.g. PS1) to file."""
    ref_files = {}
    for fname in os.listdir(ref_dir):
        if fname.endswith("_reference_solution.json"):
            pset = fname.split("_reference_solution.json")[0]
            ref_files[pset] = ref_dir / fname
    return ref_files


def clean_json_string(raw: str) -> str:
    """
    Removes most control characters except for whitespace and printable.
    This is a best-effort approach to avoid JSONDecodeError from invalid control characters.
    """
    # Remove ASCII control characters except for whitespace (\t, \n, \r)
    # \x00-\x1f covers all control chars; keep \t (09), \n (0a), \r (0d)
    cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', raw)
    return cleaned

def parse_generated_responses(path: Path) -> Dict[str, Any]:
    """
    Loads a generated responses json file (array of objects).
    Returns {problem_id: response_dict}
    Attempts to clean invalid control characters before parsing.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    try:
        arr = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[WARN] JSON decode error in {path.name}: {e}. Attempting to clean and reload.")
        cleaned = clean_json_string(raw)
        try:
            arr = json.loads(cleaned)
        except Exception as e2:
            print(f"[ERROR] Failed to load cleaned JSON in {path.name}: {e2}")
            return {}
    return {entry["id"]: entry for entry in arr}
def parse_reference_solutions(path: Path) -> Dict[str, Any]:
    """
    Loads a reference solution file, which is a sequence of JSON objects (not JSONL, not an array).
    Returns {problem_id: reference_dict}
    Attempts to clean and parse each JSON object. Logs only the file name.
    """
    refs = {}
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    # Split on }{ that is not inside quotes (best effort), add missing braces back
    # This works if each object starts on a new line
    raw_objects = []
    buf = ''
    brace_count = 0
    for c in content:
        buf += c
        if c == '{':
            brace_count += 1
        elif c == '}':
            brace_count -= 1
            if brace_count == 0:
                raw_objects.append(buf)
                buf = ''
    for idx, obj_str in enumerate(raw_objects, 1):
        obj_str = obj_str.strip()
        if not obj_str:
            continue
        try:
            entry = json.loads(obj_str)
        except json.JSONDecodeError as e:
            cleaned = clean_json_string(obj_str)
            try:
                entry = json.loads(cleaned)
                print(f"[WARN] Cleaned JSONDecodeError in {path.name} object {idx}: {e}")
            except Exception as e2:
                print(f"[ERROR] Failed to parse object {idx} in {path.name}: {e2}")
                continue
        refs[entry["id"]] = entry
    return refs

def extract_problem_set(problem_id: str) -> str:
    """Extracts the problem set code from a problem id (e.g. PS1 from PS1_Q1_a)"""
    return problem_id.split("_")[0]


def main():
    SUMMARY_REPORT_DIR.mkdir(exist_ok=True)

    # ---- 1. Discovery ----
    print("Discovering models and files...")
    models = discover_models(GENERATED_RESPONSES_DIR)
    print(f"Models found: {models}")
    generated_files = discover_generated_files(GENERATED_RESPONSES_DIR, models)
    # Only print the file names, not full paths
    gen_file_names = {model: path.name for model, path in generated_files.items()}
    print(f"Generated response files: {gen_file_names}")
    reference_files = discover_reference_files(PROBLEMS_SOLUTION_DIR)
    ref_file_names = {pset: path.name for pset, path in reference_files.items()}
    print(f"Reference solution files: {ref_file_names}")

    # ---- 2. Parsing ----
    print("Parsing generated responses...")
    all_generated = {}  # model -> {problem_id: response}
    for model, path in generated_files.items():
        all_generated[model] = parse_generated_responses(path)

    print("Parsing reference solutions...")
    all_references = {}  # pset -> {problem_id: reference}
    for pset, path in reference_files.items():
        all_references[pset] = parse_reference_solutions(path)

    # ---- 3. Pairing and Scoring ----
    print("Pairing responses and reference solutions...")
    summary_rows = [("model", "problem_set", "problem_id", "semantic_similarity", "keyword_match", "math_accuracy", "total_score", "report_path")]
    num_scored = 0
    num_missing = 0

    for model, responses in all_generated.items():
        for problem_id, generated_response in responses.items():
            problem_set = extract_problem_set(problem_id)
            # Find reference
            ref_map = all_references.get(problem_set)
            if ref_map is None:
                print(f"[WARN] No reference solution file for problem set {problem_set} ({problem_id})")
                num_missing += 1
                continue
            reference_solution = ref_map.get(problem_id)
            if reference_solution is None:
                print(f"[WARN] No reference for {problem_id} in {problem_set}_reference_solution.json")
                num_missing += 1
                continue
            # ---- 4. Scoring ----
            scores = score_response(generated_response, reference_solution)
            report_name = f"readme_{model}_{problem_id}.md"
            report_path = SUMMARY_REPORT_DIR / report_name
            # Write markdown report
            write_markdown_report(report_path, model, problem_set, generated_response, reference_solution, scores)
            print(f"Scored {model}/{problem_id} -> {report_path.name}")
            summary_rows.append((
                model, problem_set, problem_id,
                scores["semantic_similarity"],
                scores["keyword_match"],
                scores["math_accuracy"],
                scores["total_score"],
                report_path.name
            ))
            num_scored += 1

    # ---- 5. Optional: Write Summary CSV ----
    if num_scored:
        import csv
        with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerows(summary_rows)
        print(f"Summary CSV written to {SUMMARY_CSV.name}")

    print(f"Processed {num_scored} pairs. {num_missing} missing references or solutions.")

if __name__ == "__main__":
    main()