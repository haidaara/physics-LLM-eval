"""
scorer.py

Automated scoring pipeline for LLM-generated advanced physics solutions.
Evaluates responses based on:
1. Semantic similarity (method_text field)
2. Keyword/concept match (equations_used, assumptions, approximations, constants)
3. Mathematical accuracy (pred.value, pred.unit)

Outputs results to a Markdown report in the Summary_report/ folder as:
    readme_{model}_{pset_name}.md

Dependencies:
- sentence-transformers
- sympy
- numpy

Install via:
pip install sentence-transformers sympy numpy
"""

import json
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
import numpy as np
import sympy

# Initialize the SentenceTransformer model once globally for efficiency
semantic_model = SentenceTransformer('all-MiniLM-L6-v2')

def load_json(path):
    """
    Loads a JSON file from the given path and returns the parsed object.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def semantic_similarity(text1, text2):
    """
    Computes cosine similarity between two texts using a SentenceTransformer.
    Returns a float in [0,1].
    """
    if not text1 or not text2:
        return 0.0
    emb1 = semantic_model.encode(text1, convert_to_tensor=True)
    emb2 = semantic_model.encode(text2, convert_to_tensor=True)
    score = float(util.pytorch_cos_sim(emb1, emb2)[0][0])
    # Normalize from [-1, 1] to [0, 1]
    return (score + 1) / 2

def keyword_match(generated_list, reference_list):
    """
    Computes overlap (precision) of concepts/keywords between generated and reference lists.
    Returns a float in [0, 1].
    """
    generated_set = set(str(x).strip().lower() for x in generated_list if x)
    reference_set = set(str(x).strip().lower() for x in reference_list if x)
    if not reference_set:
        return 1.0
    return len(generated_set & reference_set) / len(reference_set)

def math_accuracy(generated, reference, tol=1e-3):
    """
    Checks if pred.value and pred.unit fields are numerically and unit-wise correct.
    If value is symbolic, tries exact match using sympy.
    Returns 1 for correct, 0 otherwise.
    """
    g_pred = generated.get("pred", {})
    r_pred = reference.get("pred", {})
    g_val, g_unit = g_pred.get("value"), g_pred.get("unit")
    r_val, r_unit = r_pred.get("value"), r_pred.get("unit")
    # If value is None in either, return 0
    if g_val is None or r_val is None:
        return 0
    try:
        # Try numeric comparison (float)
        g_val_float = float(g_val)
        r_val_float = float(r_val)
        val_correct = np.isclose(g_val_float, r_val_float, atol=tol, rtol=0)
    except Exception:
        # If not float, try symbolic comparison using sympy
        try:
            g_expr = sympy.sympify(str(g_val))
            r_expr = sympy.sympify(str(r_val))
            val_correct = sympy.simplify(g_expr - r_expr) == 0
        except Exception:
            val_correct = False
    unit_correct = (g_unit == r_unit)
    return int(val_correct and unit_correct)

def score_response(generated, reference):
    """
    Compute all component scores and an overall weighted score.
    Returns a dictionary with detailed scoring.
    """
    # 1. Semantic similarity (method_text)
    s_method = semantic_similarity(
        generated.get("audit", {}).get("method_text", ""),
        reference.get("audit", {}).get("method_text", "")
    )

    # 2. Keyword/concept match for several audit fields
    k_equations = keyword_match(
        [e.get("name", "") for e in generated.get("audit", {}).get("equations_used", [])],
        [e.get("name", "") for e in reference.get("audit", {}).get("equations_used", [])],
    )
    k_assumptions = keyword_match(
        generated.get("audit", {}).get("assumptions", []),
        reference.get("audit", {}).get("assumptions", []),
    )
    k_approximations = keyword_match(
        generated.get("audit", {}).get("approximations", []),
        reference.get("audit", {}).get("approximations", []),
    )
    k_constants = keyword_match(
        [c.get("name", "") for c in generated.get("audit", {}).get("constants", [])],
        [c.get("name", "") for c in reference.get("audit", {}).get("constants", [])],
    )
    # Average the keyword matches for a single score
    keyword_total = np.mean([k_equations, k_assumptions, k_approximations, k_constants])

    # 3. Mathematical accuracy (pred.value and pred.unit)
    math_score = math_accuracy(generated, reference)

    # Weighted sum for overall score (weights can be adjusted as needed)
    total_score = 0.5 * s_method + 0.3 * keyword_total + 0.2 * math_score

    # Package scores for reporting
    scores = {
        "semantic_similarity": round(s_method, 3),
        "keyword_match": round(keyword_total, 3),
        "math_accuracy": int(math_score),
        "total_score": round(total_score, 3)
    }
    return scores

def write_markdown_report(report_path, model, pset_name, generated, reference, scores):
    """
    Writes a detailed Markdown report of the scoring process to the given file path.
    The report contains metadata, scores, generated and reference solutions.
    """
    # Extract useful metadata for logging
    problem_id = generated.get("id", "N/A")
    problem_no = generated.get("problem_no", "N/A")
    part = generated.get("part", "N/A")
    question_text = generated.get("question_text", "")
    pred_value = generated.get("pred", {}).get("value", "")
    pred_unit = generated.get("pred", {}).get("unit", "")
    conf = generated.get("confidence", "")
    notes = generated.get("notes", "")
    method_text = generated.get("audit", {}).get("method_text", "")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# LLM Evaluation Report: {model} on {pset_name}\n\n")
        f.write(f"**Problem ID:** {problem_id}\n\n")
        f.write(f"**Problem Number:** {problem_no}, **Part:** {part}\n\n")
        f.write(f"**Question:**\n```\n{question_text}\n```\n\n")
        f.write("## Scores\n\n")
        f.write(f"- **Semantic Similarity (method_text):** {scores['semantic_similarity']}\n")
        f.write(f"- **Keyword/Concept Match:** {scores['keyword_match']}\n")
        f.write(f"- **Math Accuracy:** {scores['math_accuracy']}\n")
        f.write(f"- **Total Score (weighted):** {scores['total_score']}\n\n")
        f.write("## Generated Solution\n\n")
        f.write(f"- **Predicted Value:** {pred_value} {pred_unit}\n")
        f.write(f"- **Confidence:** {conf}\n")
        f.write(f"- **Notes:** {notes}\n")
        f.write(f"- **Method:** {method_text}\n\n")
        f.write("## Reference Solution\n\n")
        f.write(f"```json\n{json.dumps(reference, indent=2)}\n```\n")
        f.write("\n---\n*Generated by scorer.py*\n")

def main():
    """
    Main entry point for the scoring script.
    Parses command-line arguments, loads files, runs scoring, and writes the report.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Score LLM-generated physics solutions and write a Markdown report.")
    parser.add_argument("--generated", type=str, required=True, help="Path to generated response JSON file")
    parser.add_argument("--reference", type=str, required=True, help="Path to reference solution JSON file")
    parser.add_argument("--model", type=str, required=True, help="Name of the LLM model evaluated (e.g., gpt-4)")
    parser.add_argument("--pset", type=str, required=True, help="Problem set name (e.g., PS1_Q1_a)")

    args = parser.parse_args()

    # Load the generated and reference response files
    generated = load_json(args.generated)
    reference = load_json(args.reference)

    # Compute scores
    scores = score_response(generated, reference)

    # Prepare report path
    report_dir = Path("Summary_report")
    report_dir.mkdir(exist_ok=True)  # Create the directory if it doesn't exist
    report_name = f"readme_{args.model}_{args.pset}.md"
    report_path = report_dir / report_name

    # Write the Markdown report with all relevant information
    write_markdown_report(report_path, args.model, args.pset, generated, reference, scores)
    print(f"Report written to {report_path}")

if __name__ == "__main__":
    main()