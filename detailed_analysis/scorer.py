#!/usr/bin/env python3
"""
scorer.py  

Design goals:
- Two task types:
    * numeric: check value against gold with abs/rel tolerance + strict unit match
    * text:    enforce must_include / banned across all string fields

Assumptions:
- Gold file is a JSON array (or JSONL fallback) of entries:
    {
      "id": "PS1_Q1_a",
      "gold": {
        "type": "numeric",
        "value": 1.25,
        "unit": "m",
        "tol_abs": 0.05,      # optional (0 means disabled)
        "tol_rel": 0.02       # optional (0 means disabled)
      }
    }
  or
    {
      "id": "PS1_Q2_b",
      "gold": {
        "type": "text",
        "must_include": ["Gauss's law"],
        "banned": ["nonsense"]
      }
    }

Output:
- CSV and JSON report, one row per question:
  id, present, schema, passed, type, reason, detail_json
"""

import argparse, json, math, os, sys, csv, re
from typing import Any, Dict, List, Tuple, Optional


from pathlib import Path as _P


SCRIPT_DIR   = _P(__file__).resolve().parent
DEFAULT_GOLD  = SCRIPT_DIR / "problems_solution" / "PS1_gold.json"
DEFAULT_PREDS = SCRIPT_DIR / "problems_solution" / "preds"
DEFAULT_OUT   = SCRIPT_DIR / "score_simple_out"
# --------------------------------------------


# ---------- basic I/O ----------

def load_gold(path: str) -> Dict[str, Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Gold not found: {path}")
    raw = p.read_text(encoding="utf-8").strip()
    items: List[Dict[str, Any]] = []
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = [data]
    except Exception:
        # JSONL fallback
        try:
            items = [json.loads(line) for line in raw.splitlines() if line.strip()]
        except Exception:
            # Concatenated objects fallback:  }\n{  ->  },{  and wrap in []
            s = re.sub(r'}\s*\n+\s*{', '},{', raw)
            try:
                items = json.loads('[' + s + ']')
            except Exception:
                raise ValueError('Gold file is not valid JSON array/JSONL/concatenated JSON objects.')
    out = {}
    for it in items:
        if isinstance(it, dict) and "id" in it:
            out[it["id"]] = it
    return out

def load_predictions(pred_dir: str) -> Dict[str, Dict[str, Any]]:
    out = {}
    for p in Path(pred_dir).glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                data = data[0]
            if isinstance(data, dict) and "id" in data:
                out[data["id"]] = data
        except Exception:
            # ignore unreadable files
            pass
    return out

# ---------- helpers ----------

def flatten_strings(x: Any) -> str:
    acc: List[str] = []
    def walk(v):
        if isinstance(v, str):
            acc.append(v)
        elif isinstance(v, dict):
            for vv in v.values(): walk(vv)
        elif isinstance(v, list):
            for vv in v: walk(vv)
    walk(x)
    return " ".join(acc)

def extract_value_unit(obj: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
    v = None
    u = None
    if isinstance(obj, dict):
        if isinstance(obj.get("pred"), dict):
            v = obj["pred"].get("value", None)
            u = obj["pred"].get("unit", None)
        if v is None and "value" in obj:
            v = obj.get("value", None)
        if u is None and "unit" in obj:
            u = obj.get("unit", None)
    try:
        v = float(v) if v is not None else None
    except Exception:
        v = None
    if u is not None and not isinstance(u, str):
        u = None
    return v, u

# ---------- scoring ----------

def score_text(pred_obj: Any, spec: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
    """Return (passed, detail_dict, reason)."""
    content = flatten_strings(pred_obj) if not isinstance(pred_obj, str) else pred_obj
    must = spec.get("must_include", []) or []
    banned = spec.get("banned", []) or []
    missing = [m for m in must if m not in content]
    present_b = [b for b in banned if b in content]
    passed = (len(missing) == 0) and (len(present_b) == 0)
    reason = "ok" if passed else ("missing_must" if missing else "banned_present")
    detail = {"missing_must": missing, "present_banned": present_b, "content_len": len(content)}
    return passed, detail, reason

def score_numeric(pred_obj: Dict[str, Any], spec: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str, bool]:
    """Return (passed, detail_dict, reason, schema_ok)."""
    v_pred, u_pred = extract_value_unit(pred_obj)
    v_gold = float(spec.get("value"))
    u_gold = spec.get("unit", None)
    tol_abs = float(spec.get("tol_abs", 0.0))
    tol_rel = float(spec.get("tol_rel", 0.0))

    # minimal schema check
    schema_ok = (v_pred is not None)
    if not schema_ok:
        return False, {"error": "prediction missing numeric value"}, "bad_schema", False

    unit_ok = ( (u_gold or "") == (u_pred or "") )  # strict, simple
    err_abs = abs(v_pred - v_gold)
    within_abs = (tol_abs > 0 and err_abs <= tol_abs)
    if v_gold == 0.0:
        err_rel = math.inf if v_pred != 0 else 0.0
        within_rel = (tol_rel > 0 and err_rel <= tol_rel)
    else:
        err_rel = err_abs / abs(v_gold)
        within_rel = (tol_rel > 0 and err_rel <= tol_rel)

    passed = unit_ok and (within_abs or within_rel)
    reason = "ok" if passed else ("unit_mismatch" if not unit_ok else "out_of_tolerance")
    detail = {
        "v_pred": v_pred, "u_pred": u_pred,
        "v_gold": v_gold, "u_gold": u_gold,
        "err_abs": err_abs, "err_rel": (None if err_rel == math.inf else err_rel),
        "within_abs": within_abs, "within_rel": within_rel
    }
    return passed, detail, reason, True

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description="Simple scorer: numeric + text tasks.")
    ap.add_argument("--gold",  default=str(DEFAULT_GOLD),  help="Path to gold JSON")
    ap.add_argument("--preds", default=str(DEFAULT_PREDS), help="Directory with prediction JSONs")
    ap.add_argument("--out",   default=str(DEFAULT_OUT),   help="Output folder")

    args = ap.parse_args()

    gold = load_gold(args.gold)
    preds = load_predictions(args.preds)

    rows: List[Dict[str, Any]] = []
    for qid, entry in gold.items():
        g = entry.get("gold", {})
        gtype = g.get("type")
        pred_obj = preds.get(qid)
        present = pred_obj is not None
        passed = False
        reason = "no_prediction"
        schema_ok = True
        detail = {}

        if not present:
            rows.append({
                "id": qid, "type": gtype, "present": False,
                "schema_ok": False, "passed": False, "reason": reason,
                "detail_json": json.dumps(detail, ensure_ascii=False)
            })
            continue

        if gtype == "text":
            passed, detail, reason = score_text(pred_obj, g)
        elif gtype == "numeric":
            passed, detail, reason, schema_ok = score_numeric(pred_obj, g)
        else:
            reason = "unknown_gold_type"

        rows.append({
            "id": qid, "type": gtype, "present": True,
            "schema_ok": schema_ok, "passed": passed, "reason": reason,
            "detail_json": json.dumps(detail, ensure_ascii=False)
        })

    # write outputs
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "score_report.csv"
    json_path = out_dir / "score_report.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id","type","present","schema_ok","passed","reason","detail_json"])
        w.writeheader()
        for r in rows: w.writerow(r)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("Wrote:", csv_path)
    print("Wrote:", json_path)

if __name__ == "__main__":
    main()
