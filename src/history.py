"""Persistent experiment history stored as a single JSON file."""

import json
import os
from pathlib import Path

import pandas as pd


def load_history(path):
    """Return (entries, warning). A damaged file is set aside, not lost."""
    path = Path(path)
    if not path.exists():
        return [], None
    try:
        with path.open("r", encoding="utf-8") as f:
            entries = json.load(f)
        if not isinstance(entries, list):
            raise ValueError("unexpected format")
        return entries, None
    except (OSError, ValueError) as exc:
        backup = path.with_suffix(".corrupt.json")
        try:
            os.replace(path, backup)
            note = f" It was moved to {backup.name}."
        except OSError:
            note = ""
        return [], f"The history file could not be read ({exc}).{note}"


def save_history(path, entries):
    """Write atomically so an interrupted save never truncates the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(entries, f, indent=1)
    os.replace(tmp, path)


def summary_frame(entries):
    """One row per experiment, newest first."""
    rows = []
    for e in reversed(entries):
        c, q = e["config"], e["qaoa"]
        rows.append({
            "Time": pd.Timestamp(e["timestamp"]).tz_convert(None),
            "ID": e["id"],
            "Qubits": e["num_qubits"],
            "k": c["num_selected"],
            "λ": c["risk_aversion"],
            "Penalty": c["penalty"],
            "Layers p": c["reps"],
            "Shots": c["shots"],
            "Max iter": c["maxiter"],
            "Optimizer": c["optimizer"],
            "Seed": c["seed"],
            "Valid": q["feasible"],
            "Optimal": q["matches_optimum"],
            "Rank": q["rank"],
            "Gap": q.get("normalized_gap"),
            "P(optimal)": q["prob_optimal"],
            "P(valid)": q["prob_feasible"],
            "Evaluations": q["evaluations"],
            "Runtime (s)": q["runtime_s"],
            "Data": f"{e['data']['start']} → {e['data']['end']}",
        })
    return pd.DataFrame(rows)
