"""Fit per-measurement scale & offset from tailor ground truth and write app/calibration_profile.json."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUTPUT_PATH = Path("app/calibration_profile.json")


def load_rows(csv_path: Path) -> dict[str, list[tuple[str, float, float]]]:
    grouped: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["measurement"].strip()
            subject = row["subject_id"].strip()
            ai_val = float(row["ai_cm"])
            tailor_val = float(row["tailor_cm"])
            grouped[name].append((subject, ai_val, tailor_val))
    return grouped


def fit_calibration(csv_path: Path) -> None:
    grouped = load_rows(csv_path)
    if not grouped:
        raise SystemExit("No rows found in CSV.")

    profile: dict[str, dict[str, float]] = {}
    print(f"\n{'Measurement':<26} {'N':>3} {'Raw MAE':>9} {'Cal MAE':>9} {'Scale':>7} {'Offset':>8}")
    print("-" * 68)

    for name, entries in sorted(grouped.items()):
        subjects = sorted({s for s, _, _ in entries})
        split_idx = max(1, int(len(subjects) * 0.7))
        train_subs = set(subjects[:split_idx]) if len(subjects) >= 5 else set(subjects)
        test_subs = set(subjects[split_idx:]) if len(subjects) >= 5 else set(subjects)

        train_ai = np.array([a for s, a, _ in entries if s in train_subs], dtype=float)
        train_ref = np.array([r for s, _, r in entries if s in train_subs], dtype=float)
        test_ai = np.array([a for s, a, _ in entries if s in test_subs], dtype=float)
        test_ref = np.array([r for s, _, r in entries if s in test_subs], dtype=float)

        if len(train_ai) >= 10 and np.std(train_ai) > 0.5:
            slope, intercept = np.polyfit(train_ai, train_ref, 1)
            scale = float(np.clip(slope, 0.85, 1.15))
            offset = float(np.mean(train_ref - scale * train_ai))
        else:
            # With fewer than 10 subjects, use pure bias offset to avoid overfitting.
            scale = 1.0
            offset = float(np.mean(train_ref - train_ai))

        raw_mae = float(np.mean(np.abs(test_ai - test_ref)))
        cal_mae = float(np.mean(np.abs((test_ai * scale + offset) - test_ref)))

        profile[name] = {"scale": round(scale, 4), "offset_cm": round(offset, 2)}
        print(f"{name:<26} {len(entries):>3} {raw_mae:>8.2f}cm {cal_mae:>8.2f}cm {scale:>7.3f} {offset:>+7.2f}")

    OUTPUT_PATH.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved calibration profile to {OUTPUT_PATH}")
    if len(subjects) < 10:
        print("Note: Fewer than 10 subjects detected — using offset-only mode. Collect 50+ subjects for full showroom calibration.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/calibrate_tailor_data.py <path-to-csv>")
    fit_calibration(Path(sys.argv[1]))