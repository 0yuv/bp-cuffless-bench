"""Load the PPG-BP dataset and build per-segment feature records.

Dataset: PPG-BP Database (Liang et al., 2018), figshare 5459299.
219 subjects x 3 segments = 657 single-channel PPG records, each with a
reference systolic/diastolic BP and subject demographics (age, sex, weight,
height, heart rate).

Layout:
  data/Data File/PPG-BP dataset.xlsx   one row per subject
  data/Data File/0_subject/<id>_<seg>.txt   one signal per line, 1000 samples

The raw data is NOT redistributed in this repo. This module reads it locally.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "Data File"


@dataclass
class Subject:
    subject_id: int
    sex: str
    age: int
    height: float
    weight: float
    sbp: float
    dbp: float
    heart_rate: float
    bmi: float


def load_subjects() -> dict[int, Subject]:
    import openpyxl

    wb = openpyxl.load_workbook(DATA / "PPG-BP dataset.xlsx", read_only=True)
    sh = wb.active
    rows = list(sh.iter_rows(values_only=True))
    out: dict[int, Subject] = {}
    for r in rows[2:]:
        if r[0] is None or r[1] is None:
            continue
        out[int(r[1])] = Subject(
            subject_id=int(r[1]),
            sex=str(r[2] or ""),
            age=int(r[3] or 0),
            height=float(r[4] or 0),
            weight=float(r[5] or 0),
            sbp=float(r[6]),
            dbp=float(r[7]),
            heart_rate=float(r[8] or 0),
            bmi=float(r[9] or 0),
        )
    return out


def load_segments() -> list[tuple[int, int, np.ndarray]]:
    """Return (subject_id, segment_index, signal) for every record."""
    out = []
    for path in sorted(glob.glob(str(DATA / "0_subject" / "*.txt"))):
        m = re.match(r"(\d+)_(\d+)\.txt", os.path.basename(path))
        if not m:
            continue
        sid, seg = int(m.group(1)), int(m.group(2))
        vals = np.loadtxt(path, dtype=float, ndmin=1)
        out.append((sid, seg, vals))
    return out


def build_records() -> list[dict]:
    """One record per segment with features + labels + subject id."""
    subjects = load_subjects()
    records = []
    for sid, seg, sig in load_segments():
        if sid not in subjects:
            continue
        s = subjects[sid]
        feats = ppg_features(sig)
        records.append({
            "subject_id": sid,
            "segment": seg,
            "sbp": s.sbp,
            "dbp": s.dbp,
            "age": s.age,
            "sex": 1 if s.sex.lower().startswith("m") else 0,
            "bmi": s.bmi,
            "heart_rate": s.heart_rate,
            **feats,
        })
    return records


def ppg_features(sig: np.ndarray) -> dict:
    """Interpretable pulse-shape features from one PPG segment.

    These mirror the Windkessel-derived quantities: rise time, reflection
    index, pulse-area ratio, and the systolic upstroke slope.
    """
    x = np.asarray(sig, dtype=float)
    # Detrend and normalise amplitude to be scale-free.
    x = x - np.mean(x)
    rng = (x.max() - x.min()) or 1.0
    x = x / rng

    # Peak (systolic) and trough (diastolic) of the segment.
    i_max = int(np.argmax(x))
    i_min = int(np.argmin(x))
    pp = x[i_max] - x[i_min]

    # Beat period estimate via autocorrelation of the detrended signal.
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac[: len(x) // 10] = 0  # ignore the zero-lag ridge
    beat = int(np.argmax(ac)) if len(ac) else len(x)
    beat = max(beat, 10)

    rise_time = i_max / beat if beat else 0.0
    area = float(np.trapezoid(x - x[i_min], dx=1.0))
    area_ratio = area / (pp * len(x) + 1e-9)

    # Upstroke slope (max positive first difference).
    d = np.diff(x)
    upstroke = float(np.max(d)) if d.size else 0.0

    # Reflection index: second peak in the first part of a beat.
    first = x[:beat] if beat <= len(x) else x
    if len(first) > 6:
        d2 = np.gradient(np.gradient(first))
        idx = int(np.argmax(d2))
        refl = float((first[idx] - x[i_min]) / (pp + 1e-9))
    else:
        refl = 0.0

    return {
        "seg_pp": float(pp),
        "rise_time": float(rise_time),
        "area_ratio": float(area_ratio),
        "upstroke": upstroke,
        "reflection_index": float(refl),
        "beat_period": int(beat),
    }


if __name__ == "__main__":
    subs = load_subjects()
    recs = build_records()
    print(f"subjects: {len(subs)}, segments: {len(recs)}")
    sbp = np.array([r["sbp"] for r in recs])
    dbp = np.array([r["dbp"] for r in recs])
    print(f"SBP {sbp.min():.0f}..{sbp.max():.0f} (mean {sbp.mean():.1f})")
    print(f"DBP {dbp.min():.0f}..{dbp.max():.0f} (mean {dbp.mean():.1f})")
    print("sample record keys:", sorted(recs[0].keys()))
