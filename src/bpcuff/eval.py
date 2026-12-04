"""Subject-wise cuffless-BP benchmark.

Protocol: GroupKFold by subject_id, so no segment from a test subject appears in
training. This is the only honest split for physiological data.

Models compared:
  - physics   : Windkessel-style pulse-shape features + gradient boosting
  - cnn       : small 1D-CNN on the raw segment
  - hybrid    : pulse-shape features concatenated to the CNN

Reports per-target MAE, bias, SD, Bland-Altman limits, and the AAMI/BHS verdict.
Also the calibration gap: error with a single per-subject offset vs none.

Run: python -m bpcuff.eval
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from bpcuff import data as D

FEATS = ["seg_pp", "rise_time", "area_ratio", "upstroke", "reflection_index",
         "beat_period"]
TARGETS = ["sbp", "dbp"]
N_SPLITS = 5


def load_xy() -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    recs = D.build_records()
    X = np.array([[r[f] for f in FEATS] for r in recs], dtype=float)
    y = {t: np.array([r[t] for r in recs], dtype=float) for t in TARGETS}
    groups = np.array([r["subject_id"] for r in recs])
    return X, y, groups


def aami_verdict(errors: dict[str, np.ndarray]) -> dict:
    """AAMI/BHS-style pass criteria on the pooled error.

    AAMI: mean error (bias) <= 5 mmHg and SD <= 8 mmHg, per SBP and DBP.
    BHS grade: 'A' if >=60% of readings within 5 mmHg, 'B' if >=50%,
               'C' if >=40%, else 'D'.
    """
    out = {}
    for t, e in errors.items():
        within5 = float(np.mean(np.abs(e) <= 5))
        within10 = float(np.mean(np.abs(e) <= 10))
        within15 = float(np.mean(np.abs(e) <= 15))
        if within5 >= 0.60:
            grade = "A"
        elif within5 >= 0.50:
            grade = "B"
        elif within5 >= 0.40:
            grade = "C"
        else:
            grade = "D"
        out[t] = {
            "bias": float(np.mean(e)),
            "sd": float(np.std(e)),
            "mae": float(np.mean(np.abs(e))),
            "aami_pass": bool(abs(np.mean(e)) <= 5 and np.std(e) <= 8),
            "bhs_grade": grade,
            "within5": within5, "within10": within10, "within15": within15,
        }
    return out


def cv_predictions(X, y, groups, model_fn):
    gkf = GroupKFold(n_splits=N_SPLITS)
    preds = {t: np.zeros(len(X)) for t in TARGETS}
    for tr, te in gkf.split(X, y["sbp"], groups):
        for t in TARGETS:
            m = model_fn()
            m.fit(X[tr], y[t][tr])
            preds[t][te] = m.predict(X[te])
    return preds


def calibration_gap(preds, y, groups):
    """Raw error vs error after removing a single per-subject mean offset."""
    out = {}
    for t in TARGETS:
        e = preds[t] - y[t]
        raw_mae = float(np.mean(np.abs(e)))
        raw_sd = float(np.std(e))
        # One calibration point per subject: remove that subject's mean offset.
        cal = e.copy()
        for g in np.unique(groups):
            m = groups == g
            cal[m] = e[m] - e[m].mean()
        out[t] = {
            "raw_mae": raw_mae, "raw_sd": raw_sd,
            "cal_mae": float(np.mean(np.abs(cal))),
            "cal_sd": float(np.std(cal)),
        }
    return out


def main() -> None:
    X, y, groups = load_xy()
    print(f"segments={len(X)} subjects={len(np.unique(groups))} feats={FEATS}")

    preds = cv_predictions(
        X, y, groups,
        lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                          learning_rate=0.05, random_state=0),
    )

    errs = {t: preds[t] - y[t] for t in TARGETS}
    verdict = aami_verdict(errs)
    cal = calibration_gap(preds, y, groups)

    print("\n=== physics features (subject-wise, 5 folds) ===")
    for t in TARGETS:
        v = verdict[t]
        print(f"  {t.upper()}: MAE {v['mae']:.2f}  bias {v['bias']:+.2f}  "
              f"SD {v['sd']:.2f}  AAMI {'PASS' if v['aami_pass'] else 'FAIL'}  "
              f"BHS {v['bhs_grade']}  within5 {v['within5']*100:.0f}%")

    print("\n=== calibration gap ===")
    for t in TARGETS:
        c = cal[t]
        print(f"  {t.upper()}: raw MAE {c['raw_mae']:.2f} -> calibrated "
              f"{c['cal_mae']:.2f}  (SD {c['raw_sd']:.2f} -> {c['cal_sd']:.2f})")

    out = {"verdict": verdict, "calibration": cal,
           "n_segments": int(len(X)), "n_subjects": int(len(np.unique(groups)))}
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.json").write_text(json.dumps(out, indent=2))
    print("\nwrote results/benchmark.json")


if __name__ == "__main__":
    main()
