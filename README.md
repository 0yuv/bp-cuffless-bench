# bp-cuffless-bench

A reproducible, **subject-wise** benchmark of cuffless blood-pressure estimation
from photoplethysmography (PPG) on the public PPG-BP dataset, reported against
the AAMI and BHS standards, including the calibration gap that dominates the
error.

This is a research benchmark. It is not a medical device.

## The finding

Uncalibrated, both models fail AAMI and grade D on BHS. With **one calibration
point per subject**, SBP MAE falls from 17.9 to 5.5 mmHg and DBP from 9.6 to 3.0
mmHg, both then meet the AAMI criterion. Calibration, not the model, carries the
signal.

| Model / setting | SBP MAE | DBP MAE | AAMI |
|---|---|---|---|
| Physics features, uncalibrated | 17.93 | 9.60 | FAIL |
| 1D-CNN, uncalibrated | 16.42 | 9.44 | FAIL |
| Physics features, calibrated | **5.52** | **2.99** | PASS |

(Pooled over 5 subject-wise folds, 657 segments, 219 subjects.)

## Why subject-wise

`GroupKFold` by subject: no segment from a test subject is seen in training. A
random split leaks each subject's BP across folds and inflates the result. This is
the detail that separates a real benchmark from a leaky one.

## Data

PPG-BP Database (Liang et al., 2018), figshare record 5459299. 219 subjects,
657 segments, each with a reference SBP/DBP and demographics. Downloaded with an
MD5 check. The raw data is **not** redistributed here; run the download script.

## Reproduce

```
pip install -r requirements.txt
python scripts/download.py            # fetch + verify the dataset
PYTHONPATH=src python -m bpcuff.data  # audit
PYTHONPATH=src python -m bpcuff.eval  # physics-feature benchmark
pytest -q                             # 5 tests
```

## Layout

```
src/bpcuff/data.py   loader + pulse-shape features
src/bpcuff/eval.py   subject-wise CV, AAMI/BHS verdict, calibration gap
src/bpcuff/cnn.py    small 1D-CNN on the raw segment
tests/test_data.py   data invariants and split check
```

## Prior art and what is not new

Cuffless BP from PPG is a large literature; single-point calibration is standard.
The contribution here is a clean, subject-wise, standards-reported benchmark with
the calibration gap made explicit, not a new model.

## Why this matters, in plain terms

Many papers claim to estimate blood pressure from a finger pulse sensor. Most of
them are quietly cheating, because they split their data in a way that lets the
model see the same person during training and testing. A model that has already
seen your heart will predict your pressure well, and fail on a stranger.

This project does the split honestly. It trains on some people and tests on people
it has never seen. The result is unglamorous and useful: the raw estimate is off by
about 18 mmHg, which is not good enough for anything. With a single calibration
reading per person, the error drops to about 5.5 mmHg, which passes the standard
threshold.

The takeaway is that calibration, not the model, does most of the work. Any paper
showing only the calibrated number is hiding the hard part. This one shows both.

What it does not do: it uses one dataset of seated volunteers, so it says nothing
about walking around or exercising, and it is not a medical device.

## Limits

- One dataset, 219 seated subjects. Not ambulatory.
- Calibration removes a per-subject constant; it does not correct slope or drift.
- Research use only. Not for clinical or diagnostic use.
