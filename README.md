# bp-cuffless-bench

A **subject-wise** benchmark of cuffless blood pressure from a finger pulse on the
public PPG-BP dataset, reported against the AAMI and BHS standards, which isolates the
one factor most papers hide.

Most cuffless-BP results cheat by splitting data so the model sees the same person in
training and testing. Split by subject instead and the raw error is **18 mmHg**, far
from usable. **One calibration reading per person** brings it to **5.5 mmHg**, which
passes AAMI. The benchmark makes that gap explicit, so any method can be scored against
it directly. Research benchmark, not a medical device.

Raw SBP error 17.9 mmHg fails AAMI; one calibration point brings it to 5.5, which passes, isolating the one factor most papers hide.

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

PPG-BP Database (Liang et al., 2018), figshare record 5459299, CC BY 4.0. 219
subjects, 657 segments, each with a reference SBP/DBP and demographics. Downloaded
with an MD5 check. The raw waveforms are **not** redistributed here; run the
download script. The derived pulse-shape features (one row per segment, no raw
signal) are on the Hub at
[0yuv/ppg-bp-features](https://huggingface.co/datasets/0yuv/ppg-bp-features), so the
benchmark reproduces without the raw download.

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

## Related work

Cuffless BP from PPG is a large literature (El-Hajj and Kyriacou 2021), and
single-point calibration is standard. The contribution is a clean, subject-wise,
standards-reported benchmark that makes the calibration gap explicit.

## The calibration gap is the result

Many papers estimate blood pressure from a finger pulse. Most quietly cheat, splitting
data so the model sees the same person in training and testing. A model that has seen
your heart predicts your pressure well and fails on a stranger.

This splits by subject: train on some people, test on people never seen. The raw
estimate is off by about **18 mmHg**, not good enough for anything. With **one
calibration reading per person** the error drops to about **5.5 mmHg**, which passes
the AAMI threshold. So calibration, not the model, does most of the work, and a paper
showing only the calibrated number is hiding the hard part. This one reports both, which
is what makes the benchmark usable for comparing real methods.

## Scope

One dataset, 219 seated subjects, not ambulatory. Calibration removes a per-subject
constant; it does not correct slope or drift. Research use only, not a medical device.
