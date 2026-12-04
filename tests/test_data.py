import numpy as np
import pytest

from bpcuff import data as D


def test_subjects_and_segments_counts():
    subs = D.load_subjects()
    segs = D.load_segments()
    assert len(subs) == 219
    assert len(segs) == 657
    # Every segment's subject must exist in the label table.
    assert all(sid in subs for sid, _, _ in segs)


def test_signal_length_and_values():
    segs = D.load_segments()
    sid, seg, sig = segs[0]
    # Base segment length is 2100 samples at 1000 Hz (~2.1 s); a couple of
    # records are double-length. The loader resamples in the CNN path.
    assert len(sig) in (2100, 4200)
    assert np.isfinite(sig).all()


def test_bp_ranges_physiological():
    subs = D.load_subjects()
    sbp = np.array([s.sbp for s in subs.values()])
    dbp = np.array([s.dbp for s in subs.values()])
    assert sbp.min() >= 70 and sbp.max() <= 200
    assert dbp.min() >= 40 and dbp.max() <= 120
    assert (sbp > dbp).all()


def test_features_are_finite():
    segs = D.load_segments()[:20]
    for _, _, sig in segs:
        f = D.ppg_features(sig)
        for k, v in f.items():
            assert np.isfinite(v), f"{k} not finite"


def test_subjectwise_no_segment_leak():
    # Each subject contributes 3 segments; a subject-wise split must keep all of
    # a subject's segments together. This guards the split invariant.
    segs = D.load_segments()
    from collections import Counter
    per = Counter(sid for sid, _, _ in segs)
    assert set(per.values()) == {3}
