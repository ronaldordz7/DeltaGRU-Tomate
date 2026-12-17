"""Bootstrap pareado y F1 desde matrices de confusión."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from tomate.stats import _f1_from_cm, bootstrap_delta_f1


def test_f1_from_cm_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        yt, yp = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
        cm = confusion_matrix(yt, yp, labels=[0, 1, 2])
        ref = f1_score(yt, yp, average="macro", labels=[0, 1, 2], zero_division=0)
        assert np.isclose(_f1_from_cm(cm), ref)


def test_bootstrap_detects_better_model():
    rng = np.random.default_rng(0)
    rows = []
    for t in range(30):
        y = rng.integers(0, 3, 5)
        for seed in range(3):
            good = np.where(rng.random(5) < 0.9, y, rng.integers(0, 3, 5))
            bad = np.where(rng.random(5) < 0.5, y, rng.integers(0, 3, 5))
            for mode, pred in (("M1", good), ("M0", bad)):
                for yt, yp in zip(y, pred):
                    rows.append({"model": mode, "seed": seed, "split": "test", "tomate_id": f"T{t}", "y_true": yt, "y_pred": yp})
    res = bootstrap_delta_f1(pd.DataFrame(rows), n_iter=500)
    assert res["delta_f1_macro"] > 0.2
    assert res["supports_h1"]
