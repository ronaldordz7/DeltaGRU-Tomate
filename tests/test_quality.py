"""Clasificador de la calidad actual: decisión con abstención, CV agrupada y curva de cobertura."""

import numpy as np

from tomate.quality import REVIEW, cv_probabilities, decide, selective_curve


def test_decide_abstains_between_thresholds():
    assert decide([0.9, 0.1, 0.55, 0.7, 0.3], ["optima", "usar_pronto"], 0.7) == \
        ["usar_pronto", "optima", REVIEW, "usar_pronto", "optima"]


def test_cv_probabilities_are_out_of_fold_by_tomato():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 3)
    y = np.repeat(rng.integers(0, 2, 40), 3)
    X = rng.normal(size=(120, 5)) + y[:, None] * 2.0  # señal clara
    prob = cv_probabilities(X, y, groups, C=1.0, folds=5, reps=2)
    assert prob.shape == (2, 120) and ((prob.mean(0) >= 0.5) == y).mean() > 0.9
    # sin señal, la probabilidad fuera de pliegue no acierta más que el azar
    noise = cv_probabilities(rng.normal(size=(120, 5)), y, groups, C=1.0, folds=5, reps=2).mean(0)
    assert ((noise >= 0.5) == y).mean() < 0.75


def test_selective_curve_coverage_falls_and_accuracy_rises():
    y = np.array([1, 1, 0, 0, 1, 0])
    prob = np.array([0.95, 0.6, 0.05, 0.45, 0.4, 0.55])
    c = selective_curve(y, prob, thresholds=[0.5, 0.9])
    assert c["cobertura"].tolist() == [1.0, 2 / 6] and c["acierto"].iloc[1] == 1.0
