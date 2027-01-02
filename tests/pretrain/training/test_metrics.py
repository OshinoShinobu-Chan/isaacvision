from dataclasses import replace

import numpy as np
import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.models.worldtoken.actions import CLASSES
from isaacvision.pretrain.training.metrics import action_scores, check_derivative, learning_rate


def test_retained_logit_gradient_requires_the_entire_update_denominator():
    logits = np.full((1, 3, 3), 987.0)
    allowed = np.array([[True, False, True]])
    labels = np.array([[-1, 0, 2]])
    gradient = np.array([[[0, 0, 0], [-0.5, 0, 0.5], [0.5, 0, -0.5]]]) / 27
    assert check_derivative(logits, labels, allowed, gradient, 27) == 0
    with pytest.raises(ValueError, match="denominator"):
        check_derivative(logits, labels, allowed, gradient, 2)
    for row, column in ((0, 0), (1, 1)):
        faulty = gradient.copy()
        faulty[0, row, column] = 1e-10
        with pytest.raises(ValueError, match="masked"):
            check_derivative(logits, labels, allowed, faulty, 27)


@pytest.mark.parametrize("vectors", [list, np.asarray])
def test_actions_count_native_edges_relative_to_observed_history(vectors):
    p = vectors([0, 0, 256, 256, 1, 2, 0])
    keys = vectors([-1, CLASSES[256], CLASSES[256], CLASSES[1], CLASSES[2], 0, 0])
    pred = vectors([1, CLASSES[256], CLASSES[256], 0, CLASSES[1], 0, 0])
    result = action_scores(p, keys, pred)
    assert (result["targets"], result["changes"]) == (6, 4)
    assert (result["waiting"], result["held"], result["switching"]) == (1, 1, 2)
    assert result["changed_correct"] == 2
    assert result["accuracy"] == 4 / 6
    assert result["last_action_accuracy"] == 2 / 6
    assert result["press_f1"] == 0.5
    assert result["release_f1"] == 0.8
    assert action_scores([0], [0], [0])["release_f1"] is None


def test_lr_is_tied_to_training_steps_not_instrumentation_calls():
    settings = load_config(DEFAULT_CONFIG).pretrain
    rates = [learning_rate(settings, i) for i in range(1, 13)]
    assert rates[0] == settings.learning_rate
    assert rates[-1] == pytest.approx(3e-5)
    assert sorted(set(rates), reverse=True) == rates
    assert learning_rate(replace(settings, warmup=0.25), 1) == settings.learning_rate / 3
