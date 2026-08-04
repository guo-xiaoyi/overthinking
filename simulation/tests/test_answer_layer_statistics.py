from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

from overthinking_sim import (
    CorrectAnswer,
    compute_answer_paths,
    generate_observable_paths,
    load_executable_configuration,
)

FIXTURES = Path(__file__).parent / "fixtures" / "parameters"


def test_predeclared_conditional_answer_family() -> None:
    """Canonical Phase 3 family: K=12, delta_family=1e-6, seed=318602."""

    base = load_executable_configuration(FIXTURES / "interior.yaml")
    replications = 50_000
    horizon = 4
    base = replace(
        base,
        runtime=replace(base.runtime, replications=replications, horizon=horizon),
    )
    latent = np.zeros((replications, horizon), dtype=np.uint8)
    child_sequences = np.random.SeedSequence(318602).spawn(4)
    observables = generate_observable_paths(
        base,
        latent,
        answer_rng=np.random.default_rng(child_sequences[1]),
        productivity_rng=np.random.default_rng(child_sequences[2]),
        content_rng=np.random.default_rng(child_sequences[3]),
    )

    family_size = 12
    delta_family = 1e-6
    delta_i = delta_family / family_size
    evaluated_index = horizon - 1
    productive_count = 1
    minimum_count = 5_000

    for leakage in (0.0, 1.0):
        configuration = replace(base, model=replace(base.model, leakage=leakage))
        answers = compute_answer_paths(configuration, observables)
        for correct_answer in (CorrectAnswer.A, CorrectAnswer.B):
            mask = (observables.correct_answers == correct_answer) & (
                answers.productive_counts[:, evaluated_index] == productive_count
            )
            samples = answers.accumulators[mask, evaluated_index]
            count = samples.size
            metadata = (
                f"K={family_size}, delta_family={delta_family}, delta_i={delta_i}, "
                f"seed=318602, spawn_keys=(1,2,3), step={horizon}, alpha={leakage}, "
                f"answer={correct_answer.name}, N={productive_count}, n={count}"
            )
            assert count >= minimum_count, metadata

            sign = 1.0 if correct_answer == CorrectAnswer.A else -1.0
            target_mean = base.model.signal_mean * sign * productive_count
            variance_multiplier = productive_count + leakage**2 * (horizon - productive_count)
            target_variance = base.model.signal_std**2 * variance_multiplier
            mean_radius = float(np.sqrt(target_variance / count) * norm.ppf(1.0 - delta_i / 2.0))
            estimate_mean = float(np.mean(samples))
            assert abs(estimate_mean - target_mean) <= mean_radius, (
                f"{metadata}, mean_target={target_mean}, mean_estimate={estimate_mean}, "
                f"mean_radius={mean_radius}"
            )

            variance_statistic = (count - 1) * float(np.var(samples, ddof=1)) / target_variance
            variance_interval = chi2.ppf([delta_i / 2.0, 1.0 - delta_i / 2.0], count - 1)
            assert variance_interval[0] <= variance_statistic <= variance_interval[1], (
                f"{metadata}, variance_target={target_variance}, "
                f"variance_statistic={variance_statistic}, interval={variance_interval}"
            )

            accuracy_target = float(answers.conditional_accuracy_targets[mask, evaluated_index][0])
            accuracy_estimate = float(np.mean(answers.is_correct[mask, evaluated_index]))
            accuracy_radius = float(np.sqrt(np.log(2.0 / delta_i) / (2.0 * count)))
            assert abs(accuracy_estimate - accuracy_target) <= accuracy_radius, (
                f"{metadata}, accuracy_target={accuracy_target}, "
                f"accuracy_estimate={accuracy_estimate}, radius={accuracy_radius}"
            )
