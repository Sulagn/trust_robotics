"""
evaluation/metrics.py

Evaluation metrics for TRUST-HRI.

Three metrics:
  1. Decision accuracy    — how often robot chose the right human
  2. Trust variance       — how stable the trust curve is
  3. Adaptation speed     — how quickly trust reaches a threshold
"""

import numpy as np


def compute_accuracy(selected, ground):
    """
    Compare robot's human selection against ground truth each step.

    Args:
        selected: list of human IDs the robot chose each step
        ground:   list of correct human IDs each step

    Returns:
        float: proportion of correct decisions (0.0 to 1.0)

    WHY THIS MATTERS:
    A random selector would score 1/N for N humans.
    With 2 humans → baseline 50%, with 3 humans → baseline 33%.
    Any score above baseline means the trust model is learning.
    """
    if len(selected) == 0:
        return 0.0
    correct = sum(1 for s, g in zip(selected, ground) if s == g)
    return correct / len(selected)


def compute_baseline_accuracy(num_humans):
    """
    Returns random chance accuracy for N humans.
    Used as comparison baseline in evaluation.
    """
    return 1.0 / num_humans


def compute_trust_variance(history, human):
    """
    Measure how stable the trust curve is for a given human.

    Args:
        history: list of dicts — one per step, each maps human→score
        human:   string ID like "H1"

    Returns:
        float: variance of trust scores across all steps

    WHY THIS MATTERS:
    Low variance = stable, consistent trust (good for reliable humans)
    High variance = erratic trust (can indicate unstable behaviour)
    The temporal smoothing mechanism is specifically designed to
    reduce variance — this metric validates that it is working.
    """
    values = [t[human] for t in history if human in t]
    if len(values) < 2:
        return 0.0
    return float(np.var(values))


def compute_adaptation_speed(history, human, threshold=0.65):
    """
    Measure how many steps it takes for trust to reach the threshold.

    Args:
        history:   list of trust score dicts per step
        human:     string ID like "H1"
        threshold: float — the trust level considered "established"

    Returns:
        int: step number when threshold was first reached,
             or len(history) if never reached

    WHY THIS MATTERS:
    A system that takes 9/10 steps to trust someone is too slow.
    A system that trusts someone after 1 step is too fast (naive).
    This metric lets us measure and tune response speed.
    """
    for i, t in enumerate(history):
        if human in t and t[human] >= threshold:
            return i + 1   # 1-indexed step number
    return len(history)


def compute_all_metrics(trust_history, selected_humans, ground_truth, humans):
    """
    Convenience function — computes and returns all metrics at once.

    Returns a dict with accuracy, baseline, per-agent variance and speed.
    """
    results = {}

    results["accuracy"] = compute_accuracy(selected_humans, ground_truth)
    results["baseline"] = compute_baseline_accuracy(len(humans))
    results["improvement"] = results["accuracy"] - results["baseline"]

    results["per_agent"] = {}
    for h in humans:
        results["per_agent"][h] = {
            "variance": compute_trust_variance(trust_history, h),
            "adaptation_speed": compute_adaptation_speed(
                trust_history, h, threshold=0.65
            )
        }

    return results
