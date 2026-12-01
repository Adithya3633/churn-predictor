"""Threshold and business impact calculations based on held-out evaluation data."""

import math

import numpy as np


class ImpactInputError(ValueError):
    pass


def build_threshold_curve(y_true, probabilities, operating_threshold):
    actual = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    thresholds = np.unique(np.concatenate((scores, [0.0, 1.0, operating_threshold])))
    thresholds = sorted((float(value) for value in thresholds), reverse=True)
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    cumulative_true_positives = np.cumsum(actual[order] == 1)
    cutoffs = np.searchsorted(-sorted_scores, -np.asarray(thresholds), side="right")

    curve = []
    for threshold, predicted_count in zip(thresholds, cutoffs):
        predicted_count = int(predicted_count)
        true_positive = int(cumulative_true_positives[predicted_count - 1]) if predicted_count else 0
        positive_count = int(np.count_nonzero(actual == 1))
        curve.append({
            "threshold": threshold,
            "precision": round(true_positive / predicted_count, 6) if predicted_count else 0.0,
            "recall": round(true_positive / positive_count, 6) if positive_count else 0.0,
            "predicted_positive_rate": round(predicted_count / len(actual), 6),
        })

    return curve, float(np.mean(actual))


def metrics_at_threshold(curve, threshold):
    selected = None
    for point in curve:
        if point["threshold"] >= threshold:
            selected = point
        else:
            break
    if selected is None:
        raise ValueError("Threshold curve does not cover the requested threshold")
    return selected


def _bounded_number(values, name, minimum, maximum, integer=False):
    if isinstance(values.get(name), bool):
        raise ImpactInputError(f"{name} must be a number")
    try:
        value = float(values[name])
    except (KeyError, TypeError, ValueError):
        raise ImpactInputError(f"{name} must be a number") from None
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ImpactInputError(f"{name} must be between {minimum} and {maximum}")
    if integer and not value.is_integer():
        raise ImpactInputError(f"{name} must be a whole number")
    return int(value) if integer else value


def estimate_business_impact(meta, values):
    threshold = _bounded_number(values, "threshold", 0.0, 1.0)
    customer_count = _bounded_number(values, "customer_count", 1, 1_000_000, integer=True)
    monthly_bill = _bounded_number(values, "monthly_bill", 0, 100_000)
    offer_cost = _bounded_number(values, "offer_cost", 0, 1_000_000)
    success_rate_percent = _bounded_number(values, "success_rate", 0, 100)
    months_retained = _bounded_number(values, "months_retained", 1, 60, integer=True)

    curve = meta.get("threshold_curve")
    if not curve:
        raise ValueError("Threshold performance data is missing; retrain the model to generate it")

    operating_metrics = metrics_at_threshold(curve, threshold)
    test_prevalence = meta["test_churn_rate"]
    expected_churners = customer_count * test_prevalence
    targeted_customers = customer_count * operating_metrics["predicted_positive_rate"]
    detected_churners = expected_churners * operating_metrics["recall"]
    success_rate = success_rate_percent / 100
    expected_saves = detected_churners * success_rate
    revenue_preserved = expected_saves * monthly_bill * months_retained
    campaign_cost = targeted_customers * offer_cost

    return {
        "threshold": threshold,
        "precision": operating_metrics["precision"],
        "recall": operating_metrics["recall"],
        "predicted_positive_rate": operating_metrics["predicted_positive_rate"],
        "estimated_churners": round(expected_churners, 1),
        "targeted_customers": round(targeted_customers, 1),
        "detected_churners": round(detected_churners, 1),
        "expected_saves": round(expected_saves, 1),
        "revenue_preserved": round(revenue_preserved, 2),
        "campaign_cost": round(campaign_cost, 2),
        "net_impact": round(revenue_preserved - campaign_cost, 2),
        "evaluation_rows": meta["test_metrics"]["test_rows"],
        "test_churn_rate": round(test_prevalence, 4),
    }
