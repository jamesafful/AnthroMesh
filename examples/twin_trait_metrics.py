"""Paired distribution and subgroup-direction scores for trait forecasts."""
import math

BENCHMARKS = ("population", "traits_only", "direct_subgroup")
GAIN_FLOOR = .01
COVERAGE_FLOOR = .90


def jsd(left, right):
    if len(left) != len(right):
        raise ValueError("Option counts differ.")
    if any(not math.isfinite(v) or v < 0 for series in (left, right) for v in series):
        raise ValueError("Invalid probability mass.")
    if any(not math.isclose(sum(series), 1, abs_tol=1e-8) for series in (left, right)):
        raise ValueError("Distributions must sum to one.")
    total = 0.0
    for p, q in zip(left, right, strict=True):
        midpoint = (p + q) / 2
        if p:
            total += .5 * p * math.log2(p / midpoint)
        if q:
            total += .5 * q * math.log2(q / midpoint)
    return total


def direction(prediction, predicted_rest, observed, observed_rest, threshold=.05):
    correct = included = 0
    for p, p0, y, y0 in zip(prediction, predicted_rest, observed, observed_rest, strict=True):
        if abs(y - y0) >= threshold:
            included += 1
            correct += (p - p0) * (y - y0) > 0
    return {"correct": correct, "included": included}


def paired_point_estimates(cells):
    """Equal weight to each intersection, using identical items for every arm."""
    if not cells or any(not items for items in cells):
        raise ValueError("Each scored intersection must contain paired items.")
    arms = (*BENCHMARKS, "matched_profiles")
    return {arm: sum(sum(jsd(row[arm], row["observed"]) for row in items) / len(items)
                    for items in cells) / len(cells) for arm in arms}


def decision(estimates, paired_lower_bounds, valid, supported):
    if not 0 <= valid <= supported or supported == 0:
        raise ValueError("Invalid forecast coverage counts.")
    gains = {name: estimates[name] - estimates["matched_profiles"]
             for name in ("population", "traits_only")}
    gates = {name: gain >= GAIN_FLOOR and paired_lower_bounds[name] > 0
             for name, gain in gains.items()}
    gates["coverage"] = valid / supported >= COVERAGE_FLOOR
    return {"gains_bits": gains, "forecast_coverage": valid / supported,
            "gates": gates, "passed": all(gates.values())}
