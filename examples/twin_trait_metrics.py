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


def clustered_report(clusters, valid, supported, draws=4000, seed=20261208):
    """Resample intersections, families and respondent rows with paired arms."""
    import random

    if not clusters or any(not cluster["items"] or not cluster["respondents"] for cluster in clusters):
        raise ValueError("Scoring needs nonempty cells and aligned respondent rows.")
    families = sorted({item["family"] for cluster in clusters for item in cluster["items"]})
    if len(families) < 2:
        raise ValueError("Clustered scoring needs at least two question families.")
    arms = (*BENCHMARKS, "matched_profiles")
    comparators = ("population", "traits_only")

    def estimates(cell_indices, family_weights, resample=None):
        totals = dict.fromkeys(arms, 0.)
        used = 0
        for index in cell_indices:
            cell = clusters[index]
            respondents = cell["respondents"]
            if resample:
                respondents = resample.choices(respondents, k=len(respondents))
            metrics = dict.fromkeys(arms, 0.)
            counted = 0
            for item in cell["items"]:
                weight = family_weights.get(item["family"], 0)
                if not weight:
                    continue
                values = [r[item["id"]] for r in respondents if r.get(item["id"]) is not None]
                if not values:
                    continue
                size = len(item["matched_profiles"])
                observed = [values.count(choice) / len(values) for choice in range(size)]
                for arm in arms:
                    metrics[arm] += weight * jsd(item[arm], observed)
                counted += weight
            if counted:
                for arm in arms:
                    totals[arm] += metrics[arm] / counted
                used += 1
        return {arm: value / used for arm, value in totals.items()} if used else None

    from collections import Counter

    indices = range(len(clusters))
    point = estimates(indices, dict.fromkeys(families, 1))
    if point is None or draws < 100:
        raise ValueError("Need paired observations and at least 100 bootstrap draws.")
    rng = random.Random(seed)
    gains = {arm: [] for arm in comparators}
    for _ in range(draws):
        sample = estimates(rng.choices(indices, k=len(clusters)),
                           Counter(rng.choices(families, k=len(families))), rng)
        if sample is not None:
            for arm in comparators:
                gains[arm].append(sample[arm] - sample["matched_profiles"])
    intervals = {}
    for arm, values in gains.items():
        if len(values) < .95 * draws:
            raise ValueError("Too many bootstrap draws had no paired observations.")
        values.sort()
        intervals[arm] = [values[math.floor(t * (len(values) - 1))] for t in (.0125, .9875)]
    result = decision(point, {arm: bounds[0] for arm, bounds in intervals.items()}, valid, supported)
    return {**result, "mean_jsd_bits": point, "paired_ci97_5": intervals,
            "families": len(families), "intersections": len(clusters),
            "bootstrap_draws": draws}
