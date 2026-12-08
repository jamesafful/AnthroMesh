"""Trait forecast arms with an injected probability backend."""
import json
import math

from twin_trait_preflight import DONOR_CAP, ESS_FLOOR, effective_size, rank


def select(rows, traits):
    return sorted((row for row in rows if all(row[key] == value for key, value in traits.items())),
                  key=lambda row: rank(row["pid"]))


def distribution(raw, size):
    try:
        data = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid probability JSON") from exc
    if not isinstance(data, list) or len(data) != size or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in data):
        raise ValueError("Invalid probability vector")
    mass = sum(data)
    if abs(mass - 1) > 1e-6:
        raise ValueError("Probability vector must sum to one")
    return [v / mass for v in data]


def empirical(rows, option_count):
    counts = [.5] * option_count
    for row in rows:
        answer = row.get("target_index")
        if type(answer) is int and 0 <= answer < option_count:
            counts[answer] += 1
    total = sum(counts)
    return [count / total for count in counts]


def forecast(traits, item, profiles, reference_answers, predict):
    """Reference targets live in a separate collection from visible profiles."""
    if not traits or traits.keys() - {"age", "region"}:
        return {"status": "UNSUPPORTED_TRAIT"}
    donors = select(profiles, traits)[:DONOR_CAP]
    weights = [donor["weight"] for donor in donors]
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Donor weights must be finite and positive")
    if effective_size(weights) < ESS_FLOOR:
        return {"status": "INSUFFICIENT_SUPPORT"}
    size = len(item["options"])
    prompt = {"traits": traits, "question": item["text"], "options": item["options"]}
    try:
        trait_prob = distribution(predict({**prompt, "profile": None}), size)
    except ValueError:
        return {"status": "INVALID_TRAITS_FORECAST"}
    valid = []
    for weight, donor in zip(weights, donors):
        try:
            prediction = predict({**prompt, "profile": donor["evidence"]})
            valid.append((weight, distribution(prediction, size)))
        except ValueError:
            continue
    weights = [w for w, _ in valid]
    ess = effective_size(weights)
    if ess < ESS_FLOOR:
        return {"status": "INSUFFICIENT_SUPPORT", "ess": ess, "valid_donors": len(valid)}
    mass = sum(weights)
    return {"status": "OK", "ess": ess, "valid_donors": len(valid),
            "population": empirical(reference_answers, size),
            "direct_subgroup": empirical(select(reference_answers, traits), size),
            "traits_only": trait_prob,
            "matched_profiles": [sum(w * p[i] for w, p in valid) / mass for i in range(size)]}
