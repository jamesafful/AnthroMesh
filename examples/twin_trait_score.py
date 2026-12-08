"""Score an externally frozen Stage 1 run from its completed forecast checkpoint."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from twin_trait_forecast import distribution, empirical
from twin_trait_freeze import verify_freeze
from twin_trait_metrics import clustered_report, direction, paired_point_estimates
from twin_trait_preflight import AGES, REGIONS, ESS_FLOOR


def checkpoint_scores(path, freeze):
    with path.open(encoding="utf-8") as source:
        if json.loads(next(source)) != freeze["checkpoint_identity"]:
            raise ValueError("Checkpoint identity differs from the frozen run.")
        scores = {}
        for line in source:
            row = json.loads(line)
            key = row["key"]
            if key in scores:
                raise ValueError("Duplicate prediction key.")
            scores[key] = row["probabilities"]
    expected = set(freeze["expected_prediction_keys"])
    if not expected or not scores.keys() <= expected:
        raise ValueError("Checkpoint contains unexpected predictions.")
    if scores.keys() != expected:
        raise ValueError("Incomplete checkpoint. Resolve or explicitly record failed predictions first.")
    return scores


def assemble(manifest, scores, records):
    output = {"primary": [], "secondary": []}
    support = Counter()
    directions = Counter()
    evaluation = records["evaluation"]
    reference = records["reference"]
    items = {item["id"]: {**item, "family": family}
             for family, members in manifest["all_question_families"]["evaluation"].items()
             for item in members}

    def matches(row, traits):
        return all(row[k] == v for k, v in traits.items())

    def observed(rows, key, size):
        answers = [row[key] for row in rows if row.get(key) is not None]
        if len(answers) < manifest["evaluation_count_floor"]:
            return None
        return [answers.count(i) / len(answers) for i in range(size)]

    for cell in manifest["cells"]:
        if not cell["predictive_support"]:
            continue
        group = "primary" if cell["primary"] else "secondary"
        traits = {key: cell[key] for key in ("age", "region") if cell[key] is not None}
        matches_eval = [r for r in evaluation if matches(r, traits)]
        rest_eval = [r for r in evaluation if not matches(r, traits)]
        matches_ref = [r for r in reference if matches(r, traits)]
        rest_ref = [r for r in reference if not matches(r, traits)]
        paired = []
        for key, item in items.items():
            support[(group, "supported")] += 1
            size = len(item["options"])

            def vector(number):
                prediction_key = json.dumps([traits, number, key], sort_keys=True)
                raw = scores.get(prediction_key)
                return distribution(json.dumps(raw), size) if raw is not None else None

            try:
                trait = vector(0)
                donors = [p for n in range(1, int(cell["donor_ess"]) + 1)
                          if (p := vector(n)) is not None]
            except ValueError:
                continue
            if trait is None or len(donors) < ESS_FLOOR:
                continue
            support[(group, "valid")] += 1
            actual = observed(matches_eval, key, size)
            if actual is None:
                continue
            baseline = lambda rows: empirical(({"target_index": r.get(key)} for r in rows), size)
            forecasts = {"family": item["family"], "id": key, "observed": actual,
                         "population": baseline(reference), "direct_subgroup": baseline(matches_ref),
                         "traits_only": trait,
                         "matched_profiles": [sum(p[i] for p in donors) / len(donors) for i in range(size)]}
            paired.append(forecasts)
            rest = observed(rest_eval, key, size)
            if rest is not None:
                reference_rest = baseline(rest_ref)
                for arm in ("population", "direct_subgroup", "traits_only", "matched_profiles"):
                    result = direction(forecasts[arm], reference_rest, actual, rest)
                    for metric, value in result.items():
                        directions[(group, arm, metric)] += value
        if paired:
            output[group].append({"traits": traits, "respondents": matches_eval, "items": paired})
    return output, support, directions


def data_rows(path, ids, manifest):
    membership = {pid: role for role in ("reference", "evaluation") for pid in ids[role]}
    records = {"reference": [], "evaluation": []}
    item_options = {i["column"]: {label.strip(): n for n, label in enumerate(i["options"])}
                  for items in manifest["all_question_families"]["evaluation"].values() for i in items}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            role = membership.get(row["pid"])
            age = row["QID13"]
            region = row["QID11"].split(" (", 1)[0]
            if role is None or age not in AGES or region not in REGIONS:
                continue
            parsed = {"age": age, "region": region}
            for col, options in item_options.items():
                label = row[col].strip()
                if label and label not in options:
                    raise ValueError(f"Unrecognized catalog answer label in {col}.")
                parsed[col] = options.get(label)
            records[role].append(parsed)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("private_ids", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allowed-signers", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists. The official result must never be overwritten.")
    freeze = verify_freeze(args.freeze, args.manifest, args.allowed_signers)
    manifest = json.loads(args.manifest.read_bytes())
    scores = checkpoint_scores(args.checkpoint, freeze)
    ids = json.loads(args.private_ids.read_text(encoding="utf-8"))
    for role in ("reference", "evaluation"):
        if hashlib.sha256("\n".join(ids[role]).encode()).hexdigest() != manifest["split_sha256"][role]:
            raise ValueError("Participant split mismatch.")
    if set(ids["reference"]) & set(ids["evaluation"]):
        raise ValueError("Reference and evaluation overlap.")
    with args.data.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != freeze["data_sha256"]:
            raise ValueError("Response archive hash mismatch.")
    with args.output.open("x", encoding="utf-8") as output:
        cells, support, directions = assemble(manifest, scores, data_rows(args.data, ids, manifest))
        if len(cells["primary"]) < 8 or len({row["id"] for c in cells["primary"] for row in c["items"]}) < 20:
            result = {"status": "feasibility_only"}
        else:
            result = clustered_report(cells["primary"], support["primary", "valid"], support["primary", "supported"])
        result["coverage_counts"] = {".".join(key): value for key, value in support.items()}
        result["direction_counts"] = {".".join(key): value for key, value in directions.items()}
        result["secondary_mean_jsd_bits"] = paired_point_estimates(
            [cell["items"] for cell in cells["secondary"]]) if cells["secondary"] else None
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
