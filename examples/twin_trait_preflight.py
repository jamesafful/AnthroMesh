"""Stage 1 trait feasibility audit. Only PID, age and region are projected."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

AGES = ("18-29", "30-49", "50-64", "65+")
REGIONS = ("Northeast", "Midwest", "South", "West", "Pacific")
SEED = "anthromesh-trait-person-v1/"
ESS_FLOOR = 25
DONOR_CAP = 40
EVAL_FLOOR = 20
FAMILIES = {
    "evaluation": {"pricing_device": [f"QID9_{i}" for i in range(1, 41)],
                   "ultimatum_game": [f"QID{i}" for i in range(224, 231)]},
    "development": {"mental_accounting": [f"QID{i}" for i in range(149, 153)]},
}


def effective_size(weights):
    squares = sum(weight * weight for weight in weights)
    return sum(weights) ** 2 / squares if squares else 0.0


def rank(pid):
    return hashlib.sha256((SEED + pid).encode()).digest()


def audit(folder):
    catalog = json.loads((folder / "question_catalog.json").read_text(encoding="utf-8-sig"))
    families = {}
    for role, groups in FAMILIES.items():
        families[role] = {}
        for family, ids in groups.items():
            items = []
            for identifier in ids:
                candidates = [q for q in catalog if q["QuestionID"] == identifier
                              and q["csv_columns"] == [identifier]
                              and q["BlockName"].strip() in
                              {"Economic preferences", "Product Preferences - Pricing"}
                              and q["QuestionType"] == "MC" and 2 <= len(q["Options"]) <= 7]
                if len(candidates) != 1:
                    raise ValueError(f"Catalog ambiguity for {identifier}")
                q = candidates[0]
                items.append({"id": identifier, "block": q["BlockName"].strip(),
                              "column": identifier, "text": q["QuestionText"], "options": q["Options"]})
            families[role][family] = items

    path = folder / "wave1_3_response.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        pid, age, region = (header.index(column) for column in ("pid", "QID13", "QID11"))
        people = sorted(((row[pid], row[age], row[region]) for row in reader),
                        key=lambda row: rank(row[0]))
    n = len(people)
    if len({row[0] for row in people}) != n:
        raise ValueError("Duplicate respondent IDs.")
    splits = {"reference": people[:n // 2], "calibration": people[n // 2:3 * n // 4],
              "evaluation": people[3 * n // 4:]}
    cells = []
    ages, regions = list(enumerate(AGES, 1)), list(enumerate(REGIONS, 1))
    for a, g in list(itertools.product(ages, regions)) + [(a, None) for a in ages] + [(None, g) for g in regions]:
        counts = {role: sum((a is None or ra == str(a[0])) and (g is None or rg == str(g[0]))
                            for _, ra, rg in rows) for role, rows in splits.items()}
        ess = effective_size([1] * min(counts["reference"], DONOR_CAP))
        cells.append({"age": a[1] if a else None, "region": g[1] if g else None,
                      "primary": bool(a and g), "counts": counts, "donor_ess": ess,
                      "predictive_support": ess >= ESS_FLOOR,
                      "scoreable_if_complete": counts["evaluation"] >= EVAL_FLOOR})
    exact = {role: [row[0] for row in rows] for role, rows in splits.items()}
    return {"stage": "Stage 1 demographics only", "status": "preflight; backend unselected",
            "participant_seed": SEED, "ess_floor": ESS_FLOOR, "donor_cap": DONOR_CAP, "evaluation_count_floor": EVAL_FLOOR,
            "split_counts": {role: len(ids) for role, ids in exact.items()},
            "split_sha256": {role: hashlib.sha256("\n".join(ids).encode()).hexdigest()
                             for role, ids in exact.items()},
            "backend": None, "outcomes_read_for_analysis": False,
            "all_question_families": families, "cells": cells}, exact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("private_ids", type=Path)
    args = parser.parse_args()
    report, exact = audit(args.data)
    with args.private_ids.open("x", encoding="utf-8") as output:
        json.dump(exact, output, indent=2)
    print(json.dumps(report, indent=2, ensure_ascii=True))
