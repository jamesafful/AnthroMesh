"""Record explicit agent decisions locally and replay a chronological baseline."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from uuid import uuid4


def append(path, event):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False) + "\n")


def record(args):
    options = args.option
    if len(set(options)) != len(options) or len(options) < 2:
        raise ValueError("Supply at least two distinct options.")
    if args.choice not in options:
        raise ValueError("The recorded choice must be one of the offered options.")
    append(args.log, {
        "id": str(uuid4()), "timestamp": datetime.now(timezone.utc).isoformat(),
        "action_class": args.action_class, "reversible": args.reversible,
        "context": args.context, "options": options, "choice": args.choice,
        "edit": args.edit,
    })


def replay(events, costs):
    histories, scored, cold = defaultdict(Counter), [], []
    for event in sorted(events, key=lambda row: row["timestamp"]):
        group = event["action_class"], event["reversible"], tuple(sorted(event["options"]))
        past = histories[group]
        if past:
            prediction = max(group[2], key=lambda option: (past[option], option))
            confidence = (past[prediction] + 1) / (sum(past.values()) + len(group[2]))
            scored.append((event, confidence, prediction != event["choice"]))
        else:
            cold.append((event, None, False))
        past[event["choice"]] += 1

    answered, errors, missing_cost, baseline_cost, policy_cost = 0, 0, 0, 0., 0.
    for event, confidence, wrong in cold + scored:
        config = costs.get(event["action_class"])
        if not config:
            missing_cost += 1
            continue
        ask, mistake = config["ask"], config["mistake"]
        if not (math.isfinite(ask) and math.isfinite(mistake) and ask >= 0 and mistake > 0):
            raise ValueError("Costs must be finite with nonnegative ask and positive mistake.")
        baseline_cost += ask
        act = confidence is not None and event["reversible"] and (1 - confidence) * mistake < ask
        answered += act
        errors += act and wrong
        policy_cost += mistake * wrong if act else ask

    curve = []
    ranked = sorted(scored, key=lambda row: (-row[1], row[0]["timestamp"], row[0]["id"]))
    for fraction in (.10, .25, .50, 1.):
        n = round(fraction * len(ranked))
        curve.append({"coverage": n / len(ranked) if ranked else None, "answered": n,
                      "error": sum(row[2] for row in ranked[:n]) / n if n else None})
    return {"records": len(events), "scored": len(scored), "cold_start": len(events)-len(scored),
            "risk_coverage": curve, "cost_policy": {"answered": answered, "errors": errors,
            "missing_cost": missing_cost, "realized_cost": policy_cost, "ask_only_cost": baseline_cost}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    actions = parser.add_subparsers(dest="mode", required=True)
    add = actions.add_parser("record")
    add.add_argument("--action-class", required=True)
    add.add_argument("--reversible", action=argparse.BooleanOptionalAction, required=True)
    add.add_argument("--context", required=True)
    add.add_argument("--option", action="append", required=True)
    add.add_argument("--choice", required=True)
    add.add_argument("--edit")
    report = actions.add_parser("replay")
    report.add_argument("--costs", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "record":
        record(args)
    else:
        events = [json.loads(line) for line in args.log.read_text(encoding="utf-8").splitlines()]
        costs = json.loads(args.costs.read_text(encoding="utf-8"))
        print(json.dumps(replay(events, costs), indent=2))


if __name__ == "__main__":
    main()
