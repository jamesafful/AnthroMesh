"""Prepare and score Twin-2K trait prompts without loading target labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from twin_trait_offline import OfflineVLLM
from twin_trait_freeze import file_hash, verify_freeze
from twin_trait_preflight import AGES, DONOR_CAP, REGIONS, rank

EVIDENCE_IDS = ("QID32", "QID33", "QID34", "QID148")


def load_profiles(data, ids, catalog):
    """Project only the trait and explicitly allowlisted evidence columns."""
    wanted = set(ids)
    questions = {}
    for item in catalog:
        if (item["QuestionID"] in EVIDENCE_IDS
                and item["BlockName"].strip() == "Personality"
                and item["csv_columns"] == [item["QuestionID"]]):
            questions[item["QuestionID"]] = item["QuestionText"]
    if set(questions) != set(EVIDENCE_IDS):
        raise ValueError("Evidence catalog does not match the allowlist.")
    with data.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        pid, age, region, *evidence = (header.index(key) for key in
                                      ("pid", "QID13", "QID11", *EVIDENCE_IDS))
        for row in reader:
            age_value = row[age]
            region_value = row[region].split(" (", 1)[0]
            if row[pid] not in wanted or age_value not in AGES or region_value not in REGIONS:
                continue
            yield (row[pid], {"age": age_value, "region": region_value},
                   [{"question": questions[key], "answer": row[index]}
                    for key, index in zip(EVIDENCE_IDS, evidence, strict=True) if row[index]])


def jobs(manifest, profiles, stage):
    families = manifest["all_question_families"]
    items = [item for group in families[stage].values() for item in group]
    if stage == "development":
        items = items[:3]
    for cell in manifest["cells"]:
        if not cell["predictive_support"]:
            continue
        traits = {key: cell[key] for key in ("age", "region") if cell[key] is not None}
        donors = sorted((p for p in profiles if all(p[1][k] == v for k, v in traits.items())),
                        key=lambda p: rank(p[0]))[:DONOR_CAP]
        if len(donors) != cell["donor_ess"]:
            raise ValueError("Donor bank does not match the preflight count.")
        if stage == "development":
            donors = donors[:2]
        for donor_number, (_, _, profile) in enumerate([(None, None, None), *donors]):
            for item in items:
                key = json.dumps([traits, donor_number, item["id"]], sort_keys=True)
                payload = {"traits": traits, "profile": profile, "question": item["text"],
                           "options": item["options"]}
                yield key, payload


def run(engine, prompts, checkpoint, identity, batch_size):
    completed = set()
    if checkpoint.exists():
        with checkpoint.open(encoding="utf-8") as source:
            metadata = json.loads(next(source))
            if metadata != identity:
                raise ValueError("Checkpoint belongs to a different run.")
            for line in source:
                row = json.loads(line)
                if row["key"] in completed:
                    raise ValueError("Duplicate checkpoint key.")
                completed.add(row["key"])
    else:
        with checkpoint.open("x", encoding="utf-8") as output:
            output.write(json.dumps(identity) + "\n")
    with checkpoint.open("a", encoding="utf-8") as output:
        buffer = []
        def flush():
            scores = engine.predict_many([payload for _, payload in buffer])
            for (key, _), probabilities in zip(buffer, scores, strict=True):
                output.write(json.dumps({"key": key, "probabilities": probabilities}) + "\n")
            output.flush()
            buffer.clear()
        for key, payload in prompts:
            if key not in completed:
                buffer.append((key, payload))
            if len(buffer) == batch_size:
                flush()
        if buffer:
            flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("private_ids", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--stage", choices=("development", "evaluation"), default="development")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--count-only", action="store_true")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--allowed-signers", type=Path)
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    ids = json.loads(args.private_ids.read_text(encoding="utf-8"))["reference"]
    split_hash = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if split_hash != manifest["split_sha256"]["reference"]:
        raise ValueError("Reference split hash mismatch.")
    frozen = None
    if args.stage == "evaluation" and not args.count_only:
        if not args.freeze or not args.allowed_signers:
            parser.error("Evaluation requires a verified signed freeze.")
        frozen = verify_freeze(args.freeze, args.manifest, args.allowed_signers)
        for name in ("question_catalog.json", "wave1_3_response_label.csv"):
            if file_hash(args.folder / name) != frozen["inference_input_sha256"][name]:
                raise ValueError(f"Frozen inference input changed: {name}")
    catalog = json.loads((args.folder / "question_catalog.json").read_text(encoding="utf-8-sig"))
    profiles = list(load_profiles(args.folder / "wave1_3_response_label.csv", ids, catalog))
    prompts = jobs(manifest, profiles, args.stage)
    if args.count_only:
        print(json.dumps({"stage": args.stage, "requests": sum(1 for _ in prompts),
                          "evidence_fields": EVIDENCE_IDS, "reference_profiles": len(profiles)}))
        return
    if not (args.model and args.revision and args.checkpoint):
        parser.error("Live development requires --model, --revision and --checkpoint.")
    identity = {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "model": args.model,
                "revision": args.revision, "context": args.context, "stage": args.stage,
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                "offline_sha256": hashlib.sha256(Path(__file__).with_name(
                    "twin_trait_offline.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    if frozen:
        if identity != frozen["checkpoint_identity"]:
            raise ValueError("Model or run configuration differs from the signed freeze.")
        prompts = list(prompts)
        if set(frozen["expected_prediction_keys"]) != {key for key, _ in prompts}:
            raise ValueError("Frozen forecast inventory mismatch.")
    engine = OfflineVLLM(args.model, args.revision, args.context)
    run(engine, prompts, args.checkpoint, identity, 64)


if __name__ == "__main__":
    main()
