"""Prepare and score Twin-2K trait prompts without loading target labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import monotonic

from twin_trait_offline import OfflineVLLM
from twin_trait_freeze import file_hash, verify_freeze
from twin_trait_preflight import AGES, DONOR_CAP, REGIONS, rank

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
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
    for cell in manifest["cells"]:
        if stage == "development" and (cell["age"], cell["region"]) != ("30-49", "South"):
            continue
        if not cell["predictive_support"]:
            continue
        traits = {key: cell[key] for key in ("age", "region") if cell[key] is not None}
        donors = sorted((p for p in profiles if all(p[1][k] == v for k, v in traits.items())),
                        key=lambda p: rank(p[0]))[:DONOR_CAP]
        if len(donors) != cell["donor_ess"]:
            raise ValueError("Donor bank does not match the preflight count.")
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
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--stage", choices=("development", "evaluation"), default="development")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--llama-port", type=int)
    parser.add_argument("--colab-nf4", action="store_true")
    parser.add_argument("--gguf-sha256")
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
    if args.llama_port:
        if args.stage != "development" or not args.gguf_sha256:
            parser.error("CPU fallback requires a development run and weight hashes.")
        identity["backend"] = "llama.cpp"
        identity["gguf_sha256"] = args.gguf_sha256
        identity["llama_adapter_sha256"] = file_hash(Path(__file__).with_name("twin_trait_llama.py"))
    if args.colab_nf4:
        from twin_trait_colab import BATCH_SIZE, DATASET_REVISION, VERSIONS
        if args.llama_port:
            parser.error("Select one inference backend.")
        identity.update(backend="transformers-nf4", versions=VERSIONS, device="Tesla T4",
                        dataset_revision=DATASET_REVISION, batch_size=BATCH_SIZE)
    if frozen:
        if identity != frozen["checkpoint_identity"]:
            raise ValueError("Model or run configuration differs from the signed freeze.")
        prompts = list(prompts)
        if set(frozen["expected_prediction_keys"]) != {key for key, _ in prompts}:
            raise ValueError("Frozen forecast inventory mismatch.")
    if args.llama_port:
        from twin_trait_llama import LocalLlama
        engine = LocalLlama(args.llama_port, args.context)
    elif args.colab_nf4:
        from twin_trait_colab import ColabNF4
        engine = ColabNF4(args.model, args.revision, args.context)
    else:
        engine = OfflineVLLM(args.model, args.revision, args.context)
    started = monotonic()
    run(engine, prompts, args.checkpoint, identity, BATCH_SIZE if args.colab_nf4 else 64)
    if args.stage == "development":
        import math

        with args.checkpoint.open(encoding="utf-8") as source:
            next(source)
            counts = {}
            for line in source:
                row = json.loads(line)
                _, ordinal, item = json.loads(row["key"])
                p = row["probabilities"]
                if not p or any(not math.isfinite(v) or v < 0 for v in p) or not math.isclose(sum(p), 1):
                    raise ValueError("Invalid development probability vector.")
                counts.setdefault(item, [0, 0])[bool(ordinal)] += 1
        if len(counts) != 4 or any(n != [1, DONOR_CAP] for n in counts.values()):
            raise ValueError("Incomplete live development scores.")
        if len(list(jobs({"cells": [{"age": "30-49", "region": "South",
                                     "predictive_support": False}],
                          "all_question_families": manifest["all_question_families"]},
                         profiles, "development"))) != 0:
            raise ValueError("Sparse development cell reached the engine.")
        seconds = monotonic() - started
        print(json.dumps({"model": args.model, "revision": args.revision,
                          "items": counts, "engine_seconds": seconds,
                          "new_option_tokens": engine.scored_tokens,
                          "output_tokens_per_second": engine.scored_tokens / seconds,
                          "sparse_cell_skipped": True}))


if __name__ == "__main__":
    main()
