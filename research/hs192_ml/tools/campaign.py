"""Freeze intervention choices on validation parents and run paired HS192 tests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import pynvml as nv

from corpus_dispatch import idle, put_json, read_json
from run_arm import SUITE, limits
from qualification_audit import audit

RUN_ARM = Path(__file__).with_name("run_arm.py")
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")


def held(corpus, splits):
    records = map(read_json, sorted((corpus / "queue/finished").glob("*.json")))
    return [row for row in records if row["status"] == "native_held" and row["split"] in splits]


@contextmanager
def card(uuid):
    lock = Path("/tmp") / f"hsml-{uuid}.lock"
    with lock.open("a") as reservation:
        fcntl.flock(reservation, fcntl.LOCK_EX)
        nv.nvmlInit()
        try:
            device = nv.nvmlDeviceGetHandleByUUID(uuid)
            if nv.nvmlDeviceGetName(device) != "Quadro RTX 8000":
                raise ValueError("Formal comparisons require one Quadro RTX 8000 per case")
            idle(device)
            yield device
        finally:
            nv.nvmlShutdown()


class Campaign:
    def __init__(self, args):
        self.args = args
        self.corpus = args.data / "corpus"
        self.research = args.data / "research"
        self.archived = args.archive
        self.policy = self.research / "frozen-policy.json"
        self.ml_python = args.data / "runtime/.venv/bin/python"

    def fixture(self, draw):
        return self.corpus / "cases" / str(draw) / "fixture"

    def run(self, device, case, stage, label, arm, policy, budget, *extra):
        output = stage / label
        if (output / "arm.json").is_file():
            return read_json(output / "arm.json")
        idle(device)
        stage.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(f"Review interrupted case output {output}")
        cmd = [sys.executable, "-u", str(RUN_ARM), str(case), str(output), str(policy),
               "--native-source", str(self.args.packet / "dev/native-control"),
               "--native-binary", str(self.args.packet.parent / "HS192_MATILDA_Tickets/dev/matilda-hs192/matilda.ft"),
               "--research-source", str(self.args.packet / "dev/live-source"),
               "--ml-python", str(self.ml_python), "--gpu", self.args.gpu, "--arm", arm,
               "--budget", str(budget), *extra]
        with (stage / f"{label}.log").open("w") as log:
            proc = subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT)
        result = read_json(output / "arm.json") or {"status": "failed", "arm": arm}
        print(f"{stage.name}/{label} {result['status']} (exit {proc.returncode})", flush=True)
        return result

    def compare(self, case, stage, rows, reference):
        if rows.get("A", {}).get("status") != "native_held":
            return {"status": "native denominator did not hold", "arms": rows}
        if not (reference / "run/solver.json").is_file() or not read_json(reference / "run/solver.json").get("stable_verified"):
            return {"status": "independent FP64 reference did not hold", "arms": rows}
        scores = {}
        baseline = stage / "A" / rows["A"]["active_solve"]
        observations = ("candidate_fields_s", "held_fields_s")
        for arm, row in rows.items():
            if row["status"] != "native_held":
                continue
            product = stage / arm / row["active_solve"]
            compare = SUITE / "compare_fields.py"
            to_reference = audit(case, product, reference, compare)
            to_native = audit(case, product, baseline, compare)
            passed = to_reference["qualifies"] and to_native["qualifies"]
            scores[arm] = {"passed": passed, "against_reference": to_reference, "against_native": to_native}
        ratios = {}
        for numerator, denominator in ("BA", "DC", "CA", "DB", "DA"):
            if all(scores.get(arm, {}).get("passed") for arm in (numerator, denominator)):
                ratios[f"{numerator}/{denominator}"] = {name: rows[numerator][name] / rows[denominator][name]
                                                          for name in observations}
        interaction = {name: rows["D"][name] - rows["B"][name] - rows["C"][name] + rows["A"][name]
                       for name in observations} if all(scores.get(arm, {}).get("passed") for arm in "ABCD") else None
        return {"status": "scored", "arms": rows, "scores": scores, "ratios": ratios, "interaction_s": interaction}

    def pair(self, case, stage, order, budget, policy, archive_reference=None):
        report = stage / "pair.json"
        if report.is_file():
            return read_json(report)
        with card(self.args.gpu) as device:
            rows = {arm: self.run(device, case, stage, arm, arm, policy, budget) for arm in order}
            reference = archive_reference
            if reference is None:
                result = self.run(device, case, stage, "reference", "R", policy, 585)
                reference = stage / "reference" / result.get("active_solve", "solve")
        scored = self.compare(case, stage, rows, reference)
        if case.is_relative_to(self.corpus):
            corpus_run = case.parent / "solve"
            reference_verified = read_json(reference / "run/solver.json").get("stable_verified")
            if reference_verified and read_json(case.parent / "record.json").get("status") == "native_held":
                independent = audit(case, corpus_run, reference, SUITE / "compare_fields.py")
                put_json(case.parent / "independent-audit.json", independent)
        put_json(report, scored)
        return scored

    def freeze(self):
        rows = held(self.corpus, {"train", "validation"})
        parents = {}
        for row in rows:
            if row["split"] == "validation":
                parents.setdefault(row["parent"], self.fixture(row["draw_id"]))
        if len(parents) < 2:
            raise ValueError("Two distinct held validation parents are required")
        stage = self.research / "validation"
        stage.mkdir(exist_ok=True)
        models = self.research / "models"
        choices = read_json(models / "pilot-selection.json")
        density = []
        for report in sorted(models.glob("density-*/same-field-fp32.json")):
            name = report.parent.name
            rated = read_json(report)["validated"]
            rates = [max(row["network"]["force_over_C"][key]["rms"] for key in ("pressure", "flory_minus"))
                     for row in rated if not row["fp64"]]
            density.append((median(rates), name))
        seed_models = [models / choices["seed"]] + sorted(models.glob("seed-w*-n32")) + sorted(models.glob("seed-w*-n64"))
        sorted_seed = sorted((min(row["validation_rms"] for row in read_json(path / "train.json")["curve"]), path.name)
                             for path in seed_models if (path / "train.json").is_file())
        policy = {"seed": {"method": "network", "weights": f"models/{sorted_seed[0][1]}/model.pt",
                           "table": "models/wall-table-n8.json", "dtype": "fp32"},
                  "hybrid": {"plugin": "../runtime/hsml-torch-density.so", "weights": f"models/{min(density)[1]}/model.pt",
                             "dtype": "fp32", "cadence": 1, "max_force_error": .002},
                  "validation_parents": list(parents), "density_rank_by_same_field_early_force_rms": density,
                  "seed_rank_by_held_patch_rms": sorted_seed}
        development = self.research / "development-policy.json"
        put_json(development, policy)
        analytic = []
        by_gain = {gain: [] for gain in (.5, 1)}
        for fixture in parents.values():
            subset = stage / fixture.parent.name
            with card(self.args.gpu) as device:
                base = self.run(device, fixture, subset, "initial-interface", "A", development, 80, "--initial-only")
                normal = base["initial"]
                analytic.append(normal)
                self.run(device, fixture, subset, "initial-table", "B", development, 100,
                         "--initial-only", "--seed-kind", "table")
                zero = self.run(device, fixture, subset, "initial-zero", "B", development, 100,
                                "--initial-only", "--seed-kind", "zero")
                if normal != zero["initial"] or zero["seed"]["mode"] != "zero":
                    raise ValueError("The zero correction did not reproduce the native seed residual")
                for gain, values in by_gain.items():
                    model = self.run(device, fixture, subset, f"initial-network-{gain}", "B", development, 100,
                                     "--initial-only", "--seed-gain", str(gain))
                    result = model["initial"]
                    ratio = max(result[key] / max(normal[key], 1e-8) for key in normal)
                    values.append(ratio if model["seed"]["mode"] == "network" else 1e6)
        policy["seed"]["gain"] = min(by_gain, key=lambda gain: median(by_gain[gain]))
        policy["seed"]["guard"] = {label: 1.05 * max(row[label] for row in analytic) for label in analytic[0]}
        values = [limits(self.fixture(row["draw_id"])) for row in rows]
        policy["seed"]["domain"] = {key: [min(row[key] for row in values), max(row[key] for row in values)] for key in values[0]}
        policy["seed"]["validation_initial_ratios"] = by_gain
        put_json(development, policy)

        first = next(iter(parents.values()))
        tested = []
        with card(self.args.gpu) as device:
            for cadence in (1, 2, 4, 8):
                label = f"cadence-{cadence}"
                result = self.run(device, first, stage, label, "C", development, 120, "--cadence", str(cadence))
                events = result.get("evaluator_events", {})
                tested.append((cadence, events.get("native-audit-passed", 0),
                               result.get("timing", {}).get("first_native_s") or 120))
        policy["hybrid"]["cadence"] = min(tested, key=lambda row: (-row[1], row[2], row[0]))[0]
        policy["hybrid"]["validation_cadences"] = tested
        put_json(development, policy)
        pairs = [self.pair(fixture, stage / f"held-{fixture.parent.name}", ORDERS[i % 4], 480, development)
                 for i, fixture in enumerate(parents.values())]
        shadow_stage = stage / f"held-{first.parent.name}"
        with card(self.args.gpu) as device:
            shadow = self.run(device, first, shadow_stage, "shadow", "C", development, 480, "--shadow")
        base = pairs[0]["arms"].get("A", {})
        if base.get("status") == shadow["status"] == "native_held":
            paths = [shadow_stage / arm / row["active_solve"] / "run" for arm, row in (("A", base), ("shadow", shadow))]
            fields = ("observer.csv", "diagnostic-observer.csv", "w_ps.npy", "w_pmma.npy", "phi_ps.npy", "phi_pmma.npy")
            integrity = {}
            for filename in fields:
                hashes = []
                for path in paths:
                    with (path / filename).open("rb") as stream:
                        hashes.append(file_digest(stream, "sha256").hexdigest())
                integrity[filename] = hashes[0] == hashes[1]
            put_json(shadow_stage / "shadow-parity.json", {"bitwise": integrity, "events": shadow.get("evaluator_events", {})})
        ranks = {}
        for arm in "BCD":
            timings = [row["arms"][arm]["held_fields_s"] / row["arms"]["A"]["held_fields_s"]
                       for row in pairs if row.get("scores", {}).get(arm, {}).get("passed")]
            ranks[arm] = {"ratio": median(timings) if timings else None, "passed": len(timings)}
        policy["finalist"] = min(ranks, key=lambda arm: (-ranks[arm]["passed"], ranks[arm]["ratio"] or 100, arm))
        policy["validation_rank"] = ranks
        policy["selection_basis"] = "Training subsets screened on parent-exclusive validation; no test outcomes used"
        policy["files_sha256"] = {}
        for path in (policy["seed"]["weights"], policy["seed"]["table"], policy["hybrid"]["weights"], policy["hybrid"]["plugin"]):
            with (self.research / path).open("rb") as stream:
                policy["files_sha256"][path] = file_digest(stream, "sha256").hexdigest()
        put_json(self.policy, policy)

    def factorial(self):
        policy = read_json(self.policy)
        for filename, expected in policy["files_sha256"].items():
            with (self.research / filename).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Frozen model or runtime changed: {filename}")
        register = read_json(self.corpus / "population/registered-draws.json")
        factorial = register["sealed_factorial"]
        nominal = register["cohorts"]["test"]["nominal"]
        draw_order = factorial + [draw for draw in nominal if draw not in factorial]
        cases = ["HS192", "HS192-B", "HS192-C", *draw_order]
        status = []
        root = self.research / "factorial"
        root.mkdir(exist_ok=True)
        for index, case in enumerate(cases):
            if index % self.args.workers != self.args.slot:
                continue
            archived = isinstance(case, str)
            fixture = self.archived / "fixtures" / case if archived else self.fixture(case)
            if not fixture.is_dir():
                status.append({"case": case, "status": "no durable registered fixture"})
                continue
            reference = self.archived / ("runs/HS01-reference-585" if case == "HS192" else f"holdouts/{case}-reference-585") if archived else None
            arm_order = ORDERS[index % 4] if archived or case in factorial else ("A" + policy["finalist"])[::1 if index % 2 == 0 else -1]
            pair = self.pair(fixture, root / str(case), arm_order, 360 if case in ("HS192-B", "HS192-C") else 480,
                             self.policy, reference)
            status.append({"case": case, "status": pair["status"], "order": arm_order})
            if case == "HS192":
                finalist = policy["finalist"]
                for repeat, repeats in ((2, finalist + "A"), (3, "A" + finalist)):
                    self.pair(fixture, root / f"HS192-pair{repeat}", repeats, 480, self.policy, reference)
        put_json(root / f"worker-{self.args.slot}.json", status)

    def throughput(self):
        root = self.research / "factorial"
        pairs = [read_json(path) for path in sorted(root.glob("*/pair.json"))]
        ratios = {arm: [p["ratios"][arm + "/A"]["held_fields_s"]
                        for p in pairs if arm + "/A" in p.get("ratios", {})] for arm in "BCD"}
        arms = sorted((median(values), arm) for arm, values in ratios.items() if values)
        best = arms[0][1] if arms else None
        rounds = ["A", best] if best else ["A"]
        case_ids = ("HS192", "HS192-B")
        cases = [self.archived / "fixtures" / case for case in case_ids]
        output = self.research / "throughput"
        output.mkdir(exist_ok=True)

        def compete(arm, stage, fixture, gpu, device):
            args = copy(self.args)
            args.gpu = gpu
            return Campaign(args).run(device, fixture, stage, arm, arm, self.policy, 480)

        samples = {}
        for arm in rounds:
            gpus = (self.args.gpu, self.args.second_gpu)
            with card(gpus[0]) as left, card(gpus[1]) as right, ThreadPoolExecutor(max_workers=2) as pool:
                start = time.monotonic()
                futures = {name: pool.submit(compete, arm, output / name, fixture, gpu, device)
                           for name, fixture, gpu, device in zip(case_ids, cases, gpus, (left, right), strict=True)}
                results = {name: task.result() for name, task in futures.items()}
            success = sum(row["status"] == "native_held" for row in results.values())
            seconds = time.monotonic() - start
            samples[arm] = {"exits_wall_s": seconds, "native_held": success, "raw_gpu_wall_s": sum(
                row.get("cold_exit_s", row.get("elapsed_s", 0)) for row in results.values()), "cases": results}
        put_json(output / "paired-throughput.json", {"best_strict_arm": best, "samples": samples,
                                                    "comparison_cases": case_ids})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "factorial", "throughput"))
    for key in ("packet", "data", "archive"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--second-gpu")
    args = parser.parse_args()
    os.environ.update(MATILDA_DIRECT_DEVICE_HOST="1", PYTHONDONTWRITEBYTECODE="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    campaign = Campaign(args)
    if args.phase == "freeze":
        campaign.freeze()
    elif args.phase == "factorial":
        campaign.factorial()
    else:
        if not args.second_gpu or args.second_gpu == args.gpu:
            parser.error("Two distinct GPU UUIDs are required for throughput")
        campaign.throughput()


if __name__ == "__main__":
    main()
