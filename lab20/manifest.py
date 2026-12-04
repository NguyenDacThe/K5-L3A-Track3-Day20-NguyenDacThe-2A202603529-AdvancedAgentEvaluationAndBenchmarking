"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import check_lockfile, sha256_file, tree_sha256, verify_checksums, verify_harness_pin, verify_pin

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    runs = sum(sprint["full_runs"] for sprint in sprint_plan["sprints"].values()) + sprint_plan["regression_runs"]
    cost = full_run_cost_usd * runs * (1 + sprint_plan["safety_margin"])
    microdollars = round(cost * 1_000_000)
    return math.ceil(microdollars / 10_000) / 100


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    benchmark = verify_pin(BENCH_DIR)
    if not benchmark["ok"]:
        raise ValueError("benchmark tree does not match PIN.json")
    task_ids_file = SLICES / "retail_dev_task_ids.json"
    if not verify_checksums(SLICES / "SHA256SUMS").get(task_ids_file.name):
        raise ValueError("original retail task IDs do not match SHA256SUMS")
    tasks = json.loads(task_ids_file.read_text(encoding="utf-8"))
    task_ids = tasks["task_ids"] if isinstance(tasks, dict) else tasks
    lock_path = ROOT / "requirements.lock"
    lock = check_lockfile(lock_path)
    if not lock["ok"]:
        raise ValueError("installed dependencies do not match requirements.lock: " + ", ".join(lock["mismatches"]))

    registry = load_yaml(CONFIG / "models.yaml")
    config = load_yaml(CONFIG / "eval_config.yaml")
    origin = harness_commit_sha()
    release = verify_harness_pin(HARNESS_DIR)
    target = registry["targets"][model]
    user_sim = registry["simulators"][simulator]
    prompt = ROOT / registry["harnesses"][harness]["system_prompt"]
    rel = baseline["reliability"]
    econ = baseline["economics"]
    budget = compute_budget_cap(econ["full_run_cost_usd"], load_yaml(CONFIG / "sprint_plan.yaml"))
    return {
        "team_name": team_name,
        "frozen_at": datetime.now(ICT).isoformat(timespec="seconds") if frozen_at is None else frozen_at,
        "benchmark": {
            "name": "tau2-bench-retail",
            "repo_commit_sha": benchmark["commit_sha"],
            "task_ids_sha256": sha256_file(task_ids_file),
            "total_tasks": len(task_ids),
            "evaluated_tasks": rel["N_tasks"],
            "audit_exclusions": exclusions,
        },
        "harness": {
            "git_commit_sha": origin["sha"],
            "sha_source": origin["source"],
            "dirty": origin["dirty"],
            "release_sha": release["release_sha"],
            "release_tree_match": release["ok"],
            "system_prompt_sha256": sha256_file(prompt),
        },
        "models": {
            "target_model": target["snapshot"],
            "target_params": target["params"],
            "user_simulator": user_sim["snapshot"],
            "simulator_params": user_sim["params"],
        },
        "protocol": {
            "k": k,
            "n_trials": n_trials,
            **config["guardrails"],
            "seed": config["seed"],
            "hard_budget_cap_usd_n21_n23": budget,
        },
        "baseline_metrics": {
            "pass_1": round(rel["pass_1"], 4),
            "pass_k": round(rel["pass_k"], 4),
            "ci_95_pass_k": [round(bound, 4) for bound in rel["pass_k_bootstrap_ci"]],
            "cost_per_solved_task_usd": round(econ["cost_per_solved_task_usd"], 4),
            "latency_per_solved_task_sec": round(econ["latency_per_solved_task_sec"], 2),
            "p50_latency_sec": round(econ["p50_latency_sec"], 2),
            "p95_latency_sec": round(econ["p95_latency_sec"], 2),
            "eval_overhead_usd": round(econ["eval_overhead_usd"], 4),
            "full_run_cost_usd": round(econ["full_run_cost_usd"], 4),
        },
        "environment": {
            "python": lock["python"],
            "requirements_lock_sha256": sha256_file(lock_path),
            "packages": lock["packages"],
        },
    }


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    if not isinstance(m, dict):
        return ["manifest must be a mapping"]
    problems = []

    def section(name: str) -> dict:
        value = m.get(name)
        if isinstance(value, dict):
            return value
        problems.append(f"{name} must be a mapping")
        return {}

    def numeric(value) -> bool:
        return isinstance(value, (float, int)) and not isinstance(value, bool)

    team = m.get("team_name")
    if not isinstance(team, str) or not team.strip() or any(char in team for char in "<>"):
        problems.append("team_name must be a personal identifier without angle brackets")
    try:
        timestamp = datetime.fromisoformat(m.get("frozen_at"))
        if timestamp.utcoffset() is None:
            raise ValueError("timezone missing")
    except (TypeError, ValueError):
        problems.append("frozen_at must be an ISO-8601 timestamp with a timezone")

    benchmark, harness = section("benchmark"), section("harness")
    for group, contents, key, pattern in (
        ("benchmark", benchmark, "repo_commit_sha", SHA1_RE),
        ("benchmark", benchmark, "task_ids_sha256", SHA256_RE),
        ("harness", harness, "git_commit_sha", SHA1_RE),
        ("harness", harness, "system_prompt_sha256", SHA256_RE),
    ):
        value = contents.get(key)
        if not isinstance(value, str) or not pattern.fullmatch(value):
            problems.append(f"{group}.{key} must be a lowercase hex digest of the required length")
    if harness.get("dirty") is True:
        problems.append("harness has uncommitted changes")

    exclusions = benchmark.get("audit_exclusions")
    if not isinstance(exclusions, list):
        problems.append("benchmark.audit_exclusions must be a list")
    else:
        for index, entry in enumerate(exclusions):
            if (not isinstance(entry, dict) or not isinstance(entry.get("id"), str)
                    or not entry["id"].strip() or entry.get("reason") not in ("Ambiguous-Instruction", "Checker-Bug")):
                problems.append(f"benchmark.audit_exclusions[{index}] requires an id and an allowed reason")

    models = section("models")
    for key in ("target_model", "user_simulator"):
        value = models.get(key)
        if not isinstance(value, str) or not value.strip() or any(s in value.lower() for s in ("latest", "preview")):
            problems.append(f"models.{key} must identify a pinned snapshot")

    protocol = section("protocol")
    k, n_trials = protocol.get("k"), protocol.get("n_trials")
    if type(k) is not int or type(n_trials) is not int or not 1 <= k <= n_trials:
        problems.append("protocol requires integer 1 <= k <= n_trials")
    cap = protocol.get("hard_budget_cap_usd_n21_n23")
    if not numeric(cap) or not 0 < cap < math.inf:
        problems.append("protocol.hard_budget_cap_usd_n21_n23 must be finite and positive")

    metrics = section("baseline_metrics")
    for key in ("pass_1", "pass_k"):
        value = metrics.get(key)
        if not numeric(value) or not 0 <= value <= 1:
            problems.append(f"baseline_metrics.{key} must be in [0, 1]")
    ci, pass_k = metrics.get("ci_95_pass_k"), metrics.get("pass_k")
    if (not isinstance(ci, list) or len(ci) != 2 or not all(numeric(bound) for bound in ci)
            or not numeric(pass_k) or not 0 <= ci[0] <= pass_k <= ci[1] <= 1):
        problems.append("baseline_metrics.ci_95_pass_k must be a two-bound interval containing pass_k")
    economic_keys = ["cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec", "eval_overhead_usd"]
    economic_keys.extend(key for key in ("p50_latency_sec", "full_run_cost_usd") if key in metrics)
    for key in economic_keys:
        value = metrics.get(key)
        if not numeric(value) or not value >= 0:
            problems.append(f"baseline_metrics.{key} must be nonnegative")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
