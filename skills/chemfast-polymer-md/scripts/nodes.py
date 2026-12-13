#!/usr/bin/env python3
"""Split a manifest across explicit compute slots and run the local partition."""

import argparse
import csv
import json
import os
import re
import shutil
import socket
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
FIELDS = ["mol_id", "smiles", "primary_family", "repeat_atoms"]


def read_tasks(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"mol_id", "smiles"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} needs mol_id and smiles columns")
        tasks = [{key: (row.get(key) or "").strip() for key in FIELDS} for row in reader]
    ids = [row["mol_id"] for row in tasks]
    if len(set(ids)) != len(ids) or any(not ID.fullmatch(i) for i in ids):
        raise ValueError(f"Duplicate or invalid mol_id in {path}")
    if any(not row["smiles"] or
           (row["repeat_atoms"] and not re.fullmatch(r"[1-9][0-9]*", row["repeat_atoms"]))
           for row in tasks):
        raise ValueError("PSMILES must be present and supplied repeat_atoms must be positive integers")
    return tasks


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_nodes(path):
    nodes = json.loads(path.read_text(encoding="utf-8"))["nodes"]
    if not nodes or any(not ID.fullmatch(name) for name in nodes):
        raise ValueError("Configure at least one safe node name")
    for name, node in nodes.items():
        slots = node["slots"]
        gpus = [str(slot["gpu"]) for slot in slots]
        cpus = [cpu for slot in slots for cpu in slot["cpus"]]
        if not slots or len(set(gpus)) != len(gpus) or any(not slot["cpus"] for slot in slots):
            raise ValueError(f"{name}: each slot needs a unique GPU and a nonempty CPU mask")
        if len(cpus) != len(set(cpus)) or any(type(cpu) is not int or cpu < 0 for cpu in cpus):
            raise ValueError(f"{name}: CPU masks overlap or contain invalid CPU IDs")
        if int(node.get("capacity", 0)) < 0 or int(node["reserve_bytes"]) < 0 or int(node["bytes_per_system"]) < 1:
            raise ValueError(f"{name}: invalid capacity, disk reserve, or per-system budget")
    return nodes


def validated_tasks(path, report=False):
    tasks = read_tasks(path)
    from generate_predefined_cg import build_config
    if not tasks:
        raise ValueError("Empty polymer manifest")
    for task in tasks:
        try:
            _, chains, atoms = build_config(task["smiles"])
            if report:
                print(f"{task['mol_id']}: {chains} chains x {atoms} atoms = {chains * atoms}")
        except ValueError as exc:
            raise ValueError(f"{task['mol_id']}: {exc}") from exc
    return tasks


def plan(args):
    tasks, nodes = validated_tasks(args.tasks), read_nodes(args.nodes)
    assigned = {name: [] for name in nodes}
    order = [name for name in sorted(nodes) for _ in nodes[name]["slots"]]
    if sum(int(node.get("capacity", len(tasks))) for node in nodes.values()) < len(tasks):
        raise ValueError("Combined node capacity is smaller than the manifest")
    next_slot = 0
    for task in tasks:
        for _ in order:
            node = order[next_slot % len(order)]
            next_slot += 1
            if len(assigned[node]) < int(nodes[node].get("capacity", len(tasks))):
                assigned[node].append(task)
                break
    args.out.mkdir(parents=True, exist_ok=False)
    for node, subset in assigned.items():
        directory = args.out / node
        directory.mkdir()
        write_csv(directory / "tasks.csv", FIELDS, subset)
        (directory / "node.json").write_text(json.dumps(nodes[node], indent=2) + "\n", encoding="utf-8")
        print(f"{node}: {len(subset)} systems")


def local_checks(node, root, runner):
    if node["hostname"] != socket.gethostname():
        raise ValueError(f"Expected hostname {node['hostname']}, found {socket.gethostname()}")
    allowed = os.sched_getaffinity(0)
    cpu_ids = {cpu for slot in node["slots"] for cpu in slot["cpus"]}
    if cpu_ids - allowed or len(allowed - cpu_ids) < 2:
        raise ValueError("Use permitted CPUs and keep at least two eligible logical CPUs unassigned")
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    aliases = {}
    for line in out.splitlines():
        index, uuid = (part.strip() for part in line.split(",", 1))
        aliases[index] = aliases[uuid] = uuid
    node_gpus = [aliases.get(str(slot["gpu"])) for slot in node["slots"]]
    if not all(node_gpus) or len(set(node_gpus)) != len(node_gpus):
        raise ValueError("Configured GPUs must exist and identify distinct devices")
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited is not None:
        granted = {entry.strip() for entry in inherited.split(",")}
        if not set(node_gpus).issubset(granted):
            raise ValueError("For this static node runner, the inherited CUDA GPU grant must list the assigned UUIDs")
    if shutil.disk_usage(root).free < int(node["reserve_bytes"]):
        raise ValueError("Free space is below reserve_bytes")
    subprocess.run([node["chemfast_python"], "-c",
                    "import MDAnalysis, numpy, scipy, networkx, numba, torch; from rdkit import Chem; from chemfast.cli import main; "
                    "from chemfast.cg.pipeline import get_cgff_parameters"], check=True)
    subprocess.run([node["pygamd_python"], "-c", "from poetry import molgen, cu_gala, numerical"], check=True)
    subprocess.run([node["gmx"], "--version"], check=True)
    subprocess.run([node["chemfast_python"], str(runner), "--help"], check=True,
                   stdout=subprocess.DEVNULL)
    return node_gpus


def last_record(root, name):
    paths = sorted((root / name).glob("*/result.json"))
    if not paths:
        return {"status": "pending"}
    return json.loads(paths[-1].read_text(encoding="utf-8"))


def status(root, tasks):
    results = []
    for task in tasks:
        name = task["mol_id"]
        record = last_record(root, name)
        results.append({"mol_id": name, "status": record["status"], "stage": record.get("stage", ""),
                        "modeling": record.get("modeling", ""), "evaluation": record.get("evaluation", ""),
                        "production": record.get("production", ""), "analysis": record.get("analysis", ""),
                        "seconds": round(sum(record.get("seconds", {}).values()), 3),
                        "error": record.get("error", "")})
    write_csv(root / "summary.csv", ["mol_id", "status", "stage", "modeling", "evaluation", "production", "analysis", "seconds", "error"],
              results)
    print(dict(Counter(row["status"] for row in results)))
    return all(row["status"] == "success" for row in results)


def run_node(args):
    directory = args.assignment.resolve()
    tasks = read_tasks(directory / "tasks.csv")
    node = json.loads((directory / "node.json").read_text(encoding="utf-8"))
    root = directory / "runs"
    runner = args.runner.resolve()
    if args.status:
        root.mkdir(exist_ok=True)
        status(root, tasks)
        return 0
    gpu_uuids = local_checks(node, directory, runner)
    if args.check:
        return 0
    import fcntl
    import signal
    from datetime import datetime, timezone
    from threading import Event

    root.mkdir(exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop = Event()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        queue = Queue()
        for row in tasks:
            state = last_record(root, row["mol_id"])["status"]
            if state != "success" and (state == "pending" or args.retry):
                queue.put(row)
        def worker(slot, uuid):
            cpu_list = ",".join(map(str, slot["cpus"]))
            minimum_free = int(node["reserve_bytes"]) + len(node["slots"]) * int(node["bytes_per_system"])
            while not stop.is_set() and shutil.disk_usage(root).free >= minimum_free:
                try:
                    row = queue.get_nowait()
                except Empty:
                    break
                output = root / row["mol_id"] / stamp
                command = ["taskset", "-c", cpu_list, node["chemfast_python"], str(runner),
                           "--mol-id", row["mol_id"], "--smiles", row["smiles"], "--out-dir", str(output), "--gpu", uuid,
                           "--threads", str(len(slot["cpus"])), "--pygamd-python", node["pygamd_python"],
                           "--gmx", node["gmx"]]
                if row["repeat_atoms"]:
                    command.extend(["--repeat-atoms", row["repeat_atoms"]])
                print(f"{row['mol_id']} {uuid}", flush=True)
                with subprocess.Popen(command, start_new_session=True) as process:
                    while not stop.is_set():
                        try:
                            process.wait(timeout=1)
                            break
                        except subprocess.TimeoutExpired:
                            continue
                    if process.poll() is None:
                        process.terminate()
                    rc = process.wait()
                if not (output / "result.json").exists():
                    output.mkdir(parents=True, exist_ok=True)
                    (output / "result.json").write_text(json.dumps({
                        "status": "failed", "stage": "launch", "error": f"Runner exit {rc}"
                    }) + "\n", encoding="utf-8")

        previous = {sig: signal.signal(sig, lambda *_: stop.set())
                    for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            with ThreadPoolExecutor(max_workers=len(node["slots"])) as executor:
                for _ in executor.map(worker, node["slots"], gpu_uuids):
                    pass
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        held = queue.qsize()
    complete = status(root, tasks)
    if stop.is_set():
        print(f"Queue interrupted. {held} assigned jobs remain pending.")
        return 130
    if held:
        print(f"{held} jobs remain pending because of the disk reserve")
    return int(not complete)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    validate = sub.add_parser("validate", help="Check PSMILES and estimate atom counts without running MD")
    validate.add_argument("--tasks", type=Path, required=True)
    split = sub.add_parser("plan", help="Assign systems to nodes without launching jobs")
    split.add_argument("--nodes", type=Path, required=True)
    split.add_argument("--tasks", type=Path, required=True)
    split.add_argument("--out", type=Path, required=True)
    local = sub.add_parser("local", help="Run the standard ChemFAST workflow on this node",
                           description="Build each polymer, screen at 400 K for 100 ps, then run 33 ns of MD "
                                       "and report six properties at 600, 800, 900 and 1000 K. "
                                       "Each GPU slot processes its queue serially.")
    local.add_argument("assignment", type=Path)
    local.add_argument("--runner", type=Path, default=Path(__file__).resolve().with_name("run_system.py"))
    group = local.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Check node resources without launching jobs")
    group.add_argument("--status", action="store_true", help="Summarize existing runs without launching jobs")
    group.add_argument("--retry", action="store_true", help="Include unsuccessful systems alongside pending ones")
    args = cli.parse_args()
    if args.action == "validate":
        validated_tasks(args.tasks, report=True)
        return 0
    if args.action == "plan":
        plan(args)
        return 0
    return run_node(args)


if __name__ == "__main__":
    raise SystemExit(main())
