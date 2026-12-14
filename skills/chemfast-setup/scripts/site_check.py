"""Inspect this machine by default. Use --ssh only for a requested remote inventory. Never starts MD."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys

try:
    from importlib import metadata
except ImportError:  # Inventory can run on older login hosts.
    metadata = None


def platform_warning(system):
    if system == "Darwin":
        return ("The PyGAMD CUDA modules used by ChemFAST have no native macOS build "
                "(Apple Silicon or Intel). Local inventory and RDKit input checks are still possible. "
                "Use Linux with an NVIDIA GPU and CUDA for these simulations.")
    if system != "Linux":
        return "Local inspection is available. These simulation workflows require Linux with NVIDIA CUDA."
    return None


def inventory():
    tools = {tool: shutil.which(tool) for tool in
             ("python", "conda", "chemfast", "gmx", "nvidia-smi", "taskset", "flock")}
    result = dict(target="local", hostname=socket.gethostname(), system=platform.system(), python=sys.executable,
                  commands=tools, workdir=str(Path.cwd()), free_bytes=shutil.disk_usage(".").free,
                  allowed_cpus=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                  cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  presq_home=os.environ.get("PRESQ_HOME"))
    warning = platform_warning(result["system"])
    if warning:
        result["platform_warning"] = warning
    if tools["nvidia-smi"]:
        try:
            gpu_info = subprocess.check_output(
                [tools["nvidia-smi"], "--query-gpu=index,uuid,name,memory.free", "--format=csv,noheader"],
                stderr=subprocess.STDOUT, text=True, timeout=20)
            result["gpu_inventory"] = gpu_info.splitlines()
        except subprocess.CalledProcessError as exc:
            result["gpu_error"] = exc.output.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["gpu_error"] = str(exc)
    versions = {}
    for package in ("chemfast", "pygamd", "MDAnalysis", "rdkit", "numpy", "scipy",
                    "numba", "torch", "networkx", "matplotlib", "tqdm"):
        if metadata is None:
            versions[package] = None
            continue
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    result.update(mode="inventory", jobs_submitted=0, package_versions=versions,
                  unchecked=["workflow imports", "force-field files", "GPU allocation",
                             "GPU execution", "physical results"])
    return result


def check(node, workflow):
    warning = platform_warning(platform.system())
    if warning:
        raise SystemExit(warning)
    if socket.gethostname() != node["hostname"]:
        raise SystemExit("Hostname mismatch")
    cpus = [cpu for slot in node["slots"] for cpu in slot["cpus"]]
    if (not cpus or any(not slot["cpus"] for slot in node["slots"])
            or len(cpus) != len(set(cpus)) or set(cpus) - os.sched_getaffinity(0)):
        raise SystemExit("Missing, overlapping or unavailable CPU masks")
    if shutil.disk_usage(".").free < int(node["reserve_bytes"]) + len(node["slots"])*int(node["bytes_per_system"]):
        raise SystemExit("Insufficient space for the reserve and one job per slot")
    gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                                       text=True, timeout=15)
    aliases = {}
    for line in gpu_info.splitlines():
        index, uuid = map(str.strip, line.split(",", 1))
        aliases[index] = aliases[uuid] = uuid
    devices = [aliases.get(str(s["gpu"])) for s in node["slots"]]
    if not all(devices) or len(set(devices)) != len(devices):
        raise SystemExit("GPU unavailable or assigned twice")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        granted = {aliases.get(key.strip()) for key in os.environ["CUDA_VISIBLE_DEVICES"].split(",")}
        if set(devices) - granted:
            raise SystemExit("Configured GPU outside inherited allocation")
    chem, pygamd, gmx = [Path(node[key]) for key in ("chemfast_python", "pygamd_python", "gmx")]
    for path in (chem, pygamd, gmx):
        if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
            raise SystemExit(f"Expected an absolute executable path: {path}")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(chem.parent), str(gmx.parent), env["PATH"]])
    env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    imports = "import chemfast, rdkit, numpy, scipy, numba, matplotlib, tqdm; from chemfast.cli import main; "
    if workflow == "polymer":
        imports += ("import torch, networkx, MDAnalysis; from numba import cuda; "
                    "from chemfast.cg.pipeline import get_cgff_parameters; "
                    "from chemfast.conf.misc import _density_optim; "
                    "sys.exit(0 if torch.cuda.is_available() and cuda.is_available() else 'Torch/Numba CUDA unavailable')")
    else:
        imports += "from MDAnalysis.lib.formats.libmdaxdr import XTCFile"
        for tool in ("git", "bash", "sed", "flock", "awk", "patch", "tar", "cmp", "cp"):
            if not shutil.which(tool, path=env["PATH"]):
                raise SystemExit(f"Missing tool: {tool}")
        if chem.name != "python" or gmx.name != "gmx":
            raise SystemExit("PI requires python and gmx command names in PATH")
        if not Path(node["presq_home"]).is_absolute():
            raise SystemExit("Use an absolute PreSQ checkout path")
        expected = (Path(__file__).resolve().parents[1] / "assets/upstream-revision.txt").read_text().strip()
        rev = subprocess.check_output(["git", "-C", node["presq_home"], "rev-parse", "HEAD"], text=True)
        if rev.strip() != expected:
            raise SystemExit("Wrong PreSQ revision")
        subprocess.run([chem.with_name("chemfast"), "prepare_cg", "--help"], env=env,
                       stdout=subprocess.DEVNULL, check=True, timeout=120)
    subprocess.run([chem, "-c", "import sys; " + imports], env=env, check=True, timeout=120)
    subprocess.run([pygamd, "-c", "from poetry import cu_gala, molgen, numerical"], env=env, check=True, timeout=120)
    info = subprocess.check_output([gmx, "--version"], text=True, env=env, timeout=30)
    print(info)
    if not any("gpu support" in line.lower() and "cuda" in line.lower() for line in info.splitlines()):
        raise SystemExit("No CUDA build detected in gmx --version")
    print("Executable checks passed. Verify grants, force-field data and a pilot separately.")


def save_env(node, path, pi):
    folders = [Path(node[k]).parent for k in ("chemfast_python", "gmx")]
    exports = ['export PATH=' + shlex.quote(os.pathsep.join(map(str, folders))) + ':"$PATH"',
               "export PYGAMD_PYTHON=" + shlex.quote(node["pygamd_python"])]
    if pi:
        exports.append("export PRESQ_HOME=" + shlex.quote(node["presq_home"]))
    with path.open("x", encoding="utf-8") as out:
        out.write("\n".join(exports) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nodes", type=Path)
    cli.add_argument("--node")
    cli.add_argument("--ssh", help="Read-only inventory via an existing SSH alias")
    cli.add_argument("--report", type=Path, help="Save inventory JSON locally to a new file")
    cli.add_argument("--write-env", type=Path)
    cli.add_argument("--workflow", choices=["polymer", "pi", "both"])
    args = cli.parse_args()
    if bool(args.workflow) != bool(args.nodes):
        cli.error("Provide --workflow when checking a node, omit it for inventory")
    if args.report and args.nodes:
        cli.error("--report is for local or SSH inventory only")
    if args.ssh is not None:
        if args.nodes or args.node or args.write_env or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.ssh):
            cli.error("For SSH inventory supply only --ssh and an existing SSH alias")
        raw = subprocess.check_output(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.ssh, "python3", "-B", "-"],
            input=Path(__file__).read_bytes(), timeout=60)
        report = json.loads(raw)
        report.update(target="ssh", ssh_alias=args.ssh)
    if args.write_env and not args.nodes:
        cli.error("--write-env requires a checked node")
    if bool(args.nodes) != bool(args.node):
        cli.error("Use --nodes and --node together")
    if args.nodes:
        node = json.loads(args.nodes.read_text(encoding="utf-8-sig"))["nodes"][args.node]
        modes = ["polymer", "pi"] if args.workflow == "both" else [args.workflow]
        for mode in modes:
            check(node, mode)
        if args.write_env:
            save_env(node, args.write_env, "pi" in modes)
    else:
        if args.ssh is None:
            report = inventory()
        output = json.dumps(report, indent=2)
        if args.report:
            with args.report.open("x", encoding="utf-8") as handle:
                handle.write(output + "\n")
        print(output)
