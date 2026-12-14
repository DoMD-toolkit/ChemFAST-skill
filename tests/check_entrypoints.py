"""Offline tests for read-only inspection, execution boundaries and batch status."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

skills = Path(__file__).resolve().parents[1] / "skills"
aa = skills / "chemfast-polymer-md"
site = skills / "chemfast-setup/scripts/site_check.py"
sys.path.insert(0, str(aa / "scripts"))
import nodes
import run_system as runner


def check_inspection(root):
    output = subprocess.check_output([sys.executable, "-B", site], cwd=root)
    result = json.loads(output)
    assert result["jobs_submitted"] == 0 and result["mode"] == "inventory"
    assert "MDAnalysis" in result["package_versions"] and not list(root.iterdir())
    report = root / "environment_report.json"
    with patch.object(sys, "argv", [str(site), "--ssh", "gpu-a", "--report", str(report)]), \
            patch.object(subprocess, "check_output", return_value=output) as ssh, \
            patch.object(subprocess, "Popen", side_effect=AssertionError("Unexpected process")), \
            redirect_stdout(io.StringIO()):
        runpy.run_path(str(site), run_name="__main__")
    ssh.assert_called_once()
    assert ssh.call_args.args[0][-4:] == ["gpu-a", "python3", "-B", "-"]
    assert json.loads(report.read_text())["ssh_alias"] == "gpu-a"
    assert list(root.iterdir()) == [report]
    print("Inventory: no implicit writes, mocked SSH and local JSON OK")


def check_stops(root):
    def pack(sdf, gro, count, target):
        sdf.touch()
        gro.touch()
        return target

    config, chains, atoms = runner.build_config("*CC*")
    for profile in nodes.PROFILES:
        out = root / profile
        (out / "aa").mkdir(parents=True)
        (out / "aa/atomistic.sdf").write_text("mock")
        (out / "config.json").write_text(json.dumps(config))
        args = SimpleNamespace(smiles="*CC*", repeat_atoms=None, out_dir=out, threads=1,
                               gpu="0", pygamd_python=sys.executable, cg_timeout=5,
                               gmx="gmx", maxwarn=10, profile=profile)
        record = {"seconds": {}, "density_attempts": []}
        with patch.object(subprocess, "Popen") as process, patch.object(runner, "produce") as produce, \
                patch.object(runner, "check_gro", return_value=chains * atoms), \
                patch.object(runner, "validate_topology"), patch.object(runner, "check_density", pack), \
                patch.object(runner, "em_force", return_value=100), \
                patch.object(runner, "completed_eq", return_value=100000):
            process.return_value.__enter__.return_value.wait.return_value = 0
            runner.run_system(args, record, lambda: None)
            assert record["em"] == "success"
            assert produce.call_count == int(profile in ("standard", "full"))
            if profile == "model":
                assert record["stage"] == "em_mdrun" and not (out / "evaluation/eq_try").exists()
            elif profile == "screen":
                assert record["stage"] == "eq_mdrun" and record["evaluation"] == "success"
            else:
                cmd = process.call_args.args[0]
                assert cmd[cmd.index("--profile") + 1] == profile
                assert record["analysis"] == "success"
    print("Model, screen, standard and extended stopping points OK")


def check_plans(root):
    cli = [sys.executable, "-B", aa / "scripts/nodes.py"]
    inputs = root / "assignments"
    subprocess.run([*cli, "plan", "--nodes", aa / "assets/nodes.example.json",
                    "--tasks", aa / "assets/examples.csv", "--profile", "model",
                    "--pilot-hours", "1.25", "--out", inputs], check=True)
    node = inputs / "node-a"
    assert json.loads((node / "node.json").read_text())["profile"] == "model"
    for flags in ([], ["--check", "--run"], ["--status", "--retry"]):
        result = subprocess.run([*cli, "local", node, *flags], capture_output=True)
        assert result.returncode == 2
    subprocess.run([*cli, "local", node, "--status"], check=True)
    assert not (node / "runs").exists()
    ids = [row["mol_id"] for row in nodes.read_tasks(node / "tasks.csv")]
    for i, state in enumerate(["failed", "success"]):
        attempt = node / "runs" / ids[0] / str(i)
        attempt.mkdir(parents=True)
        (attempt / "result.json").write_text(json.dumps({"status":state, "seconds":{"test":120}}))
    assert nodes.snapshot([node]) == {"success":1, "pending":1}
    assert not (node / "runs/summary.csv").exists()
    print("Plan, explicit dispatch, read-only progress and retry counting OK")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        root = Path(directory)
        check_inspection(root)
        check_stops(root)
        check_plans(root)
