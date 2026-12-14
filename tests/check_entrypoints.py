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
    assert result["target"] == "local" and "ssh_alias" not in result
    assert "MDAnalysis" in result["package_versions"] and not list(root.iterdir())
    for system in ("Linux", "Darwin", "Windows"):
        with patch.object(sys, "argv", [str(site)]), patch("platform.system", return_value=system), \
                patch("shutil.which", return_value=None), \
                patch.object(subprocess, "Popen", side_effect=AssertionError("Unexpected connection")), \
                redirect_stdout(io.StringIO()) as stdout:
            module = runpy.run_path(str(site), run_name="__main__")
            local = json.loads(stdout.getvalue())
            assert local["target"] == "local" and local["jobs_submitted"] == 0
            assert ("platform_warning" in local) == (system != "Linux")
            if system == "Darwin":
                assert "PyGAMD" in local["platform_warning"] and "macOS" in local["platform_warning"]
                try:
                    module["check"]({}, "polymer")
                except SystemExit as exc:
                    assert str(exc) == local["platform_warning"]
                else:
                    raise AssertionError("macOS passed GPU workflow validation")
    report = root / "environment_report.json"
    with patch.object(sys, "argv", [str(site), "--ssh", "gpu-a", "--report", str(report)]), \
            patch.object(subprocess, "check_output", return_value=output) as ssh, \
            patch.object(subprocess, "Popen", side_effect=AssertionError("Unexpected process")), \
            redirect_stdout(io.StringIO()):
        runpy.run_path(str(site), run_name="__main__")
    ssh.assert_called_once()
    assert ssh.call_args.args[0][-4:] == ["gpu-a", "python3", "-B", "-"]
    remote = json.loads(report.read_text())
    assert remote["target"] == "ssh" and remote["ssh_alias"] == "gpu-a"
    assert list(root.iterdir()) == [report]
    print("Inventory: local default, macOS warning, explicit SSH and no implicit writes OK")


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
    plan = subprocess.run([*cli, "plan", "--nodes", aa / "assets/nodes.example.json",
                           "--tasks", aa / "assets/examples.csv", "--profile", "model",
                           "--out", inputs], check=True, capture_output=True, text=True)
    assert "H replaces the two outermost *" in plan.stdout
    assert "wall time" not in plan.stdout and "pilot" not in plan.stdout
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
    with redirect_stdout(io.StringIO()) as status:
        assert nodes.snapshot([node]) == {"success":1, "pending":1}
    assert "hours" not in status.getvalue() and " h " not in status.getvalue()
    assert not (node / "runs/summary.csv").exists()
    print("Plan, explicit dispatch, read-only progress and retry counting OK")


def check_previews(root):
    from inspect_psmiles import inspect
    from model_report import build, screen_traces
    from fetch_model import fetch

    data = inspect("*C(=S)N(*)c1ccccc1", root / "inspection")
    assert data["shortest_path_elements"] == ["C", "N"]
    assert data["chain_motifs"]["thiourea"] == 9 and data["chain_motifs"]["N-H sites"] == 1
    assert data["chain"]["atoms"] == 10 * data["repeat"]["atoms"] + 2

    def energy(command, **kwargs):
        Path(command[command.index("-o") + 1]).write_text(
            '@ s0 legend "Density"\n@ s1 legend "Pressure"\n@ s2 legend "Potential"\n'
            '@ s3 legend "Temperature"\n0 800 20 -400 0\n100 950 30 -500 400\n')

    with patch.object(subprocess, "run", energy):
        screen_traces("eq1.edr", "gmx", root)
    assert (root / "energy.csv").read_text().splitlines()[-1] == "100,-500,400,30,0.95"
    assert (root / "energy.png").stat().st_size > 0

    case = root / "model"
    (case / "evaluation/em/em0.gro").touch()
    (case / "aa/system.top").touch()
    (case / "result.json").write_text(json.dumps(dict(
        em="success", mol_id="PE", smiles="*CC*", em_fmax_kj_mol_nm=500, target_density_g_cm3=.8)))
    frame = dict(chains=323, atoms=20026, box_nm=[7, 7, 7], density_g_cm3=.8,
                 topology_charge_e=0, source="em0.gro")
    with patch("model_report.structures", return_value=frame), patch("model_report.screen_traces") as traces:
        result = build(case, root / "bundle", "gmx")
        traces.assert_not_called()

    def scp(command, **kwargs):
        Path(command[-1]).write_bytes(Path(result["archive"]).read_bytes())

    with patch.object(subprocess, "run", scp):
        try:
            fetch("gpu-a", "/case/model.zip", "bad", root / "retrieved")
        except ValueError as exc:
            assert "checksum" in str(exc) and not (root / "retrieved").exists()
        else:
            raise AssertionError("Invalid digest accepted")
        page = fetch("gpu-a", "/case/model.zip", result["sha256"], root / "retrieved")
    assert "Default end caps" in page.read_text(encoding="utf-8")
    assert "energy.png" not in page.read_text(encoding="utf-8")
    assert json.loads((page.parent / "chemistry.json").read_text())["chain"]["formula"] == "C20H42"
    argv = ["run_system.py", "--out-dir", str(root / "finished"), "--profile", "model", "--smiles", "*CC*"]
    with patch.object(sys, "argv", argv), patch.object(runner, "run_system"), \
            patch("model_report.build", side_effect=ValueError("preview unavailable")), \
            patch("signal.signal"), patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0"}), \
            redirect_stdout(io.StringIO()):
        assert runner.main() == 0
    final = json.loads((root / "finished/result.json").read_text())
    assert final["status"] == "success" and "preview unavailable" in final["model_report"]["error"]
    print("PSMILES inspection, model archive, energy columns and checked retrieval OK")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        root = Path(directory)
        check_inspection(root)
        check_stops(root)
        check_plans(root)
        check_previews(root)
