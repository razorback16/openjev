"""docker/hardware: every preset has a settings file per model, named for the model, which
docker-compose.yml's services load; one-GPU presets mark themselves so the paired services refuse
to start (docker/entrypoint.sh) and the solo service runs the model alone."""
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PRESETS = sorted(p for p in (ROOT / "docker" / "hardware").iterdir() if p.is_dir())
ONE_GPU = {"rtx3090", "rtx4090"}
BACKEND = {"pplx-decider-v1.3": "decider", "diffusiongemma-26b": "diffusiongemma"}


def settings(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if line and not line.startswith("#"))


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.name)
def test_each_preset_has_a_file_per_model(preset):
    assert sorted(f.name for f in preset.glob("*.env")) == sorted(f"{m}.env" for m in BACKEND)
    for model, backend in BACKEND.items():
        s = settings(preset / f"{model}.env")
        assert s["OPENJEV_BACKEND"] == backend
        assert (s.get("OPENJEV_ONE_MODEL") == "1") == (preset.name in ONE_GPU)


def test_one_gpu_presets_exist():
    assert ONE_GPU <= {p.name for p in PRESETS}


@pytest.mark.parametrize("paired", ["1", ""])
def test_entrypoint_refuses_paired_services_on_one_gpu(paired, tmp_path):
    env = {"PATH": str(tmp_path), "OPENJEV_ONE_MODEL": "1", "OPENJEV_PAIRED": paired,
           "OPENJEV_UPSTREAM": "http://unused", "OPENJEV_BACKEND": "decider"}
    # past the check, OPENJEV_UPSTREAM makes it exec `python -m openjev`, which an empty PATH
    # doesn't have (127)
    r = subprocess.run([shutil.which("bash"), str(ROOT / "docker" / "entrypoint.sh")], env=env, capture_output=True, text=True,
                       timeout=30)
    if paired:
        assert r.returncode == 1 and "docker compose up -d solo" in r.stderr
    else:
        assert r.returncode == 127 and "docker compose up -d solo" not in r.stderr
