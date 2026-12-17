"""Build an offline Windows x64 demo zip from the prepared default gallery."""

import argparse
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.makezip import collect_files, git_files, write_zip
from src.config import DEFAULT_CONFIG, load_config
from src.data import gallery_path

TOP = "IR-Demo"
MODELS = ("clip", "siglip", "dinov2", "phash")
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
LAUNCHER = r"""@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "IR_CONFIG=%CD%\configs\default.yaml"
set "IR_DEMO_AUTH="
set "HF_HOME=%CD%\models"
set "HF_HUB_CACHE=%HF_HOME%\hub"
set "HUGGINGFACE_HUB_CACHE=%HF_HUB_CACHE%"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "GRADIO_ANALYTICS_ENABLED=False"
echo Open http://127.0.0.1:7860 in your browser when the demo is ready.
echo Press Ctrl+C in this window to stop both services.
"runtime\python.exe" run.py --host 127.0.0.1 --port 7860 --offline
if errorlevel 1 pause
"""
PROBE = """from src.config import load_config, resolve_path
from src.data import read_manifest
from src.pipeline import SearchEngine

cfg = load_config()
engine = SearchEngine.from_cache(cfg, lazy_flat=True, lazy_tags=True)
expected_ids = {row["image_id"] for row in read_manifest(resolve_path(cfg, "data") / "gallery.json")}
for representation in ("clip", "siglip", "dinov2", "phash", "fusion", "fusion_nococo"):
    if engine.gallery_ids(representation) != expected_ids:
        raise SystemExit(f"{representation}: cached IDs do not match gallery.json")
for representation in ("clip", "siglip", "dinov2"):
    for kind in ("cluster", "hnsw", "ivfpq"):
        if set(engine.index_for(representation, kind).ids.tolist()) != expected_ids:
            raise SystemExit(f"{representation}@{kind}: cached IDs do not match gallery.json")
"""


def project_files(cfg):
    """Check required gallery files and collect only files used by the demo."""
    data = Path(cfg["paths"]["data"])
    cache = Path(cfg["paths"]["cache"])
    required = [data / f for f in ("gallery.json", "queries_semantic.json",
                                   "queries_box.json", "queries_holidays.json")]
    for rep in MODELS:
        for kind in ("flat",) if rep == "phash" else ("flat", "cluster", "hnsw", "ivfpq"):
            payload = "cluster.npz" if kind == "cluster" else "index.faiss"
            required.extend(cache / rep / kind / f for f in ("meta.json", "ids.npy", payload))
    for variant in cfg["tags"]["variants"]:
        required.extend(cache / variant / f for f in ("tagger.json", "text_emb.npy", "vocab.json",
                                                       "dictionary.txt", "postings.txt"))
    missing = [p for p in required if not (ROOT / p).is_file()]
    if missing:
        raise ValueError("Missing prepared files: " + ", ".join(map(str, missing[:8]))
                         + ". Run the README data and index preparation steps first.")

    for name in ("gallery.json", "queries_semantic.json", "queries_box.json", "queries_holidays.json"):
        records = json.loads((ROOT / data / name).read_text(encoding="utf-8"))
        if name == "gallery.json" and not records:
            raise ValueError("The gallery manifest is empty.")
        if name in ("gallery.json", "queries_semantic.json", "queries_holidays.json"):
            paths = (gallery_path(cfg, record) if name != "queries_semantic.json"
                     else ROOT / data / "val2017" / record["file_name"] for record in records)
            missing = [path for path in paths if not path.is_file()]
            if missing:
                raise ValueError(f"{name}: {len(missing)} missing image(s), first: {missing[0]}")

    code = [name for name in git_files(ROOT)
            if name == "run.py" or (name.startswith(("app/", "src/")) and name.endswith(".py"))]
    prefix = cache.as_posix() + "/"
    index_dirs = {f"{prefix}{rep}/{kind}/" for rep in MODELS
                  for kind in ("flat", "cluster", "ivfpq", "hnsw")}
    tag_dirs = {f"{prefix}{variant}/" for variant in cfg["tags"]["variants"]}
    files = collect_files(ROOT, cfg, code, code_only=False)
    return [(path, name) for path, name in files
            if not name.startswith(prefix) or name.startswith(tuple(index_dirs | tag_dirs))]


def model_files(cfg):
    """Select only the active HF snapshots, resolving local Windows files or symlinks."""
    import open_clip
    import timm
    from huggingface_hub.constants import HF_HUB_CACHE

    specs = cfg["models"]
    repos = [open_clip.get_pretrained_cfg(specs[rep]["arch"], specs[rep]["pretrained"]).get("hf_hub")
             for rep in ("clip", "siglip")]
    repos.append(timm.get_pretrained_cfg(specs["dinov2"]["timm_name"]).hf_hub_id)
    files = []
    for repo in repos:
        if not repo:
            raise ValueError("This packer requires Hugging Face weights for the configured models.")
        folder = Path(HF_HUB_CACHE) / ("models--" + repo.strip("/").replace("/", "--"))
        ref = folder / "refs" / "main"
        if not ref.is_file():
            raise ValueError(f"Missing offline model cache for {repo}. Load the model locally first.")
        snapshot = folder / "snapshots" / ref.read_text(encoding="utf-8").strip()
        weights = [path for path in snapshot.rglob("*") if path.is_file()]
        if not any(path.suffix in {".bin", ".pth", ".safetensors"} for path in weights):
            raise ValueError(f"No local weights found in {snapshot}")
        files.extend((path, f"models/hub/{folder.name}/{path.relative_to(folder).as_posix()}")
                     for path in [ref, *weights])
    return files


def offline_env(root):
    env = dict(os.environ, IR_CONFIG=str(root / "configs" / "default.yaml"),
               HF_HOME=str(root / "models"), HF_HUB_CACHE=str(root / "models" / "hub"),
               HUGGINGFACE_HUB_CACHE=str(root / "models" / "hub"), HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", GRADIO_ANALYTICS_ENABLED="False",
               PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    for key in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(key, None)
    return env


def build_runtime(stage):
    uv = shutil.which("uv")
    if uv:
        command = [uv]
    else:
        try:
            importlib.metadata.version("uv")
        except importlib.metadata.PackageNotFoundError:
            raise ValueError("Install uv on the build PC first: python -m pip install uv") from None
        command = [sys.executable, "-m", "uv"]

    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(stage / "managed"),
               UV_PYTHON_INSTALL_BIN="0", UV_PYTHON_INSTALL_REGISTRY="0")
    subprocess.run([*command, "python", "install", version], env=env, check=True)
    python = Path(subprocess.check_output([*command, "python", "find", "--managed-python", "--system",
                                          version], env=env, text=True).strip())
    if not python.is_relative_to(stage / "managed"):
        raise ValueError(f"uv selected an interpreter outside the package staging directory: {python}")
    runtime = stage / "runtime"
    python.parent.rename(runtime)
    python = runtime / python.name
    if python.name.lower() != "python.exe":
        raise ValueError(f"Unexpected Windows runtime entry point: {python.name}")
    install = [*command, "pip", "install", "--python", str(python), "--only-binary", ":all:"]
    torch = [f"{name}=={importlib.metadata.version(name).split('+')[0]}+cpu"
             for name in ("torch", "torchvision")]
    packages = [name.strip() for name in (ROOT / "requirements.txt").read_text().splitlines()
                if name.strip() and name.strip() not in {"torch", "torchvision", "pytest"}]
    pinned = [f"{name}=={importlib.metadata.version(name)}" for name in packages]
    subprocess.run([*install, "--extra-index-url", CPU_INDEX, "--index-strategy",
                    "unsafe-best-match", *pinned, *torch], env=env, cwd=stage, check=True)
    subprocess.run([*command, "pip", "check", "--python", str(python)], env=env, check=True)
    return python


def bundle(project, weights, cfg, out):
    with tempfile.TemporaryDirectory(prefix="ir-demo-build-", dir=out.parent) as temp:
        stage = Path(temp)
        print("Preparing standalone Python and CPU dependencies...", flush=True)
        python = build_runtime(stage)
        config = stage / "configs" / "default.yaml"
        config.parent.mkdir()
        import yaml
        cfg["models"]["device"] = "cpu"
        config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        (stage / "Start Demo.cmd").write_bytes(LAUNCHER.replace("\n", "\r\n").encode("ascii"))
        for path, name in weights:
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)

        print("Checking bundled model weights offline and validating source gallery indexes...",
              flush=True)
        subprocess.run([str(python), "-m", "app.backend", "--check-weights"], cwd=ROOT,
                       env=offline_env(stage), check=True)
        subprocess.run([str(python), "-c", PROBE], cwd=ROOT, env=offline_env(stage), check=True)
        staged = [p for folder in ("runtime", "models", "configs") for p in
                  (stage / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        staged.append(stage / "Start Demo.cmd")
        files = project + [(path, path.relative_to(stage).as_posix()) for path in staged]
        print(f"Writing {len(files):,} files to {out}...", flush=True)

        def progress():
            next_update = 0.0
            for i, file in enumerate(files, 1):
                yield file
                now = time.monotonic()
                if now >= next_update or i == len(files):
                    print(f"  Packed {i:,}/{len(files):,} files", flush=True)
                    next_update = now + 2

        try:
            write_zip(progress(), out, top=TOP)
        finally:
            out.with_name(out.name + ".part").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check prepared files and weights only")
    parser.add_argument("--name", default=f"IR-Demo-Windows-x64-{datetime.date.today():%Y%m%d}.zip",
                        help="ZIP filename under the Git-ignored dist directory")
    args = parser.parse_args()
    if not args.name.lower().endswith(".zip") or any(c in args.name for c in '/\\:'):
        parser.error("--name must be a .zip filename, without a directory")
    if not args.check and (sys.platform != "win32" or platform.machine().upper() != "AMD64"
                           or sys.maxsize <= 2**32):
        parser.error("Build on the prepared Windows x64 PC with 64-bit Python. "
                     "Use --check to check assets on another platform.")

    try:
        cfg = load_config(DEFAULT_CONFIG)
        project = project_files(cfg)
        weights = model_files(cfg)
        print(f"Found {len(project):,} project files and {len(weights):,} cached model files.",
              flush=True)
        if args.check:
            return
        out = ROOT / "dist" / args.name
        out.parent.mkdir(exist_ok=True)
        if out.exists():
            parser.error(f"{out} already exists. Choose a different --name.")
        ignored = subprocess.run(["git", "check-ignore", "-q", "--", str(out)], cwd=ROOT)
        if ignored.returncode != 0:
            raise ValueError(f"Git does not ignore {out}")
        bundle(project, weights, cfg, out)
        print(f"Ready: {out} ({out.stat().st_size / 2**30:.2f} GiB)")
        print("Extract the entire ZIP and double-click IR-Demo/Start Demo.cmd.")
    except (OSError, ValueError, subprocess.CalledProcessError,
            importlib.metadata.PackageNotFoundError) as exc:
        parser.exit(1, f"Cannot package demo: {exc}\n")


if __name__ == "__main__":
    main()
