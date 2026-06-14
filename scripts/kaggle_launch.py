"""Trigger Kaggle GPU training headlessly — no browser code-pasting.

Uploads the repo as a private Kaggle Dataset (``<user>/arcjepa-src``) and pushes a GPU
kernel (``<user>/arcjepa-train``) that runs scripts/train_all.py and writes checkpoints +
metrics to its output. Re-run any time to update code + relaunch.

    python scripts/kaggle_launch.py --jepa-steps 15000 --wm-steps 25000 --ac-steps 8000

Then monitor with:  python scripts/kaggle_monitor.py --watch

One-time prerequisites (cannot be automated): a Kaggle account + API token at
~/.kaggle/kaggle.json (Account -> Create New API Token). Training uses only synthetic data,
so it needs NO competition data / rules acceptance (that's only for the scored submission).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    path = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)["username"]
    raise SystemExit("No Kaggle username: set KAGGLE_USERNAME or create ~/.kaggle/kaggle.json")


def _wandb_key() -> str | None:
    """W&B key from local env or ~/.netrc (`wandb login`). Never printed."""
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"]
    try:
        import netrc
        auth = netrc.netrc(os.path.expanduser("~/.netrc")).authenticators("api.wandb.ai")
        if auth and auth[2]:
            return auth[2]
    except Exception:
        pass
    return None


def _run(cmd: list[str]) -> tuple[int, str]:
    print("+", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    print(out.strip())
    return p.returncode, out


def _wait_ready(slug: str, timeout: int = 600) -> None:
    """Block until the dataset finishes processing — else the kernel mounts nothing."""
    print(f"waiting for dataset {slug} to be ready ...")
    for _ in range(max(1, timeout // 10)):
        _, out = _run(["kaggle", "datasets", "status", slug])
        if "ready" in out.lower():
            print("dataset ready.")
            return
        time.sleep(10)
    print("WARNING: dataset not 'ready' after wait; pushing kernel anyway")


def _stage_dataset(user: str, run_args: list[str], tmp: str) -> str:
    d = os.path.join(tmp, "dataset")
    os.makedirs(d)
    for sub in ("src", "scripts", "configs"):
        shutil.copytree(os.path.join(REPO, sub), os.path.join(d, sub),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(os.path.join(REPO, "kaggle", "kaggle_entry.py"), d)
    with open(os.path.join(d, "run_args.json"), "w") as f:
        json.dump(run_args, f)
    with open(os.path.join(d, "dataset-metadata.json"), "w") as f:
        json.dump({"title": "arcjepa-src", "id": f"{user}/arcjepa-src",
                   "licenses": [{"name": "CC0-1.0"}]}, f)
    return d


def _stage_kernel(user: str, tmp: str, enable_internet: bool, run_args: list[str],
                  wandb_key: str | None = None, config_yaml: str | None = None) -> str:
    k = os.path.join(tmp, "kernel")
    os.makedirs(k)
    # bake run_args (+ optional W&B key + config contents) directly into the kernel code (pushed
    # fresh every time -> no dataset race; key lands only in the private kernel, never the repo)
    entry = open(os.path.join(REPO, "kaggle", "kaggle_entry.py")).read()
    entry = entry.replace("RUN_ARGS = None", "RUN_ARGS = " + json.dumps(run_args), 1)
    if wandb_key:
        entry = entry.replace("WANDB_KEY = None", "WANDB_KEY = " + json.dumps(wandb_key), 1)
    if config_yaml:
        entry = entry.replace("CONFIG_YAML = None", "CONFIG_YAML = " + json.dumps(config_yaml), 1)
    with open(os.path.join(k, "kaggle_entry.py"), "w") as f:
        f.write(entry)
    with open(os.path.join(k, "kernel-metadata.json"), "w") as f:
        json.dump({
            "id": f"{user}/arcjepa-train", "title": "arcjepa-train",
            "code_file": "kaggle_entry.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": enable_internet,
            "dataset_sources": [f"{user}/arcjepa-src"], "competition_sources": [],
            "kernel_sources": [],
        }, f)
    return k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml", help="path INSIDE the dataset")
    ap.add_argument("--games", type=int, default=150)
    ap.add_argument("--levels", type=int, default=8)
    ap.add_argument("--jepa-steps", type=int, default=15000)
    ap.add_argument("--wm-steps", type=int, default=25000)
    ap.add_argument("--ac-steps", type=int, default=8000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--wandb", action="store_true", help="live W&B dashboard (needs WANDB key)")
    ap.add_argument("--no-internet", action="store_true", help="disable kernel internet (no W&B)")
    ap.add_argument("--skip-data", action="store_true",
                    help="re-push the kernel only; reuse the already-uploaded code dataset")
    args = ap.parse_args()

    user = _username()
    cfg_path = os.path.join(REPO, args.config)
    if not os.path.exists(cfg_path):
        raise SystemExit(f"config not found locally: {cfg_path}")
    config_yaml = open(cfg_path).read()
    wandb_key = _wandb_key() if args.wandb else None
    if args.wandb and not wandb_key:
        print("WARNING: --wandb set but no local W&B key found (set WANDB_API_KEY or run "
              "`wandb login`). Live curves will be OFF; metrics still saved to metrics.jsonl.")
    run_args = [
        # --config is resolved against the dataset ROOT inside kaggle_entry.py (relative path)
        "--out-dir", "/kaggle/working", "--config", args.config,
        "--games", str(args.games), "--levels", str(args.levels),
        "--jepa-steps", str(args.jepa_steps), "--wm-steps", str(args.wm_steps),
        "--ac-steps", str(args.ac_steps), "--ckpt-every", str(args.ckpt_every),
    ] + (["--wandb"] if args.wandb else [])

    with tempfile.TemporaryDirectory() as tmp:
        if not args.skip_data:
            ds = _stage_dataset(user, run_args, tmp)
            # create the code dataset, or version it if it already exists
            rc, out = _run(["kaggle", "datasets", "create", "-p", ds, "-r", "zip"])
            if rc != 0 and ("already exists" in out or "409" in out):
                _run(["kaggle", "datasets", "version", "-p", ds, "-m", "update", "-r", "zip"])
            elif rc != 0:
                raise SystemExit("dataset upload failed (see output above)")
            _wait_ready(f"{user}/arcjepa-src")   # critical: kernel mounts nothing if not ready

        kd = _stage_kernel(user, tmp, not args.no_internet, run_args, wandb_key, config_yaml)
        rc, _ = _run(["kaggle", "kernels", "push", "-p", kd])
        if rc != 0:
            raise SystemExit("kernel push failed (see output above)")

    print("\n=== launched ===")
    print(f"kernel:  https://www.kaggle.com/code/{user}/arcjepa-train")
    print(f"monitor: python scripts/kaggle_monitor.py --watch")


if __name__ == "__main__":
    main()
