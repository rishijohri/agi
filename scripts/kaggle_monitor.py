"""Monitor the Kaggle training kernel and pull checkpoints/metrics — no browser needed.

    python scripts/kaggle_monitor.py            # one status check
    python scripts/kaggle_monitor.py --watch    # poll until done, then download outputs

Note on "real-time": the Kaggle API exposes *status* while running (queued/running/complete/
error) but does NOT stream logs. Full logs + checkpoints + metrics.jsonl arrive when the run
finishes (or from the last completed version) via ``kaggle kernels output``. For live loss
curves, launch with ``--wandb`` and watch the W&B dashboard. Because train_all checkpoints
every --ckpt-every steps, a finished/cutoff run still yields the latest weights here.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

from kaggle_launch import _username  # reuse credential lookup
import _bootstrap  # noqa: F401


def _status(kid: str) -> str:
    p = subprocess.run(["kaggle", "kernels", "status", kid], capture_output=True, text=True)
    return ((p.stdout or "") + (p.stderr or "")).strip()


def _pull_outputs(kid: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", kid, "-p", out_dir])
    manifest = os.path.join(out_dir, "manifest.json")
    if os.path.exists(manifest):
        with open(manifest) as f:
            m = json.load(f)
        print("stages:", [s["stage"] for s in m.get("stages", [])])
    files = [f for f in os.listdir(out_dir) if f.endswith((".pt", ".jsonl", ".json", ".log"))]
    print(f"downloaded to {out_dir}: {sorted(files)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default=None, help="kernel id (default <user>/arcjepa-train)")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=120, help="poll seconds (watch mode)")
    ap.add_argument("--out", default="checkpoints/kaggle_out")
    args = ap.parse_args()

    kid = args.id or f"{_username()}/arcjepa-train"
    print(f"kernel: {kid}")
    while True:
        st = _status(kid)
        print(f"[{time.strftime('%H:%M:%S')}] {st}")
        done = any(w in st.lower() for w in ("complete", "error", "cancel"))
        if not args.watch or done:
            if done:
                _pull_outputs(kid, args.out)
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
