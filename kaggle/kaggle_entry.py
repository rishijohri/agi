"""Kernel entry point — runs on Kaggle GPU. Pushed as the kernel's code_file.

It finds the arcjepa code (uploaded as the ``arcjepa-src`` dataset under /kaggle/input),
reads run arguments from ``run_args.json`` in that dataset (written by scripts/kaggle_launch.py),
and runs scripts/train_all.py, writing all checkpoints + metrics to /kaggle/working (which
becomes the kernel's downloadable output). Periodic checkpoints mean a runtime cutoff still
yields the latest weights.
"""
import glob
import json
import os
import subprocess
import sys

WANDB_KEY = None    # kaggle_launch injects the W&B key here at push time (private kernel only)
CONFIG_YAML = None  # kaggle_launch injects the config file CONTENTS here (avoids dataset race)

# reduce CUDA fragmentation (set before torch is imported)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _ensure_torch_supports_gpu() -> None:
    """Kaggle's bleeding-edge torch (2.10/cu128) dropped Pascal (sm_60 / P100) support. If the
    assigned GPU's arch isn't in the installed torch, install a compatible torch and re-exec.
    Needs kernel internet (kaggle_launch enables it unless --no-internet)."""
    if os.environ.get("ARCJEPA_TORCH_FIXED"):
        return
    try:
        import torch
        if not torch.cuda.is_available():
            return
        cc = "sm_%d%d" % torch.cuda.get_device_capability(0)
        if cc in torch.cuda.get_arch_list():
            return
        print(f"[kaggle_entry] installed torch {torch.__version__} lacks {cc}; "
              f"installing torch 2.5.1+cu121 (supports sm_60..sm_90) ...")
    except Exception as e:
        print("[kaggle_entry] torch GPU check failed:", e)
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
                    "torch==2.5.1", "--index-url", "https://download.pytorch.org/whl/cu121"])
    os.environ["ARCJEPA_TORCH_FIXED"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)  # re-run with the compatible torch


_ensure_torch_supports_gpu()


def _find_root() -> str:
    """Locate the dir holding scripts/train_all.py anywhere under /kaggle/input (robust to
    however Kaggle nests the mounted dataset)."""
    inp = "/kaggle/input"
    if not os.path.isdir(inp):
        raise SystemExit("[kaggle_entry] /kaggle/input missing")
    tree = []
    for dp, _dn, fn in os.walk(inp):
        if dp[len(inp):].count(os.sep) <= 3:
            tree.append(f"{dp} :: {','.join(sorted(fn)[:6])}")
        if "train_all.py" in fn and os.path.basename(dp) == "scripts":
            return os.path.dirname(dp)
    print("[kaggle_entry] tree under /kaggle/input:\n" + "\n".join(tree[:80]))
    raise SystemExit("[kaggle_entry] scripts/train_all.py not found under /kaggle/input")


ROOT = _find_root()
print("[kaggle_entry] ROOT =", ROOT)

sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

# W&B auth for live curves: a launcher-injected key wins; Kaggle Secret is the fallback.
if WANDB_KEY:
    os.environ["WANDB_API_KEY"] = WANDB_KEY
    print("[kaggle_entry] W&B key injected by launcher")
else:
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ.setdefault("WANDB_API_KEY", UserSecretsClient().get_secret("WANDB_API_KEY"))
        print("[kaggle_entry] W&B key from Kaggle Secret")
    except Exception:
        print("[kaggle_entry] no W&B key (live curves off; metrics still saved to metrics.jsonl)")

RUN_ARGS = None  # kaggle_launch injects the run-args list here at push time (reliable; no dataset race)

_default = [
    "--out-dir", "/kaggle/working",
    "--config", os.path.join(ROOT, "configs/full.yaml"),
    "--games", "150", "--levels", "8",
    "--jepa-steps", "15000", "--wm-steps", "25000", "--ac-steps", "8000",
    "--ckpt-every", "1000",
]
# GPU/torch diagnostics — surfaces "no kernel image" arch mismatches in the log
try:
    import torch
    print(f"[kaggle_entry] torch={torch.__version__} cuda={torch.version.cuda} "
          f"avail={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[kaggle_entry] gpu={torch.cuda.get_device_name(0)} "
              f"cc={torch.cuda.get_device_capability(0)} supported_archs={torch.cuda.get_arch_list()}")
except Exception as e:
    print("[kaggle_entry] torch diagnostic failed:", e)

rc = os.path.join(ROOT, "run_args.json")
if RUN_ARGS is not None:
    args = RUN_ARGS
elif os.path.exists(rc):
    args = json.load(open(rc))
else:
    args = _default

# Resolve --config against the REAL ROOT (handles relative paths and the legacy hardcoded
# /kaggle/input/arcjepa-src/... form — Kaggle actually mounts under /kaggle/input/datasets/...).
for i in range(len(args) - 1):
    if args[i] == "--config":
        v = args[i + 1]
        if v.startswith("/kaggle/input/arcjepa-src/"):
            v = v[len("/kaggle/input/arcjepa-src/"):]
        args[i + 1] = v if os.path.isabs(v) else os.path.join(ROOT, v)

# Resolve --extra-data (a shipped real-trajectory buffer) against the dataset ROOT too.
for i in range(len(args) - 1):
    if args[i] == "--extra-data":
        v = args[i + 1]
        args[i + 1] = v if os.path.isabs(v) else os.path.join(ROOT, v)

# If the config was injected by the launcher, write it locally and point --config at it
# (removes the dataset dependency entirely -> immune to dataset-versioning races).
if CONFIG_YAML:
    _cfgp = "/kaggle/working/_run_config.yaml"
    os.makedirs("/kaggle/working", exist_ok=True)
    with open(_cfgp, "w") as _f:
        _f.write(CONFIG_YAML)
    for i in range(len(args) - 1):
        if args[i] == "--config":
            args[i + 1] = _cfgp
    print("[kaggle_entry] wrote injected config ->", _cfgp)

print("train_all args:", args)

sys.argv = ["train_all.py"] + args
import train_all  # noqa: E402  (path set above)

train_all.main()
