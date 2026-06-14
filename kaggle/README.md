# Train on Kaggle GPU — headless (no browser code-pasting)

Trigger, monitor, and pull checkpoints from Kaggle's GPU entirely from your terminal.

## One-time setup (cannot be automated)
1. Kaggle account → **Account → Create New API Token** → save `~/.kaggle/kaggle.json`
   (`chmod 600 ~/.kaggle/kaggle.json`).
2. `pip install -e ".[kaggle]"` (installs the `kaggle` client; `wandb` for live curves).

Training uses **only synthetic data**, so it needs **no competition data and no rules
acceptance** — that's only required later for the scored submission.

## Launch + monitor
```bash
# upload code as a private dataset + push a GPU kernel that runs the full pipeline
python scripts/kaggle_launch.py --jepa-steps 15000 --wm-steps 25000 --ac-steps 8000

# poll status; when the run finishes, download checkpoints + metrics.jsonl + manifest.json
python scripts/kaggle_monitor.py --watch
```
Re-running `kaggle_launch.py` versions the code dataset and relaunches.

## What you get
- `kaggle_launch.py` → `<user>/arcjepa-src` (code dataset) + `<user>/arcjepa-train` (GPU kernel
  running `scripts/train_all.py`: collect → JEPA → world-model → actor-critic).
- Outputs in `/kaggle/working` (downloaded by the monitor): `jepa.pt`, `world_model.pt`,
  `actor_critic.pt`, `metrics.jsonl`, `manifest.json`. Checkpoints are written every
  `--ckpt-every` steps, so a runtime cutoff still leaves the latest weights.

## "Real-time" stats — what's actually possible
| Capability | How |
|---|---|
| Trigger headlessly | ✅ `kaggle kernels push` (in `kaggle_launch.py`) |
| Checkpoint saving | ✅ periodic → `/kaggle/working` → `kaggle kernels output` |
| Coarse status while running | ✅ `kaggle kernels status` (queued/running/complete/error) |
| **Live loss curves** | `--wandb` → a [W&B](https://wandb.ai) dashboard (training kernels have internet) |
| Full logs/metrics | after the run via `kaggle kernels output` |

The Kaggle API does **not** stream logs mid-run. For true live curves, run `wandb login` once
locally (stores the key in `~/.netrc`) and pass `--wandb`; `kaggle_launch.py` reads the key and
injects it into the **private** kernel at push time (never written to the repo). NOTE: Kaggle
**Secrets do not work for API-pushed kernels** (they attach per-kernel via the UI and don't carry
through `kaggle kernels push`) — hence the local-injection approach. Without `--wandb` you still
get status while running + the full `metrics.jsonl`/checkpoints on completion.
