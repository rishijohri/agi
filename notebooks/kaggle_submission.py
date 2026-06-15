"""ARC-AGI-3 Kaggle submission — JEPA world-model agent, real gateway scoring.

This file documents the CELLS of the Kaggle submission notebook. The scored submission runs the
official ARC-AGI-3-Agents framework (``main.py --agent myagent``) against the competition GATEWAY
(the private 110 games) — the gateway computes the authoritative score into submission.parquet.
There is NO synthetic dry-run / fake-score path: our agent (notebooks/my_agent.py ->
arcjepa.submission.JepaArcPolicy) plays the real games with the trained weights, or it errors.

Attach three datasets to the notebook:
  1. the Competition data  (arc-prize-2026-arc-agi-3)  — wheels + framework + gateway
  2. the arcjepa source     (e.g. rishijohri/arcjepa-src, what scripts/kaggle_launch.py uploads)
  3. the trained weights    (world_model.pt + actor_critic.pt from the training run)

Convert to a Kaggle Notebook and run each `# === CELL n ===` block as one cell. Settings:
Internet OFF, Accelerator GPU (P100). Validated offline: the agent core (JepaArcPolicy) round-
trips against real frames in tests/ and scripts/eval_real.py reproduces the official score.
"""

# === CELL 0 — install the official SDK from the bundled competition wheels (offline) ===
CELL_0 = r"""
!pip install --no-index --find-links \
    /kaggle/input/competitions/arc-prize-2026-arc-agi-3/arc_agi_3_wheels \
    arc-agi python-dotenv
"""

# === CELL 1 — stage our agent into the framework (no code duplication; copy from the dataset) ===
CELL_1 = r"""
import os, shutil, glob

COMP = "/kaggle/input/competitions/arc-prize-2026-arc-agi-3"
WORK = "/kaggle/working/ARC-AGI-3-Agents"

# copy the framework to a writable location
if os.path.exists(WORK):
    shutil.rmtree(WORK)
shutil.copytree(f"{COMP}/ARC-AGI-3-Agents", WORK)

# locate our committed agent adapter (notebooks/my_agent.py) in the attached arcjepa dataset
my_agent = next(iter(glob.glob("/kaggle/input/**/notebooks/my_agent.py", recursive=True)), None)
assert my_agent, "attach the arcjepa source dataset (must contain notebooks/my_agent.py)"
shutil.copy(my_agent, f"{WORK}/agents/templates/my_agent.py")

# minimal registry: only import what we need (the stock __init__ eagerly imports heavy templates)
with open(f"{WORK}/agents/__init__.py", "w") as f:
    f.write('''from typing import Type
from dotenv import load_dotenv
from .agent import Agent, Playback
from .swarm import Swarm
from .templates.random_agent import Random
from .templates.my_agent import MyAgent
load_dotenv()
AVAILABLE_AGENTS: dict[str, Type[Agent]] = {"random": Random, "myagent": MyAgent}
''')

# point the framework at the local gateway (online API to gateway:8001, no internet needed)
with open(f"{WORK}/.env", "w") as f:
    f.write('''SCHEME=http
HOST=gateway
PORT=8001
ARC_API_KEY=test-key-123
ARC_BASE_URL=http://gateway:8001/
OPERATION_MODE=online
RECORDINGS_DIR=/kaggle/working/server_recording
''')
print("staged MyAgent from", my_agent)
"""

# === CELL 2 — run against the gateway during the competition rerun (else this is a no-op) ===
CELL_2 = r"""
import os
if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    # wait for the gateway, then play every game with our agent (gateway writes the scorecard)
    !curl --fail --retry 999 --retry-all-errors --retry-delay 5 \
          --retry-max-time 600 http://gateway:8001/api/games
    !cd /kaggle/working/ARC-AGI-3-Agents && MPLBACKEND=agg python main.py --agent myagent
"""

# === CELL 3 — local/non-rerun: write a placeholder submission so "Save Version" succeeds ===
CELL_3 = r"""
import os
if not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    import pandas as pd
    pd.DataFrame(data=[['1_0', '1', True, 1]],
                 columns=['row_id', 'game_id', 'end_of_game', 'score']
                 ).to_parquet('/kaggle/working/submission.parquet', index=False)
"""

if __name__ == "__main__":
    print(__doc__)
    for name in ("CELL_0", "CELL_1", "CELL_2", "CELL_3"):
        print(f"\n# {'='*70}\n# {name}\n# {'='*70}")
        print(globals()[name])
