"""Trajectory replay buffer for world-model training and imagination.

Stores transitions grouped by episode so we can sample contiguous chunks of length
``seq_len`` (needed for the block-causal world model + multi-step rollout loss).

Storage is **compact**: each episode keeps its frames *once* as an ``int8`` array of shape
``[n+1, H, W]`` (consecutive transitions share a frame, so we dedup), plus small action/reward
arrays. This is ~16× smaller than storing two int64 grids per transition — important because a
JEPA needs millions of frames. Grids are cast back to int64 at sample time (embedding indices).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .types import Transition


@dataclass
class _Episode:
    frames: np.ndarray   # [n+1, H, W] int8  (frames[i]=state at step i; frames[i+1]=next state)
    kind: np.ndarray     # [n] int64
    xy: np.ndarray       # [n, 2] int64 (-1 where not a click)
    reward: np.ndarray   # [n] float32
    done: np.ndarray     # [n] float32
    changed: np.ndarray  # [n] float32

    def __len__(self) -> int:
        return len(self.kind)


class ReplayBuffer:
    def __init__(self, capacity_episodes: int = 100_000):
        self.capacity = capacity_episodes
        self._episodes: list[_Episode] = []

    def add_episode(self, transitions: list[Transition]) -> None:
        if not transitions:
            return
        # assumes a contiguous episode: transitions[i].next_frame == transitions[i+1].frame
        frames = [transitions[0].frame.grid] + [t.next_frame.grid for t in transitions]
        ep = _Episode(
            frames=np.stack(frames).astype(np.int8),
            kind=np.array([t.action.kind for t in transitions], dtype=np.int64),
            xy=np.array([[t.action.x if t.action.x is not None else -1,
                          t.action.y if t.action.y is not None else -1]
                         for t in transitions], dtype=np.int64),
            reward=np.array([t.reward for t in transitions], dtype=np.float32),
            done=np.array([t.done for t in transitions], dtype=np.float32),
            changed=np.array([t.changed for t in transitions], dtype=np.float32),
        )
        self._episodes.append(ep)
        if len(self._episodes) > self.capacity:
            self._episodes.pop(0)

    def save(self, path: str) -> None:
        """Persist compactly to a single ``.npz`` (concatenated arrays + episode offsets).
        Smaller and faster to mmap than a pickle — enables larger-than-pickle corpora."""
        if not self._episodes:
            np.savez_compressed(path, empty=np.array(True))
            return
        np.savez_compressed(
            path,
            frames=np.concatenate([ep.frames for ep in self._episodes], axis=0),
            f_off=np.cumsum([0] + [ep.frames.shape[0] for ep in self._episodes]),
            kind=np.concatenate([ep.kind for ep in self._episodes]),
            xy=np.concatenate([ep.xy for ep in self._episodes]),
            reward=np.concatenate([ep.reward for ep in self._episodes]),
            done=np.concatenate([ep.done for ep in self._episodes]),
            changed=np.concatenate([ep.changed for ep in self._episodes]),
            s_off=np.cumsum([0] + [len(ep) for ep in self._episodes]),
        )

    @classmethod
    def load(cls, path: str, mmap: bool = False,
             capacity_episodes: int = 100_000) -> "ReplayBuffer":
        """Load a buffer saved with :meth:`save`. ``mmap=True`` keeps the (large) frame array on
        disk and slices it lazily at sample time — streaming without holding it all in RAM."""
        data = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
        buf = cls(capacity_episodes=capacity_episodes)
        if "frames" not in data:
            return buf
        f_off, s_off = np.asarray(data["f_off"]), np.asarray(data["s_off"])
        frames, kind, xy = data["frames"], data["kind"], data["xy"]
        reward, done, changed = data["reward"], data["done"], data["changed"]
        for i in range(len(s_off) - 1):
            buf._episodes.append(_Episode(
                frames=frames[f_off[i]:f_off[i + 1]],               # memmap view when mmap=True
                kind=np.asarray(kind[s_off[i]:s_off[i + 1]]),
                xy=np.asarray(xy[s_off[i]:s_off[i + 1]]),
                reward=np.asarray(reward[s_off[i]:s_off[i + 1]]),
                done=np.asarray(done[s_off[i]:s_off[i + 1]]),
                changed=np.asarray(changed[s_off[i]:s_off[i + 1]]),
            ))
        return buf

    def merge(self, other: "ReplayBuffer") -> None:
        """Append another buffer's episodes (e.g. real ARC-AGI-3 trajectories into a procedural
        buffer) so the world model trains on a real + synthetic mix."""
        self._episodes.extend(other._episodes)
        if len(self._episodes) > self.capacity:
            self._episodes = self._episodes[-self.capacity:]

    def __len__(self) -> int:
        return sum(len(ep) for ep in self._episodes)

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    def sample_sequences(self, batch_size: int, seq_len: int,
                         rng: np.random.Generator | None = None) -> dict[str, torch.Tensor]:
        """Return a batch of contiguous sub-trajectories.

        Shapes: grids/next_grids [B,T,H,W] int64; action_kind [B,T] int64;
        action_xy [B,T,2] int64; reward/done/changed [B,T] float32.
        """
        rng = rng or np.random.default_rng()
        eligible = [ep for ep in self._episodes if len(ep) >= seq_len]
        if not eligible:
            raise ValueError(f"no episodes of length >= {seq_len} in buffer")
        g, ng, kinds, xys, rews, dones, chg = [], [], [], [], [], [], []
        for _ in range(batch_size):
            ep = eligible[int(rng.integers(len(eligible)))]
            s = int(rng.integers(len(ep) - seq_len + 1))
            g.append(ep.frames[s:s + seq_len])
            ng.append(ep.frames[s + 1:s + seq_len + 1])
            kinds.append(ep.kind[s:s + seq_len])
            xys.append(ep.xy[s:s + seq_len])
            rews.append(ep.reward[s:s + seq_len])
            dones.append(ep.done[s:s + seq_len])
            chg.append(ep.changed[s:s + seq_len])
        return {
            "grids": torch.as_tensor(np.stack(g)).long(),
            "next_grids": torch.as_tensor(np.stack(ng)).long(),
            "action_kind": torch.as_tensor(np.stack(kinds)),
            "action_xy": torch.as_tensor(np.stack(xys)),
            "reward": torch.as_tensor(np.stack(rews)),
            "done": torch.as_tensor(np.stack(dones)),
            "changed": torch.as_tensor(np.stack(chg)),
        }

    def all_frames(self) -> np.ndarray:
        """Flat int64 array of all observed grids [N, H, W] — for representation-metric probes."""
        if not self._episodes:
            return np.empty((0,))
        return np.concatenate([ep.frames for ep in self._episodes]).astype(np.int64)
