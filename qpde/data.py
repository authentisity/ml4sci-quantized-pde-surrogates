"""Kuramoto-Sivashinsky data, held in device memory."""

from pathlib import Path

import h5py
import torch

MODEL_STEP = 4  # one model step is 4 solver steps
SECONDS_PER_STEP = 0.8  # nominal 4 * 0.2 s, the unit PDE-Refiner reports in


class KSData:
    def __init__(self, data_dir, split, device="cpu", dtype=torch.float32):
        path = Path(data_dir) / f"KS_{split}_fixed_viscosity.h5"
        with h5py.File(path, "r") as f:
            group = f[split]
            key = next(k for k in group if k.startswith("pde_"))
            self.u = torch.as_tensor(group[key][()], dtype=dtype, device=device)
            self.dt = torch.as_tensor(group["dt"][()], dtype=dtype, device=device)
            self.dx = torch.as_tensor(group["dx"][()], dtype=dtype, device=device)

    @property
    def n_frames(self):
        return self.u.shape[1]

    def sample(self, batch_size, unroll=0):
        """Random (start state, target `unroll + 1` model steps later, dt, dx)."""
        gap = MODEL_STEP * (unroll + 1)
        i = torch.randint(len(self.u), (batch_size,), device=self.u.device)
        t = torch.randint(self.n_frames - gap, (batch_size,), device=self.u.device)
        return self.u[i, t], self.u[i, t + gap], self.dt[i], self.dx[i]

    def rollout_frames(self):
        """True trajectories at model-step resolution, shape (N, steps + 1, X)."""
        return self.u[:, ::MODEL_STEP]

    def calibration_batches(self, n_batches=20, batch_size=128):
        """Model-input tuples for calibrating activation ranges."""
        batches = []
        for _ in range(n_batches):
            x, _, dt, dx = self.sample(batch_size)
            batches.append((x, dt, dx))
        return batches
