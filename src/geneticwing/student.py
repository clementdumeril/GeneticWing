"""Students that imitate the teacher: conditional flow matching and a regression baseline.

Flow matching (Lipman et al. 2023; rectified flow, Liu et al. 2023) learns a
velocity field ``v_theta(x, t, c)`` transporting Gaussian noise ``x_0`` to the
teacher's genomes ``x_1`` along straight lines:

    L = E || v_theta((1 - t) x_0 + t x_1, t, c) - (x_1 - x_0) ||^2

and generates by integrating ``dx/dt = v_theta`` from ``t = 0`` to ``1`` with a
few Euler steps. Because it models a distribution, it can put mass on both
orbit directions instead of averaging them, which is what the deterministic
regression baseline (``c -> x``, mean squared error) does (hypothesis H3).

Genomes are standardized with the training mean and spread; generated
genomes are mapped back and clipped to the unit box of the gene bounds.
Both students train and sample on ``device`` ("cpu", "cuda", or "auto").

Randomness: a constructor seeds PyTorch's global generator (``seed``) and draws
the initial weights. ``fit`` draws its batches from a NumPy generator of its own
(its ``seed``), but the noise and flow times come from PyTorch's global
generator, so a training run is repeated by building the student and fitting it
right away, on the same kind of device. ``sample`` and ``mutate`` draw only from
the ``rng`` they are given; without one they are not repeatable.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from torch import nn


def _mlp(n_in: int, n_out: int, width: int, depth: int) -> nn.Sequential:
    layers, n = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(n, width), nn.SiLU()]
        n = width
    layers.append(nn.Linear(n, n_out))
    return nn.Sequential(*layers)


class _TimeEmbedding(nn.Module):
    """Flow times ``(B,)`` -> sines and cosines ``(B, dim)`` at ``dim / 2`` frequencies from 1 to 1000 rad."""

    def __init__(self, dim: int = 16):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0.0, math.log(1000.0), dim // 2)))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        angles = t[:, None] * self.freqs[None]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class VelocityField(nn.Module):
    """The network ``v_theta(x, t, c)``: an MLP (SiLU) on the state, the context and the embedded flow time."""

    def __init__(self, dim: int, context_dim: int, width: int = 512, depth: int = 4, time_dim: int = 16):
        super().__init__()
        self.time = _TimeEmbedding(time_dim)
        self.net = _mlp(dim + context_dim + time_dim, dim, width, depth)

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Standardized states ``(B, dim)``, times ``(B,)`` in [0, 1], contexts ``(B, context_dim)`` -> ``(B, dim)``."""
        return self.net(torch.cat([x, c, self.time(t)], dim=-1))


@dataclass
class Standardizer:
    """Per-gene shift and scale of unit-box vectors, each ``(dim,)``."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Standardizer:
        """From the training set ``(n, dim)``; the 1e-3 keeps a gene that never varies from dividing by zero."""
        return cls(x.mean(axis=0), x.std(axis=0) + 1e-3)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, z: np.ndarray) -> np.ndarray:
        """Back to the unit box, clipped to it."""
        return np.clip(z * self.std + self.mean, 0.0, 1.0)


@dataclass
class TrainingLog:
    losses: list[float]  # batch loss at every step
    seconds: float  # wall-clock time of the training


def resolve_device(device: str = "auto") -> torch.device:
    """``"auto"`` is CUDA when PyTorch sees a GPU, else the CPU; anything else is taken as it is."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def _batches(n: int, batch: int, steps: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    for _ in range(steps):
        yield rng.integers(0, n, size=batch)


class FlowMatchingStudent:
    """Conditional flow matching: samples vectors of the unit box ``(dim,)`` given a context ``(context_dim,)``.

    Trained on the teacher's genomes in phase 3, and on the latent GA's best
    points in ``scenarios/phase6_distill.py``. Contexts are used as given, not
    standardized here: the callers normalize them.
    """

    def __init__(
        self, dim: int, context_dim: int, width: int = 512, depth: int = 4, seed: int = 0, device: str = "auto"
    ):
        torch.manual_seed(seed)
        self.device = resolve_device(device)
        self.model = VelocityField(dim, context_dim, width, depth).to(self.device)
        self.scaler: Standardizer | None = None
        self.dim, self.context_dim = dim, context_dim

    def fit(
        self,
        genomes: np.ndarray,
        contexts: np.ndarray,
        steps: int = 20_000,
        batch: int = 256,
        lr: float = 1e-3,
        seed: int = 0,
    ) -> TrainingLog:
        """Train on pairs ``(n, dim)`` (unit box) and ``(n, context_dim)``.

        The loss is the squared velocity error in standardized units, averaged
        over the batch and the genes; AdamW, with a cosine schedule from ``lr``
        to 0. ``seed`` drives the batches only (see the module's note on
        randomness).
        """
        self.scaler = Standardizer.fit(genomes)
        x1_all = torch.as_tensor(self.scaler.forward(genomes), dtype=torch.float32, device=self.device)
        c_all = torch.as_tensor(contexts, dtype=torch.float32, device=self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        rng, losses, start = np.random.default_rng(seed), [], time.perf_counter()
        self.model.train()
        for idx in _batches(len(x1_all), batch, steps, rng):
            idx = torch.as_tensor(idx, device=self.device)
            x1, c = x1_all[idx], c_all[idx]
            x0 = torch.randn_like(x1)
            t = torch.rand(len(x1), device=self.device)
            xt = (1 - t[:, None]) * x0 + t[:, None] * x1
            loss = torch.mean((self.model(xt, t, c) - (x1 - x0)) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        self.model.eval()
        return TrainingLog(losses, time.perf_counter() - start)

    def state(self) -> dict:
        """What is saved: ``model`` (the network's state dict, on the CPU), ``mean`` and ``std`` (the
        standardizer, NumPy). Not the sizes, which :meth:`from_state` needs: ``phase6_distill.py`` adds
        ``width``, ``depth`` and ``context_dim`` to the file."""
        return {
            "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "mean": self.scaler.mean,
            "std": self.scaler.std,
        }

    @classmethod
    def from_state(
        cls, state: dict, dim: int, context_dim: int, width: int = 512, depth: int = 4, device: str = "cpu"
    ) -> FlowMatchingStudent:
        """Rebuild a trained student from :meth:`state`, given the sizes it was trained with."""
        student = cls(dim, context_dim, width, depth, device=device)
        student.model.load_state_dict(state["model"])
        student.model.eval()
        student.scaler = Standardizer(np.asarray(state["mean"]), np.asarray(state["std"]))
        return student

    @torch.no_grad()
    def integrate(self, z: np.ndarray, contexts: np.ndarray, t0: float = 0.0, n_steps: int = 8) -> np.ndarray:
        """Euler integration of the flow from ``t0`` to 1, in standardized space.

        ``z`` ``(n, dim)`` is the state at ``t0``, ``contexts`` is ``(n, context_dim)``; returns ``(n, dim)``.
        """
        x = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        c = torch.as_tensor(contexts, dtype=torch.float32, device=self.device)
        ts = np.linspace(t0, 1.0, n_steps + 1)
        for a, b in pairwise(ts):
            t = torch.full((len(x),), float(a), device=self.device)
            x = x + (b - a) * self.model(x, t, c)
        return x.cpu().numpy()

    def sample(
        self, context: np.ndarray, n: int, n_steps: int = 8, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """``n`` genomes ``(n, dim)`` (unit box) for one context ``(context_dim,)``; pass ``rng`` to repeat a draw."""
        rng = rng or np.random.default_rng()
        z = rng.standard_normal((n, self.dim))
        c = np.tile(context, (n, 1))
        return self.scaler.inverse(self.integrate(z, c, 0.0, n_steps))

    def mutate(
        self,
        genomes: np.ndarray,
        context: np.ndarray,
        t0: float = 0.6,
        n_steps: int = 4,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Learned mutation (Diffusion-ES style): partly re-noise, then flow back to the data.

        One child per row of ``genomes`` ``(n, dim)``, all for one context. ``t0``
        is the share of the parent kept: 1 returns it, 0 is a new sample. Pass
        ``rng`` to repeat a draw.
        """
        rng = rng or np.random.default_rng()
        x1 = self.scaler.forward(genomes)
        xt = t0 * x1 + (1 - t0) * rng.standard_normal(x1.shape)
        c = np.tile(context, (len(genomes), 1))
        return self.scaler.inverse(self.integrate(xt, c, t0, n_steps))


def smooth_genomes(genomes: np.ndarray, width: int = 3, genes_per_point: int = 3) -> np.ndarray:
    """Moving average of each gene channel along the control polygon.

    The teacher's trajectories are smooth; the student's errors are mostly
    high-frequency jitter between neighbouring control points, which the
    second derivatives (C_L, thrust) amplify. Filtering removes it.
    ``genomes`` is ``(P, dim)``; ``width`` is in control points.
    """
    from scipy.ndimage import uniform_filter1d

    g = genomes.reshape(len(genomes), -1, genes_per_point)
    return uniform_filter1d(g, width, axis=1, mode="nearest").reshape(len(genomes), -1)


class RegressionStudent:
    """Deterministic baseline: one genome per context, trained with mean squared error (standardized genes)."""

    def __init__(
        self, dim: int, context_dim: int, width: int = 512, depth: int = 4, seed: int = 0, device: str = "auto"
    ):
        torch.manual_seed(seed)
        self.device = resolve_device(device)
        self.model = _mlp(context_dim, dim, width, depth).to(self.device)
        self.scaler: Standardizer | None = None

    def fit(
        self,
        genomes: np.ndarray,
        contexts: np.ndarray,
        steps: int = 20_000,
        batch: int = 256,
        lr: float = 1e-3,
        seed: int = 0,
    ) -> TrainingLog:
        """As :meth:`FlowMatchingStudent.fit`; here ``seed`` drives every draw, since there is no noise."""
        self.scaler = Standardizer.fit(genomes)
        y_all = torch.as_tensor(self.scaler.forward(genomes), dtype=torch.float32, device=self.device)
        c_all = torch.as_tensor(contexts, dtype=torch.float32, device=self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        rng, losses, start = np.random.default_rng(seed), [], time.perf_counter()
        self.model.train()
        for idx in _batches(len(y_all), batch, steps, rng):
            idx = torch.as_tensor(idx, device=self.device)
            loss = torch.mean((self.model(c_all[idx]) - y_all[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        self.model.eval()
        return TrainingLog(losses, time.perf_counter() - start)

    @torch.no_grad()
    def predict(self, context: np.ndarray) -> np.ndarray:
        """One context ``(context_dim,)`` -> one genome, as a batch ``(1, dim)`` in the unit box."""
        y = self.model(torch.as_tensor(context[None], dtype=torch.float32, device=self.device)).cpu().numpy()
        return self.scaler.inverse(y)
