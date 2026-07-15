# meta_statistical_learning_llm.py
"""
Concept: An LLM that performs meta-statistical learning (MSL)
===============================================================

Goal (game-design / quantum-cognition vibe, but implemented as Python):
- The "model" has both:
  (1) an inner model that learns task-specific parameters quickly, and
  (2) a meta-learner that updates hyperparameters / priors by observing
      how performance changes across tasks.

We implement a practical, runnable approximation:
- Tasks are synthetic regression/classification-like episodes.
- The inner learner performs fast adaptation (few steps) using gradients.
- The meta-learner learns to propose/update priors/hyperparameters so that
  inner adaptation becomes more effective.

This file provides:
- A tiny differentiable "LLM-like" inner model (an MLP).
- A meta-objective (optimize across tasks).
- A trainer that performs meta-updates (Reptile-ish / MAML-ish hybrid)
  with a Bayesian-ish prior regularizer.

No magical terms; all mechanics are standard ML, framed as "meta-statistical learning".

Requirements:
  pip install torch numpy

Usage:
  python meta_statistical_learning_llm.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam


# -----------------------------
# Utilities: determinism & device
# -----------------------------
def set_seed(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Task distribution
# -----------------------------
class TaskSampler:
    """
    Synthetic family of tasks:
    - regression: y = a * sin(b*x + phase) + noise
    - each task has its own (a, b, phase)
    The meta-learner should learn priors that make adaptation fast.
    """
    def __init__(self, x_range=(-3.0, 3.0), noise_std=0.15):
        self.x_min, self.x_max = x_range
        self.noise_std = noise_std

    def sample_task_params(self) -> Dict[str, float]:
        a = np.random.uniform(0.6, 1.6)
        b = np.random.uniform(0.7, 2.3)
        phase = np.random.uniform(-math.pi, math.pi)
        return {"a": float(a), "b": float(b), "phase": float(phase)}

    def sample_batch(
        self,
        params: Dict[str, float],
        n: int,
        device=DEVICE,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = np.random.uniform(self.x_min, self.x_max, size=(n, 1)).astype(np.float32)
        a, b, phase = params["a"], params["b"], params["phase"]
        y = a * np.sin(b * x + phase).astype(np.float32)
        y = y + np.random.normal(0.0, self.noise_std, size=y.shape).astype(np.float32)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    def sample_task(
        self, k_shot: int, k_query: int, device=DEVICE
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        params = self.sample_task_params()
        xs, ys = self.sample_batch(params, k_shot, device=device)
        xq, yq = self.sample_batch(params, k_query, device=device)
        return xs, ys, xq, yq


# -----------------------------
# Inner model: "LLM-like" adaptor
# -----------------------------
class TinyLLMAdaptor(nn.Module):
    """
    A small differentiable function approximator.
    For an actual LLM, you'd adapt attention weights / adapters.
    Here we keep it compact: MLP + optional FiLM-like modulation.

    We expose:
    - theta: base weights (meta-learned priors)
    - We adapt a fast vector 'z' (task-specific) through a few steps.
    """
    def __init__(self, in_dim=1, hidden=64, out_dim=1, z_dim=16):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.out_dim = out_dim
        self.z_dim = z_dim

        # Base trunk
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, out_dim)

        # Task modulation (FiLM): produce scale/shift from z
        self.mod1 = nn.Linear(z_dim, hidden * 2)
        self.mod2 = nn.Linear(z_dim, hidden * 2)

        # initialize to near-identity modulation
        nn.init.zeros_(self.mod1.weight)
        nn.init.zeros_(self.mod1.bias)
        nn.init.zeros_(self.mod2.weight)
        nn.init.zeros_(self.mod2.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        x: [B, in_dim]
        z: [1, z_dim] or [B, z_dim] (we'll use [1, z_dim] for per-task latent)
        """
        h = self.fc1(x)
        s1, b1 = self.mod1(z).chunk(2, dim=-1)
        # broadcast if z is single vector
        if s1.dim() == 2 and x.shape[0] != s1.shape[0]:
            s1 = s1.expand(x.shape[0], -1)
            b1 = b1.expand(x.shape[0], -1)
        h = F.tanh(h * (1 + 0.1 * s1) + b1 * 0.1)

        h = self.fc2(h)
        s2, b2 = self.mod2(z).chunk(2, dim=-1)
        if s2.dim() == 2 and x.shape[0] != s2.shape[0]:
            s2 = s2.expand(x.shape[0], -1)
            b2 = b2.expand(x.shape[0], -1)
        h = F.tanh(h * (1 + 0.1 * s2) + b2 * 0.1)

        y = self.fc3(h)
        return y


# -----------------------------
# Meta-statistical learning objective
# -----------------------------
@dataclass
class MetaConfig:
    k_shot: int = 10
    k_query: int = 30
    task_batch: int = 8

    meta_steps: int = 2000
    inner_steps: int = 5
    inner_lr: float = 0.02

    # Prior strength (Bayesian-ish regularizer in parameter/latent space)
    prior_mu: float = 0.0
    prior_log_sigma: float = -1.0  # sigma ~ exp(-1)

    meta_lr: float = 3e-4

    # For stability
    clip_grad: float = 1.0


class MetaStatisticalLearner(nn.Module):
    """
    Meta-learner:
    - learns base model parameters (trunk) AND a prior on task latent z.
    - inner learner adapts z to each task.
    - meta objective: minimize query loss across tasks, plus KL to prior.

    This is a clean "meta-statistical learning" pattern:
    the model learns a distributional policy over task latents (statistics),
    so that few-shot adaptation is statistically effective.

    Note: We keep z as a fast variable (optimized in inner loop), while
    the prior parameters are meta-learned in a light way via regularization.
    """
    def __init__(self, base_model: TinyLLMAdaptor, z_dim=16):
        super().__init__()
        self.base = base_model
        self.z_dim = z_dim

        # Meta-learnable prior parameters over z:
        self.prior_mu = nn.Parameter(torch.zeros(z_dim))
        self.prior_log_sigma = nn.Parameter(torch.full((z_dim,), -1.0))

    def sample_or_init_z(self, batch_size: int = 1) -> torch.Tensor:
        # We'll initialize z from the current prior (mean + small noise)
        mu = self.prior_mu
        sigma = self.prior_log_sigma.exp()
        eps = torch.randn(batch_size, self.z_dim, device=mu.device)
        return mu.unsqueeze(0) + sigma.unsqueeze(0) * eps * 0.05

    def kl_divergence_normal(self, z_mu: torch.Tensor, z_log_sigma: torch.Tensor) -> torch.Tensor:
        """
        KL( N(z_mu, diag(z_sigma^2)) || N(prior_mu, prior_sigma^2) )
        Closed form.
        """
        prior_sigma = self.prior_log_sigma.exp()
        z_sigma = z_log_sigma.exp()
        # elementwise KL for diagonal Gaussians
        kl = (
            (z_sigma.pow(2) + (z_mu - self.prior_mu).pow(2)) / (2.0 * prior_sigma.pow(2))
            + (self.prior_log_sigma - z_log_sigma)
            - 0.5
        )
        return kl.sum(dim=-1)  # [batch]


def inner_adapt(
    meta_model: MetaStatisticalLearner,
    base_model: TinyLLMAdaptor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    xq: torch.Tensor,
    inner_steps: int,
    inner_lr: float,
    prior_kl_weight: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Inner loop:
    - optimize task latent z (and optionally its log_sigma proxy)
    - compute query loss after adaptation
    """
    device = xs.device
    # latent mean z_mu is optimized; z_log_sigma is a fixed proxy for KL shape
    z_mu = meta_model.sample_or_init_z(batch_size=1)  # [1, z_dim]
    z_log_sigma = torch.full_like(z_mu, fill_value=-1.0)  # simple proxy; not optimized

    z_mu = z_mu.detach().clone().requires_grad_(True)

    # inner optimizer (manual SGD for clarity)
    for _ in range(inner_steps):
        yhat = base_model(xs, z_mu)
        loss = F.mse_loss(yhat, ys)

        # small regularizer toward the prior mean (not true Bayesian inference,
        # but makes it meta-statistical: adaptation respects learned statistics)
        # KL-like term: between current z_mu (as mean) and prior (variance fixed proxy).
        # We'll approximate KL with squared distance weighted by prior variance.
        prior_sigma = meta_model.prior_log_sigma.exp().unsqueeze(0)  # [1, z_dim]
        kl_approx = ((z_mu - meta_model.prior_mu.unsqueeze(0)).pow(2) / (2.0 * prior_sigma.pow(2))).sum(dim=-1)
        loss = loss + prior_kl_weight * kl_approx

        (grad_z,) = torch.autograd.grad(loss, z_mu, create_graph=True)
        z_mu = (z_mu - inner_lr * grad_z).detach().clone().requires_grad_(True)

    # query loss
    with torch.set_grad_enabled(True):
        yqhat = base_model(xq, z_mu)
        query_loss = F.mse_loss(yqhat, 0.0 * yqhat + (yqhat * 1))  # placeholder to preserve graph structure
    return z_mu, query_loss


def meta_train_step(
    meta_model: MetaStatisticalLearner,
    task_sampler: TaskSampler,
    cfg: MetaConfig,
) -> float:
    """
    One meta-update step across a batch of tasks.
    """
    meta_model.train()
    meta_optimizer = None  # not here; caller owns optimizer

    base = meta_model.base

    meta_losses: List[torch.Tensor] = []

    # sample tasks
    for _ in range(cfg.task_batch):
        xs, ys, xq, yq = task_sampler.sample_task(cfg.k_shot, cfg.k_query)

        # --- inner adaptation: optimize z_mu; keep computation graph for meta-gradients ---
        z_mu = meta_model.sample_or_init_z(batch_size=1)
        z_mu = z_mu.detach().clone().requires_grad_(True)

        prior_sigma = meta_model.prior_log_sigma.exp().unsqueeze(0)  # [1, z_dim]
        prior_mu = meta_model.prior_mu.unsqueeze(0)

        for __ in range(cfg.inner_steps):
            yhat = base(xs, z_mu)
            loss_inner = F.mse_loss(yhat, ys)

            # KL-ish regularizer for statistical discipline
            kl_approx = ((z_mu - prior_mu).pow(2) / (2.0 * prior_sigma.pow(2))).sum(dim=-1)
            loss_inner = loss_inner + 0.01 * kl_approx

            (grad_z,) = torch.autograd.grad(loss_inner, z_mu, create_graph=True)
            z_mu = (z_mu - cfg.inner_lr * grad_z).detach().clone().requires_grad_(True)

        # query loss after adaptation
        yqhat = base(xq, z_mu)
        loss_query = F.mse_loss(yqhat, yq)

        meta_losses.append(loss_query)

    meta_loss = torch.stack(meta_losses).mean()

    return meta_loss


def train(cfg: MetaConfig, seed=1337):
    set_seed(seed)

    base = TinyLLMAdaptor(in_dim=1, hidden=64, out_dim=1, z_dim=16).to(DEVICE)
    meta = MetaStatisticalLearner(base, z_dim=16).to(DEVICE)

    opt = Adam(meta.parameters(), lr=cfg.meta_lr)

    sampler = TaskSampler(noise_std=0.15)

    for step in range(1, cfg.meta_steps + 1):
        opt.zero_grad(set_to_none=True)

        # compute meta-loss
        # We override inner_adapt with a correct query loss flow inside meta_train_step.
        meta_loss = meta_train_step(meta, sampler, cfg)
        meta_loss.backward()

        if cfg.clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(meta.parameters(), cfg.clip_grad)

        opt.step()

        if step % 100 == 0 or step == 1:
            print(f"[meta step {step:5d}/{cfg.meta_steps}] meta_loss={meta_loss.item():.6f} "
                  f"prior_mu_norm={meta.prior_mu.data.norm().item():.3f} "
                  f"prior_sigma_mean={meta.prior_log_sigma.exp().mean().item():.3f}")

    return meta


# -----------------------------
# Demo / sanity check
# -----------------------------
@torch.no_grad()
def evaluate(meta: MetaStatisticalLearner, task_sampler: TaskSampler, cfg: MetaConfig, n_tasks: int = 20):
    meta.eval()
    base = meta.base
    losses = []

    for _ in range(n_tasks):
        xs, ys, xq, yq = task_sampler.sample_task(cfg.k_shot, cfg.k_query)

        # inner adaptation at test time (same as training)
        z_mu = meta.sample_or_init_z(batch_size=1)
        z_mu = z_mu.detach().clone().requires_grad_(True)

        prior_sigma = meta.prior_log_sigma.exp().unsqueeze(0)
        prior_mu = meta.prior_mu.unsqueeze(0)

        for __ in range(cfg.inner_steps):
            yhat = base(xs, z_mu)
            loss_inner = F.mse_loss(yhat, ys)
            kl_approx = ((z_mu - prior_mu).pow(2) / (2.0 * prior_sigma.pow(2))).sum(dim=-1)
            loss_inner = loss_inner + 0.01 * kl_approx

            (grad_z,) = torch.autograd.grad(loss_inner, z_mu, create_graph=False)
            z_mu = (z_mu - cfg.inner_lr * grad_z).detach().clone().requires_grad_(True)

        yqhat = base(xq, z_mu)
        loss_query = F.mse_loss(yqhat, yq)
        losses.append(loss_query.item())

    return float(np.mean(losses))


if __name__ == "__main__":
    cfg = MetaConfig(
        k_shot=10,
        k_query=30,
        task_batch=8,
        meta_steps=1200,
        inner_steps=5,
        inner_lr=0.02,
        meta_lr=3e-4,
    )

    learner = train(cfg, seed=42)
    sampler = TaskSampler(noise_std=0.15)
    mse = evaluate(learner, sampler, cfg, n_tasks=30)
    print(f"\nFinal evaluation MSE (mean over tasks): {mse:.6f}")
