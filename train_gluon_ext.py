import abc
import argparse
import copy
import gc
import glob
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

wandb = None

# Read the code of this file ASAP, for logging
with open(sys.argv[0]) as _f:
    code = _f.read()

# -----------------------------------------------------------------------------#
# Input toggles
# -----------------------------------------------------------------------------#
INPUTFROMJSON = True   # enable input from JSON file
INPUTFROMCLI = True    # enable input from CLI
INPUTMANUALLY = False  # manually input from the code

# -----------------------------------------------------------------------------#
# Pre-parse JSON config (allow --config-file even before full argparse is built)
# -----------------------------------------------------------------------------#
cfg_parser = argparse.ArgumentParser(add_help=False)
cfg_parser.add_argument(
    "--config-file", "--config_file",
    type=str,
    default=None,
    help="path to JSON file with hyperparameter overrides",
)
cfg_args, remaining_argv = cfg_parser.parse_known_args(sys.argv[1:])

override_data: Dict[str, Any] = {}
if INPUTFROMJSON and cfg_args.config_file:
    with open(cfg_args.config_file, "r") as _f:
        override_data = json.load(_f)


# -----------------------------------------------------------------------------#
# Utilities
# -----------------------------------------------------------------------------#
def _human(nbytes: int) -> str:
    """Return human-readable bytes (B/KiB/MiB/GiB)."""
    units = ["B", "KiB", "MiB", "GiB"]
    v = float(nbytes)
    for u in units:
        if v < 1024 or u == units[-1]:
            return f"{v:,.1f} {u}"
        v /= 1024


def dump_param_and_grad_sizes(model: torch.nn.Module, *, only_grads: bool = False) -> None:
    """Print name, shape, #elements, and memory for every parameter (and grad)."""
    header = f"{'PARAMETER':60}  {'SHAPE':>15}  {'#ELEMS':>10}  {'PARAM MEM':>10}  {'GRAD MEM':>10}"
    print("=" * len(header))
    print(header)
    print("=" * len(header))

    tot_p, tot_g = 0, 0
    for name, p in model.named_parameters():
        p_bytes = p.numel() * p.element_size()
        g_bytes = p.grad.numel() * p.grad.element_size() if p.grad is not None else 0
        tot_p += p_bytes
        tot_g += g_bytes

        if only_grads and g_bytes == 0:
            continue

        print(
            f"{name:60}  {str(list(p.shape)):>15}  "
            f"{p.numel():>10,}  {_human(p_bytes):>10}  {_human(g_bytes):>10}"
        )

    print("-" * len(header))
    print(
        f"{'TOTAL':60}  {'':15}  "
        f"{sum(p.numel() for p in model.parameters()):>10,}  "
        f"{_human(tot_p):>10}  {_human(tot_g):>10}"
    )
    print("=" * len(header))


# -----------------------------------------------------------------------------#
# Scion optimizer helpers
# -----------------------------------------------------------------------------#
def zeropower_via_svd(G: Tensor) -> Tensor:
    U, _, V = G.svd()
    return U @ V.T


def zeropower_via_newtonschulz5(G: Tensor, steps: int) -> Tensor:
    """
    Newton-Schulz iteration to compute an orthogonalization of G.
    Uses a quintic iteration chosen to maximize slope at zero. This produces
    something like U S' V^T with S' ≈ diag(Uniform(0.5, 1.5)) which is fine
    empirically relative to UV^T (where USV^T = G is the SVD).
    """
    assert G.ndim >= 2  # batched Muon implementation by @scottjmaddox (used by @YouJiacheng)
    a, b, c = (3.4445, -4.7750, 2.0315)

    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm ≤ 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)

    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A  # quintic computation strategy
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


# -----------------------------------------------------------------------------#
# Norm bases
# -----------------------------------------------------------------------------#
class Norm(abc.ABC):
    def __init__(self, apply_dim_scaling: bool = True, n_row_split: int = 1, n_col_split: int = 1):
        self.apply_dim_scaling = apply_dim_scaling
        self.n_row_split = n_row_split
        self.n_col_split = n_col_split

    @staticmethod
    def _foreach_subblock(M: Tensor, n_row_split: int, n_col_split: int):
        """Yield slices (r0, r1, c0, c1) that partition a 2‑D tensor."""
        H, W = M.shape
        h = (H + n_row_split - 1) // n_row_split
        w = (W + n_col_split - 1) // n_col_split
        for r0 in range(0, H, h):
            for c0 in range(0, W, w):
                yield r0, min(r0 + h, H), c0, min(c0 + w, W)

    # ---- public API ---------------------------------------------------
    @abc.abstractmethod
    def _lmo_block(self, block: Tensor, *, scaled: bool) -> Tensor:
        """Receives one 2-D block and returns the update for that block only."""

    def lmo(
        self,
        gradient: Tensor,
        *,
        scaled: bool = True,
        n_row_split: int | None = None,
        n_col_split: int | None = None,
    ) -> Tensor:
        """
        Default implementation: split → call _lmo_block for each part → stitch back.
        Subclasses may override if they need a faster batched version.
        """
        if gradient.ndim != 2:
            # 1‑D vectors or bias terms → delegate to single block
            return self._lmo_block(gradient, scaled=scaled)

        nr = n_row_split or self.n_row_split
        nc = n_col_split or self.n_col_split

        if nr == 1 and nc == 1:
            return self._lmo_block(gradient, scaled=scaled)

        out = torch.empty_like(gradient)
        for r0, r1, c0, c1 in self._foreach_subblock(gradient, nr, nc):
            out[r0:r1, c0:c1] = self._lmo_block(gradient[r0:r1, c0:c1], scaled=scaled)
        return out

    @abc.abstractmethod
    def calculate_primal_norm(self, param: Tensor) -> Tensor: ...

    def calculate_dual_norm(self, param: Tensor) -> Tensor:
        update = self.lmo(param, scaled=False, n_col_split=1, n_row_split=1)
        u = update.flatten()
        p = param.flatten().to(u.dtype)
        return -torch.dot(u, p)


class Spectral(Norm):
    def __init__(self, steps: int = 5, apply_dim_scaling: bool = False, n_row_split: int = 1, n_col_split: int = 1):
        super().__init__(apply_dim_scaling, n_row_split, n_col_split)
        self.steps = steps

    # Fast path: exact nr × nc grid → one batched Newton–Schulz
    def _lmo_exact_grid(self, G: Tensor, *, scaled: bool) -> Tensor:
        nr, nc = self.n_row_split, self.n_col_split
        r, c = G.size(-2) // nr, G.size(-1) // nc  # exact divisors

        # (nr, r, nc, c) → (nr*nc, r, c)
        G_batch = G.contiguous().view(nr, r, nc, c).permute(0, 2, 1, 3).reshape(-1, r, c)

        # Newton–Schulz orthogonalization (batched)
        update = zeropower_via_newtonschulz5(G_batch, self.steps)  # (B, r, c)

        # scale & sign in‑place
        if scaled and self.apply_dim_scaling:
            scale = -((r / c) ** 0.5)  # same for every block
            update.mul_(scale)
        else:
            update.neg_()  # multiply by −1

        # (B, r, c) → (nr, r, nc, c) → (d_out, d_in)
        update = (
            update.reshape(nr, nc, r, c)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view_as(G)
        )
        return update

    # Reference impl. for one block (kept for ragged fallback)
    def _lmo_block(self, gradient_block: Tensor, *, scaled: bool = False) -> Tensor:
        flat = gradient_block.reshape(len(gradient_block), -1)
        update = zeropower_via_newtonschulz5(flat, self.steps).view_as(gradient_block)

        if scaled and self.apply_dim_scaling:
            d_out, d_in = gradient_block.shape
            update.mul_(-((d_out / d_in) ** 0.5))
        else:
            update.neg_()
        return update

    # Choose fast path when split is exact, else defer to base loop
    def lmo(
        self,
        gradient: Tensor,
        *,
        scaled: bool = True,
        n_row_split: int | None = None,
        n_col_split: int | None = None,
    ) -> Tensor:
        nr = n_row_split or self.n_row_split
        nc = n_col_split or self.n_col_split

        if (
            gradient.ndim == 2
            and gradient.size(-2) % nr == 0
            and gradient.size(-1) % nc == 0
            and (nr > 1 or nc > 1)
        ):
            return self._lmo_exact_grid(gradient, scaled=scaled)

        # Ragged grid or non‑matrix
        return super().lmo(gradient, scaled=scaled, n_row_split=nr, n_col_split=nc)

    def calculate_primal_norm(self, param: Tensor) -> Tensor:
        return torch.linalg.norm(param, ord=2)


class Sign(Norm):
    """1 → ∞ norm update (just the sign). Block-splitting is pointless."""

    def __init__(self, apply_dim_scaling: bool = False, n_row_split: int = 1, n_col_split: int = 1):
        super().__init__(apply_dim_scaling, n_row_split, n_col_split)

    # Sign norm is elementwise sign, skip block logic entirely
    def lmo(self, gradient: Tensor, *, scaled: bool = True, **unused) -> Tensor:  # type: ignore[override]
        _, d_in = gradient.shape
        factor = -1.0 / d_in if (scaled and self.apply_dim_scaling) else -1.0
        return gradient.sign().mul_(factor)

    _lmo_block = lmo  # alias

    def calculate_primal_norm(self, param: Tensor) -> Tensor:
        return param.norm(float("inf"))


class ColumnMax(Norm):
    """1 → 2 operator norm (dual = L₂,₁)."""

    def __init__(self, apply_dim_scaling: bool = True, n_row_split: int = 1, n_col_split: int = 1):
        super().__init__(apply_dim_scaling, n_row_split, n_col_split)

    def _lmo_exact_grid(self, G: Tensor, *, scaled: bool) -> Tensor:
        nr, nc = self.n_row_split, self.n_col_split
        r, c = G.size(-2) // nr, G.size(-1) // nc
        G4 = G.contiguous().view(nr, r, nc, c)  # (nr, r, nc, c)

        col_norm = G4.norm(2, dim=1, keepdim=True).clamp_min_(1e-12)  # (nr, 1, nc, c)
        G4 = G4 / col_norm

        if scaled and self.apply_dim_scaling:
            G4 *= -(r ** 0.5)  # d_out_block = r
        else:
            G4.neg_()

        return G4.view_as(G)

    def _lmo_block(self, block: Tensor, *, scaled: bool = True) -> Tensor:
        d_out, _ = block.shape
        col_norm = block.norm(2, dim=-2, keepdim=True).clamp_min_(1e-12)
        block = block / col_norm
        if scaled and self.apply_dim_scaling:
            block *= -(d_out ** 0.5)
        else:
            block.neg_()
        return block

    def lmo(
        self,
        gradient: Tensor,
        *,
        scaled: bool = True,
        n_row_split: int | None = None,
        n_col_split: int | None = None,
    ) -> Tensor:
        nr = n_row_split or self.n_row_split
        nc = n_col_split or self.n_col_split

        if (
            gradient.ndim == 2
            and gradient.size(-2) % nr == 0
            and gradient.size(-1) % nc == 0
            and (nr > 1 or nc > 1)
        ):
            return self._lmo_exact_grid(gradient, scaled=scaled)

        return super().lmo(gradient, scaled=scaled, n_row_split=nr, n_col_split=nc)

    def calculate_primal_norm(self, param: Tensor) -> Tensor:
        return param.norm(2, dim=-2).amax(dim=-1)


class RowMax(Norm):
    r"""2 → ∞ operator norm (dual = L₁,₂)."""

    def __init__(self, apply_dim_scaling: bool = True, n_row_split: int = 1, n_col_split: int = 1):
        super().__init__(apply_dim_scaling, n_row_split, n_col_split)

    def _lmo_exact_grid(self, G: Tensor, *, scaled: bool) -> Tensor:
        nr, nc = self.n_row_split, self.n_col_split
        r, c = G.size(-2) // nr, G.size(-1) // nc
        G4 = G.contiguous().view(nr, r, nc, c)  # (nr, r, nc, c)

        row_norm = G4.norm(2, dim=-1, keepdim=True).clamp_min_(1e-12)  # (nr, r, nc, 1)
        G4 = G4 / row_norm

        if scaled and self.apply_dim_scaling:
            G4 *= -((1.0 / c) ** 0.5)
        else:
            G4.neg_()
        return G4.view_as(G)

    def _lmo_block(self, block: Tensor, *, scaled: bool = True) -> Tensor:
        _, d_in = block.shape
        row_norm = block.norm(2, dim=-1, keepdim=True).clamp_min_(1e-12)
        block = block / row_norm
        if scaled and self.apply_dim_scaling:
            block *= -((1.0 / d_in) ** 0.5)
        else:
            block.neg_()
        return block

    def lmo(
        self,
        gradient: Tensor,
        *,
        scaled: bool = True,
        n_row_split: int | None = None,
        n_col_split: int | None = None,
    ) -> Tensor:
        nr = n_row_split or self.n_row_split
        nc = n_col_split or self.n_col_split

        if (
            gradient.ndim == 2
            and gradient.size(-2) % nr == 0
            and gradient.size(-1) % nc == 0
            and (nr > 1 or nc > 1)
        ):
            return self._lmo_exact_grid(gradient, scaled=scaled)

        return super().lmo(gradient, scaled=scaled, n_row_split=nr, n_col_split=nc)

    def calculate_primal_norm(self, param: Tensor) -> Tensor:
        return param.norm(2, dim=-1).amax(dim=-1)


class Nuclear(Norm):
    """Dual of the spectral norm (Schatten‑1)."""

    def __init__(
        self,
        apply_dim_scaling: bool = True,
        power_iters: int = 5,
        eps: float = 1e-6,
        n_row_split: int = 1,
        n_col_split: int = 1,
    ):
        super().__init__(apply_dim_scaling, n_row_split, n_col_split)
        self.power_iters, self.eps = power_iters, eps

    def _leading_singular(self, G: Tensor) -> tuple[Tensor, Tensor]:
        """Batched leading singular vectors (supports B×m×n input)."""
        *batch, m, n = G.shape
        Gf = G.reshape(-1, m, n)  # (B, m, n)

        v = torch.randn(Gf.size(0), n, dtype=G.dtype, device=G.device)
        v /= v.norm(dim=1, keepdim=True).clamp_min(self.eps)

        for _ in range(self.power_iters):
            u = (Gf @ v.unsqueeze(-1)).squeeze(-1)  # (B, m)
            u /= u.norm(dim=1, keepdim=True).clamp_min(self.eps)

            v = (Gf.transpose(1, 2) @ u.unsqueeze(-1)).squeeze(-1)  # (B, n)
            v /= v.norm(dim=1, keepdim=True).clamp_min(self.eps)

        return u.view(*batch, m), v.view(*batch, n)

    def _lmo_exact_grid(self, G: Tensor, *, scaled: bool) -> Tensor:
        nr, nc = self.n_row_split, self.n_col_split
        r, c = G.size(-2) // nr, G.size(-1) // nc

        # (nr, r, nc, c) → (nr*nc, r, c)
        G_batch = G.contiguous().view(nr, r, nc, c).permute(0, 2, 1, 3).reshape(-1, r, c)

        u, v = self._leading_singular(G_batch)  # (B, r), (B, c)
        update = u.unsqueeze(-1) * v.unsqueeze(-2)  # outer product, (B, r, c)

        if scaled and self.apply_dim_scaling:
            update.mul_(-((c / r) ** 0.5))  # −√(d_in/d_out)
        else:
            update.neg_()

        # (B, r, c) → (nr, r, nc, c) → (d_out, d_in)
        update = (
            update.reshape(nr, nc, r, c)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view_as(G)
        )
        return update

    def _lmo_block(self, gradient_block: Tensor, *, scaled: bool = True) -> Tensor:
        u, v = self._leading_singular(gradient_block)
        factor = -((gradient_block.shape[-1] / gradient_block.shape[-2]) ** 0.5) if (
            scaled and self.apply_dim_scaling
        ) else -1.0
        return (u.unsqueeze(-1) * v.unsqueeze(-2)).mul_(factor)

    def lmo(
        self,
        gradient: Tensor,
        *,
        scaled: bool = True,
        n_row_split: int | None = None,
        n_col_split: int | None = None,
    ) -> Tensor:
        nr = n_row_split or self.n_row_split
        nc = n_col_split or self.n_col_split

        if (
            gradient.ndim == 2
            and gradient.size(-2) % nr == 0
            and gradient.size(-1) % nc == 0
            and (nr > 1 or nc > 1)
        ):
            return self._lmo_exact_grid(gradient, scaled=scaled)

        # Ragged grid → safe default in Norm
        return super().lmo(gradient, scaled=scaled, n_row_split=nr, n_col_split=nc)

    def calculate_primal_norm(self, param: Tensor) -> Tensor:
        return torch.linalg.svdvals(param).sum(dim=-1)


class ColumnSum(Norm):
    def __init__(self, apply_dim_scaling: bool = True) -> None:
        raise NotImplementedError("ColumnSumNorm has not yet been implemented.")


class RowSum(Norm):
    def __init__(self, apply_dim_scaling: bool = True) -> None:
        raise NotImplementedError("RowSumNorm has not yet been implemented.")


class Frobenius(Norm):
    def __init__(self, apply_dim_scaling: bool = False, n_row_split: int = 1, n_col_split: int = 1):
        super().__init__(apply_dim_scaling, n_row_split, n_col_split)

    def _lmo_exact_grid(self, G: Tensor, *, scaled: bool) -> Tensor:
        nr, nc = self.n_row_split, self.n_col_split
        r, c = G.size(-2) // nr, G.size(-1) // nc  # exact

        G4 = G.contiguous().view(nr, r, nc, c)  # (nr, r, nc, c)

        if scaled and self.apply_dim_scaling:
            G4.neg_()  # −G (in‑place)
        else:
            # Frobenius norm per block
            fnorm = G4.square().sum(dim=(1, 3), keepdim=True).sqrt_().clamp_min_(1e-12)
            G4.div_(fnorm).neg_()  # −G / ‖G‖_F

        return G4.view_as(G)

    def _lmo_block(self, gradient_block: Tensor, *, scaled: bool = True) -> Tensor:
        if scaled and self.apply_dim_scaling:
            return gradient_block.neg()
        fnorm = gradient_block.norm(p="fro") + 1e-12
        return gradient_block.mul(-1.0 / fnorm)

    def lmo(
        self,
        gradient: Tensor,
        *,
        scaled: bool = True,
        n_row_split: int | None = None,
        n_col_split: int | None = None,
    ) -> Tensor:
        nr = n_row_split or self.n_row_split
        nc = n_col_split or self.n_col_split

        if (
            gradient.ndim == 2
            and gradient.size(-2) % nr == 0
            and gradient.size(-1) % nc == 0
            and (nr > 1 or nc > 1)
        ):
            return self._lmo_exact_grid(gradient, scaled=scaled)

        return super().lmo(gradient, scaled=scaled, n_row_split=nr, n_col_split=nc)

    def calculate_primal_norm(self, param: Tensor) -> Tensor:
        return param.norm(p="fro")

    def calculate_dual_norm(self, param: Tensor) -> Tensor:
        return param.norm(p="fro")


norm_dict = {
    "Spectral": Spectral,
    "Sign": Sign,
    "ColumnMax": ColumnMax,
    "RowMax": RowMax,
    "Nuclear": Nuclear,
    "ColumnSum": ColumnSum,
    "RowSum": RowSum,
    "Frobenius": Frobenius,
}


def _ratio_mask(mat: Tensor, dim: int, ratio: float) -> Tensor:
    """
    Return a 1-D {0,1} mask broadcastable to `mat`.
    * `ratio` ∈ (0, 1] — fraction of rows/cols to **keep**.
    * `dim = -1` keeps columns with largest column-2-norms.
    * `dim = -2` keeps rows    with largest row-2-norms.
    """
    if dim == -1:  # column keep
        if ratio >= 1.0 or ratio <= 0.0:
            return torch.ones(mat.size(-1), device=mat.device, dtype=mat.dtype)
        k = int(math.ceil(ratio * mat.size(-1)))
        norms = mat.norm(p=2, dim=-2).float()  # (cols,)
        topk = torch.topk(norms, k, largest=True).indices
        mask = torch.zeros_like(norms)
        mask[topk] = 1.0
        return mask

    if dim == -2:  # row keep
        if ratio >= 1.0 or ratio <= 0.0:
            return torch.ones(mat.size(-2), device=mat.device, dtype=mat.dtype)
        k = int(math.ceil(ratio * mat.size(-2)))
        norms = mat.norm(p=2, dim=-1).float()  # (rows,)
        topk = torch.topk(norms, k, largest=True).indices
        mask = torch.zeros_like(norms)
        mask[topk] = 1.0
        return mask

    raise ValueError("dim must be -1 (columns) or -2 (rows)")


class Scion(torch.optim.Optimizer):
    def __init__(self, param_groups: List[Dict], lr: float = 1e-3, momentum: float = 1.0, unconstrained: bool = False):
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "unconstrained": unconstrained,
        }
        super().__init__(param_groups, defaults)
        self.global_step = 0

    @torch.no_grad()
    def step(self) -> None:
        self.global_step += 1
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            scale = group.get("scale", 1.0)
            unconstrained = group["unconstrained"]

            # pull / build the two norm backends (once per group)
            if "norm_backend1" not in group:  # cache for speed
                group["norm_backend1"] = norm_dict[group["norm1"]](**group["norm1_kwargs"])
                group["norm_backend2"] = norm_dict[group["norm2"]](**group["norm2_kwargs"])
            nb1, nb2 = group["norm_backend1"], group["norm_backend2"]

            beta_1, beta_2, beta_3 = group.get("betas", (1.0, 0.0, 0.0))
            mode = group.get("mode", "raw")  # "raw" | "sign"

            for param in group["params"]:
                if param.grad is None:
                    continue

                grad = param.grad
                state = self.state[param]

                # ---- momentum update -------------------------------------------------
                if momentum != 1.0:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(grad)
                        state["momentum_buffer"] = buf
                    buf.mul_(1 - momentum).add_(grad, alpha=momentum)
                    grad = buf

                # ---- determine betas (possibly adaptive) --------------------------------
                use_adaptive = (mode == "adaptive") and (group.get("block_type") != "lm_head") \
                    and (group.get("layer_idx") != "head")
                if use_adaptive:
                    # --- Adaptive mixing: Spectral LMO (O) ⊕ Frobenius LMO (N = -G/||G||_F) ---
                    eps = 1e-12

                    # flatness τ = ||G||_* / ||G||_F  (nuclear via Spectral dual; Frobenius via norm)
                    nuclear = nb1.calculate_dual_norm(grad).clamp_min(eps)   # ||G||_*
                    fro = grad.float().norm(p="fro").clamp_min(eps)          # ||G||_F
                    tau = (nuclear / fro).item()

                    rule = group.get("adaptive_rule", "tau")  # "tau2"|"tau"|"tau_sqrt"
                    if rule == "tau2":
                        alpha_inst = 1.0 - 1.0 / (tau * tau)       # α^(1) = 1 - 1/τ²
                    elif rule == "tau_sqrt":
                        alpha_inst = 1.0 - 1.0 / (tau ** 0.5)      # α^(3) = 1 - 1/√τ
                    else:
                        alpha_inst = 1.0 - 1.0 / tau               # α^(2) = 1 - 1/τ  (default)

                    # clamp & smooth
                    alpha_max = float(group.get("alpha_max", 0.30))
                    alpha_inst = float(max(0.0, min(alpha_max, alpha_inst)))
                    ema = float(group.get("alpha_ema", 0.90))
                    alpha_prev = float(state.get("alpha", 0.0))
                    alpha_k = ema * alpha_prev + (1.0 - ema) * alpha_inst
                    state["alpha"] = alpha_k

                    beta1_eff = 1.0 - alpha_k   # Spectral LMO (orthogonalized)
                    beta2_eff = alpha_k         # Frobenius LMO (normalized gradient)
                    beta3_eff = 0.0             # no raw/sign path
                else:
                    beta1_eff = float(beta_1)
                    beta2_eff = float(beta_2)
                    beta3_eff = float(beta_3)

                # ---- dropout before LMO ----------------------------------------------
                drop_when = group.get("dropout_when", "AFT")
                if drop_when == "BEF":
                    # rows
                    if group.get("row_dropout_enable", False):
                        if group.get("row_dropout_mode", "random") == "topk":
                            ratio = group.get("row_topk_ratio", 1.0)
                            keep = _ratio_mask(grad, dim=-2, ratio=ratio).unsqueeze(-1)
                            rescale = 1.0
                        else:
                            prob = group["row_dropout_p"]
                            keep = (torch.rand(grad.size(-2), device=grad.device) < prob).float().unsqueeze(-1)
                            rescale = 1.0 / prob if prob < 1.0 else 1.0
                        grad.mul_(keep * rescale)

                    # cols
                    if group.get("col_dropout_enable", False):
                        if group.get("col_dropout_mode", "random") == "topk":
                            ratio = group.get("col_topk_ratio", 1.0)
                            keep = _ratio_mask(grad, dim=-1, ratio=ratio).unsqueeze(0)
                            rescale = 1.0
                        else:
                            prob = group["col_dropout_p"]
                            keep = (torch.rand(grad.size(-1), device=grad.device) < prob).float().unsqueeze(0)
                            rescale = 1.0 / prob if prob < 1.0 else 1.0
                        grad.mul_(keep * rescale)

                # ---- build blended update: beta₁·LMO₁ + beta₂·LMO₂ + beta₃·raw/sign ----
                if "update_buffer" not in state or state["update_buffer"].shape != grad.shape:
                    state["update_buffer"] = torch.empty_like(grad)
                update = state["update_buffer"]
                update.zero_()

                # beta₁ · LMO₁ (Spectral LMO)
                if beta1_eff != 0.0:
                    update.add_(nb1.lmo(grad), alpha=beta1_eff)


                # beta₂ · LMO₂
                if beta2_eff != 0.0:
                    update.add_(nb2.lmo(grad), alpha=beta2_eff)

                # beta₃ · raw / sign
                if beta3_eff != 0.0:
                    if mode == "sign":
                        update.add_(grad.sign().neg_(), alpha=beta3_eff)
                    else:  # "raw" or "adaptive" → use raw gradient
                        update.add_(grad, alpha=-beta3_eff)
                
                if group.get("block_type") != "lm_head" and group.get("layer_idx") != "head":
                    tag = f"{group.get('block_type', 'unknown')}_L{group.get('layer_idx', 'x')}"
                    if mode == "adaptive":
                        # log once per optimizer step
                        if self.global_step % group.get("val_loss_every", 5) == 0:
                            print0(
                                f"[{tag}] step {self.global_step}: "
                                f"beta1={beta1_eff:.4f}, beta2={beta2_eff:.4f}, beta3={beta3_eff:.4f}",
                                console=True
                            )
                            if wandb_log and getattr(wandb, "run", None):
                                wandb.log({
                                    f"betas/{tag}/beta1": beta1_eff,
                                    f"betas/{tag}/beta2": beta2_eff,
                                    f"betas/{tag}/beta3": beta3_eff,
                                }, step=self.global_step)

                if scale != 1.0:
                    update.mul_(scale)

                # ---- dropout after LMO ------------------------------------------------
                if drop_when == "AFT":
                    # rows
                    if group.get("row_dropout_enable", False):
                        if group.get("row_dropout_mode", "random") == "topk":
                            ratio = group.get("row_topk_ratio", 1.0)
                            keep = _ratio_mask(update, dim=-2, ratio=ratio).unsqueeze(-1)
                            rescale = 1.0
                        else:
                            prob = group["row_dropout_p"]
                            keep = (torch.rand(update.size(-2), device=update.device) < prob).float().unsqueeze(-1)
                            rescale = 1.0 / prob if prob < 1.0 else 1.0
                        update.mul_(keep * rescale)

                    # cols
                    if group.get("col_dropout_enable", False):
                        if group.get("col_dropout_mode", "random") == "topk":
                            ratio = group.get("col_topk_ratio", 1.0)
                            keep = _ratio_mask(update, dim=-1, ratio=ratio).unsqueeze(0)
                            rescale = 1.0
                        else:
                            prob = group["col_dropout_p"]
                            keep = (torch.rand(update.size(-1), device=update.device) < prob).float().unsqueeze(0)
                            rescale = 1.0 / prob if prob < 1.0 else 1.0
                        update.mul_(keep * rescale)

                # ---- apply update -----------------------------------------------------
                if unconstrained:
                    param.data.add_(update, alpha=lr)
                else:
                    param.data.mul_(1 - lr).add_(update, alpha=lr)


# -----------------------------------------------------------------------------#
# GPT‑2 modules
# -----------------------------------------------------------------------------#
class Rotary(nn.Module):
    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        self.inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))  # (d / 2,)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # input: (B, T, H, d)
        seq_len = x.shape[1]
        if self.inv_freq.device != x.device:
            # move the table if it is on a new GPU
            self.inv_freq = self.inv_freq.to(x.device)

        if seq_len != self.seq_len_cached:
            # rebuild only if length changed
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)  # (T,)
            freqs = torch.outer(t, self.inv_freq).to(x.device)  # (T, d/2)
            self.cos_cached = freqs.cos().bfloat16()
            self.sin_cached = freqs.sin().bfloat16()

        # Broadcasted: (1, T, 1, d/2)
        return self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    assert x.ndim == 4  # (B, T, H, d)
    dhalf = x.shape[3] // 2
    x_even, x_odd = x[..., :dhalf], x[..., dhalf:]  # actually first half and second half
    # same across head and batch, different across length and head_dim
    y_even = x_even * cos + x_odd * sin
    y_odd = -x_even * sin + x_odd * cos
    return torch.cat((y_even, y_odd), dim=3).type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0

        self.attn_w_q = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.attn_w_k = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.attn_w_v = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.attn_c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)  # output projection
        self.attn_c_proj.weight.data.zero_()  # zero init suggested by @Grad62304977
        self.rotary = Rotary(self.head_dim)

    def forward(self, x: Tensor) -> Tensor:
        B, T, _ = x.size()
        q = self.attn_w_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.attn_w_k(x).view(B, T, self.n_head, self.head_dim)
        v = self.attn_w_v(x).view(B, T, self.n_head, self.head_dim)
        # no fused initialization; defined separately

        cos, sin = self.rotary(q)
        # QK norm suggested by @Grad62304977
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view_as(x)  # re‑assemble heads side by side
        y = self.attn_c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.mlp_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.mlp_proj.weight.data.zero_()  # zero init suggested by @Grad62304977

    def forward(self, x: Tensor) -> Tensor:
        x = self.mlp_fc(x)
        x = F.relu(x).square()
        x = self.mlp_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(F.rms_norm(x, (x.size(-1),)))
        x = x + self.mlp(F.rms_norm(x, (x.size(-1),)))
        return x


# -----------------------------------------------------------------------------#
# GPT model
# -----------------------------------------------------------------------------#
@dataclass
class GPTConfig:
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6  # head dim 128 suggested by @Grad62304977
    n_embd: int = 768


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight sharing

    def forward(self, idx: Tensor, targets: Tensor | None = None, return_logits: bool = True):
        # idx (B, T) → token embeddings (B, T, E)
        x = self.transformer.wte(idx)
        for block in self.transformer.h:
            x = block(x)
        x = F.rms_norm(x, (x.size(-1),))  # across the last dimension E

        if targets is not None:
            logits = self.lm_head(x)        # (B, T, V)
            logits = logits.float()         # use tf32/fp32 for logits
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference‑time mini‑optimization: only forward the lm_head on the last position
            logits = self.lm_head(x[:, [-1], :])  # [B, 1, V]
            logits = logits.float()
            loss = None

        if not return_logits:  # perf: skip returning logits when not needed
            logits = None
        return logits, loss


# -----------------------------------------------------------------------------#
# Simple distributed data loader
# -----------------------------------------------------------------------------#
def _peek_data_shard(file: Path) -> int:
    header = torch.from_file(str(file), shared=False, size=3, dtype=torch.int32)
    if int(header[0]) != 20240520:
        raise RuntimeError("magic number mismatch in .bin header")
    if int(header[1]) != 1:
        raise RuntimeError("unsupported .bin version")
    return int(header[2])


def _load_data_shard(file: Path) -> torch.Tensor:
    header = torch.from_file(str(file), dtype=torch.int32, size=256)
    ntok = int(header[2])  # number of uint16 tokens

    # Allocate pinned host buffer once (contiguous, CPU).
    tokens = torch.empty(ntok, dtype=torch.uint16, pin_memory=True)

    with file.open("rb", buffering=0) as f:
        f.seek(256 * 4)  # skip 1‑KiB header
        nbytes = f.readinto(tokens.numpy())

    assert nbytes == 2 * ntok, "number of tokens read does not match header"
    return tokens


class DistributedDataLoader:
    def __init__(self, filename_pattern: str, B: int, T: int, process_rank: int, world_size: int):
        self.process_rank = process_rank
        self.world_size = world_size
        self.B, self.T = B, T
        self.files = [Path(f) for f in sorted(glob.glob(filename_pattern))]
        assert self.files, f"no files match {filename_pattern}"

        # load and validate all data shards, count number of tokens in total
        ntok_total = 0
        for fname in self.files:
            shard_ntok = _peek_data_shard(fname)
            assert shard_ntok >= world_size * B * T + 1, "shard too small for given world_size · B · T"
            ntok_total += int(shard_ntok)
        self.ntok_total = ntok_total

        self.reset()

    def reset(self):
        self.current_shard = 0
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def advance(self):
        """Advance to next data shard."""
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def next_batch(self) -> tuple[Tensor, Tensor]:
        B, T = self.B, self.T

        buf = self.tokens[self.current_position : self.current_position + B * T + 1].to(
            dtype=torch.long, non_blocking=True
        )
        x = buf[:-1].view(B, T).to(device, non_blocking=True)
        y = buf[1:].view(B, T).to(device, non_blocking=True)

        # advance current position and load next shard if necessary
        self.current_position += B * T * self.world_size
        if self.current_position + (B * T * self.world_size + 1) > self.tokens.numel():
            self.advance()

        return x, y


# -----------------------------------------------------------------------------#
# Main
# -----------------------------------------------------------------------------#
if __name__ == "__main__":
    # ---------------- Dataclass -----------------
    @dataclass
    class Hyperparameters:
        # data hyperparams
        input_bin: str = "data/fineweb10B/fineweb_train_*.bin"
        input_val_bin: str = "data/fineweb10B/fineweb_val_*.bin"

        # training hyperparams
        batch_size: int = 16 * 32
        device_batch_size: int = 32  # 4, 8, 16 GPUs are good
        sequence_length: int = 1024
        num_iterations: int = 5000
        val_loss_every: int = 50
        unconstrained: bool = True
        adamw_beta1: float = 0.9
        adamw_beta2: float = 0.95

        # scheduler hyperparams
        warmup_iters: int = 0
        warmdown_iters: int = 0
        weight_decay: float = 0.0

        # layerwise optimizer hyperparams (JSON‑only)
        layer_optimizers1: List[Dict[str, Any]] = field(
            default_factory=lambda: [{"norm": "Spectral", "apply_dim_scaling": True}] * 12
        )
        layer_optimizers2: List[Dict[str, Any]] = field(
            default_factory=lambda: [{"norm": "RowMax", "apply_dim_scaling": True}] * 12
        )
        block_lrs: List[float] = field(default_factory=lambda: [0.00036] * 12)
        block_scales: List[float] = field(default_factory=lambda: [3000] * 12)
        block_momentums: List[float] = field(default_factory=lambda: [0.1] * 12)

        # head‑specific (JSON‑only)
        head_optimizer1: Dict[str, Any] = field(default_factory=lambda: {"norm": "Sign", "apply_dim_scaling": True})
        head_optimizer2: Dict[str, Any] = field(default_factory=lambda: {"norm": "Sign", "apply_dim_scaling": True})
        head_lr: float = 0.00036
        head_scale: float = 3000
        head_momentum: float = 0.1

        # validation & structure
        val_tokens: int = 10485760
        n_layer: int = 12
        n_head: int = 6
        n_embd: int = 768
        num_vocab: int = 50304

        # warm kernel
        warm_kernel: bool = True

        # mixing gradient trials
        mix_grad_betas: List[List[float]] = field(default_factory=lambda: [[0.4, 0.4, 0.2]] * 12)
        head_mix_grad_betas: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
        mix_grad_mode: str = "raw"        # "raw" | "adaptive"

        # stochastic dropout trials
        row_dropout_enable: bool = False  # mask rows of update matrix
        row_dropout_p: float = 1.0        # keep‑probability for rows
        row_dropout_mode: str = "topk"
        row_topk_ratio: float = 1.0       # keep ratio

        col_dropout_enable: bool = False  # mask columns of update matrix
        col_dropout_p: float = 1.0        # keep‑probability for columns
        col_dropout_mode: str = "topk"
        col_topk_ratio: float = 1.0       # keep ratio

        # control the timing of dropping out
        dropout_when: str = "AFT"  # "AFT" (mask after LMO) | "BEF" (mask before LMO)

        # Wandb logging, optional
        wandb_log: bool = False
        wandb_project: str = "test"

        # experiment info
        exp_root_dir: str = "exp_test"

        # adaptive mixing rule for Muon/Scion (only used when mix_grad_mode == "adaptive")
        # choices: "tau2" (α=1-1/τ²), "tau" (α=1-1/τ), "tau_sqrt" (α=1-1/√τ)
        mix_grad_adaptive_rule: str = "tau"

        # caps & smoothing for α_k
        mix_grad_alpha_max: float = 0.30     # clamp α_k to [0, α_max]
        mix_grad_alpha_ema: float = 0.90     # EMA smoothing for α_k

    h0 = Hyperparameters()

    # ---------------- Build argparse + apply JSON overrides -----------------
    parser = argparse.ArgumentParser(description="Train NanoGPT Hyperparams", parents=[cfg_parser])

    # automatically add flags for all scalar & list‑of‑scalar fields
    for f in fields(Hyperparameters):
        name = "--" + f.name.replace("_", "-")
        default = getattr(h0, f.name)

        if isinstance(default, bool):
            action = "store_false" if default else "store_true"
            parser.add_argument(name, action=action, default=default)
        elif isinstance(default, (int, float, str)):
            parser.add_argument(name, type=type(default), default=default)
        elif isinstance(default, list) and default and isinstance(default[0], (int, float, str)):
            parser.add_argument(name, nargs="+", type=type(default[0]), default=default)
        # skip dicts & list‑of‑dicts here (they come from JSON only)

    if INPUTFROMCLI:
        args = parser.parse_args(remaining_argv)
    else:
        args = parser.parse_args([])

    args.config_file = cfg_args.config_file if INPUTFROMJSON else None

    # inject defaults for JSON‑only fields
    for f in fields(Hyperparameters):
        if not hasattr(args, f.name):
            setattr(args, f.name, getattr(h0, f.name))

    # finally apply JSON overrides
    if INPUTFROMJSON:
        for key, val in override_data.items():
            if not hasattr(args, key):
                raise ValueError(f"Unknown config key in {cfg_args.config_file!r}: {key}")
            setattr(args, key, val)

    # ---------------- Manual overrides (optional) -----------------
    if INPUTMANUALLY is True:
        # layer‑wise blocks
        manual_layer_opt = {"norm": "Spectral", "steps": 5, "apply_dim_scaling": True}
        args.layer_optimizers1 = [manual_layer_opt.copy() for _ in range(args.n_layer)]
        args.layer_optimizers2 = [manual_layer_opt.copy() for _ in range(args.n_layer)]
        args.block_scales = [3000] * args.n_layer
        # lm‑head / embedding block
        args.head_optimizer = {"norm": "Sign", "apply_dim_scaling": True}
        args.head_scale = 3000

    # ---------------- W&B project / run names -----------------
    wandb_log = args.wandb_log
    wandb_project = args.wandb_project

    cfg_tag = Path(args.config_file).stem if args.config_file else "run"

    def _mix_tag(norm1: str, beta1: float, norm2: str, beta2: float, beta3: float, mode: str, scale: float) -> str:
        """
        Example:
        spectral_0.3_rowmax_0.5_raw_0.2_scale1.0
        spectral_0.3_rowmax_0.5_sign_0.2_scale5
        """
        raw_tag = "sign" if mode == "sign" else "raw"
        return f"{norm1.lower()}_{beta1:g}_{norm2.lower()}_{beta2:g}_{raw_tag}_{beta3:g}_scale{scale:g}"

    # assemble layer tag (use index‑0 to keep strings concise)
    norm1_layer = args.layer_optimizers1[0]["norm"]
    norm2_layer = args.layer_optimizers2[0]["norm"]
    beta1_layer, beta2_layer, beta3_layer = args.mix_grad_betas[0]
    scale_layer = args.block_scales[0]
    mode = args.mix_grad_mode

    layer_mix_tag = _mix_tag(norm1_layer, beta1_layer, norm2_layer, beta2_layer, beta3_layer, mode, scale_layer)

    # assemble head tag
    norm1_head = args.head_optimizer1["norm"]
    norm2_head = args.head_optimizer2["norm"]
    beta1_head, beta2_head, beta3_head = args.head_mix_grad_betas
    scale_head = args.head_scale

    head_mix_tag = _mix_tag(norm1_head, beta1_head, norm2_head, beta2_head, beta3_head, mode, scale_head)

    # final artifact names
    wandb_run_name = f"{cfg_tag}_nanogpt_layer_{layer_mix_tag}_head_{head_mix_tag}"
    npz_file_name = f"metrics_middle_{cfg_tag}_layer_{layer_mix_tag}_head_{head_mix_tag}.npz"

    # include extra dropout information in the file name
    drop_tag = ""
    # rows
    if args.row_dropout_enable:
        if args.row_dropout_mode == "random" and args.row_dropout_p < 1.0:
            drop_tag += f"_rd{args.row_dropout_p:g}"
        elif args.row_dropout_mode == "topk" and args.row_topk_ratio < 1.0:
            drop_tag += f"_rt{args.row_topk_ratio:g}"
    # columns
    if args.col_dropout_enable:
        if args.col_dropout_mode == "random" and args.col_dropout_p < 1.0:
            drop_tag += f"_cd{args.col_dropout_p:g}"
        elif args.col_dropout_mode == "topk" and args.col_topk_ratio < 1.0:
            drop_tag += f"_ct{args.col_topk_ratio:g}"
    # timing
    drop_tag += f"_dw{args.dropout_when.lower()}"

    wandb_run_name += drop_tag
    npz_file_name = npz_file_name.replace(".npz", f"{drop_tag}.npz")

    # add split tag
    row_split = args.layer_optimizers1[0].get("n_row_split", 1)
    col_split = args.layer_optimizers1[0].get("n_col_split", 1)
    split_tag = f"_rs{row_split}_cs{col_split}"
    wandb_run_name += split_tag
    npz_file_name = npz_file_name.replace(".npz", f"{split_tag}.npz")

    # ---------------- Sanity check -----------------
    assert len(args.layer_optimizers1) == args.n_layer, "Not enough optimizers 1 specified for blocks"
    assert len(args.layer_optimizers2) == args.n_layer, "Not enough optimizers 2 specified for blocks"
    assert len(args.block_lrs) == args.n_layer, "Not enough learning rate specified for blocks"
    assert len(args.block_scales) == args.n_layer, "Not enough scaling factor specified for blocks"
    assert len(args.block_momentums) == args.n_layer, "Not enough momentum specified for blocks"

    # ---------------- DDP setup -----------------
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert torch.cuda.is_available()

    # Use LOCAL_RANK for per-node GPU binding
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(local_rank)

    # torchrun sets these env variables
    dist.init_process_group(backend="nccl")
    dist.barrier()
    master_process = (rank == 0)

    # ---------------- Logging setup -----------------
    logfile = None
    if master_process:
        run_id = f"{cfg_tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        exp_root = Path(args.exp_root_dir) / run_id
        log_dir = exp_root / "logs"
        ckpt_dir = exp_root / "checkpoints"
        metrics_dir = exp_root / "metrics"

        for d in (log_dir, ckpt_dir, metrics_dir):
            d.mkdir(parents=True, exist_ok=True)

        logfile = log_dir / "log.txt"

        # metric buffers
        steps_arr: list[int] = []
        train_time_arr: list[float] = []
        val_loss_arr: list[float] = []
        dual_norm_logs: dict[str, list[float]] = defaultdict(list)
        L_est_logs: dict[str, list[float]] = defaultdict(list)
        all_keys: set[str] = set()
        pending_layer_metrics: list[Any] = []  # fills between validations

    def print0(s: str, console: bool = False):
        if master_process:
            with open(logfile, "a") as f:  # type: ignore[arg-type]
                if console:
                    print(s)
                print(s, file=f)

    def _block_from_param(pname: str) -> str:
        """Map parameter name to a short block tag."""
        tbl = {
            r"\.attn_w_q\.": "q",
            r"\.attn_w_k\.": "k",
            r"\.attn_w_v\.": "v",
            r"\.attn_c_proj": "proj",
            r"\.mlp_fc\.": "mlp_fc",
            r"\.mlp_proj\.": "mlp_proj",
        }
        for pat, tag in tbl.items():
            if re.search(pat, pname):
                return tag
        return "other"

    # ---------------- Optionally print the code & hyperparams -----------------
    print0("Final hyperparameters:")
    for f in fields(Hyperparameters):
        val = getattr(args, f.name)
        print0(f"{f.name}: {val}")

    # print0(code)  # disabled by default
    print0("=" * 100)
    print0(f"Running Python {sys.version}")
    print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}")

    def nvidia_smi():
        import subprocess
        return subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout

    print0(nvidia_smi())
    print0("=" * 100)

    # ---------------- Model & data setup -----------------
    B, T = args.device_batch_size, args.sequence_length

    # steps to take in the val loop
    assert args.val_tokens % (B * T * world_size) == 0
    val_steps = args.val_tokens // (B * T * world_size)

    # gradient accumulation steps for desired global batch size
    assert args.batch_size % (B * world_size) == 0
    train_accumulation_steps = args.batch_size // (B * world_size)

    raw_model: nn.Module = GPT(
        GPTConfig(vocab_size=args.num_vocab, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    ).cuda()

    # autocast context: bfloat16 for eligible ops, keep sensitive ops in fp32
    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    # ---------------- Optimizer parameter groups -----------------
    scion_optim_groups: list[dict] = []
    adamw_optim_groups: list[dict] = []

    for i, block in enumerate(raw_model.transformer.h):
        cfg1, cfg2 = args.layer_optimizers1[i], args.layer_optimizers2[i]
        lr = args.block_lrs[i]
        scale = args.block_scales[i]
        momentum = args.block_momentums[i]
        betas = args.mix_grad_betas[i]  # [beta_1, beta_2, beta_3]

        # first optimiser decides whether AdamW or Scion is used
        if cfg1["norm"] == "AdamW":
            adamw_optim_groups.append(
                {
                    "params": list(block.parameters()),
                    "lr": lr,
                    "weight_decay": args.weight_decay,
                }
            )
        else:
            scion_optim_groups.append(
                {
                    "params": list(block.parameters()),
                    "lr": lr,
                    "momentum": momentum,
                    # norm #1
                    "norm1": cfg1["norm"],
                    "norm1_kwargs": {k: v for k, v in cfg1.items() if k != "norm"},
                    # norm #2
                    "norm2": cfg2["norm"],
                    "norm2_kwargs": {k: v for k, v in cfg2.items() if k != "norm"},
                    # mixing
                    "betas": betas,
                    "mode": args.mix_grad_mode,  # "raw" or "sign"
                    "adaptive_rule": args.mix_grad_adaptive_rule,
                    "alpha_max": args.mix_grad_alpha_max,
                    "alpha_ema": args.mix_grad_alpha_ema,
                    "scale": scale,
                    # dropout
                    "row_dropout_enable": args.row_dropout_enable,
                    "row_dropout_p": args.row_dropout_p,
                    "row_dropout_mode": args.row_dropout_mode,
                    "row_topk_ratio": args.row_topk_ratio,
                    "col_dropout_enable": args.col_dropout_enable,
                    "col_dropout_p": args.col_dropout_p,
                    "col_dropout_mode": args.col_dropout_mode,
                    "col_topk_ratio": args.col_topk_ratio,
                    # dropout timing
                    "dropout_when": args.dropout_when,
                    "layer_idx": i,
                    "block_type": "attn",
                }
            )

    # lm‑head handled separately
    cfg_head1, cfg_head2 = args.head_optimizer1, args.head_optimizer2
    if cfg_head1["norm"] == "AdamW":
        adamw_optim_groups.append(
            {
                "params": list(raw_model.lm_head.parameters()),
                "lr": args.head_lr,
                "weight_decay": args.weight_decay,
            }
        )
    else:
        scion_optim_groups.append(
            {
                "params": list(raw_model.lm_head.parameters()),
                "lr": args.head_lr,
                "momentum": args.head_momentum,
                # norms
                "norm1": cfg_head1["norm"],
                "norm1_kwargs": {k: v for k, v in cfg_head1.items() if k != "norm"},
                "norm2": cfg_head2["norm"],
                "norm2_kwargs": {k: v for k, v in cfg_head2.items() if k != "norm"},
                # mixing
                "betas": args.head_mix_grad_betas,
                "mode": args.mix_grad_mode,
                "adaptive_rule": args.mix_grad_adaptive_rule,
                "alpha_max": args.mix_grad_alpha_max,
                "alpha_ema": args.mix_grad_alpha_ema,
                "scale": args.head_scale,
                # dropout (disabled for head)
                "row_dropout_enable": False,
                "row_dropout_p": 1.0,
                "row_dropout_mode": "topk",
                "row_topk_ratio": 1.0,
                "col_dropout_enable": False,
                "col_dropout_p": 1.0,
                "col_dropout_mode": "topk",
                "col_topk_ratio": 1.0,
                # timing
                "dropout_when": args.dropout_when,
                "layer_idx": "head",
                "block_type": "lm_head",
            }
        )

    # ---------------- Optimizer instances -----------------
    optimizers: list[torch.optim.Optimizer] = []

    if scion_optim_groups:
        optimizer_scion = Scion(
            scion_optim_groups,
            lr=0.0,            # per‑group lrs are explicitly defined
            momentum=0.0,      # per‑group momentum defined
            unconstrained=args.unconstrained,
        )
        optimizers.append(optimizer_scion)

    if adamw_optim_groups:
        optimizer_adamw = torch.optim.AdamW(adamw_optim_groups, betas=(args.adamw_beta1, args.adamw_beta2))
        optimizers.append(optimizer_adamw)

    # ---------------- Warm up the kernel before compile & DDP -----------------
    if args.warm_kernel:
        _model_backup = copy.deepcopy(raw_model.state_dict())
        _opt_backup = [copy.deepcopy(opt.state_dict()) for opt in optimizers]

        warmup_steps = 10
        _x_wu = torch.randint(0, args.num_vocab, (B, T), device=device, dtype=torch.long)
        _y_wu = torch.randint(0, args.num_vocab, (B, T), device=device, dtype=torch.long)

        raw_model.train()
        for _ in range(warmup_steps):
            with ctx:
                _, _loss = raw_model(_x_wu, _y_wu, return_logits=False)
                _loss.backward()
            for _opt in optimizers:
                if isinstance(_opt, Scion):
                    _opt.step()
                else:
                    _opt.step()

        torch.cuda.synchronize()  # force kernel build

        # restore original state
        raw_model.load_state_dict(_model_backup)
        for _opt, _st in zip(optimizers, _opt_backup):
            _opt.load_state_dict(_st)
        del _model_backup, _opt_backup, _x_wu, _y_wu, _loss
        torch.cuda.empty_cache()

    # ---------------- Compile & DDP -----------------
    model = torch.compile(raw_model, dynamic=False)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    raw_model = model.module

    # ---------------- LR schedulers -----------------
    def get_lr(it: int) -> float:
        assert it <= args.num_iterations
        if it < args.warmup_iters:  # 1) linear warmup
            return (it + 1) / args.warmup_iters
        elif it <= args.num_iterations - args.warmdown_iters:  # 2) constant lr
            return 1.0
        else:  # 3) linear warmdown
            decay_ratio = (args.num_iterations - it) / args.warmdown_iters
            return decay_ratio

    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, get_lr) for opt in optimizers]

    # ---------------- Wandb logging -----------------
    config_keys = [k for k, v in vars(args).items() if not k.startswith("_") and isinstance(v, (int, float, bool, str))]
    configuration = {k: vars(args)[k] for k in config_keys}
    if wandb_log and master_process:
        import wandb

        run = wandb.init(project=wandb_project, name=wandb_run_name, config=configuration)

    # ---------------- Dataloaders -----------------
    train_loader = DistributedDataLoader(args.input_bin, B, T, rank, world_size)
    val_loader = DistributedDataLoader(args.input_val_bin, B, T, rank, world_size)
    print0(
        f"Training DataLoader: total number of tokens: {train_loader.ntok_total} across {len(train_loader.files)} files"
    )
    print0(
        f"Validation DataLoader: total number of tokens: {val_loader.ntok_total} across {len(val_loader.files)} files"
    )
    print0("=" * 100)

    # ---------------- Main loop -----------------
    training_time_ms = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    train_loader.reset()
    for step in range(args.num_iterations + 1):
        last_step = step == args.num_iterations

        # ---------------- Validation -----------------
        record_this_step = (
            step == 0
            or (args.val_loss_every > 0 and step > 0 and step % args.val_loss_every == 0)
            or last_step
        )
        if record_this_step:
            torch.cuda.synchronize()  # stop the clock
            training_time_ms += 1000 * (time.perf_counter() - t0)

            model.eval()
            val_loader.reset()
            val_loss = torch.zeros((), device="cuda")

            with torch.no_grad():
                for _ in range(val_steps):
                    x_val, y_val = val_loader.next_batch()
                    with ctx:
                        _, _loss = model(x_val, y_val, return_logits=False)
                        val_loss += _loss.detach()

            # average across processes and batches
            dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
            val_loss /= val_steps  # global mean loss per token

            # log
            if master_process:
                denom = max(step, 1)  # avoid /0 on step 0
                avg_ms = training_time_ms / denom
                msg = (
                    f"step:{step}/{args.num_iterations} "
                    f"val_loss:{val_loss:.4f} "
                    f"train_time:{training_time_ms:.0f}ms "
                    f"step_avg:{avg_ms:.2f}ms"
                )
                print0(msg, console=True)

                if wandb_log:
                    wandb.log({"val_loss": val_loss.item(), "step": step, "train_time": training_time_ms})

                steps_arr.append(step)            # type: ignore[name-defined]
                train_time_arr.append(training_time_ms)  # type: ignore[name-defined]
                val_loss_arr.append(val_loss.item())     # type: ignore[name-defined]

            torch.cuda.synchronize()
            t0 = time.perf_counter()

        # ---------------- Training -----------------
        model.train()
        for micro in range(train_accumulation_steps):
            x, y = train_loader.next_batch()

            with ctx:
                _, loss = model(x, y, return_logits=False)
                loss = loss / train_accumulation_steps

            if micro + 1 < train_accumulation_steps:
                # don't sync gradients on intermediate micro‑steps
                with model.no_sync():
                    loss.backward()
            else:
                loss.backward()  # sync on the last accumulation step

        # ---------------- Optimizer & Scheduler -----------------
        for opt, sch in zip(optimizers, schedulers):
            if isinstance(opt, Scion):
                opt.step()
            else:
                if not last_step:  # Skip weight updates on the final pass for AdamW, etc.
                    opt.step()

            if not last_step:  # LR scheduler only advances when we actually update
                sch.step()

        if not last_step:
            model.zero_grad(set_to_none=True)

    # ---------------- Save metrics & cleanup -----------------
    if master_process:
        print(f"peak memory consumption: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB")
        out_dict: dict[str, np.ndarray] = {
            "steps": np.asarray(steps_arr, dtype=np.int32),                 # type: ignore[name-defined]
            "train_time": np.asarray(train_time_arr, dtype=np.float64),     # type: ignore[name-defined]
            "val_loss": np.asarray(val_loss_arr, dtype=np.float32),         # type: ignore[name-defined]
        }

        for k in sorted(all_keys):  # type: ignore[name-defined]
            out_dict[f"dual_norm_{k}"] = np.asarray(dual_norm_logs[k], dtype=np.float32)  # type: ignore[name-defined]
            out_dict[f"L_est_{k}"] = np.asarray(L_est_logs[k], dtype=np.float32)          # type: ignore[name-defined]

        np.savez_compressed(metrics_dir / npz_file_name, **out_dict)  # type: ignore[arg-type]
        if wandb_log:
            run.finish()  # type: ignore[name-defined]

    # Free memory
    del raw_model
    if hasattr(model, "module"):
        del model.module
    del model
    if "optimizer_scion" in locals():
        del optimizer_scion
    if "optimizer_adamw" in locals():
        del optimizer_adamw
    del schedulers
    del train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Clean up
    dist.destroy_process_group()
