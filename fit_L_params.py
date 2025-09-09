#!/usr/bin/env python3
"""
Fit positive L0^i and L1^i for each parameter block from a metrics .npz file.

Objective
---------
    Σ_k (L̂[k] - (L0 + L1·g[k]))²
  + λ Σ_k max(0, L̂[k] - (L0 + L1·g[k]))²

with **L0 > 0, L1 > 0** enforced by a soft-plus re-parameterisation.

Outputs
-------
1. <run>_fitted_L0_L1.txt        tidy ASCII table (param, L0, L1, rmse, n)
2. <run>_val_loss_vs_step.pdf
3. <run>_val_loss_vs_time.pdf
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


# ────────────────────────────────────────────────────────────────────────────
def positive(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth, strictly-positive mapping (soft-plus)."""
    return F.softplus(x) + eps


# ────────────────────────────────────────────────────────────────────────────
def fit_L0_L1(
    npz_path: Path,
    out_dir: Path,
    *,
    lam: float = 0.1,
    iters: int = 2_000,
    lr: float = 0.05,
    float_digits: int = 4,
    min_samples: int = 3,
) -> None:
    """Load NPZ ➜ fit positive (L0,L1) per parameter block ➜ write TXT + plots."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1 ────── load arrays ────────────────────────────────────────────────
    data       = np.load(npz_path)
    steps      = data["steps"]
    train_time = data["train_time"]
    val_loss   = data["val_loss"]

    dual_pat = re.compile(r"^dual_norm_(L\d+_.+)$")
    lest_pat = re.compile(r"^L_est_(L\d+_.+)$")

    dual_map, lest_map = {}, {}
    for k in data.files:
        if (m := dual_pat.match(k)):
            dual_map[m.group(1)] = data[k]
        if (m := lest_pat.match(k)):
            lest_map[m.group(1)] = data[k]

    keys = sorted(set(dual_map) & set(lest_map))
    if len(keys) != 73:
        raise AssertionError(
            f"Expected 73 parameter blocks but found {len(keys)} "
            f"({', '.join(keys)})"
        )

    rows: list[dict] = []

    # 2 ────── fit each block ─────────────────────────────────────────────
    for key in keys:
        y_raw = lest_map[key].astype(np.float32)
        x_raw = dual_map[key].astype(np.float32)

        mask     = np.isfinite(y_raw) & np.isfinite(x_raw)
        n_total  = int(mask.size)
        n_valid  = int(mask.sum())

        if n_total == 0:
            print(f"[skip] {key:<20s}  no samples logged")
            continue
        if n_valid < min_samples:
            pct_bad = 100 * (1 - n_valid / n_total)
            print(
                f"[skip] {key:<20s}  valid={n_valid}/{n_total} "
                f"({pct_bad:5.1f}% non-finite) — too few points"
            )
            continue

        y_np, x_np = y_raw[mask], x_raw[mask]

        y = torch.tensor(y_np)
        x = torch.tensor(x_np)

        # positive-constrained parameters
        raw_L0 = torch.nn.Parameter(torch.zeros(1))
        raw_L1 = torch.nn.Parameter(torch.zeros(1))
        opt    = torch.optim.Adam([raw_L0, raw_L1], lr=lr)

        for _ in range(iters):
            L0 = positive(raw_L0)
            L1 = positive(raw_L1)

            y_hat = L0 + L1 * x
            loss  = ((y - y_hat) ** 2).mean() \
                  + lam * torch.clamp(y - y_hat, min=0).pow(2).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            L0_val = positive(raw_L0).item()
            L1_val = positive(raw_L1).item()
            rmse   = torch.sqrt(((y - (L0_val + L1_val * x)) ** 2).mean()).item()

        rows.append(
            dict(param=key, L0=L0_val, L1=L1_val, rmse=rmse, num_samples=int(x.numel()))
        )

    # 3 ────── pretty TXT table ───────────────────────────────────────────
    out_txt = out_dir / f"{npz_path.stem}_fitted_L0_L1.txt"

    df = pd.DataFrame(rows)
    df["layer_idx"] = df["param"].str.extract(r"L(\d+)_").astype(int)
    df = (
        df.sort_values(["layer_idx", "param"])
          .drop(columns="layer_idx")
          .assign(
              L0   = lambda d: d["L0"].map(lambda v: f"{v:.{float_digits}f}"),
              L1   = lambda d: d["L1"].map(lambda v: f"{v:.{float_digits}f}"),
              rmse = lambda d: d["rmse"].map(lambda v: f"{v:.{float_digits}f}"),
              n    = lambda d: d["num_samples"].astype(str)
          )[["param", "L0", "L1", "rmse", "n"]]
    )

    def col_width(s: pd.Series) -> int:
        parts = s.str.split(".", n=1, expand=True)
        left  = parts[0].str.len().max()
        right = parts[1].str.len().max() if parts.shape[1] > 1 else 0
        return left + 1 + right

    widths = {"param": df["param"].str.len().max()}
    for c in ["L0", "L1", "rmse"]:
        widths[c] = col_width(df[c])
    widths["n"] = df["n"].str.len().max()

    def hline(char: str) -> str:
        return "+" + "+".join(char * (widths[c] + 2) for c in df.columns) + "+\n"

    def row(vals) -> str:
        cells = [
            f" {v:<{widths['param']}} " if c == "param"
            else f" {v:>{widths[c]}} "
            for c, v in zip(df.columns, vals)
        ]
        return "|" + "|".join(cells) + "|\n"

    with open(out_txt, "w", encoding="utf-8") as fh:
        fh.write(hline("="))
        fh.write(row(df.columns))
        fh.write(hline("-"))
        for _, rec in df.iterrows():
            fh.write(row(rec))
        fh.write(hline("="))

    print(f"[OK] Saved TXT  → {out_txt}")

    # 4 ────── plots ───────────────────────────────────────────────────────
    fig1 = out_dir / f"{npz_path.stem}_val_loss_vs_step.pdf"
    fig2 = out_dir / f"{npz_path.stem}_val_loss_vs_time.pdf"

    import matplotlib
    matplotlib.use("Agg")          # headless backend (no Qt required)

    plt.figure()
    plt.plot(steps, val_loss)
    plt.xlabel("step")
    plt.ylabel("val_loss")
    plt.title("Validation loss vs Step")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(fig1)
    plt.close()

    plt.figure()
    plt.plot(train_time, val_loss)
    plt.xlabel("training time (ms)")
    plt.ylabel("val_loss")
    plt.title("Validation loss vs Training time")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(fig2)
    plt.close()

    print(f"[OK] Saved PDFs → {fig1}, {fig2}")


# ────────────────────────────────────────────────────────────────────────────
def main() -> None:
    p = argparse.ArgumentParser(
        description="Fit strictly-positive L0^i and L1^i from a metrics .npz file"
    )
    p.add_argument("npz_file", type=Path, help="metrics_middle_*.npz")
    p.add_argument("--out-dir", type=Path, default=Path("analysis_out"),
                   help="Directory for outputs (default: analysis_out/)")
    p.add_argument("--lambda", dest="lam", type=float, default=0.1,
                   help="Under-estimation penalty λ (default: 0.1)")
    p.add_argument("--iters", type=int, default=2_000,
                   help="Adam steps per parameter (default: 2000)")
    p.add_argument("--lr", type=float, default=0.05,
                   help="Adam learning rate (default: 0.05)")
    p.add_argument("--digits", dest="float_digits", type=int, default=4,
                   help="Decimal places in TXT (default: 4)")
    args = p.parse_args()

    fit_L0_L1(
        npz_path=args.npz_file,
        out_dir=args.out_dir,
        lam=args.lam,
        iters=args.iters,
        lr=args.lr,
        float_digits=args.float_digits,
    )


if __name__ == "__main__":
    main()
