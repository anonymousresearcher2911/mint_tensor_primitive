"""
MINT experiment on synthetic time series data.

Generates 50 synthetic series in three phase-offset groups (T1, T2, T3),
runs the full MINT pipeline (Mplot -> RPCA -> tensor -> PARAFAC), and
produces a figure showing the recovered factor matrices.

Intermediate results are checkpointed to .npz files so the script can be
safely interrupted and resumed.

To run:
    python mint_simple_experiment.py
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
from scipy import signal
import random
import torch
import tensorly as tl
from tensorly.decomposition import parafac

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import pyscamp
from tqdm import tqdm
from MINT import nnrobustpca, find_optimal_components_parafac

# ── seeds — identical to nmf_simple_experiment.py ─────────────────────────────
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# ── constants ──────────────────────────────────────────────────────────────────
SUBSEQ_LEN  = 23
MHEIGHT     = 365
MWIDTH      = 365
MPLOTS_FILE = "mint_simple_mplots.npz"
FACTORS_FILE = "mint_simple_factors.npz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── data generation — identical to nmf_simple_experiment.py ───────────────────
amplitude = 10
x = np.linspace(0, 8760, 8761)
sines = amplitude * (1.1 + np.sin((2 * np.pi / 24) * x))

y = np.linspace(0, 24, 25)
sawtooth = amplitude * (1.1 + signal.sawtooth((2 * np.pi / 24) * y))

multi_timeseries = {}
group_labels = {}   # series_name -> group index (0=T1, 1=T2, 2=T3)

for i in range(0, 50):
    series = sines.copy()
    wave_to_use = sawtooth

    if i < 20:
        idx_counter = 0
        group = 0          # T1: phase offset  0 days
    elif i < 40:
        idx_counter = 24 * 10
        group = 1          # T2: phase offset 10 days
    else:
        idx_counter = 24 * 20
        group = 2          # T3: phase offset 20 days

    while idx_counter < len(sines):
        this_time = random.random()
        if this_time < 0.9:
            to_place = min(
                max(0, idx_counter + random.randint(-24, 24)),
                len(sines) - 25
            )
            series[to_place : to_place + 25] = wave_to_use
        idx_counter += 24 * 30

    series += np.random.normal(0, amplitude / 15, size=len(sines))
    multi_timeseries[f'series_{i}'] = np.maximum(series, 0)
    group_labels[f'series_{i}'] = group

keys = list(multi_timeseries.keys())
random.shuffle(keys)
multi_timeseries = {k: multi_timeseries[k] for k in keys}

multi_timeseries_df = pd.DataFrame(multi_timeseries)
series_names = list(multi_timeseries_df.columns)

# ── Stage 1: MPlot + RPCA per series ──────────────────────────────────────────
# Checkpointed per series — safe to interrupt and resume at any point.
print("=== STAGE 1: MPlot + RPCA ===")

if os.path.exists(MPLOTS_FILE):
    saved = np.load(MPLOTS_FILE)
    low_rank_mplots = {k: saved[k] for k in saved.files}
    print(f"  Loaded {len(low_rank_mplots)}/50 cached MPlots from {MPLOTS_FILE}")
else:
    low_rank_mplots = {}

pbar = tqdm(series_names, desc="MPlot + RPCA", unit="series")
for series_name in pbar:
    if series_name in low_rank_mplots:
        pbar.set_postfix_str(f"{series_name}: cached")
        continue

    pbar.set_postfix_str(f"{series_name}: computing...")
    # ascontiguousarray + float64: pyscamp requires a contiguous double array
    series = np.ascontiguousarray(
        multi_timeseries_df[series_name].values,
        dtype=np.float64
    )

    try:
        mplot = pyscamp.abjoin_matrix(
            np.ascontiguousarray(series),
            np.ascontiguousarray(series),
            SUBSEQ_LEN,
            mheight=MHEIGHT,
            mwidth=MWIDTH,
            threshold=-1
        )
    except ValueError as e:
        tqdm.write(f"  Error computing MPlot for {series_name}: {e}")
        continue

    L, _ = nnrobustpca(mplot)
    low_rank_mplots[series_name] = L.detach().cpu().numpy().astype(np.float32)

    # checkpoint after every series so a crash loses at most one
    np.savez(MPLOTS_FILE, **low_rank_mplots)
    pbar.set_postfix_str(f"{series_name}: done")

# ── Stage 2: stack + globally normalize into tensor ───────────────────────────
# Fast numpy step — no separate checkpoint needed.
print("=== STAGE 2: Build tensor ===")

missing = [n for n in series_names if n not in low_rank_mplots]
if missing:
    raise RuntimeError(
        f"Stage 1 failed for {len(missing)}/50 series. "
        f"First few: {missing[:5]}. Check errors above."
    )

ordered_mplots = [low_rank_mplots[n] for n in series_names]
max_norm = max(np.linalg.norm(L) for L in ordered_mplots)
ordered_mplots = [L / (max_norm + 1e-12) for L in ordered_mplots]
tensor_np = np.stack(ordered_mplots, axis=0).astype(np.float32)
print(f"  Tensor shape: {tensor_np.shape}")

# ── Stage 3: PARAFAC ──────────────────────────────────────────────────────────
# Checkpointed — reloads factors if already computed.
print("=== STAGE 3: PARAFAC ===")

if os.path.exists(FACTORS_FILE):
    saved = np.load(FACTORS_FILE, allow_pickle=True)
    n_factors = sum(1 for k in saved.files if k.startswith('factor_'))
    factors = [saved[f'factor_{i}'] for i in range(n_factors)]
    print(f"  Loaded {n_factors} factors from {FACTORS_FILE}")
    for i, f in enumerate(factors):
        print(f"    Factor {i}: {f.shape}")
else:
    tl.set_backend('pytorch')
    tensor_t = torch.from_numpy(tensor_np).to(dtype=torch.float32, device=DEVICE)
    tensor_t = tensor_t / tl.norm(tensor_t)

    R = find_optimal_components_parafac(tensor_t)
    _, factors_raw = parafac(tensor_t, rank=R, normalize_factors=True)
    factors = [f.detach().cpu().numpy() for f in factors_raw]

    np.savez(FACTORS_FILE, **{f'factor_{i}': factors[i] for i in range(len(factors))})
    print(f"  Saved factors to {FACTORS_FILE}")
    for i, f in enumerate(factors):
        print(f"    Factor {i}: {f.shape}")

# ── Figure ─────────────────────────────────────────────────────────────────────
# Three panels: A (sensor mode, rows sorted by phase group), B and C (temporal
# modes, annotated with computed phase-offset positions).
print("=== Generating figure ===")

R = factors[0].shape[1]
GROUP_COLORS = ['#d62728', '#2ca02c', '#1f77b4']   # T1=red, T2=green, T3=blue

# ── Sort rows of A by ground-truth phase group ─────────────────────────────────
group_order   = [group_labels[s] for s in series_names]
sorted_indices = sorted(range(len(series_names)), key=lambda i: group_order[i])
A_sorted = factors[0][sorted_indices, :]

n_T1 = sum(1 for g in group_order if g == 0)   # 20
n_T2 = sum(1 for g in group_order if g == 1)   # 20
n_T3 = sum(1 for g in group_order if g == 2)   # 10

# ── Compute phase-offset positions in MPlot index space ───────────────────────
# pyscamp maps (series_len - subseq_len) valid positions onto MHEIGHT rows.
n_valid   = len(x) - SUBSEQ_LEN          # 8738 valid subsequence start positions
scale     = MHEIGHT / n_valid             # MPlot positions per time step (~0.042)
period_mp = 30 * 24 * scale               # sawtooth recurrence period in MPlot coords (~30)

phase_offsets_mp = {
    '$T_1$': 0        * 24 * scale,      # ≈  0
    '$T_2$': 10       * 24 * scale,      # ≈ 10
    '$T_3$': 20       * 24 * scale,      # ≈ 20
}

def phase_lines(ax, color, label, offset_mp):
    """Draw dashed horizontal lines at every recurrence of this phase offset."""
    pos = offset_mp
    first = True
    while pos < MHEIGHT:
        ax.axhline(
            pos,
            color=color, linewidth=0.8, linestyle='--', alpha=0.7,
            label=label if first else None
        )
        first = False
        pos += period_mp

# ── Plot ───────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(8, 11), constrained_layout=True)
outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.5, 5])

# Panel A — top row
ax_A = fig.add_subplot(outer[0])
im_A = ax_A.imshow(A_sorted, aspect='auto', cmap='viridis', interpolation='nearest')
plt.colorbar(im_A, ax=ax_A, fraction=0.046, pad=0.04)
ax_A.set_title('$A$', fontsize=13)
ax_A.set_xlabel('Component', fontsize=9)
ax_A.set_ylabel('Series (sorted by phase group)', fontsize=9)
ax_A.set_xticks(range(R))
ax_A.set_xticklabels([str(i + 1) for i in range(R)], fontsize=8)

for boundary, color, label, mid in [
    (n_T1 - 0.5,          GROUP_COLORS[0], '$T_1$', n_T1 / 2),
    (n_T1 + n_T2 - 0.5,   GROUP_COLORS[1], '$T_2$', n_T1 + n_T2 / 2),
    (None,                 GROUP_COLORS[2], '$T_3$', n_T1 + n_T2 + n_T3 / 2),
]:
    if boundary is not None:
        ax_A.axhline(boundary, color='white', linewidth=1.2, linestyle='-')
    ax_A.text(
        0.98, mid, label,
        color='white', fontsize=9, fontweight='bold', va='center', ha='right',
        transform=ax_A.get_yaxis_transform()
    )

# Panels B and C — bottom row, side by side
inner_bc = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1])

for ax, matrix, title, show_ylabel in [
    (fig.add_subplot(inner_bc[0]), factors[1], '$B$', True),
    (fig.add_subplot(inner_bc[1]), factors[2], '$C$', False),
]:
    im = ax.imshow(matrix, aspect='auto', cmap='viridis', interpolation='nearest')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('Component', fontsize=9)
    if show_ylabel:
        ax.set_ylabel('MPlot Index', fontsize=9)
    ax.set_xticks(range(R))
    ax.set_xticklabels([str(i + 1) for i in range(R)], fontsize=8)

    for (label, offset_mp), color in zip(phase_offsets_mp.items(), GROUP_COLORS):
        phase_lines(ax, color, label, offset_mp)

    ax.legend(fontsize=7, loc='lower right', framealpha=0.6)

plt.savefig('figures/mint_synthetic/mint_simple_figure.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figures/mint_synthetic/mint_simple_figure.png', dpi=150, bbox_inches='tight')
plt.savefig('figures/mint_synthetic/mint_simple_figure.svg', bbox_inches='tight')
plt.close()
print("Figure saved: figures/mint_synthetic/mint_simple_figure.pdf / .png / .svg")
