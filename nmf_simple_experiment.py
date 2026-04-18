"""
NMF baseline experiment on synthetic time series data.

Generates the same 50 synthetic series as mint_simple_experiment.py
(three phase-offset groups T1, T2, T3), runs NMF, and produces a
combined figure showing sample series alongside the W and H factor matrices.

NMF factors are checkpointed to simple_test_nmf_factors.npz so the
decomposition step can be skipped on subsequent runs.

To run:
    python nmf_simple_experiment.py
"""

import os
import sys
from sklearn.decomposition import NMF
from kneed import KneeLocator

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from MINT import plotMatrixRaw, nnrobustpca, processAll

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
from scipy import signal
import random
random.seed(42)
np.random.seed(42)


def nmf_pipeline(df_matrix, n_components = 15):
    n_components_range = range(1, min(n_components + 1, min(df_matrix.shape)) + 1)
    reconstruction_errors = []

    for i in n_components_range:
        model = NMF(n_components=i, max_iter=1000, init='random', random_state=0)
        W = model.fit_transform(df_matrix)
        H = model.components_
        reconstructed = W @ H
        error = np.linalg.norm(df_matrix - reconstructed, 'fro')
        reconstruction_errors.append(error)
    
    knee_locator = KneeLocator(
        list(n_components_range), 
        reconstruction_errors, 
        curve='convex', 
        direction='decreasing'
    )
    
    optimal_components = knee_locator.elbow
    
    # Fallback to 2 if no elbow is found
    if optimal_components is None:
        optimal_components = 2
    
    print(f"Optimal number of components: {optimal_components}")

    model = NMF(n_components=optimal_components, max_iter=1000, init='random', random_state=0)
    W = model.fit_transform(df_matrix)
    H = model.components_

    reconstructed = W @ H
    error = np.linalg.norm(df_matrix - reconstructed, 'fro')
    
    df_matrix_norm = np.linalg.norm(df_matrix)
    print(f"Normalized reconstruction Error: {error / df_matrix_norm}")
    
    return W, H

amplitude = 10

x = np.linspace(0, 8760, 8761)
sines = amplitude * (1.1 + np.sin((2*np.pi / 24) * x))

y = np.linspace(0, 24, 25)
sawtooth = amplitude * (1.1 + signal.sawtooth((2*np.pi / 24) * y))
square = amplitude * (1.1 + signal.square((2*np.pi / 24) * y))

multi_timeseries={}

first_imputation = {}   # series_name -> sample index of first placed sawtooth
group_labels = {}       # series_name -> group index (0=T1, 1=T2, 2=T3)

for i in range(0, 50):
    series = sines.copy()
    wave_to_use = sawtooth

    if (i < 20):
        idx_counter = 0
        group = 0
    elif (i < 40):
        idx_counter = 24*10
        group = 1
    else:
        idx_counter = 24*20
        group = 2

    first_placed = None
    while (idx_counter < len(sines)):
        this_time = random.random()
        if (this_time < 0.9):
            to_place = min(max(0, idx_counter + random.randint(-24,24)), len(sines) - 25)
            series[to_place : to_place + 25] = wave_to_use
            if first_placed is None:
                first_placed = to_place
        idx_counter += 24*30

    series += np.random.normal(0, amplitude/15, size=len(sines))
    multi_timeseries[f'series_{i}'] = np.maximum(series,0)
    first_imputation[f'series_{i}'] = first_placed
    group_labels[f'series_{i}'] = group

keys = list(multi_timeseries.keys())
random.shuffle(keys)

multi_timeseries = {k: multi_timeseries[k] for k in keys}

multi_timeseries_df = pd.DataFrame(multi_timeseries)

# Plot first 24*30*7 samples of three random series
n_plot = 24 * 30 * 7
sampled_cols = random.sample(list(multi_timeseries_df.columns), 3)
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
for ax, col in zip(axes, sampled_cols):
    ax.plot(multi_timeseries_df[col].iloc[:n_plot].values)
    ax.set_title(col)
    ax.set_ylabel("Amplitude")
axes[-1].set_xlabel("Sample")
plt.tight_layout()
plt.savefig("simple_test_sample_series.png", dpi=150, bbox_inches='tight')
plt.close()


NMF_FILE = "simple_test_nmf_factors.npz"

if os.path.exists(NMF_FILE):
    saved = np.load(NMF_FILE)
    W, H = saved['W'], saved['H']
    print(f"Loaded W {W.shape} and H {H.shape} from {NMF_FILE}")
else:
    W, H = nmf_pipeline(multi_timeseries_df.to_numpy(), n_components=15)
    np.savez(NMF_FILE, W=W, H=H)

colormap = "viridis"
plotMatrixRaw(W, "Simple Test (NMF Features Matrix)", "Simple Test", colormap=colormap)
plotMatrixRaw(H, "Simple Test (NMF Components Matrix)", "Simple Test", colormap=colormap)

# ── Combined NMF figure ────────────────────────────────────────────────────────
# Three rows: sample series (top), W (middle), H (bottom)
GROUP_COLORS    = ['#d62728', '#2ca02c', '#1f77b4']
GROUP_LABELS    = ['$T_1$', '$T_2$', '$T_3$']
n_plot_combined = 24 * 30   # 30 days — captures T1 (0d), T2 (10d), T3 (20d) imputations
R_nmf = W.shape[1]

# For each group pick the representative whose first imputation falls within the window
def best_rep(group_range):
    candidates = [f'series_{i}' for i in group_range]
    in_window = [(s, first_imputation[s]) for s in candidates
                 if first_imputation[s] is not None and first_imputation[s] < n_plot_combined]
    if in_window:
        return min(in_window, key=lambda x: abs(x[1]))[0]   # closest to window start
    return candidates[0]   # fallback

REPRESENTATIVES = [best_rep(range(0, 20)), best_rep(range(20, 40)), best_rep(range(40, 50))]
print(f"Representatives: {REPRESENTATIVES}")
print(f"First imputations (samples): { {r: first_imputation[r] for r in REPRESENTATIVES} }")

# Sort H columns by ground-truth phase group (mirrors sorted A in MINT figure)
series_names_nmf   = list(multi_timeseries_df.columns)
sorted_col_indices = sorted(range(len(series_names_nmf)),
                            key=lambda i: group_labels[series_names_nmf[i]])
H_sorted = H[:, sorted_col_indices]

fig_nmf = plt.figure(figsize=(9, 5.5), constrained_layout=True)
outer = gridspec.GridSpec(2, 1, figure=fig_nmf,
                          height_ratios=[1, 1.5])

# Row 1 — sample series
inner_series = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0], hspace=0.0)
for g in range(3):
    ax = fig_nmf.add_subplot(inner_series[g])
    vals = multi_timeseries_df[REPRESENTATIVES[g]].values[:n_plot_combined]
    days = np.arange(len(vals)) / 24
    ax.plot(days, vals, color=GROUP_COLORS[g], linewidth=0.5)

    # shade the actual sawtooth imputation region
    fp = first_imputation[REPRESENTATIVES[g]]
    if fp is not None and fp < n_plot_combined:
        ax.axvspan(fp / 24, (fp + 25) / 24, color='gray', alpha=0.25, zorder=0)

    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_ylabel(GROUP_LABELS[g], fontsize=11, rotation=0, labelpad=14, va='center')
    ax.set_xlim(0, n_plot_combined / 24)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xticklabels(['0d', '10d', '20d', '30d'], fontsize=8)
    if g < 2:
        ax.set_xticklabels([])
        ax.spines['bottom'].set_visible(False)
    else:
        ax.set_xlabel('Days', fontsize=8)
    if g == 0:
        ax.set_title('Sample Series', fontsize=10, pad=6)

# Row 2 — W^T (left) and H^T sorted (right), side by side
inner_mats = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1],
                                              width_ratios=[3, 1])

ax_W = fig_nmf.add_subplot(inner_mats[0])
im_W = ax_W.imshow(W.T, aspect='auto', cmap=colormap, interpolation='nearest')
plt.colorbar(im_W, ax=ax_W, fraction=0.03, pad=0.02)
ax_W.set_title('$W^\\top$', fontsize=13)
ax_W.set_xlabel('Time sample', fontsize=9)
ax_W.set_ylabel('Component', fontsize=9)
ax_W.set_yticks(range(R_nmf))
ax_W.set_yticklabels([str(i + 1) for i in range(R_nmf)], fontsize=8)

ax_H = fig_nmf.add_subplot(inner_mats[1])
im_H = ax_H.imshow(H_sorted.T, aspect='auto', cmap=colormap, interpolation='nearest')
plt.colorbar(im_H, ax=ax_H, fraction=0.1, pad=0.04)
ax_H.set_title('$H^\\top$', fontsize=13)
ax_H.set_xlabel('Component', fontsize=9)
ax_H.set_ylabel('Series (sorted by phase group)', fontsize=9)
ax_H.set_xticks(range(R_nmf))
ax_H.set_xticklabels([str(i + 1) for i in range(R_nmf)], fontsize=8)

plt.savefig('figures/nmf_synthetic/nmf_simple_figure.pdf', dpi=300, bbox_inches='tight')
plt.savefig('figures/nmf_synthetic/nmf_simple_figure.png', dpi=150, bbox_inches='tight')
plt.savefig('figures/nmf_synthetic/nmf_simple_figure.svg', bbox_inches='tight')
plt.close()
print("NMF combined figure saved: figures/nmf_synthetic/nmf_simple_figure.pdf / .png / .svg")

results = processAll(multi_timeseries_df.columns, multi_timeseries_df, 23, Mheight=365, Mwidth=365, name="Simple Test")

np.savez("simple_test_parafac_factors.npz", *[f for f in results.low_rank_factors])
