"""
MINT (Matrix Profile Informed Nonnegative Tensor decomposition) core module.

Provides:
  - nnrobustpca: Nonnegative Robust PCA for extracting low-rank Mplot components
  - find_optimal_components_parafac: elbow-based rank selection for CPD
  - plotMatrixRaw: factor matrix visualization utility
  - plotMplot: Mplot visualization utility
  - processAll: full MINT pipeline (Mplot -> RPCA -> tensor -> PARAFAC)
"""

import os

# Prevent duplicate OpenMP runtime loading
os.environ.pop("KMP_DUPLICATE_LIB_OK", None)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_SETTINGS"] = "FALSE"

import numpy as np
import torch
from contextlib import nullcontext
import tensorly as tl
from tensorly.decomposition import parafac
from tensorly.cp_tensor import cp_to_tensor
from kneed import KneeLocator
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import pyscamp


# Set backend for tensorly when needed externally
try:
    tl.set_backend('pytorch')
except Exception:
    pass

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def nnrobustpca(
    M,
    lambda_param=None,
    mu=None,
    max_iter=1000,
    tol=1e-5,
    alpha=0.5,          # SVT shrinkage scale (less aggressive)
    beta=0.1,           # soft-thresholding scale (softer)
    rank_energy=0.9,    # energy threshold for rank init
    use_fista=True,
    check_every=10,     # compute residual every N iters
    initial_q=64,       # randomized SVD working rank for init
    niter_svd=2,        # power iterations for randomized SVD
    r_max=None,         # hard cap on rank (defaults to min(m,n))
    amp=False,          # automatic mixed precision on CUDA
    verbose=False,
    device='cpu',
):
    """
    Nonnegative Robust PCA with low-rank (randomized) SVD and optional FISTA.

    Returns:
        L (torch.Tensor): Low-rank nonnegative component
        S (torch.Tensor): Sparse component
    """

    # ---- helpers ----
    def soft_threshold(X, tau):
        # elementwise soft-thresholding: sign(x)*max(|x|-tau,0)
        return torch.sign(X) * torch.clamp(X.abs() - tau, min=0.0)

    def svt_lowrank(X, tau, rank, niter=2):
        # SVT using truncated (randomized) SVD
        # torch.svd_lowrank returns U (m,k), S (k,), V (n,k)
        U, S, V = torch.svd_lowrank(X, q=min(rank, min(m, n)), niter=niter)
        S_thresh = torch.clamp(S - tau, min=0.0)
        k_eff = (S_thresh > 0).sum().item()
        if k_eff == 0:
            return torch.zeros_like(X), 0
        # reconstruct with only positive singular values
        U_k = U[:, :k_eff]
        S_k = S_thresh[:k_eff]
        V_k = V[:, :k_eff]
        # (U_k * S_k) @ V_k.T  — use broadcasting for diag
        return (U_k * S_k.unsqueeze(0)) @ V_k.T, k_eff

    # ---- prep ----
    if isinstance(M, np.ndarray):
        M = torch.tensor(M, dtype=torch.float32)
    else:
        M = M.float()
    M = M.to(device, non_blocking=True)

    m, n = M.shape
    if r_max is None:
        r_max = min(m, n)

    if lambda_param is None:
        lambda_param = 1.0 / torch.sqrt(torch.tensor(float(max(m, n)), device=device))
    if mu is None:
        mu = 1.25 / (M.norm() + 1e-12)

    # AMP context if requested & cuda
    amp_ctx = torch.autocast(device_type='cuda', dtype=torch.float16) if (amp and str(device).startswith('cuda')) else nullcontext()

    with torch.no_grad(), amp_ctx:
        # --- randomized SVD for rank/initialization (cheap) ---
        q0 = min(initial_q, min(m, n))
        U0, S0, V0 = torch.svd_lowrank(M, q=q0, niter=niter_svd)
        energy = torch.cumsum(S0, dim=0) / (S0.sum() + 1e-12)
        r = int((energy < rank_energy).sum().item() + 1)
        r = max(1, min(r, q0))

        if verbose:
            print(f"[Init] randomized rank r={r} (q0={q0}).")

        # Initial L,S
        L = (U0[:, :r] * S0[:r].unsqueeze(0)) @ V0[:, :r].T
        L.clamp_(min=0.0)
        S = M - L

        # FISTA state
        L_prev = L.clone()
        S_prev = S.clone()
        t_k = torch.tensor(1.0, device=device)

        # residual norm denominator (fixed)
        denom = M.pow(2).sum().clamp_min(1e-12)

        # adaptive rank (grow if many singular values survive)
        rank_curr = r

        for i in range(max_iter):
            # ---- L update via SVT with truncated SVD ----
            X = M - S
            L_new, k_eff = svt_lowrank(X, tau=alpha / mu, rank=rank_curr, niter=niter_svd)
            L_new.clamp_(min=0.0)

            # maybe grow rank if we're "hitting the ceiling"
            if k_eff >= max(1, int(0.9 * rank_curr)) and rank_curr < r_max:
                rank_curr = min(max(rank_curr * 2, k_eff + 2), r_max)

            # ---- S update via soft-threshold ----
            S_new = soft_threshold(M - L_new, beta * lambda_param / mu)

            # ---- convergence check (every few iters) ----
            if (i % check_every == 0) or (i == max_iter - 1):
                R = M - L_new - S_new
                err = (R.pow(2).sum() / denom).sqrt().item()
                if verbose:
                    print(f"Iter {i:4d} | rank={rank_curr:4d} | k_eff={k_eff:3d} | err={err:.3e}")
                if err < tol:
                    if verbose:
                        print(f"Converged at iteration {i}.")
                    L, S = L_new, S_new
                    break

            # ---- FISTA accel or plain update ----
            if use_fista:
                t_k_next = 0.5 * (1 + torch.sqrt(1 + 4 * t_k * t_k))
                L_extrap = L_new + ((t_k - 1) / t_k_next) * (L_new - L_prev)
                S_extrap = S_new + ((t_k - 1) / t_k_next) * (S_new - S_prev)
                L_prev, S_prev = L_new, S_new
                L, S = L_extrap, S_extrap
                t_k = t_k_next
            else:
                L, S = L_new, S_new

    return L.detach(), S.detach()


def find_optimal_components_parafac(tensor, max_components=15):
    """
    Find optimal number of components for CPD using elbow method and KneeLocator.

    Args:
        tensor: Input tensor for CPD decomposition
        max_components: Maximum number of components to test

    Returns:
        int: Optimal number of components
    """
    n_components_range = range(2, max_components + 1)
    reconstruction_errors = []

    for n_components in n_components_range:
        print(f'Testing {n_components} components...')
        try:
            weights, factors = parafac(tensor, n_components, normalize_factors=True)
            T_hat = cp_to_tensor((weights, factors))

            tensor_np = tl.to_numpy(tensor)
            T_hat_np = tl.to_numpy(T_hat)
            error = np.linalg.norm(tensor_np - T_hat_np)

            reconstruction_errors.append(error)
        except:
            print(f"CPD failed for {n_components} components.")
            reconstruction_errors.append(np.inf)

    knee_locator = KneeLocator(
        list(n_components_range), 
        reconstruction_errors, 
        curve='convex', 
        direction='decreasing'
    )

    optimal_components = knee_locator.elbow

    if optimal_components is None:
        print("WARNING: No elbow found. Falling back to 2 components.")
        optimal_components = 2

    print(f"Optimal number of components: {optimal_components}")
    return optimal_components


def plotMatrixRaw(matrix, name, originalName, colormap = "viridis"):
    """
    Plot a factor matrix without any thresholding, showing raw values.
    Saves SVG and PNG to matrix_visualizations/<originalName>/.
    """
    os.makedirs(f"matrix_visualizations/{originalName}", exist_ok=True)

    fig = plt.figure(figsize=(12,10))

    if matrix.shape[1] == 2: 
        gs = GridSpec(10, 6, figure=fig) 
        ax2 = fig.add_subplot(gs[1:10, 1:4]) 
    elif matrix.shape[0] == 2:   
        gs = GridSpec(6, 12, figure=fig)  
        ax2 = fig.add_subplot(gs[1:4, 2:10])  
    else: 
        gs = GridSpec(10, 12, figure=fig) 
        ax2 = fig.add_subplot(gs[1:10, 2:10])

    if matrix.shape[0] <= 10 or matrix.shape[1] <= 10:
        im = ax2.imshow(matrix, cmap=colormap, aspect="auto",
                       extent=[-0.5, matrix.shape[1]-0.5, matrix.shape[0]-0.5, -0.5],
                       interpolation='nearest')

        ax2.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
        ax2.grid(which='minor', color='white', linestyle='-', linewidth=1)

    else:
        im = ax2.imshow(matrix, cmap=colormap, aspect="auto")

    plt.colorbar(im, ax=ax2, label="Matrix Values")

    if matrix.shape[1] <= 10:
        ax2.set_xticks(range(matrix.shape[1]))
    else:
        step = max(1, matrix.shape[1] // 10)
        ticks = list(range(0, matrix.shape[1], step))
        if ticks[-1] != matrix.shape[1] - 1:
            ticks.append(matrix.shape[1] - 1)
        ax2.set_xticks(ticks)

    if matrix.shape[0] <= 10:
        ax2.set_yticks(range(matrix.shape[0]))
    else:
        step = max(1, matrix.shape[0] // 10)
        ticks = list(range(0, matrix.shape[0], step))
        if ticks[-1] != matrix.shape[0] - 1:
            ticks.append(matrix.shape[0] - 1)
        ax2.set_yticks(ticks)

    if matrix.shape[1] > 50:
        ax2.tick_params(axis='x', rotation=45)

    matrix_min = np.nanmin(matrix)
    matrix_max = np.nanmax(matrix)
    matrix_mean = np.nanmean(matrix)

    ax2.set_title(f"Raw Matrix: {name} ({matrix.shape[0]}×{matrix.shape[1]})\n" + 
                  f"Range: [{matrix_min:.3f}, {matrix_max:.3f}], Mean: {matrix_mean:.3f}", 
                  fontsize=14, pad=40)

    plt.subplots_adjust(top=0.8, bottom=0.25)
    plt.savefig(f"matrix_visualizations/{originalName}/matrix_{name}.svg", dpi=150, bbox_inches='tight')
    plt.savefig(f"matrix_visualizations/{originalName}/matrix_{name}.png", dpi=150, bbox_inches='tight')
    plt.close()


def plotMplot(subsequence_length, timeSeriesA, similarityMatrix, threshold, nameA):
    """
    Visualize a thresholded Mplot alongside its source time series.
    """
    histmaximum = np.nanmax(similarityMatrix)
    mplot = similarityMatrix > threshold*histmaximum

    fig = plt.figure(figsize=(12,10))
    gs = GridSpec(10,12, figure=fig)

    ax1 = fig.add_subplot(gs[0:1, 2:10])
    ax1.plot(timeSeriesA)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['left'].set_visible(False)
    ax1.spines['bottom'].set_visible(False)
    ax1.set_facecolor('none')

    ax2 = fig.add_subplot(gs[1:10,2:10])
    im = ax2.imshow(mplot, cmap = "gray", aspect= "auto")
    plt.colorbar(im, ax=ax2)

    ax3 = fig.add_subplot(gs[1:10, 0:1])
    ax3.plot(timeSeriesA, range(len(timeSeriesA)))
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["bottom"].set_visible(False)
    ax3.spines["left"].set_visible(False)
    ax3.set_facecolor("none")
    ax3.invert_xaxis()
    ax3.invert_yaxis()

    ax2.set_title("Mplot (self-join similarity matrix) for " + nameA + ", with threshold " + str(threshold), fontsize=16, pad=40)
    fig.text(0.5, -0.15, "Subsequence length: " + str(subsequence_length) + ", Time Series length: " + str(np.size(timeSeriesA)), fontsize=14, ha='center', transform=ax2.transAxes)
        
    plt.subplots_adjust(top=0.8, bottom=0.25)
    plt.show()


def processAll(listOfStations, allstationdata, subsequenceLength, Mheight = 258, Mwidth = 258, name = "Dataset"):
    """
    Full MINT pipeline: compute Mplots, apply RPCA, stack into a tensor, and factorize with PARAFAC.

    Args:
        listOfStations: list of column names (sensors/stations) to process
        allstationdata: DataFrame containing the time series for each station
        subsequenceLength: subsequence length for Mplot computation
        Mheight, Mwidth: Mplot resolution
        name: label used for output filenames and plot titles

    Returns:
        Result namedtuple with fields:
            low_rank_tensor: the stacked normalized low-rank tensor
            low_rank_factors: list of PARAFAC factor matrices [A, B, C]
    """
    from collections import namedtuple
    
    Result = namedtuple("Result", ["low_rank_tensor", "low_rank_factors"])

    LowRankMplots = []
   
    print("===TENSOR CALCULATION===")
    print("calculating Mplots...")
    index = 0
    for stationName in listOfStations:
        print(index, stationName)

        series = np.array(allstationdata[stationName].values, dtype=np.float32, order='C', copy=True).reshape(-1,)
        series = np.copy(series, order='C')

        print("beginning RPCA...")

        try: 
            mplot = pyscamp.abjoin_matrix(
                np.copy(series),
                np.copy(series),
                subsequenceLength, 
                mheight=Mheight, 
                mwidth=Mwidth, 
                threshold=-1
            )
        except ValueError as e:
            print(f"Error processing {stationName}: {e}")
            continue

        if (np.isnan(mplot).any()):
            print(f"NANs in Mplot: {stationName}")
      
        L, S = nnrobustpca(mplot)
        print("RPCA done!")

        print(L.norm())
        print(S.norm())

        # Store L matrices unnormalized; global normalization applied after all sensors are processed
        L_np = L.detach().cpu().numpy()
        L_norm = np.linalg.norm(L_np)  # Frobenius norm
        
        if index == 0:
            max_norm = L_norm
        else:
            max_norm = max(max_norm, L_norm)
        
        LowRankMplots.append(L_np.astype(np.float32))
        index += 1
    
    # Global normalization of all L matrices using the final max_norm
    LowRankMplots = [L / (max_norm + 1e-12) for L in LowRankMplots]

    print("calculating Low Rank Tensor...")
    LowRankTensorTemp = np.stack(LowRankMplots, axis = 0).astype(np.float32)
    LowRankTensor = torch.from_numpy(LowRankTensorTemp).to(dtype=torch.float32, device=DEVICE)

    print("Low Rank Tensor Shape:", LowRankTensor.shape)
    LowRankTensor = LowRankTensor / tl.norm(LowRankTensor)

    print("===FACTORIZING LOW RANK TENSOR===")
    print("calculating optimal components...")
    R = find_optimal_components_parafac(LowRankTensor)

    print("calculating factors...")
    LRWeights, LowRankFactors = parafac(LowRankTensor, rank=R, normalize_factors=True)
   
    print("Done!")

    count = 1
    for i in range(len(LowRankFactors)):
        LowRankFactors[i] = LowRankFactors[i].detach().numpy()
        factor = LowRankFactors[i]
        plotMatrixRaw(factor, name + " (Factor Matrix #" + str(count) + ")", name + " (Low Rank)")
        count += 1

    return Result(low_rank_tensor = LowRankTensor, low_rank_factors = LowRankFactors)
