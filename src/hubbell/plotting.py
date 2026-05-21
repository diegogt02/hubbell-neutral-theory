import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def plot_richness(saved_times, trajectory, save_path=None):
    """
    Plot species richness as a function of simulation time.

    Parameters
    ----------
    saved_times : array_like
        Time points corresponding to the saved states.
    trajectory : array_like
        2-D array of saved local abundance vectors (rows = time steps).
    save_path : str or None, optional
        If given, save the figure to this path instead of displaying it.
    """
    richness = np.sum(trajectory > 0, axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(saved_times, richness, color="darkblue", lw=2)
    plt.xlabel("Time")
    plt.ylabel("Species richness")
    plt.title("Species richness through time")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_rank_abundance(local_counts, relative=True, logy=True, label=None, save_path=None):
    """
    Plot the rank-abundance (Whittaker) curve for a single community state.

    Parameters
    ----------
    local_counts : array_like
        1-D vector of species abundances.
    relative : bool
        Plot relative abundances when True.
    logy : bool
        Use a log scale on the y-axis when True.
    label : str or None
        Legend label.
    save_path : str or None
        If given, save the figure instead of displaying it.
    """
    local_counts = np.array(local_counts)
    positive_counts = local_counts[local_counts > 0]
    rank_abundance = np.sort(positive_counts)[::-1]

    if relative:
        rank_abundance = rank_abundance / np.sum(rank_abundance)

    ranks = np.arange(1, len(rank_abundance) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(ranks, rank_abundance, marker="o", ms=4, lw=1.5, label=label)
    plt.xlabel("Rank")
    plt.ylabel("Relative abundance" if relative else "Abundance")
    plt.title("Rank-abundance curve")

    if logy:
        plt.yscale("log")
    if label is not None:
        plt.legend()

    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_rank_abundance_comparison(initial_counts, final_counts, relative=True, logy=True, save_path=None):
    """
    Overlay rank-abundance curves for the initial and final community states.

    Parameters
    ----------
    initial_counts : array_like
        Abundance vector at t=0.
    final_counts : array_like
        Abundance vector at t=t_max.
    relative : bool
        Plot relative abundances when True.
    logy : bool
        Use a log scale on the y-axis when True.
    save_path : str or None
        If given, save the figure instead of displaying it.
    """
    initial_counts = np.array(initial_counts)
    final_counts = np.array(final_counts)

    init_rank = np.sort(initial_counts[initial_counts > 0])[::-1]
    final_rank = np.sort(final_counts[final_counts > 0])[::-1]

    if relative:
        init_rank = init_rank / np.sum(init_rank)
        final_rank = final_rank / np.sum(final_rank)

    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(init_rank) + 1), init_rank, marker="o", ms=4, lw=1.5, label="Initial")
    plt.plot(np.arange(1, len(final_rank) + 1), final_rank, marker="s", ms=4, lw=1.5, label="Final")

    plt.xlabel("Rank")
    plt.ylabel("Relative abundance" if relative else "Abundance")
    plt.title("Rank-abundance comparison")

    if logy:
        plt.yscale("log")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_diversity_heatmaps(J_vals, m_vals, shannon_grid, simpson_grid, richness_grid, save_path=None):
    """
    Three-panel heatmap of Shannon, Simpson and richness over the (m, J) parameter grid.

    Parameters
    ----------
    J_vals : array_like
        Community-size values (y-axis, one row per value).
    m_vals : array_like
        Immigration-probability values (x-axis, one column per value).
    shannon_grid : ndarray, shape (len(J_vals), len(m_vals))
        Mean Shannon index at steady state.
    simpson_grid : ndarray
        Mean Simpson index at steady state.
    richness_grid : ndarray
        Mean species richness at steady state.
    save_path : str or None
        If given, save to file instead of displaying.
    """
    J_vals = np.asarray(J_vals)
    m_vals = np.asarray(m_vals)

    metrics = [
        (shannon_grid,  "Shannon index $H'$",   "YlGnBu"),
        (simpson_grid,  "Simpson index $1-D$",   "YlOrRd"),
        (richness_grid, "Species richness $S$",  "PuBuGn"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for ax, (grid, title, cmap) in zip(axes, metrics):
        im = ax.pcolormesh(
            np.arange(len(m_vals) + 1) - 0.5,
            np.arange(len(J_vals) + 1) - 0.5,
            grid,
            cmap=cmap,
            shading="flat",
        )
        ax.set_xticks(range(len(m_vals)))
        ax.set_xticklabels([str(m) for m in m_vals], fontsize=9)
        ax.set_yticks(range(len(J_vals)))
        ax.set_yticklabels([str(J) for J in J_vals], fontsize=9)
        ax.set_xlabel("Immigration probability $m$", fontsize=10)
        ax.set_ylabel("Community size $J$", fontsize=10)
        ax.set_title(title, fontsize=11)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        for i in range(len(J_vals)):
            for j in range(len(m_vals)):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                        fontsize=7.5, color="black")

    fig.suptitle("Diversity metrics across $(J, m)$ parameter space", fontsize=13, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_diversity_vs_m(J_vals, m_vals, shannon_grid, simpson_grid,
                        shannon_std=None, simpson_std=None, save_path=None):
    """
    Line plots of Shannon and Simpson indices vs immigration probability m,
    one line per community size J, with optional shaded ±1 std bands.

    Parameters
    ----------
    J_vals : array_like
    m_vals : array_like
    shannon_grid : ndarray, shape (len(J_vals), len(m_vals))
    simpson_grid : ndarray, same shape
    shannon_std : ndarray or None
    simpson_std : ndarray or None
    save_path : str or None
    """
    J_vals = np.asarray(J_vals)
    m_vals = np.asarray(m_vals)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(J_vals)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for idx, (J, color) in enumerate(zip(J_vals, colors)):
        label = f"$J={J}$"
        ax1.plot(m_vals, shannon_grid[idx], marker="o", ms=5, lw=2, color=color, label=label)
        if shannon_std is not None:
            ax1.fill_between(m_vals,
                             shannon_grid[idx] - shannon_std[idx],
                             shannon_grid[idx] + shannon_std[idx],
                             alpha=0.15, color=color)

        ax2.plot(m_vals, simpson_grid[idx], marker="o", ms=5, lw=2, color=color, label=label)
        if simpson_std is not None:
            ax2.fill_between(m_vals,
                             simpson_grid[idx] - simpson_std[idx],
                             simpson_grid[idx] + simpson_std[idx],
                             alpha=0.15, color=color)

    for ax, ylabel, title in [
        (ax1, "Shannon index $H'$",  "Shannon diversity vs immigration rate"),
        (ax2, "Simpson index $1-D$", "Simpson diversity vs immigration rate"),
    ]:
        ax.set_xlabel("Immigration probability $m$", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_rank_abundance_vs_m(m_vals, final_counts_by_m, J, save_path=None):
    """
    Overlay rank-abundance (Whittaker) curves for several immigration rates
    at a fixed community size J.

    Parameters
    ----------
    m_vals : array_like
        Immigration probabilities used.
    final_counts_by_m : dict  {m_value: ndarray of final abundances}
        Abundance vector at steady state for each m value.
    J : int
        Community size (used only in the title).
    save_path : str or None
    """
    m_vals = list(m_vals)
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(m_vals)))

    fig, ax = plt.subplots(figsize=(9, 5))

    for m, color in zip(m_vals, colors):
        counts = np.asarray(final_counts_by_m[m], dtype=float)
        positive = counts[counts > 0]
        ranked = np.sort(positive)[::-1] / positive.sum()
        ranks = np.arange(1, len(ranked) + 1)
        ax.plot(ranks, ranked, lw=2, color=color, label=f"$m={m}$")

    ax.set_yscale("log")
    ax.set_xlabel("Rank", fontsize=12)
    ax.set_ylabel("Relative abundance (log scale)", fontsize=12)
    ax.set_title(f"Rank-abundance curves for varying $m$  ($J={J}$)", fontsize=12)
    ax.legend(fontsize=10, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


# ── Model comparison ──────────────────────────────────────────────────────────

def plot_model_comparison_sad(counts_dict, title="SAD comparison across model variants",
                              save_path=None):
    """
    Overlay Preston octave SAD histograms for multiple model variants.

    Parameters
    ----------
    counts_dict : dict {label: array_like}
        Mapping from variant name to a 1-D abundance vector.
    title : str
    save_path : str or None
    """
    from .analysis import preston_octaves

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = plt.cm.Set2(np.linspace(0, 1, len(counts_dict)))
    labels = list(counts_dict.keys())

    # Left: Preston octaves
    ax = axes[0]
    for color, label in zip(colors, labels):
        counts = np.asarray(counts_dict[label], dtype=float)
        positive = counts[counts > 0]
        if len(positive) == 0:
            continue
        centers, octave_counts = preston_octaves(positive)
        ax.plot(centers, octave_counts, marker="o", ms=5, lw=2, color=color, label=label)
    ax.set_xlabel("$\\log_2$(abundance)  [Preston octave]", fontsize=11)
    ax.set_ylabel("Number of species", fontsize=11)
    ax.set_title("Species abundance distribution (Preston octaves)", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    # Right: rank-abundance curves
    ax = axes[1]
    for color, label in zip(colors, labels):
        counts = np.asarray(counts_dict[label], dtype=float)
        positive = counts[counts > 0]
        if len(positive) == 0:
            continue
        ranked = np.sort(positive)[::-1] / positive.sum()
        ax.plot(np.arange(1, len(ranked) + 1), ranked, lw=2, color=color, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Rank", fontsize=11)
    ax.set_ylabel("Relative abundance (log scale)", fontsize=11)
    ax.set_title("Rank-abundance curves", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    fig.suptitle(title, fontsize=13, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_model_comparison_diversity(metrics_dict, save_path=None):
    """
    Bar chart comparing diversity metrics across model variants.

    Parameters
    ----------
    metrics_dict : dict {label: dict}
        Each inner dict must have keys 'shannon', 'simpson', 'richness'.
    save_path : str or None
    """
    labels = list(metrics_dict.keys())
    shannon_vals  = [metrics_dict[l]["shannon"]  for l in labels]
    simpson_vals  = [metrics_dict[l]["simpson"]  for l in labels]
    richness_vals = [metrics_dict[l]["richness"] for l in labels]

    x = np.arange(len(labels))
    width = 0.25
    colors = plt.cm.Set2(np.linspace(0, 1, 3))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, shannon_vals,  width, label="Shannon $H'$",   color=colors[0])
    ax.bar(x,         simpson_vals,  width, label="Simpson $1-D$",  color=colors[1])
    ax.bar(x + width, richness_vals, width, label="Richness $S$",   color=colors[2])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Diversity metric value", fontsize=11)
    ax.set_title("Diversity metrics across model variants", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


# ── Speciation sweep ──────────────────────────────────────────────────────────

def plot_speciation_sweep(nu_vals, richness_mean, richness_std,
                          shannon_mean, shannon_std,
                          save_path=None):
    """
    Two-panel figure: richness and Shannon diversity vs speciation rate nu.

    Parameters
    ----------
    nu_vals : array_like
        Speciation rate values used in the sweep.
    richness_mean, richness_std : array_like
        Mean and std of species richness across replicates.
    shannon_mean, shannon_std : array_like
        Mean and std of Shannon H' across replicates.
    save_path : str or None
    """
    nu_vals = np.asarray(nu_vals)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for ax, mean, std, ylabel, title, color in [
        (ax1, richness_mean, richness_std, "Species richness $S$",
         "Richness vs speciation rate", "steelblue"),
        (ax2, shannon_mean,  shannon_std,  "Shannon index $H'$",
         "Diversity vs speciation rate", "darkorange"),
    ]:
        ax.plot(nu_vals, mean, marker="o", lw=2, color=color)
        ax.fill_between(nu_vals, mean - std, mean + std, alpha=0.2, color=color)
        ax.set_xlabel("Speciation rate $\\nu$", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


# ── Spatial plots ─────────────────────────────────────────────────────────────

def plot_spatial_diversity_across_patches(patch_counts_by_d, J, save_path=None):
    """
    Per-patch Shannon diversity for several dispersal rates d.

    Parameters
    ----------
    patch_counts_by_d : dict {d_value: ndarray of shape (n_patches, n_species)}
        Final abundance arrays, one per dispersal rate.
    J : int
        Community size per patch (for the title).
    save_path : str or None
    """
    d_vals = list(patch_counts_by_d.keys())
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(d_vals)))

    sample = next(iter(patch_counts_by_d.values()))
    n_patches = sample.shape[0]
    patch_ids = np.arange(n_patches)

    fig, ax = plt.subplots(figsize=(10, 5))
    for d_val, color in zip(d_vals, colors):
        counts = np.asarray(patch_counts_by_d[d_val], dtype=float)
        shannon_per_patch = []
        for k in range(n_patches):
            p = counts[k]
            total = p.sum()
            if total == 0:
                shannon_per_patch.append(0.0)
                continue
            probs = p[p > 0] / total
            shannon_per_patch.append(float(-np.sum(probs * np.log(probs))))
        ax.plot(patch_ids, shannon_per_patch, marker="o", lw=2, color=color,
                label=f"$d={d_val}$")

    ax.set_xlabel("Patch index", fontsize=11)
    ax.set_ylabel("Shannon diversity $H'$", fontsize=11)
    ax.set_title(f"Per-patch diversity for varying dispersal rate  ($J={J}$)", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_alpha_beta_gamma(d_vals, alpha_vals, beta_vals, gamma_vals, save_path=None):
    """
    Line plot of additive alpha, beta, gamma diversity vs dispersal rate.

    Parameters
    ----------
    d_vals : array_like
        Dispersal rate values.
    alpha_vals, beta_vals, gamma_vals : array_like
        Diversity components (Shannon-based additive partitioning).
    save_path : str or None
    """
    d_vals = np.asarray(d_vals)
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(d_vals, gamma_vals, "o-", lw=2, color="navy",       label="$\\gamma$ (total)")
    ax.plot(d_vals, alpha_vals, "s-", lw=2, color="steelblue",  label="$\\alpha$ (within-patch)")
    ax.plot(d_vals, beta_vals,  "^-", lw=2, color="darkorange", label="$\\beta$ (between-patch)")

    ax.set_xlabel("Dispersal probability $d$", fontsize=11)
    ax.set_ylabel("Shannon diversity", fontsize=11)
    ax.set_title("Alpha–Beta–Gamma diversity partitioning vs dispersal rate", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()
