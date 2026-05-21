# Hubbell Neutral Theory — Simulation & Extensions

A Python implementation and study of **Hubbell's Unified Neutral Theory of
Biodiversity and Biogeography** (Hubbell, 2001). The project simulates the
stochastic dynamics of an ecological community under strict neutrality, and
extends the baseline model in two directions — **point-mutation speciation**
and **spatial structure** — comparing how each shapes biodiversity.

## Overview

Hubbell's neutral theory assumes that all individuals within a trophic level are
ecologically equivalent: changes in species abundance arise purely from random
birth, death and dispersal events, with no niche differences or competitive
advantage. Despite this drastic simplification, the theory reproduces realistic
**species abundance distributions (SADs)**, which makes it a valuable *null
model* in ecology.

This repository implements three model variants:

- **Baseline model** — a fixed-size local community (size `J`) coupled to a
  metacommunity by immigration (probability `m`); zero-sum birth–death dynamics.
- **Speciation extension** — new species appear by point mutation at rate `ν`,
  introducing the fundamental biodiversity number `θ = 2Jν`.
- **Spatial extension** — a 1-D ring of patches with dispersal between
  neighbours (probability `d`); diversity is partitioned additively into
  `γ = α + β` (total = within-patch + between-patch).

## Repository structure

```
hubbell_project/
├── README.md
├── environment.yml           # conda environment spec
├── requirements.txt          # pip dependencies
├── src/hubbell/              # importable Python package
│   ├── metacommunity.py      # log-series metacommunity, local-community sampling
│   ├── simulation.py         # simulate_hubbell      (baseline + speciation)
│   ├── spatial.py            # simulate_spatial_hubbell  (multi-patch model)
│   ├── observables.py        # diversity indices, α/β/γ partitioning
│   ├── analysis.py           # Preston octaves, lognormal SAD fit
│   └── plotting.py           # all figure-generating functions
├── scripts/                  # runnable experiments (figures saved to results/)
│   ├── run_simulation.py     # quick single-run demo
│   ├── parameter_sweep.py    # sweep over community size J and immigration m
│   ├── speciation_sweep.py   # sweep over speciation rate ν
│   ├── spatial_comparison.py # sweep over dispersal rate d
│   └── model_comparison.py   # compare baseline / speciation / spatial
├── tests/
│   └── test_hubbell.py       # unit tests (stdlib unittest)
├── notebooks/
│   └── hubbel.ipynb          # exploratory walkthrough
├── results/                  # generated figures
└── report/
    ├── hubbell.tex           # LaTeX source of the write-up
    └── hubbell.pdf           # compiled report
```

## Installation

With **conda** (recommended):

```bash
conda env create -f environment.yml
conda activate ecology.hubbell
```

Or with **pip**:

```bash
pip install -r requirements.txt
```

## Usage

All scripts are run from the project root and write their figures to `results/`.

| Script | What it does |
|--------|--------------|
| `run_simulation.py`     | Quick proof-of-concept run — richness through time and rank-abundance curves. |
| `parameter_sweep.py`    | Sweep over community size `J` and immigration `m`; diversity heatmaps. |
| `speciation_sweep.py`   | Sweep over speciation rate `ν`; richness and Shannon diversity vs `ν`. |
| `spatial_comparison.py` | Sweep over dispersal rate `d`; per-patch diversity and α/β/γ partitioning. |
| `model_comparison.py`   | Run all three variants and compare their SADs and diversity metrics. |

```bash
conda activate ecology.hubbell
python scripts/run_simulation.py
```

The package can also be imported directly:

```python
import sys; sys.path.insert(0, "src")
from hubbell import simulate_hubbell, compute_observables

_, _, _, _, final = simulate_hubbell(
    J=500, m=0.05, t_max=25000, n_species=100, p=0.98,
    save_steps=25000, nu=0.0, random_seed=42,
)
print(compute_observables(final))
```

## Parameters

| Parameter   | Symbol | Description |
|-------------|--------|-------------|
| `J`         | *J*    | Community size (individuals per local community). |
| `m`         | *m*    | Immigration probability from the metacommunity. |
| `nu`        | *ν*    | Per-birth speciation probability (`0` = baseline model). |
| `d`         | *d*    | Dispersal probability between neighbouring patches (spatial model). |
| `n_species` | *S*    | Number of species in the metacommunity. |
| `p`         | *p*    | Log-series shape parameter (`0 < p < 1`). |
| `t_max`     | —      | Number of simulation steps. |

## Results

Example outputs (see `results/` for the full set):

**Species abundance distribution across model variants**

![Model comparison SAD](results/model_comparison_sad.png)

**Diversity vs speciation rate**

![Speciation sweep](results/speciation_sweep.png)

**Alpha–beta–gamma diversity vs dispersal rate**

![Spatial partitioning](results/spatial_alpha_beta_gamma.png)

## Tests

```bash
python tests/test_hubbell.py -v
```

The suite covers metacommunity sampling, zero-sum conservation, speciation,
the multi-patch model and the diversity partitioning identity `α + β = γ`.

## Report

A full write-up of the model, methodology and results is in
[`report/hubbell.pdf`](report/hubbell.pdf) (LaTeX source: `report/hubbell.tex`).

## Reference

Hubbell, S. P. (2001). *The Unified Neutral Theory of Biodiversity and
Biogeography.* Princeton University Press.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).
