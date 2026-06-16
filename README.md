# CS 159 — HW 3: Guidance Mechanisms for Diffusion Models

Implementation of several guidance mechanisms for diffusion models on a 2D
synthetic (Gaussian-mixture) dataset, with visualizations of conditional
sampling.

## Contents

- `CS_159_HW_3_Student_Version.ipynb` — the completed assignment notebook
  (code + writeup), with all cells executed and figures rendered.

## What's implemented

- **Heun (2nd-order) probability-flow ODE sampler** over a Karras/EDM noise schedule
- **Unguided sampling**
- **Classifier-Free Guidance (CFG)**
- **Autoguidance** (strong model guided by a weaker model)
- **Naive truncation guidance**
- A side-by-side comparison figure across all methods, plus a written reflection
  on the trade-offs (sample diversity vs. fidelity) between them.

## Running

The notebook is self-contained and depends only on `numpy`, `torch`, `matplotlib`,
and `tqdm`. Open it in Jupyter and run all cells top to bottom; it runs on CPU.
