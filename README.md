# Connectivity of simple preferential attachment on a fixed vertex set

Zenodo: [doi:10.5281/zenodo.24719275](https://doi.org/10.5281/zenodo.24719275) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

This repository contains the LaTeX source, vector figures, compiled PDF, and reproducible verification suites for *Connectivity of simple preferential attachment on a fixed vertex set*.

Consider the simple graph process on $n$ fixed vertices that starts empty and adds a missing edge $u v$ with probability proportional to $(d_u + \alpha)(d_v + \alpha)$ at fixed $\alpha > 0$. Addressing an open question of Janson and Warnke (2021), we prove directly in the simple model:
- For $\alpha > 1$: $T_n / n^{1 + 1/\alpha}$ converges in distribution to the Fr\'echet law $\exp\{-(\alpha/(2x))^\alpha\}$ ($x > 0$).
- For $0 < \alpha < 1$: $T_n / \binom{n}{2} \xrightarrow{\mathbb{P}} 1$ (connectivity occurs only at full edge density).
- For $\alpha = 1$: the graph is disconnected with high probability at every subquadratic edge count $m = o(n^2)$.

The proof embeds the process in a continuous-time chain exhibiting a universal Gumbel connectivity law at $(\log n + c)/\alpha$ for every fixed $\alpha > 0$, combined with subquadratic weight-growth control and dense-graph saturation after $\log n$.

## Repository contents

- `main.tex` / [`main.pdf`](main.pdf): Manuscript source and compiled PDF.
- `figures/`: Clean vector PDF figures (`fig1_connectivity_law_alpha_gt1.pdf`, `fig2_phase_diagram_and_saturation.pdf`, `fig3_nonuniformity_and_clock.pdf`).
- `explore.py`: Exact rational finite-state recursion ($2 \le n \le 5$), sparse matrix-exponential CTMC verification (120 parameter--time checks), and optional Gillespie sampler.
- `independent_audit.py`: Standard-library clean-room verification across 5,490 exact rational graph--parameter states, the $n = 5, m = 4$ degree-vector nonuniformity witness ($11894/12649$), and 27 65-digit decimal uniformization clock checks.

## Reproducibility

```bash
python3 explore.py --exact --ctmc
python3 independent_audit.py
pdflatex main.tex && pdflatex main.tex
```

## License

Academic preprint and companion verification code.
