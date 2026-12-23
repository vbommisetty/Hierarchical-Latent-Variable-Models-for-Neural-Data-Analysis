# Hierarchical Latent Variable Models for Neural Data Analysis

How do two neighboring layers of the superior colliculus share information while a mouse makes a decision? This project finds neurons that respond to a visual stimulus in each layer, then uses probabilistic canonical correlation analysis (PCCA) to test how much of one layer's activity can be predicted from the other.

UC San Diego data science capstone, 2024-25, by Vai Bommisetty and Beomsuk Seo, mentored by Prof. Mikio Aoi.

[Project website](https://vbommisetty.github.io/Hierarchical-Latent-Variable-Models-for-Neural-Data-Analysis/) · [Paper](Hierarchical%20Latent%20Variable%20Models%20for%20Neural%20Data%20Analysis.pdf) · [Poster](Capstone%20Poster.pdf)

## Result

![Held-out prediction error falls from 51 to 41 as latent components are added, against a baseline of 56](results/pcca_heldout_rmse.png)

On one Neuropixels recording (826 trials), 15 of 34 good clusters in SCdg and 13 of 34 in SCiw responded differently to left and right stimuli. With 14 shared latent components, PCCA predicted SCiw activity from SCdg on held-out trials with 26% lower error than a mean-only baseline (RMSE 41.0 against 55.6).

This is a single recording and a random trial split, so part of the shared signal could be slow drift across the session.

## How it works

1. **Load** spikes and trials from the [International Brain Laboratory](https://www.internationalbrainlab.com/) public dataset and keep clusters that pass quality control.
2. **Select** clusters by region, then run a permutation test on right-minus-left firing rate in 50 ms bins, with Benjamini-Hochberg correction.
3. **Reduce** each region's trial-by-trial activity with PCA, fitted on training trials only.
4. **Fit** PCCA with expectation-maximization and score how well SCdg predicts SCiw on the 25% of trials held out.

| File | What it does |
|---|---|
| `run.py` | Runs the pipeline and saves figures to `results/` |
| `preprocessing.py` | Loading, region selection, permutation tests |
| `PCCA.py` | PCCA model, adapted from [Gregory Gundersen's implementation](https://github.com/gwgundersen/ml) |
| `eda.py` | Raster, firing-rate, and permutation-test plots |
| `tests/` | Tests on simulated data with known structure |
| `notebooks/` | Original exploratory notebooks |

## Run it

Python 3.10 or newer. The first run downloads the recording and the Allen atlas.

```sh
git clone https://github.com/vbommisetty/Hierarchical-Latent-Variable-Models-for-Neural-Data-Analysis.git
cd Hierarchical-Latent-Variable-Models-for-Neural-Data-Analysis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
pytest
```

Use `python run.py --event firstMovement` or `--pid <probe id>` to try another event or recording.

## Corrections since the paper

The code was revised in December 2026, and the results above replace the PCCA results in the March 2025 paper and poster.

- **Region selection.** The original code did not filter clusters by region, so the "SCdg" and "SCiw" inputs were nearly the same set of neurons, mostly from outside the superior colliculus. Clusters are now selected by region.
- **Permutation test.** Left and right labels were shuffled separately, which made the null distribution too narrow. One label vector is now shuffled.
- **Noise estimate.** The EM update left out uncertainty in the latent variables, which understated the noise.
- **Evaluation.** Error was measured on the data used for fitting. It is now measured on held-out trials against a baseline.

## References

- Bach and Jordan (2006). *A Probabilistic Interpretation of Canonical Correlation Analysis.*
- Ghahramani and Hinton (1996). *The EM Algorithm for Mixtures of Factor Analyzers.*
- Gundersen (2018). [*Probabilistic Canonical Correlation Analysis in Detail.*](https://gregorygundersen.com/blog/2018/09/10/pcca/)
- Benjamini and Hochberg (1995). *Controlling the False Discovery Rate.*
- Related capstone by Lei, Cheung, Wang, and Shi (2024): [repository](https://github.com/courtneyacheung/Hierarchical-Latent-Variable-Models-for-Neural-Data-Analysis)
- Superior colliculus image: Anatomist90, CC BY-SA 3.0, [Wikimedia Commons](https://commons.wikimedia.org/w/index.php?curid=19132821)
