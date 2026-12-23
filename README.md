# Hierarchical Latent Variable Models for Neural Data Analysis

How much do two neighboring layers of the superior colliculus, a midbrain area that helps turn what an animal sees into movement, share from one trial to the next? This project models that shared activity with hidden signals and tests the models on trials they never saw.

UC San Diego data science capstone, 2024-25, by Vai Bommisetty and Beomsuk Seo, mentored by Prof. Mikio Aoi. Vai corrected and extended it in December 2026.

[Project website](https://vbommisetty.github.io/Hierarchical-Latent-Variable-Models-for-Neural-Data-Analysis/) · [2025 paper](Hierarchical%20Latent%20Variable%20Models%20for%20Neural%20Data%20Analysis.pdf) · [2025 poster](Capstone%20Poster.pdf)

## Results

![Held-out variance explained by four models across 15 recordings, with a wrong-trial control for each](results/model_comparison.png)

*Each dot is one recording and each bar is the average.*

On 15 Neuropixels recordings from 12 mice, activity in the deep gray layer (SCdg) predicts about **25%** of the trial-to-trial variance in the intermediate white layer (SCiw).

- **Over half of that is specific to the trial.** Pairing SCdg with SCiw from 10 trials later still explains about 11%, which is slow drift that both layers follow. The other 14 points need the matching trial. In 2 of the 15 recordings, drift explains nearly all of it.
- **Modelling time helps.** Gaussian process factor analysis (GPFA) beats the same model without smoothness in 14 of 15 recordings, by 3.5 points on average (Wilcoxon signed-rank test across mice, p = 0.007).
- **GPFA matches the other strong models but does not beat them.** PCCA and ridge regression score about the same. What GPFA adds is hidden signals you can look at over time, without fitting a separate weight for every neuron at every moment.

![The strongest shared signal separates left from right choices about 0.3 seconds after the stimulus](results/shared_signals.png)

*Shared signals from one recording (826 trials), with bands of two standard errors. The model was never told the mouse's choice, yet its strongest shared signal separates left from right.*

### Do the results hold up?

These checks use PCCA with a fixed size of 20 shared components.

| Check | Same trial | Wrong-trial control | Difference |
|---|---|---|---|
| Main analysis, size chosen by validation | 25.5% | 11.7% | 13.8 |
| Remove what stimulus, choice, reward, block and movement time explain | 22.5% | 10.5% | 12.1 |
| Drop SCdg neurons within 100 µm of an SCiw neuron | 23.1% | 10.4% | 12.7 |
| Keep only neurons passing all three quality checks (6 recordings had enough) | 24.0% | 10.8% | 13.2 |

### What this does not show

- Shared activity is not communication. Both layers could follow a third area, or movements that the task variables do not capture.
- All four models are linear, and the recordings were chosen for having at least 30 usable clusters in both layers.
- The largest model sizes tested were often the ones chosen, so slightly larger models might score a little higher.

## How it works

1. **Load** spikes and trials from the [International Brain Laboratory](https://www.internationalbrainlab.com/) Brain-Wide Map. Keep clusters that pass at least two of three quality checks and fire at least once per second.
2. **Bin** spikes in 50 ms steps from 0.5 s before the stimulus to 1 s after, and take square roots to even out the noise.
3. **Fit** each model on three quarters of a session, choosing its size on a validation block inside that training data.
4. **Predict** SCiw from SCdg on the remaining quarter, and repeat for all four quarters.

| Model | Hidden signals | Time |
|---|---|---|
| PCCA | Shared | Each neuron at each moment is its own feature |
| Factor analysis | Shared, plus private to each layer | Time bins are independent |
| GPFA | Shared, plus private to each layer | Signals are smooth, with learned timescales |
| Ridge regression | None | Predicts directly from every neuron and time bin |

| File | What it does |
|---|---|
| `compare_models.py` | Compares the four models across recordings |
| `gpfa.py` | Two-region GPFA with shared and private signals |
| `PCCA.py` | PCCA, adapted from [Gregory Gundersen's implementation](https://github.com/gwgundersen/ml) |
| `run.py` | The capstone analysis on one recording, with corrected code |
| `ibl_public.py`, `recordings.csv` | Downloads the exact files used, with no account needed |
| `preprocessing.py`, `eda.py`, `figures.py` | Neuron selection, permutation tests, and plots |
| `tests/` | Checks on simulated data where the right answer is known |
| `notebooks/` | Original 2025 notebooks |

## Run it

Python 3.10 or newer.

```sh
git clone https://github.com/vbommisetty/Hierarchical-Latent-Variable-Models-for-Neural-Data-Analysis.git
cd Hierarchical-Latent-Variable-Models-for-Neural-Data-Analysis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
python run.py                          # one recording
python compare_models.py --only KS022  # all four models on one recording
python compare_models.py               # all 15 recordings: 6 GB, about 45 minutes on 4 cores
python figures.py
```

## The original single-recording result

`run.py` repeats the capstone's analysis on its original recording with the corrected code. There, 15 of 34 SCdg clusters and 13 of 34 SCiw clusters responded differently to left and right stimuli. PCCA with 14 components predicted SCiw with 26% lower error than the average response (RMSE 41.0 against 55.6). That uses randomly chosen test trials. The wrong-trial control reaches 4%.

## Corrections since the paper

The December 2026 results replace the PCCA results in the March 2025 paper and poster.

- **Region selection.** The original code did not filter clusters by region, so the "SCdg" and "SCiw" inputs were nearly the same neurons, mostly from outside the superior colliculus.
- **Permutation test.** Left and right labels were shuffled separately, which made chance differences look too small. One set of labels is now shuffled.
- **Noise estimate.** The EM update left out uncertainty in the hidden signals, which understated the noise.
- **Evaluation.** Error was measured on the data used for fitting. It is now measured on held-out trials against a baseline.
- **Plot labels.** "Left" and "Right" were swapped on the single-cluster plots.
- **Anatomy.** SCdg is the deep gray layer, not "dorsal gray". The Allen atlas labels both layers motor related.

## References

- International Brain Laboratory (2025). [*A brain-wide map of neural activity during complex behaviour.*](https://pmc.ncbi.nlm.nih.gov/articles/PMC12408349/)
- Yu et al. (2009). [*Gaussian-process factor analysis for low-dimensional single-trial analysis of neural population activity.*](https://pmc.ncbi.nlm.nih.gov/articles/PMC2712272)
- Gokcen et al. (2022). [*Disentangling the flow of signals between populations of neurons.*](https://www.nature.com/articles/s43588-022-00282-5)
- Bach and Jordan (2006). *A Probabilistic Interpretation of Canonical Correlation Analysis.*
- Ghahramani and Hinton (1996). *The EM Algorithm for Mixtures of Factor Analyzers.*
- Gundersen (2018). [*Probabilistic Canonical Correlation Analysis in Detail.*](https://gregorygundersen.com/blog/2018/09/10/pcca/)
- Benjamini and Hochberg (1995). *Controlling the False Discovery Rate.*
- Related capstone by Lei, Cheung, Wang, and Shi (2024): [repository](https://github.com/courtneyacheung/Hierarchical-Latent-Variable-Models-for-Neural-Data-Analysis)
- Superior colliculus image: Anatomist90, CC BY-SA 3.0, [Wikimedia Commons](https://commons.wikimedia.org/w/index.php?curid=19132821)
