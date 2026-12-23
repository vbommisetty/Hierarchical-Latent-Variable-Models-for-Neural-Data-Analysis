"""Compare models of shared SCdg-SCiw activity across many recordings.

Question: how much of SCiw's trial-to-trial activity can be predicted from SCdg
on trials the model never saw, and does modelling time with Gaussian processes
help?

Every model predicts the same target: square-root spike counts of each SCiw
neuron in each 50 ms bin. Scores are the share of held-out variance explained
beyond the neuron's average response, so 0 means "no better than the average".

Guards against misleading scores:
    - Test trials are one contiguous block of the session, not random trials.
    - Model size is chosen on a validation block inside the training trials.
    - Neurons are kept by firing rate, not by how they respond to the task.
    - Each score has a control where SCdg is paired with SCiw from 10 trials
      later. That keeps slow drift and breaks everything trial-specific.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # one process per core instead

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from gpfa import TwoRegionGPFA
from ibl_public import list_recordings, load_recording
from PCCA import PCCA
from preprocessing import bin_events, region_cluster_ids

REGIONS = ("SCdg", "SCiw")
BIN = 0.05
MIN_TRIALS = 400
MIN_RATE_HZ = 1.0
N_FOLDS = 4
SHIFT = 10

SIZES = {
    "PCCA": [8, 14, 20, 30],
    "FA": [(8, 4), (16, 8), (24, 8)],  # (shared, private per region)
    "GPFA": [(8, 4), (16, 8), (24, 8)],
    "Ridge": [1e2, 1e3, 1e4, 1e5],
}


QUICK_SIZE = {"PCCA": 20, "FA": (8, 4), "GPFA": (8, 4), "Ridge": 1e3}


def load_counts(recording, cache, min_gap_um=0, min_label=0.0):
    """Square-root spike counts for both regions, shape (trials, neurons, bins)."""
    probe = load_recording(recording, cache)
    clusters = probe["clusters"]
    depth = dict(zip(clusters["cluster_id"], clusters["depth_um"]))
    label = dict(zip(clusters["cluster_id"], clusters["label"]))
    ids = [region_cluster_ids(clusters, region) for region in REGIONS]
    ids = [np.array([c for c in group if label[c] >= min_label], dtype=int) for group in ids]
    if min_gap_um:
        # Drop SCdg neurons too close to any SCiw neuron to be cleanly separated.
        other = np.array([depth[c] for c in ids[1]])
        ids[0] = np.array([c for c in ids[0]
                           if np.abs(other - depth[c]).min() >= min_gap_um], dtype=int)
    counts = []
    for group in ids:
        rates, _, keep = bin_events(probe, group, "stimOn", 0.5, 1.0, BIN)
        busy = rates.mean(axis=(0, 2)) >= MIN_RATE_HZ
        counts.append(np.sqrt(rates[:, busy] * BIN))
    return counts, probe["trials"][keep].reset_index(drop=True)


def task_design(trials):
    """Task variables: signed contrast, choice, reward, block, and movement onset time."""
    right, left = (trials[c].to_numpy(dtype=float) for c in ("contrastRight", "contrastLeft"))
    columns = [np.nan_to_num(right) ** 0.5, np.nan_to_num(left) ** 0.5, ~np.isnan(right),
               trials["choice"], trials["feedbackType"], trials["probabilityLeft"]]
    delay = (trials["firstMovement_times"] - trials["stimOn_times"]).to_numpy(dtype=float)
    for start in (0.0, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0):  # movement-time bins
        columns.append(delay >= start)
    return np.column_stack([np.ones(len(trials))] + [np.asarray(c, dtype=float) for c in columns])


def remove_task(X, design, train):
    """Subtract each neuron's task-driven response, fitted on training trials."""
    flat = X.reshape(len(X), -1)
    model = Ridge(alpha=1.0).fit(design[train], flat[train])
    return (flat - model.predict(design)).reshape(X.shape)


def fit_predict(model, size, A, B, A_test):
    """Fit on (A, B) and predict region 2 for A_test."""
    if model in ("FA", "GPFA"):
        n_shared = min(size[0], A.shape[1], B.shape[1])  # no more signals than neurons
        return TwoRegionGPFA(n_shared, size[1], smooth=model == "GPFA"
                             ).fit(A, B).predict_second(A_test)
    flat = [X.reshape(len(X), -1) for X in (A, B, A_test)]
    if model == "Ridge":
        prediction = Ridge(alpha=size).fit(flat[0], flat[1]).predict(flat[2])
    else:
        pca = [PCA(50, random_state=0).fit(X) for X in flat[:2]]
        pcca = PCCA(size, 60).fit(pca[0].transform(flat[0]), pca[1].transform(flat[1]))
        prediction = pca[1].inverse_transform(pcca.predict_second(pca[0].transform(flat[2])))
    return prediction.reshape(len(A_test), *B.shape[1:])


def squared_errors(prediction, B_train, B_test):
    """Total error of the prediction and of the average-response baseline."""
    return (np.sum((B_test - prediction) ** 2),
            np.sum((B_test - B_train.mean(axis=0)) ** 2))


def choose_size(model, A, B, quick=False):
    """Pick the model size on a validation block from the middle of the training trials."""
    if quick:
        return QUICK_SIZE[model]
    n = len(A)
    valid = np.zeros(n, dtype=bool)
    valid[int(0.4 * n):int(0.6 * n)] = True
    errors = [squared_errors(fit_predict(model, size, A[~valid], B[~valid], A[valid]),
                             B[~valid], B[valid])[0] for size in SIZES[model]]
    return SIZES[model][int(np.argmin(errors))]


def score_recording(args):
    recording, cache, options = args
    options = dict(options)
    remove = options.pop("remove_task", False)
    quick = options.pop("quick", False)
    models = options.pop("models", list(SIZES))
    (A, B), trials = load_counts(recording, cache, **options)
    if min(A.shape[1], B.shape[1]) < 10:
        return []
    design = task_design(trials) if remove else None
    n = len(A)
    totals = {(m, c): np.zeros(2) for m in models for c in ("aligned", "shifted")}
    sizes = {m: [] for m in models}
    for fold in range(N_FOLDS):
        test = np.zeros(n, dtype=bool)
        test[fold * n // N_FOLDS:(fold + 1) * n // N_FOLDS] = True
        # A neuron that is almost silent in training tells the model nothing, and
        # wrecks its predictions if it wakes up in the test block.
        active = (A[~test] ** 2).mean(axis=(0, 2)) / BIN >= MIN_RATE_HZ
        A_fold, B_fold = A[:, active], B
        if remove:
            A_fold, B_fold = (remove_task(X, design, ~test) for X in (A_fold, B_fold))
        # In the control, trial i of SCdg is paired with trial i + SHIFT of SCiw,
        # using only pairs that sit fully inside train or fully inside test.
        inside = test[:-SHIFT] == test[SHIFT:]
        pairs = {
            "aligned": (A_fold, B_fold, ~test, test),
            "shifted": (A_fold[:-SHIFT], B_fold[SHIFT:],
                        ~test[:-SHIFT] & inside, test[:-SHIFT] & inside),
        }
        for model in models:
            size = choose_size(model, A_fold[~test], B_fold[~test], quick)
            sizes[model].append(size)
            for condition, (Xa, Xb, train, held_out) in pairs.items():
                prediction = fit_predict(model, size, Xa[train], Xb[train], Xa[held_out])
                totals[model, condition] += squared_errors(prediction, Xb[train], Xb[held_out])
    return [{"recording": recording["name"], "mouse": recording["mouse"], "model": m,
             "condition": c, "trials": n, "n_SCdg": A.shape[1], "n_SCiw": B.shape[1],
             "variance_explained": 1 - error / baseline, "sizes": sizes[m]}
            for (m, c), (error, baseline) in totals.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache", default="data", help="folder for downloads (about 6 GB)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--only", help="run recordings whose name contains this text")
    parser.add_argument("--remove-task", action="store_true",
                        help="first subtract responses explained by stimulus, choice, reward, "
                             "block, and movement time")
    parser.add_argument("--min-gap-um", type=float, default=0,
                        help="drop SCdg neurons closer than this to any SCiw neuron")
    parser.add_argument("--min-label", type=float, default=0.0,
                        help="minimum IBL quality label (1 keeps only fully passing neurons)")
    parser.add_argument("--models", nargs="+", default=list(SIZES), choices=list(SIZES))
    parser.add_argument("--quick", action="store_true",
                        help="use one fixed model size instead of choosing it by validation")
    parser.add_argument("--out", default="results/model_comparison.csv")
    args = parser.parse_args()

    options = {"remove_task": args.remove_task, "min_gap_um": args.min_gap_um,
               "min_label": args.min_label, "models": args.models, "quick": args.quick}
    recordings = [r for r in list_recordings() if int(r["trials_count"]) >= MIN_TRIALS
                  and (not args.only or args.only in r["name"])]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(score_recording, [(r, args.cache, options) for r in recordings]):
            rows += result
            if result:
                print(result[0]["recording"], {(r["model"], r["condition"]):
                      round(r["variance_explained"], 4) for r in result}, flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
