"""Run the full analysis on one IBL probe and save figures to results/."""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from eda import (get_diff_arrays_for_one_cluster, plot_cluster_all,
                 plot_difference_with_significance)
from ibl_public import find_recording, load_recording
from PCCA import PCCA
from preprocessing import (
    build_pcca_matrix,
    find_sensitive_clusters,
    find_shared_probe,
    load_probe,
)

REGIONS = ("SCdg", "SCiw")
DEFAULT_RECORDING = "KS022_2019-12-09_probe00"  # the 2025 paper's: probe 3675290c


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def evaluate_latent_dims(X1, X2, dims, n_pcs=50, n_iters=100, seed=0):
    """Held-out error of predicting region 2 from region 1, per latent dimension.

    PCA and PCCA are fitted on the training trials only. The baseline predicts
    the training mean, which is what a model with no shared structure would do.
    """
    A_train, A_test, B_train, B_test = train_test_split(X1, X2, test_size=0.25,
                                                        random_state=seed)
    n1 = min(n_pcs, *A_train.shape)
    n2 = min(n_pcs, *B_train.shape)
    pca1 = PCA(n1, svd_solver="full").fit(A_train)
    pca2 = PCA(n2, svd_solver="full").fit(B_train)
    A_train, A_test = pca1.transform(A_train), pca1.transform(A_test)
    B_train, B_test = pca2.transform(B_train), pca2.transform(B_test)

    errors = [
        rmse(PCCA(k, n_iters, seed=seed).fit(A_train, B_train).predict_second(A_test), B_test)
        for k in dims
    ]
    baseline = rmse(np.broadcast_to(B_train.mean(axis=0), B_test.shape), B_test)
    return errors, baseline


def load(args):
    """A listed recording from the public bucket, or any other probe through ONE."""
    if not args.pid:
        return load_recording(find_recording(args.recording), args.cache)
    from iblatlas.atlas import AllenAtlas
    from one.api import ONE

    # 'international' is the public password IBL publishes for this open server.
    one = ONE(base_url="https://openalyx.internationalbrainlab.org",
              password="international", silent=True)
    pid = find_shared_probe(one, REGIONS) if args.pid == "auto" else args.pid
    return load_probe(pid, one, AllenAtlas())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", default=DEFAULT_RECORDING,
                        help="name, or part of a name, from recordings.csv")
    parser.add_argument("--pid", help="any other IBL probe insertion ID, or 'auto' to search "
                                      "for one covering both regions (needs IBL's server)")
    parser.add_argument("--cache", default="data", help="folder for downloads")
    parser.add_argument("--event", default="stimOn",
                        choices=["stimOn", "firstMovement", "feedback"])
    parser.add_argument("--max-dims", type=int, default=14)
    args = parser.parse_args()
    os.makedirs("results", exist_ok=True)
    probe = load(args)

    sensitive = {}
    for region in REGIONS:
        sensitive[region] = find_sensitive_clusters(probe, region, args.event)
        print(f"{region}: {len(sensitive[region])} sensitive clusters")
        if len(sensitive[region]) == 0:
            raise SystemExit(f"No sensitive clusters in {region}. Try another probe or event.")

    example = int(sensitive[REGIONS[0]][0])
    obs, null, reject, bins = get_diff_arrays_for_one_cluster(probe, example, args.event,
                                                              post_time=1.0)
    plot_difference_with_significance(bins, obs, null, reject,
                                      title=f"{args.event} - Cluster {example}")
    plot_cluster_all(probe, example)

    X1, X2 = (build_pcca_matrix(probe, sensitive[region], args.event) for region in REGIONS)
    dims = range(1, args.max_dims + 1)
    errors, baseline = evaluate_latent_dims(X1, X2, dims)
    for k, error in zip(dims, errors):
        print(f"{k:2d} latent dimensions: held-out RMSE {error:.3f} "
              f"({1 - error / baseline:.1%} below baseline)")
    print(f"mean-only baseline: {baseline:.3f}")
    # Pair each SCdg trial with the SCiw trial 10 later. Only slow drift can still help.
    (wrong,), wrong_baseline = evaluate_latent_dims(X1[:-10], X2[10:], [args.max_dims])
    print(f"wrong-trial control: {1 - wrong / wrong_baseline:.1%} below baseline")

    plt.figure()
    plt.plot(dims, errors, marker="o", label=f"{REGIONS[0]} to {REGIONS[1]}")
    plt.axhline(baseline, linestyle="--", color="gray", label="Mean-only baseline")
    plt.xlabel("Number of latent components")
    plt.ylabel("Held-out RMSE")
    plt.title("PCCA cross-region prediction error")
    plt.legend()
    plt.savefig("results/pcca_heldout_rmse.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
