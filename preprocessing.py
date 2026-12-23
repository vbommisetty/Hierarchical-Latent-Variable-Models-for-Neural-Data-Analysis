"""Load IBL recordings, find task-sensitive clusters, and build inputs for PCCA."""

import numpy as np
from statsmodels.stats.multitest import multipletests

GOOD_LABEL = 0.5  # keep clusters that pass more than one of IBL's three quality metrics


# --------------------------------------------------------------------------- loading

def load_probe(pid, one, atlas):
    """Load good clusters, their spikes, and trials for one probe insertion."""
    from brainbox.io.one import SessionLoader, SpikeSortingLoader

    loader = SpikeSortingLoader(pid=pid, one=one, atlas=atlas)
    spikes, clusters, channels = loader.load_spike_sorting()
    clusters = loader.merge_clusters(spikes, clusters, channels)

    good = np.asarray(clusters["label"]) >= GOOD_LABEL
    clusters = {key: np.asarray(val)[good] for key, val in clusters.items()}
    keep = np.isin(spikes["clusters"], clusters["cluster_id"])
    spikes = {key: val[keep] for key, val in spikes.items()}

    eid, _ = one.pid2eid(pid)
    session = SessionLoader(eid=eid, one=one)
    session.load_trials()
    return {"name": pid, "spikes": spikes, "clusters": clusters,
            "trials": session.trials}


def region_cluster_ids(clusters, acronym):
    """IDs of the clusters located in one brain region."""
    in_region = np.asarray(clusters["acronym"]) == acronym
    return np.sort(np.asarray(clusters["cluster_id"])[in_region])


def find_shared_probe(one, regions, index=0):
    """Pick a probe that passes through every region, so trials line up across regions."""
    found = [
        {str(pid) for pid in one.search_insertions(atlas_acronym=region, query_type="remote")}
        for region in regions
    ]
    shared = sorted(set.intersection(*found))
    if not shared:
        raise ValueError(f"No probe insertion covers all of {regions}.")
    return shared[index]


# --------------------------------------------------------------------------- binning

def bin_events(probe, cluster_ids, event, pre_time=0.5, post_time=0.5, bin_size=0.05):
    """Bin spikes around an event.

    Returns firing rates in Hz with shape (trials, clusters, bins), the bin
    centers, and a mask of the trials kept. Trials with a missing event time
    are dropped.
    """
    from brainbox.singlecell import bin_spikes2D

    event_times = np.asarray(probe["trials"][f"{event}_times"], dtype=float)
    keep = ~np.isnan(event_times)
    spikes = probe["spikes"]
    mask = np.isin(spikes["clusters"], cluster_ids)
    counts, time_bins = bin_spikes2D(
        spikes["times"][mask], spikes["clusters"][mask], np.asarray(cluster_ids),
        event_times[keep], pre_time=pre_time, post_time=post_time, bin_size=bin_size,
    )
    return counts / bin_size, time_bins, keep


def stimulus_side(trials):
    """True where the stimulus was on the right, False where it was on the left."""
    return ~np.isnan(np.asarray(trials["contrastRight"], dtype=float))


# --------------------------------------------------------------------------- statistics

def permutation_test(rates, is_right, alpha=0.005, n_shuffles=500, rng=None):
    """Two-sided permutation test of right-minus-left firing rate in each time bin.

    `rates` has shape (trials, bins). Each shuffle permutes one vector of trial
    labels, so every trial stays in exactly one group, as in the real data. The
    p-values are corrected across bins with Benjamini-Hochberg.
    """
    rng = np.random.default_rng() if rng is None else rng
    rates = np.asarray(rates, dtype=float)
    is_right = np.asarray(is_right, dtype=bool)
    n_right, n_left = is_right.sum(), (~is_right).sum()
    if n_right == 0 or n_left == 0:
        raise ValueError("Need at least one trial on each side.")

    def difference(labels):
        right = labels @ rates / n_right
        left = (1 - labels) @ rates / n_left
        return right - left

    observed = difference(is_right.astype(float))
    shuffled = np.stack([rng.permutation(is_right) for _ in range(n_shuffles)]).astype(float)
    null = difference(shuffled)

    # The +1 terms count the observed labelling itself, so p is never exactly 0.
    exceed = np.sum(np.abs(null) >= np.abs(observed) - 1e-12, axis=0)
    p_values = (exceed + 1) / (n_shuffles + 1)
    reject = multipletests(p_values, alpha=alpha, method="fdr_bh")[0]
    return observed, null, reject


def find_sensitive_clusters(probe, region, event="stimOn", min_bins=5, max_clusters=30,
                            pre_time=0.5, post_time=0.5, bin_size=0.05, alpha=0.005,
                            n_shuffles=2000, seed=0):
    """Clusters in `region` whose firing separates left from right trials.

    A cluster counts as sensitive when more than `min_bins` time bins are
    significant. At most `max_clusters` are returned.
    """
    ids = region_cluster_ids(probe["clusters"], region)
    if len(ids) == 0:
        raise ValueError(f"No good clusters in {region} on probe {probe['name']}.")

    rates, _, keep = bin_events(probe, ids, event, pre_time, post_time, bin_size)
    is_right = stimulus_side(probe["trials"])[keep]
    rng = np.random.default_rng(seed)

    sensitive = []
    for i, cluster_id in enumerate(ids):
        _, _, reject = permutation_test(rates[:, i, :], is_right, alpha, n_shuffles, rng)
        if reject.sum() > min_bins:
            sensitive.append(cluster_id)
        if len(sensitive) == max_clusters:
            break
    return np.array(sensitive, dtype=int)


# --------------------------------------------------------------------------- PCCA inputs

def build_pcca_matrix(probe, cluster_ids, event="stimOn", pre_time=0.5, post_time=1.0,
                      bin_size=0.05):
    """Flatten binned activity to (trials, clusters * bins)."""
    rates, _, _ = bin_events(probe, cluster_ids, event, pre_time, post_time, bin_size)
    return rates.reshape(rates.shape[0], -1)


def sort_trials_condition(trials, condition="left-right"):
    """Return (trial_idx, dividers, colors, labels) for plotting trials by condition.

    'left-right' sorts by stimulus side, 'correct-incorrect' by feedback, and
    'all' keeps every trial in one block.
    """
    if condition == "left-right":
        is_right = stimulus_side(trials)
        blocks = [np.where(~is_right)[0], np.where(is_right)[0]]
        colors, labels = ["orange", "purple"], ["Left stimulus", "Right stimulus"]
    elif condition == "correct-incorrect":
        feedback = trials["feedbackType"].to_numpy()
        blocks = [np.where(feedback > 0)[0], np.where(feedback < 0)[0]]
        colors, labels = ["green", "red"], ["Correct", "Incorrect"]
    elif condition == "all":
        blocks = [np.arange(len(trials))]
        colors, labels = ["gray"], ["All trials"]
    else:
        raise ValueError(f"Unknown condition: {condition}")

    dividers = list(np.cumsum([len(block) for block in blocks])[:-1])
    return np.concatenate(blocks), dividers, colors, labels
