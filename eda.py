"""Exploratory plots for single clusters: permutation-test curves, PSTHs and rasters."""

import matplotlib.pyplot as plt
import numpy as np
from brainbox.singlecell import bin_spikes

from preprocessing import (
    bin_events,
    permutation_test,
    sort_trials_condition,
    stimulus_side,
)


def get_diff_arrays_for_one_cluster(probe, cluster_id, event="stimOn", pre_time=0.5,
                                    post_time=0.5, bin_size=0.05, alpha=0.005,
                                    n_shuffles=500, seed=0):
    """Permutation test of right-minus-left firing rate for one cluster.

    Returns the observed difference, the shuffled null distribution, a mask of
    significant time bins, and the bin centers.
    """
    rates, time_bins, keep = bin_events(
        probe, [cluster_id], event, pre_time=pre_time, post_time=post_time, bin_size=bin_size
    )
    is_right = stimulus_side(probe["trials"])[keep]
    obs_diff, null, reject = permutation_test(
        rates[:, 0, :], is_right, alpha=alpha, n_shuffles=n_shuffles,
        rng=np.random.default_rng(seed)
    )
    return obs_diff, null, reject, time_bins


def plot_difference_with_significance(time_bins,
                                      obs_diff,
                                      shuffled_diff,
                                      final_reject,
                                      title="Observed vs. Shuffled Differences"):
    """
    Plots the observed difference in firing rates over time (obs_diff),
    overlays the null distribution (shuffled_diff) as a shaded region,
    and highlights time bins deemed significant (final_reject).

    Parameters
    ----------
    time_bins : 1D array
        The time axis (bin centers), shape (n_bins,).
    obs_diff : 1D array
        Observed difference (Right - Left) per time bin, shape (n_bins,).
    shuffled_diff : 2D array
        Null distribution from shuffled trial labels, shape (n_shuffles, n_bins).
    final_reject : 1D boolean array
        Boolean mask of which bins are significant after corrections, shape (n_bins,).
    title : str
        Plot title.
    """

    # percentile boundaries
    lower_bound = np.percentile(shuffled_diff, 2.5, axis=0)
    upper_bound = np.percentile(shuffled_diff, 97.5, axis=0)

    plt.figure(figsize=(10, 5))

    # observed difference
    plt.plot(time_bins, obs_diff, label="Observed Difference")

    # horizontal line at zero
    plt.axhline(0, linestyle='--', label="Zero Reference")

    # null distribution
    plt.fill_between(time_bins,
                     lower_bound, upper_bound,
                     alpha=0.3, label="Null Distribution (95% CI)")

    # highlight time bins that are significant
    plt.fill_between(time_bins,
                     obs_diff,
                     where=final_reject,
                     interpolate=True,
                     alpha=0.3,
                     label="Significant Bins")

    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Difference in Firing Rate (Hz)")
    plt.legend()
    name = title.replace(" - ", "_").replace(" ", "_").lower()
    plt.savefig(f"results/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_raster_psth(axs, spike_times, event_times, trial_idx, dividers, colors, labels,
                     pre_time=0.5, post_time=1.0, raster_bin=0.01, psth_bin=0.02):
    """
    Given a 2-element array of Axes: axs[0] = PSTH, axs[1] = Raster,
    plots a PSTH + raster for a single event type.
    - spike_times: 1D array of spike times for this cluster (good cluster)
    - event_times: array of times to align to (e.g. stimOn_times)
    - trial_idx, dividers, colors, labels: from sort_trials_condition
    - pre_time, post_time: time window for binning
    - raster_bin, psth_bin: bin sizes for raster and PSTH
    """
    # Drop trials with no event time, block by block so the dividers stay aligned.
    has_event = ~np.isnan(event_times)
    blocks = [block[has_event[block]] for block in np.split(np.asarray(trial_idx), dividers)]
    trial_idx = np.concatenate(blocks)
    dividers = list(np.cumsum([len(block) for block in blocks])[:-1])

    # Reorder events by condition, so row i of the raster is trial_idx[i].
    event_times = event_times[trial_idx]
    trial_idx = np.arange(len(trial_idx))

    raster, t_raster = bin_spikes(
        spike_times, event_times, pre_time=pre_time, post_time=post_time,
        bin_size=raster_bin
    )

    # build PSTH matrix
    psth, t_psth = bin_spikes(
        spike_times, event_times, pre_time=pre_time, post_time=post_time,
        bin_size=psth_bin
    )
    # convert counts to rates
    psth = psth / psth_bin

    dividers = [0] + dividers + [len(trial_idx)]

    # ========== PSTH ==========
    for block_i in range(len(dividers) - 1):
        block_start = dividers[block_i]
        block_end = dividers[block_i + 1]
        block_ids = trial_idx[block_start:block_end]
        if len(block_ids) == 0:
            continue
        color_i = colors[block_i] if block_i < len(colors) else '0.5'
        label_i = labels[block_i] if block_i < len(labels) else f"Block {block_i}"

        mean_rate = np.nanmean(psth[block_ids, :], axis=0)
        sem_rate = np.nanstd(psth[block_ids, :], axis=0) / np.sqrt(len(block_ids))

        axs[0].fill_between(t_psth, mean_rate - sem_rate, mean_rate + sem_rate,
                            color=color_i, alpha=0.3)
        axs[0].plot(t_psth, mean_rate, color=color_i, label=label_i)

    axs[0].axvline(0, linestyle='--', color='k')
    axs[0].set_ylabel("Firing Rate (Hz)")
    axs[0].legend(loc='best')

    # ========== RASTER ==========
    raster_sorted = raster[trial_idx, :]
    axs[1].imshow(raster_sorted, cmap='binary', origin='lower',
                  extent=[-pre_time, post_time, 0, len(trial_idx)],
                  aspect='auto')
    axs[1].axvline(0, linestyle='--', color='k')
    axs[1].set_ylabel("Trials (sorted)")

    width = 0.1
    for block_i in range(len(dividers) - 1):
        block_start = dividers[block_i]
        block_end = dividers[block_i + 1]
        color_i = colors[block_i] if block_i < len(colors) else '0.5'
        axs[1].fill_between(
            [post_time, post_time + width],
            [block_end, block_end], [block_start, block_start],
            color=color_i, alpha=0.5
        )

    axs[1].set_xlim([-pre_time, post_time + width])


def plot_cluster_all(probe, cluster_id):
    """Save three figures for one cluster: left/right, correct/incorrect, and all trials.

    Each figure has a row for stimulus onset, first movement and feedback, with
    the average firing rate beside a raster of every trial.
    """
    if cluster_id not in probe["clusters"]["cluster_id"]:
        raise ValueError(f"Cluster {cluster_id} is not a good cluster in {probe['name']}.")
    spikes, trials = probe["spikes"], probe["trials"]
    spike_times = spikes["times"][spikes["clusters"] == cluster_id]
    region = probe["clusters"]["acronym"][probe["clusters"]["cluster_id"] == cluster_id][0]
    events = {"stimOn_times": "Stimulus onset", "firstMovement_times": "First movement",
              "feedback_times": "Feedback"}

    for condition, title in (("left-right", "left or right stimulus"),
                             ("correct-incorrect", "correct or incorrect choice"),
                             ("all", "all trials")):
        fig, axs = plt.subplots(nrows=3, ncols=2, figsize=(10, 12))
        fig.suptitle(f"Cluster {cluster_id} ({region}): {title}", fontsize=16)
        trial_idx, dividers, colors, labels = sort_trials_condition(trials, condition)
        for row, (event, name) in zip(axs, events.items()):
            plot_raster_psth(row, spike_times, trials[event].to_numpy(), trial_idx,
                             dividers, colors, labels)
            row[0].set_title(name)
        for ax in axs[-1]:
            ax.set_xlabel("Time from event (s)")
        plt.tight_layout()
        plt.savefig(f"results/cluster_{cluster_id}_{condition}.png", dpi=150, bbox_inches="tight")
        plt.close()
