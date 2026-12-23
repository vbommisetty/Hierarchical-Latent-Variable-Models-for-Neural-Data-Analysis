"""Download IBL recordings straight from the public Brain-Wide Map bucket.

No account, password, or ONE setup is needed. `recordings.csv` lists the exact
files used, so a run always sees the same spike sorting.
"""

import csv
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import GOOD_LABEL

BUCKET = "https://ibl-brain-wide-map-public.s3.amazonaws.com/"
FILES = ("spike_times", "spike_clusters", "cluster_channels", "cluster_metrics",
         "channel_locations", "trials")
CHANNEL_SPACING_UM = 10  # Neuropixels 1.0: two sites per row, rows 20 um apart


def list_recordings(path=Path(__file__).with_name("recordings.csv")):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def find_recording(text):
    """The first listed recording whose name contains `text`."""
    for recording in list_recordings():
        if text in recording["name"]:
            return recording
    raise ValueError(f"No recording matching {text!r} in recordings.csv.")


def download(recording, cache="data"):
    """Fetch one recording's files, skipping any already in the cache."""
    folder = Path(cache) / recording["name"]
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in FILES:
        target = folder / (key + Path(recording[key]).suffix)
        if not target.exists():
            partial = target.with_suffix(".partial")
            urllib.request.urlretrieve(BUCKET + urllib.parse.quote(recording[key]), partial)
            partial.rename(target)
        paths[key] = target
    return paths


def load_recording(recording, cache="data"):
    """Return the same dictionary as `preprocessing.load_probe`, plus cluster depth."""
    from iblatlas.regions import BrainRegions

    paths = download(recording, cache)
    channels = np.load(paths["cluster_channels"])
    acronyms = BrainRegions().id2acronym(np.load(paths["channel_locations"]))[channels]
    metrics = pd.read_parquet(paths["cluster_metrics"])
    if "cluster_id" in metrics:
        metrics = metrics.set_index("cluster_id")
    ids = np.arange(len(channels))
    label = np.nan_to_num(metrics["label"].reindex(ids).to_numpy(dtype=float))
    good = label >= GOOD_LABEL

    times, clusters = np.load(paths["spike_times"]), np.load(paths["spike_clusters"])
    keep = good[clusters]
    trials = pd.read_parquet(paths["trials"])
    return {
        "name": recording["name"],
        "spikes": {"times": times[keep], "clusters": clusters[keep]},
        "clusters": {"cluster_id": ids[good], "acronym": acronyms[good], "label": label[good],
                     "depth_um": channels[good] * CHANNEL_SPACING_UM},
        "trials": trials,
    }
