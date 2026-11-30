"""Downloading and indexing the BIDS dataset.

Layout of ds006921 (checked against the OpenNeuro mirror):
    sub-<N>/ses-<N>/eeg/sub-<N>_ses-<N>_task-<EYESCLOSED|EYESOPEN>_run-<N>_eeg.set
    participants.tsv with 0/1 columns ``Amputee`` and ``Pain``.
Subject IDs are not zero-padded (sub-2, sub-10, ...), so they stay strings.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .config import BIDS_ROOT, DATASET_ID, DATASET_TAG

_FNAME = re.compile(
    r"sub-(?P<subject>[^_]+)_ses-(?P<session>[^_]+)_task-(?P<task>[^_]+)"
    r"(?:_run-(?P<run>[^_]+))?_eeg\.set$"
)


def download(
    root: Path = BIDS_ROOT, subjects: list[str] | None = None, jobs: int = 5
) -> None:
    """Download the dataset (or only some subjects) from OpenNeuro.

    ``jobs`` is the number of files fetched at once. Files already on disk
    are skipped, so an interrupted download can simply be rerun.
    """
    import openneuro

    include = None
    if subjects:
        include = ["participants.tsv", "participants.json", "phenotype"]
        include += [f"sub-{s}" for s in subjects]
    root.mkdir(parents=True, exist_ok=True)
    openneuro.download(
        dataset=DATASET_ID,
        tag=DATASET_TAG,
        target_dir=root,
        include=include,
        max_concurrent_downloads=jobs,
    )


def load_participants(root: Path = BIDS_ROOT) -> pd.DataFrame:
    """Return participants.tsv indexed by subject label, with int Amputee/Pain."""
    df = pd.read_csv(root / "participants.tsv", sep="\t", na_values=["n/a"])
    df["subject"] = df["participant_id"].str.replace("sub-", "", regex=False)
    df[["Amputee", "Pain"]] = df[["Amputee", "Pain"]].astype(int)
    return df.set_index("subject")


def list_recordings(root: Path = BIDS_ROOT) -> pd.DataFrame:
    """One row per EEG recording found on disk."""
    rows = []
    for path in sorted(root.glob("sub-*/ses-*/eeg/*_eeg.set")):
        m = _FNAME.search(path.name)
        if m:
            rows.append({**m.groupdict(), "path": path})
    return pd.DataFrame(rows, columns=["subject", "session", "task", "run", "path"])


def read_recording(rec: pd.Series | dict, root: Path = BIDS_ROOT):
    """Load one recording as an MNE Raw object (electrode positions included)."""
    from mne_bids import BIDSPath, read_raw_bids

    bids_path = BIDSPath(
        subject=rec["subject"],
        session=rec["session"],
        task=rec["task"],
        run=rec["run"],
        datatype="eeg",
        suffix="eeg",
        extension=".set",
        root=root,
    )
    return read_raw_bids(bids_path, verbose="ERROR")
