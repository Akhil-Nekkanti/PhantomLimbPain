"""Command line entry point: ``plp <download|preprocess|features|run|plot>``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .config import (
    BIDS_ROOT,
    EPOCHS_DIR,
    FEATURES_PATH,
    MIN_EPOCHS,
    RESULTS_DIR,
    PreprocConfig,
)

log = logging.getLogger("plp")


def _cmd_download(args: argparse.Namespace) -> None:
    from .data import download

    download(args.root, args.subjects, jobs=args.jobs)


def _tag(rec: dict) -> str:
    return f"sub-{rec['subject']} ses-{rec['session']} {rec['task']} run-{rec['run']}"


def _preprocess_recording(rec: dict, root: Path, out_dir: Path, cfg: PreprocConfig, force: bool):
    """Clean one recording and cache its epochs. Returns (rec, message)."""
    from .data import read_recording
    from .preprocess import cache_path, cached_with, preprocess_raw, save_epochs

    path = cache_path(out_dir, rec)
    # A cached file made with other settings (e.g. --no-ica) is redone, not reused.
    if not force and cached_with(path, cfg):
        return rec, "already cached"
    path.unlink(missing_ok=True)
    try:
        raw = read_recording(rec, root)
        n_raw = len(raw.copy().pick("eeg", exclude=[]).ch_names)
        epochs = preprocess_raw(raw, cfg)
        n_epochs, n_kept = len(epochs), len(epochs.ch_names)
        if n_epochs == 0:
            return rec, "no clean epochs left, skipping"
        if n_kept < cfg.min_channel_frac * n_raw:
            return rec, f"only {n_kept} of {n_raw} channels clean, skipping"
        save_epochs(path, epochs, n_raw, cfg)
    except Exception as err:
        return rec, f"failed: {type(err).__name__}: {err}"
    return rec, f"{n_epochs} epochs, {n_kept} of {n_raw} channels"


def _cmd_preprocess(args: argparse.Namespace) -> None:
    from joblib import Parallel, delayed

    from .data import list_recordings

    cfg = PreprocConfig(ica=not args.no_ica)
    recordings = list_recordings(args.root)
    if args.subjects:
        recordings = recordings[recordings["subject"].isin(args.subjects)]
    if recordings.empty:
        raise SystemExit(f"No recordings found under {args.root}. Run `plp download` first.")
    args.out.mkdir(parents=True, exist_ok=True)
    log.info("Preprocessing %d recordings with %d worker(s)", len(recordings), args.jobs)
    # One recording needs roughly 3 GB of RAM while it is being filtered.
    results = Parallel(n_jobs=args.jobs, return_as="generator")(
        delayed(_preprocess_recording)(rec, args.root, args.out, cfg, args.force)
        for rec in recordings.to_dict("records")
    )
    for i, (rec, message) in enumerate(results, start=1):
        log.info("[%d/%d] %s: %s", i, len(recordings), _tag(rec), message)
    log.info("Cached epochs are in %s", args.out)


def _cmd_features(args: argparse.Namespace) -> None:
    from .features import extract_features
    from .preprocess import load_epochs

    paths = sorted(args.epochs.glob("*.npz"))
    if args.subjects:
        wanted = {f"sub-{s}" for s in args.subjects}
        paths = [p for p in paths if p.name.split("_")[0] in wanted]
    if not paths:
        raise SystemExit(f"No cached epochs in {args.epochs}. Run `plp preprocess` first.")
    tables = []
    for path in paths:
        cached = load_epochs(path)
        if len(cached["data"]) < MIN_EPOCHS:
            log.info("Leaving out %s: only %d clean epochs", path.stem, len(cached["data"]))
            continue
        table = extract_features(
            cached["data"],
            cached["sfreq"],
            cached["regions"],
            level=args.level,
            positions=cached["positions"],
        )
        meta = {
            "n_epochs": len(cached["data"]),
            "n_channels": cached["data"].shape[1],
            "n_channels_raw": cached["n_channels_raw"],
        }
        for col, value in meta.items():
            table.insert(0, col, value)
        for col in ("run", "task", "session", "subject"):
            table.insert(0, col, cached[col])
        tables.append(table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(args.out, index=False)
    log.info("Wrote %s (%d recordings)", args.out, len(tables))


def _load_tables(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .data import load_participants

    features = pd.read_csv(args.features, dtype={"subject": str})
    return features, load_participants(args.root)


def _models(args: argparse.Namespace) -> list[str]:
    from .models import MODEL_NAMES, torch_available

    models = args.models or MODEL_NAMES
    if "mlp" in models and not torch_available():
        log.warning('PyTorch not installed; skipping "mlp" (pip install -e ".[nn]")')
        models = [m for m in models if m != "mlp"]
    return models


def _dataset_kwargs(args: argparse.Namespace) -> dict:
    """The options that decide which rows and columns go into an experiment."""
    return {
        "task": args.task,
        "condition": args.condition,
        "average_subjects": args.average_subjects,
        "cap": args.cap,
        "max_rows_per_subject": args.max_rows_per_subject,
    }


def _stem(args: argparse.Namespace) -> str:
    stem = f"{args.task}_{args.condition}"
    stem += f"_{'-'.join(args.feature_sets)}" if getattr(args, "feature_sets", None) else ""
    stem += f"_pca{args.pca}" if getattr(args, "pca", None) else ""
    stem += "_subjavg" if args.average_subjects else ""
    stem += f"_cap{args.cap}" if args.cap != "all" else ""
    stem += f"_max{args.max_rows_per_subject}" if args.max_rows_per_subject else ""
    # Everything that changes the numbers goes into the name, so runs with
    # different settings never overwrite each other.
    stem += "_notune" if getattr(args, "no_tune", False) else ""
    stem += f"_{'-'.join(args.models)}" if getattr(args, "models", None) else ""
    stem += f"_perm{args.permutations}" if getattr(args, "permutations", 0) else ""
    stem += f"_{args.features.stem}" if args.features != FEATURES_PATH else ""
    return stem


def _cmd_run(args: argparse.Namespace) -> None:
    from .evaluate import run_experiment
    from .plots import plot_model_comparison, plot_roc

    features, participants = _load_tables(args)
    summary, predictions = run_experiment(
        features,
        participants,
        models=_models(args),
        pca=args.pca,
        tune=not args.no_tune,
        n_permutations=args.permutations,
        feature_sets=args.feature_sets,
        n_jobs=args.jobs,
        **_dataset_kwargs(args),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    stem = _stem(args)
    summary.to_csv(args.out / f"{stem}_summary.csv", index=False)
    predictions.to_csv(args.out / f"{stem}_predictions.csv", index=False)
    plot_model_comparison(summary, args.out / f"{stem}_models.png")
    plot_roc(predictions, args.out / f"{stem}_roc.png")
    print(summary.to_string(index=False, float_format="%.3f"))


def _cmd_compare(args: argparse.Namespace) -> None:
    """Every feature set (and all of them together), with and without PCA."""
    from joblib import Parallel, delayed

    from .evaluate import run_experiment
    from .features import FEATURE_SETS, feature_set
    from .plots import plot_feature_comparison

    features, participants = _load_tables(args)
    present = {feature_set(c) for c in features.columns}
    combos = [[s] for s in FEATURE_SETS if s in present]
    combos.append([s for s in FEATURE_SETS if s in present])
    grid = [(combo, pca) for combo in combos for pca in (None, args.pca)]
    models = _models(args)
    results = Parallel(n_jobs=args.jobs)(
        delayed(run_experiment)(
            features,
            participants,
            models=models,
            pca=pca,
            tune=not args.no_tune,
            feature_sets=combo,
            **_dataset_kwargs(args),
        )
        for combo, pca in grid
    )
    summary = pd.concat([s for s, _ in results], ignore_index=True)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"compare_{_stem(args)}"
    summary.to_csv(args.out / f"{stem}.csv", index=False)
    plot_feature_comparison(summary, args.out / f"{stem}.png")
    cols = ["features", "n_features", "pca", "model", "balanced_accuracy", "roc_auc"]
    print(summary[cols].to_string(index=False, float_format="%.3f"))


def _cmd_importance(args: argparse.Namespace) -> None:
    from .evaluate import build_dataset, feature_report
    from .plots import plot_feature_report

    features, participants = _load_tables(args)
    args.average_subjects = True  # group tests need independent rows: one per subject
    kwargs = _dataset_kwargs(args)
    X, y, _, names = build_dataset(
        features, participants, feature_sets=args.feature_sets, **kwargs
    )
    report = feature_report(X, y, names)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"importance_{_stem(args)}"
    report.to_csv(args.out / f"{stem}.csv", index=False)
    plot_feature_report(report, args.out / f"{stem}.png", title=args.task)
    print(report.head(15).to_string(index=False, float_format="%.3f"))
    print(f"\n{(report['q_value'] < 0.05).sum()} of {len(report)} features have q < 0.05")


def _cmd_plot(args: argparse.Namespace) -> None:
    from .plots import plot_region_maps

    features, participants = _load_tables(args)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_region_maps(features, participants, args.out / "region_band_power.png")
    log.info("Wrote %s", args.out / "region_band_power.png")


def build_parser() -> argparse.ArgumentParser:
    from .evaluate import TASKS
    from .features import FEATURE_SETS
    from .models import MODEL_NAMES

    parser =argparse.ArgumentParser(prog="plp", description=__doc__)
    parser.add_argument("--root", type=Path, default=BIDS_ROOT, help="BIDS dataset folder")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download ds006921 from OpenNeuro")
    p.add_argument("--subjects", nargs="+", help="only these subject labels, e.g. 10 15")
    p.add_argument("--jobs", type=int, default=5, help="files downloaded at once")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("preprocess", help="clean the recordings and cache 2 s epochs (slow)")
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--no-ica", action="store_true", help="skip ICA (much faster)")
    p.add_argument("--jobs", type=int, default=1, help="recordings processed in parallel")
    p.add_argument("--force", action="store_true", help="redo recordings already cached")
    p.add_argument("--out", type=Path, default=EPOCHS_DIR)
    p.set_defaults(func=_cmd_preprocess)

    p = sub.add_parser("features", help="build the feature table from cached epochs (fast)")
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--level", choices=["recording", "epoch"], default="recording")
    p.add_argument("--epochs", type=Path, default=EPOCHS_DIR)
    p.add_argument("--out", type=Path, default=FEATURES_PATH)
    p.set_defaults(func=_cmd_features)

    def add_dataset_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--task", choices=list(TASKS), default="plp_vs_noplp")
        p.add_argument(
            "--condition", choices=["both", "EYESCLOSED", "EYESOPEN"], default="both"
        )
        p.add_argument(
            "--average-subjects",
            action="store_true",
            help="one row per subject (mean of their rows) instead of one per recording",
        )
        p.add_argument(
            "--cap",
            choices=["all", "64", "128"],
            default="all",
            help="use only recordings from one cap type (128 = check for a cap shortcut)",
        )
        p.add_argument(
            "--max-rows-per-subject",
            type=int,
            help="randomly keep at most this many rows per subject",
        )
        p.add_argument("--features", type=Path, default=FEATURES_PATH)
        p.add_argument("--out", type=Path, default=RESULTS_DIR)

    p = sub.add_parser("run", help="leave-one-subject-out evaluation of the models")
    add_dataset_args(p)
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES)
    p.add_argument("--feature-sets", nargs="+", choices=FEATURE_SETS, help="default: all")
    p.add_argument("--pca", type=int, help="number of PCA components (default: no PCA)")
    p.add_argument("--no-tune", action="store_true", help="use default hyperparameters")
    p.add_argument(
        "--permutations",
        type=int,
        default=0,
        help="e.g. 200: p-values and the shuffled-label score range (slow with tuning)",
    )
    p.add_argument("--jobs", type=int, default=1, help="permutations run in parallel")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("compare", help="compare feature sets, with and without PCA")
    add_dataset_args(p)
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES)
    p.add_argument("--pca", type=int, default=5, help="PCA size for the reduced variant")
    p.add_argument("--no-tune", action="store_true", help="use default hyperparameters")
    p.add_argument("--jobs", type=int, default=1, help="configurations run in parallel")
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("importance", help="per-feature group differences and model weights")
    add_dataset_args(p)
    p.add_argument("--feature-sets", nargs="+", choices=FEATURE_SETS, help="default: all")
    p.set_defaults(func=_cmd_importance)

    p = sub.add_parser("plot", help="region-level band power maps per group")
    p.add_argument("--features", type=Path, default=FEATURES_PATH)
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.set_defaults(func=_cmd_plot)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
