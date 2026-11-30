"""Command line entry point: ``plp <download|features|run|plot>``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .config import BIDS_ROOT, FEATURES_PATH, RESULTS_DIR, PreprocConfig

log = logging.getLogger("plp")


def _cmd_download(args: argparse.Namespace) -> None:
    from .data import download

    download(args.root, args.subjects)


def _cmd_features(args: argparse.Namespace) -> None:
    from .data import list_recordings, read_recording
    from .features import extract_features
    from .preprocess import channel_regions, preprocess_raw

    cfg = PreprocConfig(ica=not args.no_ica)
    recordings = list_recordings(args.root)
    if args.subjects:
        recordings = recordings[recordings["subject"].isin(args.subjects)]
    if recordings.empty:
        raise SystemExit(f"No recordings found under {args.root}. Run `plp download` first.")
    tables = []
    for i, rec in enumerate(recordings.to_dict("records"), start=1):
        tag = f"sub-{rec['subject']} ses-{rec['session']} {rec['task']} run-{rec['run']}"
        log.info("[%d/%d] %s", i, len(recordings), tag)
        try:
            epochs = preprocess_raw(read_recording(rec, args.root), cfg)
            if len(epochs) == 0:
                log.warning("  no clean epochs left, skipping")
                continue
            table = extract_features(
                epochs.get_data(copy=False),
                epochs.info["sfreq"],
                channel_regions(epochs.info),
                level=args.level,
            )
        except Exception:
            log.exception("  failed, skipping")
            continue
        for col in ("run", "task", "session", "subject"):
            table.insert(0, col, rec[col])
        tables.append(table)
    if not tables:
        raise SystemExit("No recording could be processed.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(args.out, index=False)
    log.info("Wrote %s (%d of %d recordings)", args.out, len(tables), len(recordings))


def _load_tables(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .data import load_participants

    features = pd.read_csv(args.features, dtype={"subject": str})
    return features, load_participants(args.root)


def _cmd_run(args: argparse.Namespace) -> None:
    from .evaluate import run_experiment
    from .models import MODEL_NAMES, torch_available
    from .plots import plot_model_comparison, plot_roc

    models = args.models or MODEL_NAMES
    if "mlp" in models and not torch_available():
        log.warning('PyTorch not installed; skipping "mlp" (pip install -e ".[nn]")')
        models = [m for m in models if m != "mlp"]
    features, participants = _load_tables(args)
    summary, predictions = run_experiment(
        features,
        participants,
        task=args.task,
        models=models,
        condition=args.condition,
        pca=args.pca,
        tune=not args.no_tune,
        n_permutations=args.permutations,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.task}_{args.condition}" + (f"_pca{args.pca}" if args.pca else "")
    summary.to_csv(args.out / f"{stem}_summary.csv", index=False)
    predictions.to_csv(args.out / f"{stem}_predictions.csv", index=False)
    plot_model_comparison(summary, args.out / f"{stem}_models.png")
    plot_roc(predictions, args.out / f"{stem}_roc.png")
    print(summary.to_string(index=False, float_format="%.3f"))


def _cmd_plot(args: argparse.Namespace) -> None:
    from .plots import plot_region_maps

    features, participants = _load_tables(args)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_region_maps(features, participants, args.out / "region_band_power.png")
    log.info("Wrote %s", args.out / "region_band_power.png")


def build_parser() -> argparse.ArgumentParser:
    from .evaluate import TASKS
    from .models import MODEL_NAMES

    parser = argparse.ArgumentParser(prog="plp", description=__doc__)
    parser.add_argument("--root", type=Path, default=BIDS_ROOT, help="BIDS dataset folder")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download ds006921 from OpenNeuro")
    p.add_argument("--subjects", nargs="+", help="only these subject labels, e.g. 10 15")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("features", help="preprocess recordings and build the feature table")
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--level", choices=["recording", "epoch"], default="recording")
    p.add_argument("--no-ica", action="store_true", help="skip ICA (much faster)")
    p.add_argument("--out", type=Path, default=FEATURES_PATH)
    p.set_defaults(func=_cmd_features)

    p = sub.add_parser("run", help="leave-one-subject-out evaluation of the models")
    p.add_argument("--task", choices=list(TASKS), default="plp_vs_noplp")
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES)
    p.add_argument("--condition", choices=["both", "EYESCLOSED", "EYESOPEN"], default="both")
    p.add_argument("--pca", type=int, help="number of PCA components (default: no PCA)")
    p.add_argument("--no-tune", action="store_true", help="use default hyperparameters")
    p.add_argument("--permutations", type=int, default=0, help="e.g. 200 for a p-value")
    p.add_argument("--features", type=Path, default=FEATURES_PATH)
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.set_defaults(func=_cmd_run)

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
