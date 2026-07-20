from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .archive import (
    assemble_archive,
    discover_parts,
    extract_archive,
    inspect_archive,
    validate_archive,
    write_archive_report,
)
from .config import MAConfig, WorkspacePaths
from .dataset import build_dataset_index


EXPECTED_ARCHIVE = {
    "entries": 18249,
    "grading_images": 13673,
    "lesion_images": 757,
    "lesion_masks": 3028,
    "lesion_xml": 757,
}


def _config(args: argparse.Namespace) -> MAConfig:
    config = MAConfig.load(args.config)
    config.validate()
    return config


def _prepare(args: argparse.Namespace) -> dict[str, Any]:
    paths = WorkspacePaths.from_root(args.workspace)
    if args.index_only:
        return build_dataset_index(paths, strict=not args.relaxed_counts)
    parts = discover_parts(paths.root)
    inspection = inspect_archive(parts)
    if not args.relaxed_counts:
        for key, expected in EXPECTED_ARCHIVE.items():
            if inspection[key] != expected:
                raise ValueError(f"archive {key}={inspection[key]}, expected {expected}")
    archive = assemble_archive(parts, paths.assembled_archive)
    validation = validate_archive(archive, full_crc=args.full_crc)
    extract_archive(archive, paths.raw)
    # Persist expensive archive validation before indexing, so a later schema
    # issue cannot discard evidence that CRC/SHA validation completed.
    preliminary = {"inspection": inspection, "validation": validation, "index": "pending"}
    write_archive_report(paths.manifests / "archive_report.json", preliminary)
    index = build_dataset_index(paths, strict=not args.relaxed_counts)
    report = {"inspection": inspection, "validation": validation, "index": index}
    write_archive_report(paths.manifests / "archive_report.json", report)
    return report


def _analyze(args: argparse.Namespace) -> dict[str, Any]:
    from .analysis import run_analysis

    return run_analysis(
        WorkspacePaths.from_root(args.workspace),
        _config(args),
        donor_limit=args.donor_limit,
        target_limit=args.target_limit,
    )


def _synthesize(args: argparse.Namespace) -> dict[str, Any]:
    from .synthesis import run_synthesis

    return run_synthesis(
        WorkspacePaths.from_root(args.workspace),
        _config(args),
        count=args.count,
        seed=args.seed,
        run=args.run,
    )


def _ablate(args: argparse.Namespace) -> dict[str, Any]:
    from .ablation import run_ablations

    names = set(args.variants.split(",")) if args.variants else None
    return run_ablations(
        WorkspacePaths.from_root(args.workspace),
        _config(args),
        count=args.count,
        seed=args.seed,
        names=names,
        run=args.run,
    )


def _evaluate(args: argparse.Namespace) -> dict[str, Any]:
    from .evaluation import (
        automated_evaluation,
        evaluate_expert_ratings,
        make_review_set,
        write_clinical_utility_protocol,
    )

    paths = WorkspacePaths.from_root(args.workspace)
    report: dict[str, Any] = {"automated": automated_evaluation(paths, args.run, args.seed)}
    if args.make_review:
        report["review"] = make_review_set(paths, args.run, args.review_count, args.seed)
    if args.ratings:
        report["expert"] = evaluate_expert_ratings(paths, args.run, args.ratings)
    report["clinical_utility_protocol"] = str(write_clinical_utility_protocol(paths, args.run))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dr-synthesis")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="validate, reconstruct, extract, and index DDR")
    prepare.add_argument("--workspace", type=Path, default=Path.cwd())
    prepare.add_argument("--full-crc", action="store_true", help="read every ZIP member and calculate SHA-256")
    prepare.add_argument("--index-only", action="store_true", help="index an already extracted dataset")
    prepare.add_argument("--relaxed-counts", action="store_true", help="allow non-DDR fixtures for development")
    prepare.set_defaults(handler=_prepare)

    analyze = subparsers.add_parser("analyze", help="build vessel maps and MA statistics")
    analyze.add_argument("--workspace", type=Path, default=Path.cwd())
    analyze.add_argument("--config", type=Path, default=Path("configs/ma.json"))
    analyze.add_argument("--donor-limit", type=int)
    analyze.add_argument("--target-limit", type=int)
    analyze.set_defaults(handler=_analyze)

    synthesize = subparsers.add_parser("synthesize", help="generate deterministic MA composites")
    synthesize.add_argument("--workspace", type=Path, default=Path.cwd())
    synthesize.add_argument("--config", type=Path, default=Path("configs/ma.json"))
    synthesize.add_argument("--count", type=int, default=100)
    synthesize.add_argument("--seed", type=int, default=20260720)
    synthesize.add_argument("--run", default="pilot")
    synthesize.set_defaults(handler=_synthesize)

    ablate = subparsers.add_parser("ablate", help="generate paired ablation variants")
    ablate.add_argument("--workspace", type=Path, default=Path.cwd())
    ablate.add_argument("--config", type=Path, default=Path("configs/ma.json"))
    ablate.add_argument("--count", type=int, default=100)
    ablate.add_argument("--seed", type=int, default=20260720)
    ablate.add_argument("--variants", help="comma-separated subset of ablation names")
    ablate.add_argument("--run", default="ablations", help="output directory name under outputs")
    ablate.set_defaults(handler=_ablate)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a synthesis run")
    evaluate.add_argument("--workspace", type=Path, default=Path.cwd())
    evaluate.add_argument("--run", default="pilot")
    evaluate.add_argument("--seed", type=int, default=20260720)
    evaluate.add_argument("--make-review", action="store_true")
    evaluate.add_argument("--review-count", type=int, default=100)
    evaluate.add_argument("--ratings", type=Path)
    evaluate.set_defaults(handler=_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    json.dump(result, sys.stdout, indent=2, sort_keys=True, default=str)
    sys.stdout.write("\n")
    return 0
