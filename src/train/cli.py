"""Command line for training: ``python -m src.train <command>``.

Commands:
    train     start a run: ``train --config configs/mlp_baseline.json [--flag value ...]``;
              every TrainConfig field is a flag (``--batch-size 8``, ``--no-amp``)
    resume    continue an interrupted run: ``resume runs/mlp_baseline [--steps N]``
    evaluate  full-field metrics of a run's checkpoint on a split part:
              ``evaluate runs/mlp_baseline --part test [--checkpoint best]``; with
              ``--rotations n [--reflections]`` also under n random rotations, with
              the equivariance error. Pair runs (pair_linearno): one step from
              ``--sources`` (default: the run's pair_eval_sources) to every
              ``--snapshot-stride``-th snapshot, or ``--rollout k``: autoregressive
              in steps of k snapshots; both also score persistence
    analyze   diagnostics of one or two runs on whole validation cases (error by
              temporal frequency, region and scale, slices, geometry
              descriptors): ``analyze runs/a [runs/b] --out analysis/a_vs_b``
    plot-analysis
              figures of an analyze output: ``plot-analysis analysis/a_vs_b``
              (needs matplotlib)
    wss       wall shear stress derived from the predicted velocity, against the
              solver's (needs `aneug wss`), with the metrics of the published WSS
              surrogates: ``wss runs/a [runs/b ...] --part val``; ``--floor-only``
              scores only the post-processing on the CFD velocity (CPU, no model)

Exit status: 0 when done, 75 when the run was interrupted (SIGTERM, Ctrl-C)
and can be resumed, 1 on errors.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

from .config import TrainConfig

EXIT_INTERRUPTED = 75
log = logging.getLogger("aneug.train")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.train", description=__doc__.split("\n")[0])
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("train", help="start a new run")
    s.add_argument("--config", help="JSON file with TrainConfig fields (flags override it)")
    TrainConfig.add_arguments(s)

    s = sub.add_parser("resume", help="continue an interrupted run from its last.pt")
    s.add_argument("run_dir")
    s.add_argument("--steps", type=int, help="new total number of steps")

    s = sub.add_parser("evaluate", help="full-field metrics of a checkpoint")
    s.add_argument("run_dir")
    s.add_argument("--checkpoint", default="best", help="best or last (default best)")
    s.add_argument("--part", default="test", choices=["train", "val", "test"])
    s.add_argument("--snapshot-stride", type=int, default=1, help="every n-th snapshot (default: all)")
    s.add_argument("--max-cases", type=int, help="only the first n cases of the part")
    s.add_argument("--data-root", help="processed_data (default: the one the run trained on)")
    s.add_argument("--device", default="auto")
    s.add_argument("--num-workers", type=int, default=4)
    s.add_argument("--chunk", type=int, help="points per chunk (default: the run's eval_chunk)")
    s.add_argument("--rotations", type=int, default=0,
                   help="also predict every field under this many random rotations: accuracy in the rotated "
                        "frames and the equivariance error (default 0: no)")
    s.add_argument("--rotation-seed", type=int, default=0, help="seed of the random rotations (default 0)")
    s.add_argument("--reflections", action="store_true", help="half of the rotations also mirror the geometry")
    s.add_argument("--max-angle", type=float, default=180.0,
                   help="largest rotation angle in degrees (default 180: uniform over all rotations)")
    s.add_argument("--sources", type=_snapshot_list,
                   help="pair runs: source snapshots, comma-separated (default: the run's pair_eval_sources)")
    s.add_argument("--rollout", type=int, default=0, metavar="K",
                   help="pair runs: autoregressive rollout from each source in steps of K snapshots "
                        "(default 0: one step from the true source)")

    s = sub.add_parser("analyze", help="error diagnostics of one or two runs on whole validation cases")
    s.add_argument("run_dirs", nargs="+", help="one or two run directories (the first picks the cases)")
    s.add_argument("--out", help="output directory (default: analysis/<run1>[_vs_<run2>])")
    s.add_argument("--cases", nargs="+", help="case ids (default: --num-cases picked from eval_val_best.csv)")
    s.add_argument("--num-cases", type=int, default=15)
    s.add_argument("--snapshot-stride", type=int, default=2,
                   help="predict every n-th snapshot, evenly over the cycle (default 2: 40 of 80)")
    s.add_argument("--checkpoint", default="best")
    s.add_argument("--descriptors-only", action="store_true",
                   help="only the geometry descriptors and their correlations (no predictions, CPU)")
    s.add_argument("--data-root", help="processed_data (default: the one the first run trained on)")
    s.add_argument("--device", default="auto")
    s.add_argument("--num-workers", type=int, default=4)
    s.add_argument("--chunk", type=int, help="points per chunk (default: each run's eval_chunk)")
    s.add_argument("--pair-source", type=int,
                   help="pair runs: predict every snapshot from the CFD field at this snapshot (default: the "
                        "run's first pair_eval_source); that snapshot itself is the given field")

    s = sub.add_parser("plot-analysis", help="figures of an analyze output directory (needs matplotlib)")
    s.add_argument("out_dir")

    s = sub.add_parser("wss", help="WSS from the predicted velocity vs the solver's WSS (literature metrics)")
    s.add_argument("run_dirs", nargs="+", help="run directories (the first gives the split and data root)")
    s.add_argument("--out", help="output directory (default: analysis/wss_<part>_<run names>)")
    s.add_argument("--part", default="val", choices=["train", "val", "test"])
    s.add_argument("--checkpoint", default="best")
    s.add_argument("--snapshot-stride", type=int, default=4,
                   help="every n-th snapshot, evenly over the cycle (default 4: 20 of 80; one run on the 63 "
                        "validation cases takes about 15 min on an A100)")
    s.add_argument("--cases", nargs="+", help="case ids (default: every case of --part)")
    s.add_argument("--max-cases", type=int, help="only the first n cases")
    s.add_argument("--k", type=int, default=32, help="volume points per wall-gradient stencil (default 32)")
    s.add_argument("--newtonian", type=float, metavar="MU",
                   help="constant viscosity in Pa s instead of the Carreau law of the CFD")
    s.add_argument("--floor-only", action="store_true",
                   help="only the CFD velocity's WSS vs the solver's (checks the post-processing; no model)")
    s.add_argument("--data-root", help="processed_data (default: the one the first run trained on)")
    s.add_argument("--device", default="auto")
    s.add_argument("--num-workers", type=int, default=4)
    s.add_argument("--chunk", type=int, help="points per chunk (default: each run's eval_chunk)")
    s.add_argument("--pair-source", type=int,
                   help="pair runs: predict every snapshot from the CFD field at this snapshot (default: the "
                        "run's first pair_eval_source); that snapshot itself is the given field")
    return p


def _snapshot_list(text: str) -> List[int]:
    try:
        return [int(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated snapshot indices, not {text!r}")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    from . import trainer  # imports torch

    try:
        if args.command == "train":
            base = json.loads(Path(args.config).read_text()) if args.config else {}
            result = trainer.train(TrainConfig.from_namespace(args, base))
        elif args.command == "resume":
            result = trainer.resume(Path(args.run_dir), steps=args.steps)
        elif args.command == "analyze":
            from . import analysis

            runs = [Path(r) for r in args.run_dirs]
            out = Path(args.out) if args.out else Path("analysis") / "_vs_".join(r.name for r in runs)
            analysis.analyze(runs, out, cases=args.cases, num_cases=args.num_cases,
                             snapshot_stride=args.snapshot_stride, checkpoint=args.checkpoint, device=args.device,
                             num_workers=args.num_workers, chunk=args.chunk, data_root=args.data_root,
                             predictions=not args.descriptors_only, pair_source=args.pair_source)
            log.info("wrote %s; figures: python -m src.train plot-analysis %s", out, out)
            return 0
        elif args.command == "wss":
            from . import wss

            runs = [Path(r) for r in args.run_dirs]
            name = "floor" if args.floor_only else "_vs_".join(r.name for r in runs)
            out = Path(args.out) if args.out else Path("analysis") / f"wss_{args.part}_{name}"
            wss.evaluate_wss(runs, out, part=args.part, checkpoint=args.checkpoint,
                             snapshot_stride=args.snapshot_stride, cases=args.cases, max_cases=args.max_cases,
                             k=args.k, newtonian=args.newtonian, floor_only=args.floor_only, device=args.device,
                             num_workers=args.num_workers, chunk=args.chunk, data_root=args.data_root,
                             pair_source=args.pair_source)
            log.info("wrote %s", out)
            return 0
        elif args.command == "plot-analysis":
            try:
                from .plots import plot_analysis

                files = plot_analysis(Path(args.out_dir))
            except ImportError as exc:
                log.error("%s: plot-analysis needs matplotlib (pip install matplotlib)", exc)
                return 1
            for f in files:
                log.info("wrote %s", f)
            return 0
        else:
            trainer.evaluate_run(Path(args.run_dir), checkpoint=args.checkpoint, part=args.part,
                                 snapshot_stride=args.snapshot_stride, max_cases=args.max_cases,
                                 data_root=args.data_root, device=args.device, num_workers=args.num_workers,
                                 chunk=args.chunk, rotations=args.rotations, rotation_seed=args.rotation_seed,
                                 reflections=args.reflections, max_angle=args.max_angle, sources=args.sources,
                                 rollout=args.rollout)
            return 0
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    return EXIT_INTERRUPTED if result["status"] == "interrupted" else 0


if __name__ == "__main__":
    sys.exit(main())
