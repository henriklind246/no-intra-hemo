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
    paraview  one case's CFD and predicted fields at a few snapshots on one tetrahedral
              mesh of its points (.vtu), with the wall, streamline seeds and the sac
              errors, for figures in ParaView: ``paraview runs/a runs/b --case stable_4361
              --snapshots 12,16,40``
    paraview-cases
              (case, snapshot) ranked by how much a second run lowers the sac velocity
              error below a first, from their evaluation CSVs: ``paraview-cases runs/a runs/b``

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

    s = sub.add_parser("paraview", help="CFD and predicted volume fields of one case as .vtu files for ParaView")
    s.add_argument("run_dirs", nargs="+", help="run directories, one panel each (the first gives the data root)")
    s.add_argument("--case", required=True, help="case id, e.g. stable_4361")
    s.add_argument("--snapshots", type=_snapshot_list, default=[12],
                   help="snapshots, comma-separated (default 12, peak inflow)")
    s.add_argument("--labels", type=lambda t: [v.strip() for v in t.split(",")],
                   help="names of the runs in the files, comma-separated (default: the run directory names)")
    s.add_argument("--out", help="output directory (default: analysis/paraview/<case>)")
    s.add_argument("--errors-only", action="store_true",
                   help="only errors.csv and summary.json (no mesh, no ParaView files)")
    s.add_argument("--sac-seeds", type=int, default=40, help="streamline seeds in the sac (default 40)")
    s.add_argument("--neck-seeds", type=int, default=20, help="streamline seeds across the neck (default 20)")
    s.add_argument("--neck-band-mm", type=float, default=0.5,
                   help="the neck: points this close to the other side of the sac boundary (default 0.5)")
    s.add_argument("--seed-min-wall-mm", type=float, default=0.2,
                   help="seeds at least this far from the wall (default 0.2)")
    s.add_argument("--wall-tolerance-mm", type=float,
                   help="mesh: wall crossings this close to an edge's end do not count (default 1e-4 mm); raise "
                        "it if summary.json reports many points in no tetrahedron")
    s.add_argument("--checkpoint", default="best")
    s.add_argument("--data-root", help="processed_data (default: the one the first run trained on)")
    s.add_argument("--device", default="auto")
    s.add_argument("--num-workers", type=int, default=4)
    s.add_argument("--chunk", type=int, help="points per chunk (default: each run's eval_chunk)")
    s.add_argument("--pair-source", type=int,
                   help="pair runs: predict from the CFD field at this snapshot (default: the run's first "
                        "pair_eval_source)")

    s = sub.add_parser("paraview-cases", help="rank (case, snapshot) by a second run's sac improvement over a first")
    s.add_argument("run_dirs", nargs=2, help="the baseline run and the run that should improve on it")
    s.add_argument("--part", default="val", choices=["train", "val", "test"])
    s.add_argument("--checkpoint", default="best")
    s.add_argument("--snapshots", type=_snapshot_list, help="only these snapshots, comma-separated")
    s.add_argument("--labels", type=lambda t: [v.strip() for v in t.split(",")])
    s.add_argument("--metric", default="sac_velocity_rel_l2", help="column to compare (default sac_velocity_rel_l2)")
    s.add_argument("--pair-source", type=int, help="pair runs: rows from this source (default: the run's first)")
    s.add_argument("--top", type=int, default=20, help="rows to print (default 20)")
    s.add_argument("--case", nargs="+", help="also print these cases' rows")
    s.add_argument("--out", help="CSV of every row (default: analysis/paraview/cases_<part>_<run1>_vs_<run2>.csv)")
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
        elif args.command == "paraview":
            from . import paraview
            from ..data.geometry import CROSS_TOL

            out = Path(args.out) if args.out else Path("analysis") / "paraview" / args.case
            tol = CROSS_TOL if args.wall_tolerance_mm is None else 1e-3 * args.wall_tolerance_mm
            paraview.export_case([Path(r) for r in args.run_dirs], out, case_id=args.case, snapshots=args.snapshots,
                                 labels=args.labels, checkpoint=args.checkpoint, device=args.device,
                                 num_workers=args.num_workers, chunk=args.chunk, data_root=args.data_root,
                                 pair_source=args.pair_source, errors_only=args.errors_only,
                                 sac_seeds=args.sac_seeds, neck_seeds=args.neck_seeds,
                                 neck_band=1e-3 * args.neck_band_mm, seed_min_wall=1e-3 * args.seed_min_wall_mm,
                                 end_tolerance=tol)
            log.info("wrote %s", out)
            return 0
        elif args.command == "paraview-cases":
            from . import paraview

            runs = [Path(r) for r in args.run_dirs]
            rows = paraview.rank_cases(runs, part=args.part, checkpoint=args.checkpoint, pair_source=args.pair_source,
                                       snapshots=args.snapshots, labels=args.labels, metric=args.metric)
            out = (Path(args.out) if args.out else
                   Path("analysis") / "paraview" / f"cases_{args.part}_{runs[0].name}_vs_{runs[1].name}.csv")
            out.parent.mkdir(parents=True, exist_ok=True)
            paraview._write_csv(out, rows)
            paraview.log_ranking(rows, args.top, args.metric, args.case)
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
