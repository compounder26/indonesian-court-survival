"""Prepare the data or work with the retained-cohort pooled study."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet-dir', type=Path, help='Directory containing the frozen replication Parquet pair')
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare', help='Validate prepared inputs; optionally rebuild them')
    prepare.add_argument('--rebuild', action='store_true')
    expanded = sub.add_parser('expanded', help='Retained-cohort pooled fits and reports')
    expanded.add_argument('action', choices=['run', 'report', 'verify'])
    expanded.add_argument('--refit', action='store_true', help='Deliberately replace fits from a different producer')
    availability = sub.add_parser('availability', help='Regenerate retained-cohort training availability HTML')
    availability.add_argument('--design-only', action='store_true', help='Refresh cohort/split visuals using existing availability counts')
    sub.add_parser('verify', help='Check saved retained-cohort fit artifacts')
    sub.add_parser('notebooks', help='Export notebook previews from their saved outputs')
    args = parser.parse_args(argv)
    if args.parquet_dir:
        os.environ["COURTS_PARQUET_DIR"] = str(args.parquet_dir.resolve())
    if args.command == 'prepare':
        from court_survival.data.replication import use_replication_inputs, load_replication
        if use_replication_inputs():
            if args.rebuild:
                parser.error("Source reconstruction requires the original study inputs. For Parquet, use prepare.")
            from court_survival.pooled.training import expanded_config
            from court_survival.pooled.dataset import pooled_frames
            cfg = expanded_config()
            _, rows, receipt = load_replication(cfg)
            receipt["evaluation_counts"] = {
                day: {role: len(frame) for role, frame in pooled_frames(
                    rows.loc[rows.origin_days.eq(day)], day, cfg
                ).items() if role in {"train", "tune", "test", "tune_evaluation", "test_evaluation"}}
                for day in cfg["origins_days"]
            }
            result = dict(status="passed", **receipt)
        else:
            from court_survival.data.pipeline import prepare_current
            from court_survival.runtime import load_config
            result = prepare_current(load_config(), rebuild=args.rebuild)
        print(json.dumps(result, indent=2, default=str))
    elif args.command == 'notebooks':
        from court_survival.presentation.notebooks import build_previews
        print(build_previews())
    elif args.command == 'availability':
        from court_survival.data.replication import use_replication_inputs
        if use_replication_inputs():
            if args.design_only:
                parser.error("Use availability for the four positive modelling checkpoints in the Parquet bundle.")
            from court_survival.presentation.replication import build_availability_report
            print(build_availability_report())
        else:
            from court_survival.presentation.availability import build_report, refresh_design
            (refresh_design if args.design_only else build_report)()
    elif args.command == 'expanded' and args.action == 'run':
        from court_survival.pooled.training import run_parallel
        run_parallel(refit=args.refit)
    elif args.command == 'expanded' and args.action == 'report':
        from court_survival.pooled.report import build_report
        build_report()
    else:
        from court_survival.pooled.report import load_results, load_diagnostics
        _, inventory, score, _ = load_results()
        load_diagnostics(inventory)
        print(json.dumps({'status': 'passed', 'retained_fits': len(inventory),
                          'score_rows': len(score), 'models_fitted': False,
                          'numerical_results_recomputed': False}))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error))
