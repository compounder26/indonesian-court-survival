"""Prepare the data or work with the retained-cohort pooled study."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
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
    if args.command == 'prepare':
        from court_survival.data.pipeline import prepare_current
        from court_survival.runtime import load_config
        print(json.dumps(prepare_current(load_config(), rebuild=args.rebuild), indent=2, default=str))
    elif args.command == 'notebooks':
        from court_survival.presentation.notebooks import build_previews
        print(build_previews())
    elif args.command == 'availability':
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
    raise SystemExit(main())
