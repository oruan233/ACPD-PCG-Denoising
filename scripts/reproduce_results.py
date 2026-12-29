#!/usr/bin/env python3
"""Run synthetic noise, real recorded noise, or cumulative module ablation."""
import argparse
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate import build_scenarios, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['synthetic_noise', 'real_noise', 'ablation'], required=True)
    parser.add_argument('--data-root', default='data/reference_wavs')
    parser.add_argument('--record-manifest')
    parser.add_argument('--noise-manifest')
    parser.add_argument('--output-dir', default='outputs/reproduce')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--version', choices=['adaptive', 'fixed'], default='adaptive')
    parser.add_argument('--table-ii', action='store_true',
                        help='Use the archived ACPD Table II scenario labels and three seeds on your records')
    args = parser.parse_args()
    if args.table_ii and (args.experiment == 'ablation' or args.version != 'adaptive'):
        parser.error('--table-ii requires the adaptive version and synthetic_noise or real_noise')
    with (ROOT / 'configs' / f'{args.experiment}.yaml').open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    real = args.experiment == 'real_noise'
    if real and not args.noise_manifest:
        parser.error('real_noise requires --noise-manifest; see docs/REPRODUCIBILITY.md')
    if args.table_ii:
        with (ROOT / 'configs' / 'table_ii.yaml').open(encoding='utf-8') as stream:
            schedule = yaml.safe_load(stream)
        scenarios, seeds = schedule[args.experiment], schedule['seeds']
    else:
        noise = config['noise']
        types = ['real_' + category for category in noise['categories']] if real else noise['types']
        scenarios = build_scenarios(types, noise['input_snr_db'])
        seeds = config.get('seeds')
    evaluate(args.data_root, args.output_dir, scenarios,
             config['seed'], config['min_duration_sec'], args.limit, version=args.version,
             noise_manifest=args.noise_manifest if real else None,
             record_manifest=args.record_manifest, seeds=seeds,
             ablation=args.experiment == 'ablation')


if __name__ == '__main__':
    main()
