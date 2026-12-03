"""Run the local Night 5 replay analysis and create the teaching report."""
from __future__ import annotations

import argparse
from pathlib import Path

from src import aperiodic, continuity, coupling, homeostasis, infraslow, kcomplex, preprocessing, reporting, slow_waves, spindle
from src.io_adapters import CONFIG, ROOT, load_context


def run(config=CONFIG, output=None):
    ctx = load_context(config,output=output)
    quality = preprocessing.run(ctx)
    modules = [homeostasis, slow_waves, spindle, coupling, infraslow, aperiodic, kcomplex, continuity]
    rows = []
    for module in modules:
        result = module.run(ctx)
        rows.extend(result)
        print(f'{module.__name__.split(".")[-1]}: {len(result)} summary rows',flush=True)
    features = reporting.write(ctx,quality,rows,ROOT)
    print(f'{len(features)} features written; local report: {ctx.reports / "report.html"}',flush=True)
    return ctx, quality, features


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    run(args.config,args.output)
