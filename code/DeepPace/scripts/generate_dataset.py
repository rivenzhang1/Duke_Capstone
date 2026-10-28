"""Generate the DeepPace-Sim dataset.

Usage:
    uv run python -m scripts.generate_dataset --out _data/v3
    uv run python -m scripts.generate_dataset --out _data/dev --limit 5 --bucketed-only

Flags:
    --out             output directory (default: _data/<dataset_version>)
    --seed            RNG seed
    --limit N         first N properties only, for iteration
    --bucketed-only   skip the full-grid on_books.parquet
    --validate        run the identity checks and anchors after generation
    --elasticity      price-demand elasticity path (docs/price-elasticity-design-v3.md);
                      a different schema and generator hash
    --policy-seed S   with --elasticity: randomised price interventions (recovery runs)

Spec: docs/simulation-spec.md.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from deeppace_sim.config import SimConfig
from deeppace_sim.generate import simulate_portfolio
from deeppace_sim.price import RandomizedPolicy
from deeppace_sim.writer import write_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=SimConfig.seed)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bucketed-only", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--elasticity", action="store_true")
    parser.add_argument("--policy-seed", type=int, default=None)
    args = parser.parse_args()

    config = SimConfig(seed=args.seed)
    if args.limit is not None:
        config = dataclasses.replace(config, n_props=args.limit)
    if args.elasticity:
        config = dataclasses.replace(
            config, constants=dataclasses.replace(config.constants, elasticity_enabled=True)
        )
    elif args.policy_seed is not None:
        parser.error("--policy-seed needs --elasticity")
    out_dir = Path(args.out) if args.out else config.output_dir / config.dataset_version

    policy = RandomizedPolicy(seed=args.policy_seed) if args.policy_seed is not None else None
    paths = write_dataset(
        list(simulate_portfolio(config, policy=policy)), config, out_dir,
        bucketed_only=args.bucketed_only,
        scenario=policy.describe() if policy is not None else None,
    )
    print(f"wrote {out_dir}  (generator {config.generator_hash})")
    for name, path in vars(paths).items():
        if path:
            print(f"  {name + ':':<20} {path}")

    if args.validate:
        from deeppace_sim.dataset import LoadedDataset
        from deeppace_sim.validate import anchors, validate_dataset, validate_prices

        ds = LoadedDataset.load(out_dir)
        reports = [validate_dataset(ds), anchors(ds)]
        if ds.priced:
            reports.append(validate_prices(ds))
        for report in reports:
            print(f"\n[{report.tier}] {report.name}: "
                  f"{sum(report.checks.values())}/{len(report.checks)}")
            for name, ok in report.checks.items():
                print(f"  [{'OK' if ok else 'FAIL'}] {name}")
            for name, value in report.measurements.items():
                print(f"  {name} = {value:.4f}")
            for name, why in report.skipped.items():
                print(f"  [skip] {name} — {why}")


if __name__ == "__main__":
    main()
