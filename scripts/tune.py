"""Headless runner for parameter tuning.

Multi-commodity CSV out: per-tick row contains aggregate portfolio stats
plus per-market columns (price/fund/castle/volume/momentum/shock for each
commodity in SimConfig.markets).

Usage:
    python -m scripts.tune                               # 2000 ticks, stdout
    python -m scripts.tune --ticks 5000 --out run.csv
    python -m scripts.tune --seed 42 --short-cap-mult 0.5
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import fields
from pathlib import Path
from typing import Iterable, TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plutus.sim import SimConfig, World
from plutus.sim.config import BUBBLE_TRADERS, CLASSIC_TRADERS

ROSTERS = {"classic": CLASSIC_TRADERS, "bubble": BUBBLE_TRADERS}

_SCALAR_TYPES = (int, float, str, bool)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plutus headless sim runner")
    p.add_argument("--ticks", type=int, default=2000)
    p.add_argument("--out", type=str, default=None, help="CSV path; stdout if omitted")
    p.add_argument("--every", type=int, default=1, help="sample every N ticks")
    p.add_argument("--roster", choices=ROSTERS, default="classic")
    # Scalar-field auto-flags from SimConfig (seed, shorting params, etc).
    for f in fields(SimConfig):
        if not isinstance(f.default, _SCALAR_TYPES):
            continue
        flag = "--" + f.name.replace("_", "-")
        p.add_argument(flag, type=type(f.default), default=None)
    return p


def cfg_from_args(args: argparse.Namespace) -> SimConfig:
    cfg = SimConfig(traders=list(ROSTERS[args.roster]))
    for f in fields(SimConfig):
        if not isinstance(f.default, _SCALAR_TYPES):
            continue
        v = getattr(args, f.name)
        if v is not None:
            setattr(cfg, f.name, v)
    return cfg


def run_sim(cfg: SimConfig, ticks: int, every: int, out: TextIO) -> None:
    world = World(cfg)
    market_names = [m.name for m in cfg.markets]
    archetype_names = [t.name for t in cfg.traders]

    # Per-market columns: price, fund, castle, vol, mom, shock.
    header = ["tick", "margin_calls", "short_notional_total", "total_equity",
              "events_active", "events_started"]
    for n in market_names:
        header += [f"{n}_price", f"{n}_fund", f"{n}_castle",
                   f"{n}_vol", f"{n}_mom", f"{n}_shock"]
    for n in archetype_names:
        header += [f"count_{n}", f"capital_{n}", f"inv_value_{n}"]

    writer = csv.writer(out)
    writer.writerow(header)

    def row(r, t: int) -> Iterable:
        active = "|".join(ae.edef.name for ae in r.active_events)
        started = "|".join(r.events_started)
        cells = [t, r.margin_calls, f"{r.short_notional_total:.2f}",
                 f"{r.total_equity:.2f}", active, started]
        for n in market_names:
            mr = r.markets[n]
            cp = "" if mr.clearing_price is None else f"{mr.clearing_price:.4f}"
            cells += [cp, f"{mr.fundamental:.4f}", f"{mr.castle:.4f}",
                      mr.volume, f"{mr.momentum:.6f}", f"{mr.shock:.6f}"]
        for n in archetype_names:
            cells += [r.trader_counts.get(n, 0),
                      f"{r.trader_capital.get(n, 0.0):.2f}",
                      f"{r.trader_inv_value.get(n, 0.0):.2f}"]
        return cells

    for t in range(1, ticks + 1):
        r = world.step()
        if t % every == 0 or t == ticks:
            writer.writerow(row(r, t))
            if sum(r.trader_counts.values()) == 0:
                print(f"# all traders bankrupt at tick {t}", file=sys.stderr)
                break


def main() -> int:
    args = build_parser().parse_args()
    cfg = cfg_from_args(args)
    out_f = open(args.out, "w", newline="") if args.out else sys.stdout
    try:
        run_sim(cfg, args.ticks, args.every, out_f)
    finally:
        if out_f is not sys.stdout:
            out_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
