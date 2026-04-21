"""Pygame entrypoint for Plutus.

Native:
    python main.py                                          # classic roster, seed=0
    python main.py --roster bubble                          # bubble-tilted ecology
    python main.py --roster bubble --momentum-alpha 0.08    # long-trend bubbles
    python main.py --seed 42 --demand-slope 0.5

Browser (via pygbag):
    When sys.platform is 'emscripten' (Pyodide), we skip argparse and boot
    straight into the bubble roster with slow momentum (the most interesting
    config to watch).

Controls:
    SPACE        pause / resume
    LEFT/RIGHT   slower / faster
    R            reset (fresh seed of this config)
    Q or ESC     quit
"""
import asyncio
import os
import sys

# NB: pygbag's dependency scanner only looks for `import pygame` in THIS file
# to decide whether to pull the pygame-ce wheel into the browser bundle.
# Transitive imports inside plutus.render aren't detected — keep this.
import pygame  # noqa: F401

print("[plutus] boot: importing app", flush=True)

# Under pygbag, main.py's directory isn't automatically on sys.path. Our
# `from plutus.render...` imports would then fail silently.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
    print(f"[plutus] sys.path += {_THIS_DIR}", flush=True)

from plutus.render.pygame_view import App
from plutus.sim import SimConfig
from plutus.sim.config import BUBBLE_TRADERS, CLASSIC_TRADERS

ROSTERS = {"classic": CLASSIC_TRADERS, "bubble": BUBBLE_TRADERS}

IS_BROWSER = sys.platform in ("emscripten", "wasi")


def _browser_config():
    # Browser visitors land directly in player mode with the classic roster
    # — more stable than bubble for first-time players to orient themselves
    # and experience the welcome / tier unlock flow as intended.
    cfg = SimConfig(seed=12, traders=list(CLASSIC_TRADERS))
    return cfg, "classic", True, 10000.0


def _native_config():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--roster", choices=ROSTERS, default="classic")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--short-cap-mult", type=float, default=None)
    p.add_argument("--maintenance-margin", type=float, default=None)
    p.add_argument("--force-cover-fraction", type=float, default=None)
    p.add_argument("--play", action="store_true",
                   help="enable player mode — you trade alongside the AI")
    p.add_argument("--starting-capital", type=float, default=10000.0,
                   help="player starting cash (default £10,000)")
    args = p.parse_args()

    cfg = SimConfig(seed=args.seed, traders=list(ROSTERS[args.roster]))
    if args.short_cap_mult is not None:
        cfg.short_cap_mult = args.short_cap_mult
    if args.maintenance_margin is not None:
        cfg.maintenance_margin = args.maintenance_margin
    if args.force_cover_fraction is not None:
        cfg.force_cover_fraction = args.force_cover_fraction
    return cfg, args.roster, args.play, args.starting_capital


async def main() -> None:
    print(f"[plutus] platform={sys.platform} browser={IS_BROWSER}", flush=True)
    if IS_BROWSER:
        cfg, roster, play, starting_cap = _browser_config()
    else:
        cfg, roster, play, starting_cap = _native_config()
    print(f"[plutus] starting app roster={roster} seed={cfg.seed} play={play}",
          flush=True)
    await App(cfg, roster_name=roster, play=play,
              starting_capital=starting_cap).run()


if __name__ == "__main__":
    asyncio.run(main())
