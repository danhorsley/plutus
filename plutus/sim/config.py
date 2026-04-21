"""All simulation tunables live here. One place to sweep when tuning.

Two levels of configuration:
  * MarketDef — per-commodity parameters (supply, demand, fundamental
    dynamics). One per tradable good.
  * TraderDef — per-archetype behaviour (belief weights, risk, anchor). One
    per behavioural archetype. Archetype behaviour is uniform across all
    markets; a trader analyses cotton and tea with the same decision
    function, just with per-market data.
  * SimConfig — everything shared: shorting/margin rules, trader & market
    rosters, RNG seed.

Adding a new commodity: append a MarketDef to SimConfig.markets.
Adding a new archetype: append a TraderDef to SimConfig.traders.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Tuple


# ==========================================================================
# Market definitions — one per commodity
# ==========================================================================
@dataclass(frozen=True)
class MarketDef:
    name: str
    color: Tuple[int, int, int]

    # ---- Fundamental price dynamics ---------------------------------------
    fundamental_start: float = 100.0
    fundamental_baseline: float = 100.0
    fundamental_reversion: float = 0.005    # per-tick pull toward baseline
    fundamental_vol: float = 0.010          # per-tick log-return std (day noise)
    shock_prob: float = 0.0015              # probability of a news shock per tick
    shock_sigma: float = 0.08               # shock magnitude (log-return std)

    # ---- Supply (producer / colonies / plantations) ---------------------
    supply_mean: float = 40.0
    supply_sigma: float = 8.0
    supply_cost: float = 60.0

    # ---- Demand (mills / households / brewers) --------------------------
    demand_intercept: float = 180.0
    demand_slope: float = 1.0
    demand_max_price: float = 300.0

    # ---- Price-discovery signals ----------------------------------------
    momentum_alpha: float = 0.2             # EMA smoothing for momentum
    castle_alpha: float = 0.006             # EMA smoothing for narrative fundamental
    # Castle tracks a blend of realised price and fundamental, not pure price.
    # beta=1.0 → legacy behaviour (pure price EMA, drifts unboundedly).
    # beta<1.0 → a slow gravity term toward fundamental that caps decoherence
    # over multi-year windows without killing short-horizon narrative.
    castle_truth_beta: float = 0.65


# --------------------------------------------------------------------------
# Default 4-commodity London roster. Each is parameterised to feel different:
#  - cotton: volatile, harvest-driven, colonial. Big shocks, flexible demand.
#  - tea:    steady trade. Low vol, inelastic demand — people drink tea at any price.
#  - sugar:  boom-bust. Medium vol but very large news shocks (blights, hurricanes).
#  - grain:  seasonal/essential. Very inelastic demand, variable supply.
#
# NOTE: quantities (supply, demand, trader sizes) are on a 100×-scaled "lot"
# basis — every old lot is 100 new lots. Prices are unchanged; the scaling
# just makes the market deep enough that a 5-lot player order is a rounding
# error rather than 10%+ of daily volume.
COTTON = MarketDef(
    name="cotton",
    color=(240, 230, 200),              # unbleached linen
    fundamental_start=60.0,             # historically cheap raw material
    fundamental_baseline=60.0,
    fundamental_reversion=0.003,        # weak anchor — long trends
    fundamental_vol=0.015,              # high daily noise
    shock_prob=0.003,                   # frequent harvest/blight news
    shock_sigma=0.12,
    supply_mean=4000.0,
    supply_sigma=1200.0,
    supply_cost=36.0,                   # scaled by k=0.60
    demand_intercept=18000.0,
    demand_slope=166.67,                # 100 / 0.60
    demand_max_price=180.0,             # 300 * 0.60
    momentum_alpha=0.10,
    castle_alpha=0.006,
)

TEA = MarketDef(
    name="tea",
    color=(120, 180, 140),              # green-brown leaf
    fundamental_start=180.0,            # luxury, monopoly-margined
    fundamental_baseline=180.0,
    fundamental_reversion=0.010,        # strong anchor — stable trade
    fundamental_vol=0.006,
    shock_prob=0.001,                   # rare shocks
    shock_sigma=0.08,
    supply_mean=5000.0,
    supply_sigma=500.0,                 # steady East India supply
    supply_cost=120.0,                  # scaled by k=1.71
    # Demand curve scaled to land equilibrium at ~180. Intercept kept; slope
    # stretched (slope/k) so price axis stretches proportionally.
    demand_intercept=12000.0,
    demand_slope=29.17,                 # 50 / 1.714
    demand_max_price=428.0,             # 250 * 1.714
    momentum_alpha=0.08,
    castle_alpha=0.004,
)

COFFEE = MarketDef(
    name="coffee",
    color=(170, 120, 90),               # roasted-bean brown
    fundamental_start=130.0,            # colonial luxury
    fundamental_baseline=130.0,
    fundamental_reversion=0.004,
    fundamental_vol=0.013,
    shock_prob=0.0022,                  # frost, drought, blight, revolutions
    shock_sigma=0.15,                   # Brazilian coffee bubbles were spectacular
    supply_mean=3500.0,
    supply_sigma=1000.0,
    supply_cost=84.5,                   # scaled by k=1.30
    demand_intercept=15000.0,
    demand_slope=65.4,                  # 85 / 1.30
    demand_max_price=338.0,             # 260 * 1.30
    momentum_alpha=0.11,
    castle_alpha=0.007,
)

TOBACCO = MarketDef(
    name="tobacco",
    color=(160, 145, 95),               # cured-leaf tan
    fundamental_start=75.0,             # excise-heavy but widely traded
    fundamental_baseline=75.0,
    fundamental_reversion=0.009,        # steady trade
    fundamental_vol=0.008,
    shock_prob=0.0012,                  # tariff changes, crop disease
    shock_sigma=0.09,
    supply_mean=4500.0,
    supply_sigma=700.0,                 # reliable Virginia production
    supply_cost=31.7,                   # scaled by k=0.487
    # Very inelastic demand — addiction means consumers pay almost whatever.
    demand_intercept=13000.0,
    demand_slope=71.9,                  # 35 / 0.487
    demand_max_price=185.0,             # 380 * 0.487
    momentum_alpha=0.08,
    castle_alpha=0.005,
)

IRON = MarketDef(
    name="iron",
    color=(140, 150, 165),              # cast-iron grey
    fundamental_start=110.0,            # industrial — costly smelting
    fundamental_baseline=110.0,
    fundamental_reversion=0.007,
    fundamental_vol=0.012,              # slightly higher daily noise
    shock_prob=0.0022,                  # more frequent news ticks
    shock_sigma=0.11,
    supply_mean=7000.0,
    supply_sigma=600.0,                 # consistent industrial production
    supply_cost=80.0,                   # costly to smelt — higher floor
    # Demand tuned so the curve extends well beyond where iron typically
    # clears, removing the old "pinned at demand ceiling" behaviour. Low
    # slope = inelastic infrastructure demand (rail, foundries pay almost
    # any price), but intercept is sized so equilibrium with supply=7000
    # sits near the MarketDef baseline (100) rather than at the ceiling.
    demand_intercept=11200.0,
    demand_slope=30.0,
    demand_max_price=500.0,
    momentum_alpha=0.07,                # slower trends; industrial cycles
    castle_alpha=0.004,
)

GRAIN = MarketDef(
    name="grain",
    color=(200, 170, 100),              # wheat amber
    fundamental_start=90.0,             # basic staple
    fundamental_baseline=90.0,
    fundamental_reversion=0.006,
    fundamental_vol=0.008,
    shock_prob=0.0015,                  # harvest-report driven
    shock_sigma=0.10,
    supply_mean=6000.0,
    supply_sigma=1500.0,                # very weather-dependent
    supply_cost=45.0,                   # scaled by k=0.90
    # Inelastic; midpoint now ≈90 given demand(150/k)~supply_mean.
    demand_intercept=12000.0,
    demand_slope=44.44,                 # 40 / 0.90
    demand_max_price=225.0,             # 250 * 0.90
    momentum_alpha=0.09,
    castle_alpha=0.005,
)

DEFAULT_MARKETS: List[MarketDef] = [COTTON, TEA, GRAIN, COFFEE, TOBACCO, IRON]


# ==========================================================================
# Events — macro regime changes (harvests, wars, panics)
# ==========================================================================
@dataclass(frozen=True)
class EventDef:
    """A macro event. Active over `duration_min..duration_max` ticks (rolled
    at firing time), applying multipliers to its affected markets and/or
    emitting one-off shocks at onset.

    Scoping:
      * system_wide=True → affects every market in the sim.
      * applicable_commodities non-empty → affects ONE randomly-chosen
        commodity from this list (intersected with the sim's market roster).
      * both empty / default → affects ONE random commodity from the roster.

    Chaining:
      * requires_active — tuple of context names; the event can only fire if
        *all* of these contexts are currently contributed by an active event.
        Use for sub-events ("naval_victory" requires "wartime").
      * contributes — context names added while this event is active.
      * on_expire_spawn — name of event auto-fired when this one expires
        (for story arcs like War → Peace).
      * cancels — names of currently-active events that are cut short when
        this one fires (for Bank Panic → Lender of Last Resort).
    """
    name: str
    display: str
    color: Tuple[int, int, int]

    # Scope
    system_wide: bool = False
    applicable_commodities: Tuple[str, ...] = ()

    # Per-tick multipliers (active during the event's duration)
    supply_mean_mult: float = 1.0
    supply_cost_mult: float = 1.0
    supply_sigma_mult: float = 1.0
    demand_intercept_mult: float = 1.0
    fundamental_vol_mult: float = 1.0

    # One-off on start
    fundamental_shock: float = 0.0           # log-return kick applied to affected markets
    # Structural (paradigm-shift) effect: log-return permanently applied to
    # each affected market's mean-reversion baseline. Transient events leave
    # this at 0 (price mean-reverts fully); structural events (new trade
    # routes, railway expansion, lasting war damage) move the equilibrium
    # to a new level that the price reverts around going forward.
    baseline_shift: float = 0.0
    maintenance_margin_override: float = 0.0 # if >0: raises margin threshold this tick (mass squeeze)

    # Scheduling
    duration_min: int = 200
    duration_max: int = 500
    weight: float = 1.0                      # 0 → never fires organically (spawn-only)

    # Rumour-mill lead time (ticks). When the scheduler rolls this event, it
    # becomes a *pending* event that fires rumour_lead_min..rumour_lead_max
    # ticks later. During the delay, rumour sources can leak it to the player
    # with varying fidelity. 0 → fires same tick it's rolled (legacy behaviour).
    rumour_lead_min: int = 0
    rumour_lead_max: int = 0

    # Context chaining
    requires_active: Tuple[str, ...] = ()
    contributes: Tuple[str, ...] = ()
    on_expire_spawn: str = ""                # name of event fired on expiry
    cancels: Tuple[str, ...] = ()            # names of active events to terminate


# --------------------------------------------------------------------------
# Default event library. Flavour is 19th-century London commodity markets.
#
# Weights are relative; event_rate_per_tick in SimConfig controls overall
# frequency. With event_rate_per_tick=0.003 (≈1 event / 330 ticks) and the
# weights below, expect a handful of events per thousand ticks.
DEFAULT_EVENTS: List[EventDef] = [
    EventDef(
        name="bountiful_harvest",
        display="Bountiful Harvest",
        color=(150, 200, 100),
        # Agricultural commodities only — iron doesn't "harvest".
        applicable_commodities=("cotton", "grain", "tea", "coffee", "tobacco"),
        supply_mean_mult=1.7,
        fundamental_shock=-0.03,
        duration_min=150, duration_max=300, weight=1.8,
        rumour_lead_min=6, rumour_lead_max=14,      # bumper crop reports
    ),
    EventDef(
        name="blight",
        display="Blight / Poor Harvest",
        color=(150, 110, 70),
        applicable_commodities=("cotton", "grain", "tea", "coffee", "tobacco"),
        supply_mean_mult=0.4,
        fundamental_shock=0.05,
        duration_min=200, duration_max=400, weight=1.2,
        rumour_lead_min=5, rumour_lead_max=12,      # wilted-leaf reports
    ),
    EventDef(
        name="railway_boom",
        display="Railway Boom",
        color=(90, 130, 180),
        applicable_commodities=("iron",),
        demand_intercept_mult=1.5,
        baseline_shift=0.05,            # industrial demand never fully retraces
        duration_min=400, duration_max=800,
        weight=0.4,
        rumour_lead_min=8, rumour_lead_max=18,      # parliament + subscriber lists
    ),
    EventDef(
        name="foundry_strike",
        display="Foundry Strike",
        color=(100, 100, 100),
        applicable_commodities=("iron",),
        supply_mean_mult=0.5,
        duration_min=80, duration_max=200,
        weight=0.3,
        rumour_lead_min=3, rumour_lead_max=8,       # workers grumbling visible
    ),
    EventDef(
        name="mill_boom",
        display="Mill Boom",
        color=(220, 140, 60),
        applicable_commodities=("cotton",),
        demand_intercept_mult=1.4,
        baseline_shift=0.03,            # mechanised cotton demand partially sticks
        duration_min=300, duration_max=600, weight=0.5,
        rumour_lead_min=6, rumour_lead_max=14,
    ),
    EventDef(
        name="war",
        display="War Declared",
        color=(180, 60, 60),
        system_wide=True,
        supply_cost_mult=1.3,
        supply_sigma_mult=1.4,
        fundamental_vol_mult=1.3,
        fundamental_shock=-0.03,
        baseline_shift=0.02,                    # wartime supply disruption leaves a residue
        duration_min=400, duration_max=800, weight=0.3,
        contributes=("wartime",),
        on_expire_spawn="peace_treaty",
        rumour_lead_min=8, rumour_lead_max=16,  # diplomatic tensions visible
    ),
    EventDef(
        name="peace_treaty",
        display="Peace Treaty",
        color=(110, 180, 130),
        system_wide=True,
        supply_cost_mult=0.92,
        fundamental_vol_mult=1.5,               # post-war repricing volatility
        fundamental_shock=0.04,
        baseline_shift=-0.012,                  # partial reversion — war damage is sticky
        duration_min=150, duration_max=250,
        weight=0.0,                             # only via on_expire_spawn from war
    ),
    EventDef(
        name="embargo",
        display="Colonial Embargo",
        color=(150, 90, 150),
        applicable_commodities=("cotton", "tea", "coffee", "tobacco"),
        supply_mean_mult=0.2,
        supply_cost_mult=1.4,
        duration_min=100, duration_max=250, weight=0.4,
        rumour_lead_min=6, rumour_lead_max=14,
    ),
    EventDef(
        name="new_trade_route",
        display="New Trade Route Opened",
        color=(110, 170, 200),
        applicable_commodities=("tea", "cotton", "coffee", "tobacco"),
        supply_mean_mult=1.5,
        supply_cost_mult=0.85,
        baseline_shift=-0.08,           # a lasting step-change in supply
        duration_min=600, duration_max=1000, weight=0.3,
        rumour_lead_min=10, rumour_lead_max=20, # charter negotiations public for weeks
    ),
    EventDef(
        name="panic",
        display="Financial Panic",
        color=(210, 70, 60),
        system_wide=True,
        maintenance_margin_override=0.60,       # one-tick mass margin squeeze
        fundamental_vol_mult=2.0,
        fundamental_shock=-0.05,
        duration_min=80, duration_max=150, weight=0.15,
        contributes=("panic",),
        rumour_lead_min=2, rumour_lead_max=5,   # panics move fast
    ),
    EventDef(
        name="gold_discovery",
        display="Gold Discovery",
        color=(230, 210, 100),
        system_wide=True,
        fundamental_shock=0.08,
        duration_min=1, duration_max=1,          # pure one-tick news kick
        weight=0.2,
        rumour_lead_min=3, rumour_lead_max=8,
    ),
    EventDef(
        name="tropical_storm",
        display="Tropical Storm",
        color=(80, 100, 180),
        applicable_commodities=("coffee", "cotton"),
        supply_mean_mult=0.3,
        duration_min=80, duration_max=150, weight=0.6,
        rumour_lead_min=1, rumour_lead_max=4,   # weather forecasts, very short lead
    ),
    # Long, grinding oversupply — cotton 1840s, wheat post-expansion, iron
    # after 1870s overbuild. Prices trade below fundamental for months,
    # giving the long-only early-game player a genuine accumulation window.
    EventDef(
        name="commodity_glut",
        display="Commodity Glut",
        color=(110, 150, 180),
        # Any single commodity — random pick at schedule time.
        supply_mean_mult=1.8,
        supply_sigma_mult=1.2,
        baseline_shift=-0.06,               # structural — new normal is cheaper
        duration_min=400, duration_max=900,
        weight=0.6,
        rumour_lead_min=8, rumour_lead_max=18,
    ),
    # System-wide bear regime. Rare, long, memorable. Everything gets cheap.
    EventDef(
        name="depression",
        display="Depression",
        color=(80, 90, 110),
        system_wide=True,
        demand_intercept_mult=0.75,
        fundamental_vol_mult=1.3,
        fundamental_shock=-0.04,
        baseline_shift=-0.04,
        duration_min=600, duration_max=1200,
        weight=0.12,
        rumour_lead_min=10, rumour_lead_max=20,
    ),
    # Pure paradigm shifts — capture unmodelled structural changes (steam
    # power, factory mechanisation, new industrial uses). No supply/demand
    # multipliers, no news shock, just a permanent baseline move. Down-shifts
    # weighted heavier: most 1820s-1850s structural change was deflationary
    # for commodities (scaled production, cheaper freight, mechanisation).
    EventDef(
        name="paradigm_shift_down",
        display="Structural Deflation",
        color=(180, 150, 210),
        # any single commodity (no applicable_commodities → random pick)
        baseline_shift=-0.07,
        duration_min=1, duration_max=1,
        weight=0.30,
        rumour_lead_min=12, rumour_lead_max=24, # long-lead structural change
    ),
    EventDef(
        name="paradigm_shift_up",
        display="Structural Demand Lift",
        color=(160, 120, 190),
        baseline_shift=0.05,
        duration_min=1, duration_max=1,
        weight=0.12,
        rumour_lead_min=12, rumour_lead_max=24,
    ),
]


# ==========================================================================
# Tier ladder — equity-based progression unlocks
# ==========================================================================
@dataclass(frozen=True)
class Tier:
    """An equity threshold at which the player earns new capabilities.
    `grants` is the cumulative set of capability flags unlocked at or above
    this tier — lookup is "any tier at or below my equity whose grants
    contain X". `label` is the UI name for the tier; `description` is the
    one-line unlock explanation shown in the celebratory pop-up.

    Standard grants:
      - "short":           allow selling beyond long inventory
      - "whale_size":      raise bankroll_max_size_frac ceiling
      - "better_rumours":  unlock higher-tier rumour sources
      - "thin_margin":     reduce maintenance_margin requirement
    """
    threshold: float                    # equity at/above this = tier unlocked
    label: str                          # "The Counting House"
    description: str                    # one-line capability summary
    grants: Tuple[str, ...] = ()
    color: Tuple[int, int, int] = (180, 180, 180)


DEFAULT_TIERS: List[Tier] = [
    Tier(
        threshold=0.0,
        label="Apprentice",
        description="Long-only access to all six commodities. Learn the tape.",
        grants=(),
        color=(140, 140, 140),
    ),
    Tier(
        threshold=20_000.0,
        label="The Counting House",
        description="Shorting enabled. Sell commodities you don't own — "
                    "but mind the margin.",
        grants=("short",),
        color=(180, 140, 90),
    ),
    Tier(
        threshold=50_000.0,
        label="Whale Status",
        description="Size cap rises 20% → 30% of equity. Your orders now "
                    "meaningfully move the market.",
        grants=("short", "whale_size"),
        color=(90, 150, 200),
    ),
    Tier(
        threshold=100_000.0,
        label="The Syndicate",
        description="Rumour quality upgrade — Factor's Clerk intel becomes "
                    "your baseline.",
        grants=("short", "whale_size", "better_rumours"),
        color=(180, 140, 210),
    ),
    Tier(
        threshold=250_000.0,
        label="Lender of Last Resort",
        description="Maintenance margin requirement halved. Your shorts can "
                    "ride out a panic.",
        grants=("short", "whale_size", "better_rumours", "thin_margin"),
        color=(220, 180, 80),
    ),
]


# ==========================================================================
# Rumour sources — leak upcoming events to the player with varying fidelity
# ==========================================================================
@dataclass(frozen=True)
class RumourSourceDef:
    """A channel through which the player hears market gossip. Each tick,
    for every pending (not-yet-fired) event, the source rolls `hit_rate`
    to leak a TRUE rumour about it. Independently it rolls `false_rate` to
    fabricate a plausible-sounding lie. `timing_noise` widens the claimed
    fire window around the true lead — better sources guess more precisely.
    `tier_required` is read by the gating layer once tiers are wired in."""
    name: str
    display: str
    hit_rate: float                 # per pending event, per tick
    false_rate: float               # per tick
    timing_noise: int = 3           # +/- ticks around true lead
    tier_required: int = 0
    color: Tuple[int, int, int] = (180, 180, 180)


DEFAULT_RUMOUR_SOURCES: List[RumourSourceDef] = [
    RumourSourceDef(
        name="pub_gossip", display="Pub Gossip",
        hit_rate=0.03, false_rate=0.008,
        timing_noise=4, tier_required=1,
        color=(170, 130, 80),
    ),
    RumourSourceDef(
        name="factors_clerk", display="Factor's Clerk",
        hit_rate=0.05, false_rate=0.003,
        timing_noise=2, tier_required=2,
        color=(130, 160, 100),
    ),
    RumourSourceDef(
        name="lloyds", display="Lloyd's Subscriber",
        hit_rate=0.07, false_rate=0.0008,
        timing_noise=1, tier_required=3,
        color=(100, 140, 200),
    ),
    RumourSourceDef(
        name="ministerial", display="Ministerial Contact",
        hit_rate=0.10, false_rate=0.0001,
        timing_noise=1, tier_required=4,
        color=(180, 140, 200),
    ),
]


# ==========================================================================
# Trader archetypes — behavioural definitions, uniform across all commodities
# ==========================================================================
@dataclass(frozen=True)
class TraderDef:
    name: str
    initial_count: int
    start_capital: float
    start_inventory: int            # units of EACH commodity at spawn

    # Belief formation weights
    value_weight: float             # anchor to perceived fundamental
    momentum_weight: float          # extrapolation of recent returns
    mood_sensitivity: float         # fear/greed amplification on momentum
    noise_sigma: float              # std of belief noise, as fraction of perceived fund

    # Action sizing
    risk_tolerance: float           # fraction of capital (or pool) per order
    max_order_size: int             # hard cap on units per order
    trade_threshold: float          # |belief/last - 1| must exceed this to trade

    # Castles-in-the-air blend
    anchor_weight: float = 0.3

    # Two-sided jobber quoting. Alongside the aggressive directional order at
    # `belief`, the trader posts a small passive order on the opposite side
    # at `belief * (1 ± quote_half_spread)` with `passive_size_frac` of the
    # aggressive qty. Fills the resting book on both sides of clearing so a
    # proper bid-ask spread exists. 0 disables passive quoting.
    quote_half_spread: float = 0.006    # 0.6% each side → 1.2% natural spread
    passive_size_frac: float = 0.25
    # Dedicated market-makers post a tight two-sided quiet quote *every*
    # tick, regardless of conviction. Others only post a quiet quote when
    # inside trade_threshold (i.e. no directional view). True for jobbers
    # (and Fenwick the rival). Keeps the near-clearing book populated so
    # the spread stays tight.
    always_quote: bool = False

    color: Tuple[int, int, int] = (200, 200, 200)


# --------------------------------------------------------------------------
# Default roster — the four archetypes we've tuned over previous phases.
CLASSIC_TRADERS: List[TraderDef] = [
    TraderDef(
        name="jobber",
        initial_count=15,
        start_capital=500000.0,
        start_inventory=500,            # per commodity (100× lot-scaled)
        value_weight=0.1,
        momentum_weight=0.85,
        mood_sensitivity=0.8,
        noise_sigma=0.02,
        risk_tolerance=0.30,
        max_order_size=1500,
        trade_threshold=0.005,
        anchor_weight=0.10,
        quote_half_spread=0.004,        # tight: jobbers make the market
        passive_size_frac=0.35,
        always_quote=True,              # jobbers post two-sided every tick
        color=(220, 90, 60),
    ),
    TraderDef(
        name="banker",
        initial_count=8,
        start_capital=1500000.0,
        start_inventory=800,
        value_weight=0.7,
        momentum_weight=-0.2,
        mood_sensitivity=0.1,
        noise_sigma=0.015,
        risk_tolerance=0.15,
        max_order_size=2500,
        trade_threshold=0.02,
        anchor_weight=0.60,
        quote_half_spread=0.006,
        passive_size_frac=0.30,
        color=(80, 120, 200),
    ),
    TraderDef(
        name="speculator",
        initial_count=10,
        start_capital=800000.0,
        start_inventory=400,
        value_weight=0.35,
        momentum_weight=0.45,
        mood_sensitivity=0.4,
        noise_sigma=0.025,
        risk_tolerance=0.22,
        max_order_size=1200,
        trade_threshold=0.01,
        anchor_weight=0.30,
        quote_half_spread=0.008,
        passive_size_frac=0.20,
        color=(200, 180, 80),
    ),
    TraderDef(
        name="noise",
        initial_count=20,
        start_capital=200000.0,
        start_inventory=200,
        value_weight=0.05,
        momentum_weight=1.2,
        mood_sensitivity=1.5,
        noise_sigma=0.06,
        risk_tolerance=0.40,
        max_order_size=800,
        trade_threshold=0.003,
        anchor_weight=0.05,
        quote_half_spread=0.012,        # wide: sloppy noise traders
        passive_size_frac=0.15,
        color=(140, 140, 140),
    ),
]


BUBBLE_TRADERS: List[TraderDef] = [
    TraderDef(
        name="jobber", initial_count=25, start_capital=600000.0, start_inventory=500,
        value_weight=0.1, momentum_weight=1.15, mood_sensitivity=1.0,
        noise_sigma=0.02, risk_tolerance=0.30, max_order_size=1500,
        trade_threshold=0.005, anchor_weight=0.08,
        quote_half_spread=0.004, passive_size_frac=0.35, always_quote=True,
        color=(220, 90, 60),
    ),
    TraderDef(
        name="banker", initial_count=4, start_capital=1000000.0, start_inventory=500,
        value_weight=0.5, momentum_weight=-0.2, mood_sensitivity=0.1,
        noise_sigma=0.015, risk_tolerance=0.15, max_order_size=2500,
        trade_threshold=0.02, anchor_weight=0.55,
        quote_half_spread=0.006, passive_size_frac=0.30,
        color=(80, 120, 200),
    ),
    TraderDef(
        name="speculator", initial_count=10, start_capital=800000.0, start_inventory=400,
        value_weight=0.30, momentum_weight=0.55, mood_sensitivity=0.5,
        noise_sigma=0.025, risk_tolerance=0.22, max_order_size=1200,
        trade_threshold=0.01, anchor_weight=0.25,
        quote_half_spread=0.008, passive_size_frac=0.20,
        color=(200, 180, 80),
    ),
    TraderDef(
        name="noise", initial_count=30, start_capital=200000.0, start_inventory=200,
        value_weight=0.05, momentum_weight=1.2, mood_sensitivity=1.5,
        noise_sigma=0.06, risk_tolerance=0.40, max_order_size=800,
        trade_threshold=0.003, anchor_weight=0.03,
        quote_half_spread=0.012, passive_size_frac=0.15,
        color=(140, 140, 140),
    ),
]


DEFAULT_TRADERS: List[TraderDef] = CLASSIC_TRADERS


# ==========================================================================
# Rivals — named personality-driven traders the player competes against
# ==========================================================================
@dataclass(frozen=True)
class RivalDef:
    """A single named rival. Expands to exactly one Trader (initial_count=1)
    via its inner TraderDef; the archetype name must be unique across
    the whole roster so the trader-archetype map can resolve it.

    `commentary` maps trigger keys to a tuple of quips. When a trigger fires
    (player drawdown, ATH, overtake, etc.) a random quip is drawn and
    emitted into the news feed in the rival's colour."""
    full_name: str                          # "Silas Crowe-Blackwood"
    short_name: str                         # "Crowe" — leaderboard / news byline
    trader: TraderDef                       # behaviour. initial_count must be 1.
    commentary: Dict[str, Tuple[str, ...]] = field(default_factory=dict)


# Commentary trigger keys (referenced from world.py):
#   player_drawdown     — player down >5% from peak this tick
#   player_ath          — player hits new all-time-high equity
#   player_margin_call  — player force-covered
#   player_big_win      — player +10% single tick
#   rival_overtakes     — rival's equity crosses above player's
#   player_overtakes    — player's equity crosses above this rival's
#   rumour_paid_off     — rumour that confirmed with the player on the right side
#   rumour_whiff        — rumour that confirmed with the player on the wrong side


DEFAULT_RIVALS: List[RivalDef] = [
    # --- The Nemesis: banker × speculator. Already enormous. ---
    RivalDef(
        full_name="Silas Crowe-Blackwood",
        short_name="Crowe",
        trader=TraderDef(
            name="crowe_blackwood", initial_count=1,
            start_capital=5_000_000.0, start_inventory=2000,
            value_weight=0.6, momentum_weight=0.3, mood_sensitivity=0.2,
            noise_sigma=0.01, risk_tolerance=0.18, max_order_size=5000,
            trade_threshold=0.012, anchor_weight=0.55,
            quote_half_spread=0.004, passive_size_frac=0.35,
            color=(160, 60, 60),
        ),
        commentary={
            "player_drawdown": (
                "Crowe-Blackwood, between puffs of his cigar: \"Mr Pennyworth's position on {commodity} is... amateurish.\"",
                "Crowe-Blackwood, to his clerk: \"Mark Pennyworth's drawdown. I told you these fresh faces can't hold a position.\"",
                "Crowe-Blackwood smirks: \"Theo Pennyworth bleeding on {commodity} again. Predictable.\"",
            ),
            "player_margin_call": (
                "Crowe-Blackwood, icily: \"Another margin call from Mr Pennyworth. One hopes he's learning.\"",
                "Crowe-Blackwood: \"A force-cover. How quaint. Perhaps young Pennyworth should stick to gilts.\"",
            ),
            "player_overtakes": (
                "Crowe-Blackwood pauses mid-sentence: \"Pennyworth passed me? A moment's luck, I assure you.\"",
            ),
            "rival_overtakes": (
                "Crowe-Blackwood, reclaiming his lead: \"Order, restored.\"",
            ),
            "player_ath": (
                "Crowe-Blackwood, unimpressed: \"Pennyworth's new high. Small numbers. Call me when it's in thousands of pounds.\"",
            ),
        },
    ),
    # --- Gary: starts same as player. Grows alongside. ---
    RivalDef(
        full_name="Thomas Ashby",
        short_name="Ashby",
        trader=TraderDef(
            name="ashby", initial_count=1,
            # Starts at Tier 1 (£20k threshold + safety margin). Above the
            # "Apprentice" zone so he trades on peer terms with the player
            # rather than wiping out from a single adverse day.
            start_capital=25_000.0, start_inventory=80,
            value_weight=0.5, momentum_weight=0.35, mood_sensitivity=0.25,
            noise_sigma=0.008, risk_tolerance=0.15, max_order_size=400,
            trade_threshold=0.010, anchor_weight=0.45,
            quote_half_spread=0.005, passive_size_frac=0.30,
            always_quote=True,              # earn the spread, don't bleed it
            color=(220, 180, 80),
        ),
        commentary={
            "player_drawdown": (
                "Ashby, smirking: \"Theo, that {commodity} trade looked rough. Try reading the book before the tape?\"",
                "Ashby: \"I stayed out of that one, Pennyworth. You might consider doing the same.\"",
                "Ashby winks: \"Still finding your feet on {commodity}, eh Theo?\"",
            ),
            "player_ath": (
                "Ashby, politely: \"Nice run, Pennyworth. I'll catch you next quarter.\"",
                "Ashby, neutral: \"New high for Theo. Noted.\"",
            ),
            "player_overtakes": (
                "Ashby: \"Right, well, Pennyworth's ahead. Short-term luck, I'm sure.\"",
                "Ashby, through gritted teeth: \"Theo's pulled ahead. Congratulations.\"",
            ),
            "rival_overtakes": (
                "Ashby: \"Back in front, Pennyworth. Try to keep up.\"",
                "Ashby, cheerfully: \"And Ashby retakes the lead. Nothing personal, Theo.\"",
            ),
            "player_margin_call": (
                "Ashby, genuinely: \"Ouch. That's happened to me too, Pennyworth. Keep your head.\"",
            ),
            "rumour_whiff": (
                "Ashby: \"Bought the rumour AND the news, Theo? Bold move.\"",
            ),
        },
    ),
    # --- Old Fenwick: the jobber. Spread-scalper. ---
    RivalDef(
        full_name="Obadiah Fenwick",
        short_name="Fenwick",
        trader=TraderDef(
            name="fenwick", initial_count=1,
            start_capital=800_000.0, start_inventory=1200,
            value_weight=0.3, momentum_weight=0.2, mood_sensitivity=0.15,
            noise_sigma=0.012, risk_tolerance=0.35, max_order_size=3000,
            trade_threshold=0.004, anchor_weight=0.35,
            quote_half_spread=0.002, passive_size_frac=0.55,     # extra tight + fat
            always_quote=True,
            color=(150, 150, 160),
        ),
        commentary={
            "player_drawdown": (
                "Old Fenwick, to no one: \"The lad crossed the spread again. Every time.\"",
                "Fenwick sighs: \"Pennyworth paying the offer. I thank him for his patronage.\"",
            ),
            "player_margin_call": (
                "Fenwick, mildly: \"Margin. It'll teach him more than any book can.\"",
            ),
            "player_overtakes": (
                "Fenwick shrugs: \"Young Pennyworth's ahead. On paper. Mark-to-market's a cruel mistress.\"",
            ),
        },
    ),
    # --- Lady Kitty: smart noise trader / trend chaser. ---
    RivalDef(
        full_name="Lady Kitty Ashborne",
        short_name="Kitty",
        trader=TraderDef(
            name="kitty_ashborne", initial_count=1,
            start_capital=500_000.0, start_inventory=300,
            value_weight=0.15, momentum_weight=1.0, mood_sensitivity=0.8,
            noise_sigma=0.04, risk_tolerance=0.45, max_order_size=2500,
            trade_threshold=0.005, anchor_weight=0.15,
            quote_half_spread=0.009, passive_size_frac=0.20,
            color=(200, 100, 180),
        ),
        commentary={
            "player_ath": (
                "Lady Kitty, clapping: \"Theo! Divine performance! Shall we drink to it?\"",
                "Lady Kitty: \"Pennyworth catches a wave! Darling, you simply must teach me.\"",
            ),
            "player_drawdown": (
                "Lady Kitty, dramatically: \"Theo's {commodity} position — oh the humanity.\"",
            ),
            "rumour_paid_off": (
                "Lady Kitty: \"Theo bought the whisper AND caught the wave. Scandalous timing.\"",
            ),
            "player_margin_call": (
                "Lady Kitty, archly: \"Pennyworth margined? Someone bring him a brandy.\"",
            ),
        },
    ),
    # --- Dr Thorne: deep-value contrarian. ---
    RivalDef(
        full_name="Dr Elias Thorne",
        short_name="Thorne",
        trader=TraderDef(
            name="thorne", initial_count=1,
            start_capital=1_200_000.0, start_inventory=400,
            value_weight=0.8, momentum_weight=-0.3, mood_sensitivity=0.05,
            noise_sigma=0.008, risk_tolerance=0.12, max_order_size=4000,
            trade_threshold=0.025, anchor_weight=0.75,
            quote_half_spread=0.007, passive_size_frac=0.25,
            color=(80, 140, 180),
        ),
        commentary={
            "player_drawdown": (
                "Dr Thorne, drily: \"Pennyworth chases trend, trend punishes Pennyworth. The oldest equation.\"",
                "Dr Thorne, entering a note: \"Theo's drawdown on {commodity} consistent with paying a growth multiple for a cyclical.\"",
            ),
            "rumour_whiff": (
                "Dr Thorne: \"Mr Pennyworth traded a rumour. I shall continue to wait for the fact.\"",
            ),
            "player_ath": (
                "Dr Thorne, barely looking up: \"A new high for Pennyworth. Curious what he thinks fundamentals have done.\"",
            ),
        },
    ),
    # --- Jago Wren: the gambler. ---
    RivalDef(
        full_name="Jago Wren",
        short_name="Wren",
        trader=TraderDef(
            name="wren", initial_count=1,
            start_capital=300_000.0, start_inventory=100,
            value_weight=0.2, momentum_weight=0.9, mood_sensitivity=1.5,
            noise_sigma=0.08, risk_tolerance=0.50, max_order_size=1800,
            trade_threshold=0.003, anchor_weight=0.08,
            quote_half_spread=0.014, passive_size_frac=0.15,
            color=(230, 140, 60),
        ),
        commentary={
            "player_drawdown": (
                "Jago Wren, loudly: \"Pennyworth's bleeding! Drinks are on Theo tonight, gents!\"",
                "Jago Wren: \"Theo caught the knife! Been there. Goes up from here usually.\"",
            ),
            "player_ath": (
                "Jago Wren: \"PENNYWORTH! Another high! Absolute cannon of a trader!\"",
            ),
            "player_overtakes": (
                "Jago Wren, raising a glass: \"Pennyworth overtakes me! Deserved! I'll beat him back by Friday!\"",
            ),
            "player_margin_call": (
                "Jago Wren, sympathetic: \"Margin call? Rite of passage, Theo. I've had four this year.\"",
            ),
            "rumour_paid_off": (
                "Jago Wren: \"Pennyworth trading on whispers now? That's the spirit!\"",
            ),
        },
    ),
]


# ==========================================================================
# Simulation config — shared across all markets
# ==========================================================================
# ==========================================================================
# Calendar — maps simulation ticks onto real dates
# ==========================================================================
# Start date is Thursday 19 July 1821 — coronation of George IV, late Regency
# England. One tick = one trading day; the exchange is closed on Sundays so
# we skip those in tick-to-date mapping. 6 trading days per week, roughly
# 313 trading days per year.
DEFAULT_START_DATE: date = date(1821, 7, 19)


# Each trading day is split into four "phases" (early morning, late morning,
# early afternoon, late afternoon). One tick = one phase. The sim dynamics
# (events, momentum, castle, etc.) are calibrated per-tick as before, but
# the UI calendar advances only every 4 ticks — so the player's grind
# spans fewer in-game years for the same real-time play.
TICKS_PER_DAY: int = 4
PHASE_LABELS: Tuple[str, str, str, str] = (
    "early morning", "late morning", "early afternoon", "late afternoon",
)


def tick_to_day_index(tick: int) -> int:
    """Which trading day (0-indexed) this tick belongs to. All 4 phases of
    a day share the same day index."""
    return max(0, tick) // TICKS_PER_DAY


def tick_phase(tick: int) -> int:
    """Phase-of-day (0-3) for this tick."""
    return max(0, tick) % TICKS_PER_DAY


def tick_to_date(tick: int, start_date: date = DEFAULT_START_DATE) -> date:
    """Map a tick index (0-indexed, tick 0 = phase 0 of start_date) to a
    calendar date. All 4 phases within a trading day share a date.
    Skips Sundays so the trading week is Mon-Sat. O(1)."""
    if tick < 0:
        return start_date
    day = tick_to_day_index(tick)
    start_weekday = start_date.weekday()                 # Mon=0 … Sun=6
    if start_weekday == 6:
        start_date = start_date + timedelta(days=1)
        start_weekday = 0
    days_in_first_week = 6 - start_weekday
    if day < days_in_first_week:
        return start_date + timedelta(days=day)
    remaining = day - days_in_first_week
    weeks_past = remaining // 6
    days_into_week = remaining % 6
    calendar_offset = days_in_first_week + 1 + weeks_past * 7 + days_into_week
    return start_date + timedelta(days=calendar_offset)


def format_date(d: date) -> str:
    """Short, readable date for UI: '19 Jul 1821'."""
    return d.strftime("%d %b %Y").lstrip("0")


def format_tick(tick: int, start_date: date = DEFAULT_START_DATE) -> str:
    """Full UI label for a tick: date + phase, e.g. '19 Jul 1821 · late morning'."""
    d = tick_to_date(tick, start_date)
    phase = PHASE_LABELS[tick_phase(tick)]
    return f"{format_date(d)} \u00b7 {phase}"


@dataclass
class SimConfig:
    seed: int = 0

    # ---- Calendar --------------------------------------------------------
    start_date: date = field(default_factory=lambda: DEFAULT_START_DATE)

    # ---- Shorting & margin (shared across all commodities) --------------
    # Short cap and margin checks are aggregate across a trader's portfolio —
    # cross-margining, so pain in one market can force covering in another.
    enable_shorting: bool = True
    short_cap_mult: float = 0.7             # max aggregate short notional / capital
    maintenance_margin: float = 0.30        # equity / short_notional trigger
    force_cover_price_mult: float = 1.05    # unused since covers are post-clearing (legacy)
    force_cover_fraction: float = 0.15      # fraction of each short covered per margin call

    # ---- Bankruptcy ------------------------------------------------------
    bankruptcy_capital: float = 0.0         # mark-to-market equity <= this → reap

    # ---- Events ----------------------------------------------------------
    # Poisson-ish arrival rate. 0.012 → ~1 event per 83 ticks (~4/year, one
    # per quarter on the 313-trading-day calendar). Keeps the rumour feed
    # active and gives paradigm shifts enough frequency to matter.
    event_rate_per_tick: float = 0.012

    # ---- Player order sizing --------------------------------------------
    # Player influence scales with equity. Below bankroll_influence_scale the
    # player is a near-pure price-taker; above it, they can submit orders
    # large enough to move the clearing price meaningfully.
    #  size_frac = min_frac + (max_frac - min_frac) * min(1, equity/scale)
    #  qty_cap   = max(1, int(equity * size_frac / last_price))
    bankroll_influence_scale: float = 50000.0
    bankroll_max_size_frac: float = 0.20
    bankroll_min_size_frac: float = 0.04
    # Bid affordability uses the submitted limit, capped at this multiple of
    # last_price so "market-order" style inflated limits aren't starved.
    player_bid_slippage_cap: float = 2.0

    # ---- Rosters ---------------------------------------------------------
    markets: List[MarketDef] = field(default_factory=lambda: list(DEFAULT_MARKETS))
    traders: List[TraderDef] = field(default_factory=lambda: list(DEFAULT_TRADERS))
    events: List[EventDef] = field(default_factory=lambda: list(DEFAULT_EVENTS))
    rumour_sources: List[RumourSourceDef] = field(
        default_factory=lambda: list(DEFAULT_RUMOUR_SOURCES)
    )
    rivals: List[RivalDef] = field(default_factory=lambda: list(DEFAULT_RIVALS))
    tiers: List[Tier] = field(default_factory=lambda: list(DEFAULT_TIERS))

    # ---- Player identity -------------------------------------------------
    player_full_name: str = "Theo Pennyworth"
    player_short_name: str = "Theo"
