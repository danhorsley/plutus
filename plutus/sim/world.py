"""Multi-commodity headless simulation core. No pygame, no I/O — just rules.

One World holds N Markets (one per commodity). Each tick:
  1. Every Market updates its own fundamental (independent Brownian walks
     + occasional news shocks).
  2. Margin-call scan runs against each trader's *aggregate* portfolio —
     cross-margined across all markets. Flagged traders skip their normal
     decisions this tick.
  3. For each Market (in shuffled order), we build a per-market order book:
       producer asks → consumer bid schedule → trader bids/asks → clear.
     Each market has its own call auction and its own clearing price.
  4. After all markets have cleared, post-clearing forced covers execute:
     each margin-called trader covers `force_cover_fraction` of each short
     position at that market's fresh clearing price.
  5. Mark-to-market reap: if aggregate equity <= bankruptcy_capital, the
     trader is insolvent and removed.

Capital is shared across markets (one cash pool per trader) — that's what
creates the contagion: a loss in cotton can force covering in sugar.

Inventory is per-commodity, signed (negative = short position).

Determinism: all randomness routes through self.rng (seeded from config).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from plutus.sim.config import (
    EventDef, MarketDef, RivalDef, SimConfig, Tier, TraderDef,
)


PRODUCER_ID = -1
CONSUMER_ID = -2


def _fmt_money(x: float) -> str:
    """Compact money formatting for quips: £12.3k, £1.2M, £500k etc."""
    v = abs(x)
    sign = "-" if x < 0 else ""
    if v >= 1_000_000:
        return f"{sign}\u00a3{v/1_000_000:.1f}M"
    if v >= 1_000:
        return f"{sign}\u00a3{v/1_000:.1f}k"
    return f"{sign}\u00a3{int(v)}"


@dataclass
class Trader:
    tid: int
    archetype: str
    capital: float
    inventory: Dict[str, int] = field(default_factory=dict)  # per-commodity, signed
    age: int = 0
    last_pnl: float = 0.0
    trades_done: int = 0
    margin_called: bool = False                               # transient per-tick flag

    def inv(self, name: str) -> int:
        return self.inventory.get(name, 0)


@dataclass
class Order:
    trader_id: int
    side: str                           # "bid" or "ask"
    price: float
    qty: int


@dataclass
class MarketReport:
    """Per-commodity snapshot for a single tick."""
    name: str
    fundamental: float
    castle: float
    clearing_price: Optional[float]
    volume: int
    momentum: float
    shock: float = 0.0
    supply_offered: int = 0
    demand_offered: int = 0
    bids_submitted: int = 0
    asks_submitted: int = 0
    # Post-clearing top-of-book from the *unmatched* portion (the resting
    # order book a fresh order would land into). best_bid < best_ask — a
    # proper spread. None if the unmatched book is empty on that side.
    best_bid: Optional[float] = None
    best_ask: Optional[float] = None
    top_bids: List[Tuple[float, int]] = field(default_factory=list)
    top_asks: List[Tuple[float, int]] = field(default_factory=list)


@dataclass
class ActiveEvent:
    """Runtime record of a currently-active event."""
    edef: EventDef
    affected: Tuple[str, ...]       # subset of market names this event touches
    started: int
    ends: int                       # tick at which it expires

    @property
    def name(self) -> str:
        return self.edef.name


@dataclass
class PendingEvent:
    """An event the scheduler has committed to but hasn't fired yet. Affected
    markets and duration are rolled at schedule time so rumours can reference
    them during the lead-up window before the fundamental shock hits."""
    edef: EventDef
    affected: Tuple[str, ...]
    duration: int
    scheduled_at: int
    fires_at: int
    pending_id: int = 0             # monotonic id, used by rumour mill

    @property
    def name(self) -> str:
        return self.edef.name


@dataclass
class TierUnlock:
    """Player crossed an equity threshold and unlocked a new tier. Added to
    world.pending_tier_unlocks; the UI pops these up and drains the queue
    once the player has acknowledged. Cumulative grants list is on the
    Tier itself."""
    tier_index: int
    label: str
    description: str
    grants: Tuple[str, ...]
    color: Tuple[int, int, int]
    unlocked_at_tick: int
    unlocked_at_equity: float


@dataclass
class RivalQuip:
    """A one-liner from a named rival, triggered by a player event (loss,
    ATH, overtake, etc.). Renders in the news feed in the rival's colour."""
    rival_archetype: str
    rival_short_name: str
    text: str
    color: Tuple[int, int, int]
    emitted_at: int
    trigger: str

    @property
    def expires_at(self) -> int:
        # Quips linger longer than rumours — they're flavour, not signal.
        return self.emitted_at + 60


@dataclass
class Rumour:
    """A piece of market gossip heard by the player. References either a real
    pending event (is_true=True, pending_id set) or a fabrication from the
    event library (is_true=False). fires_in_min..fires_in_max is the source's
    claim about when the event would hit, measured in ticks from emitted_at.

    `confirmed` flips to True when the underlying pending event actually
    fires — the UI uses this to recolour the rumour from "speculative" to
    "confirmed news". False rumours never confirm; they simply expire."""
    source: str                     # RumourSourceDef.name
    event_name: str
    event_display: str
    affected: Tuple[str, ...]
    fires_in_min: int
    fires_in_max: int
    is_true: bool
    pending_id: Optional[int]
    emitted_at: int
    confirmed: bool = False
    confirmed_at: Optional[int] = None

    @property
    def expires_at(self) -> int:
        return self.emitted_at + self.fires_in_max + 2


# ------------------------------------------------------------------ player

@dataclass
class FillRecord:
    """One player fill for the trade log."""
    tick: int
    commodity: str
    side: str               # "buy" or "sell"
    qty: int
    price: float


@dataclass
class PlayerLedger:
    """Accounting state for the player. Tracks cost basis per commodity,
    realised P&L, peak equity for drawdown, and a trade log."""
    starting_capital: float = 0.0
    realized_pnl: float = 0.0
    peak_equity: float = 0.0
    current_equity: float = 0.0
    cost_basis: Dict[str, float] = field(default_factory=dict)
    trade_log: List[FillRecord] = field(default_factory=list)
    bankrupt: bool = False
    bankrupt_at: Optional[int] = None

    @property
    def drawdown(self) -> float:
        """Current drawdown vs peak, as negative log-return."""
        if self.peak_equity <= 0:
            return 0.0
        return (self.current_equity - self.peak_equity) / self.peak_equity


@dataclass
class TickReport:
    tick: int
    markets: Dict[str, MarketReport] = field(default_factory=dict)
    # Aggregate / portfolio stats
    margin_calls: int = 0
    short_notional_total: float = 0.0
    total_equity: float = 0.0
    # Events telemetry
    active_events: List[ActiveEvent] = field(default_factory=list)
    events_started: List[str] = field(default_factory=list)
    events_ended: List[str] = field(default_factory=list)
    trader_counts: Dict[str, int] = field(default_factory=dict)
    trader_capital: Dict[str, float] = field(default_factory=dict)
    trader_inv_value: Dict[str, float] = field(default_factory=dict)


class Market:
    """Per-commodity state. Price discovery, supply/demand curves, momentum."""

    def __init__(self, mdef: MarketDef):
        self.mdef = mdef
        self.fundamental: float = mdef.fundamental_start
        self.castle: float = mdef.fundamental_start
        self.last_price: float = mdef.fundamental_start
        self.momentum: float = 0.0
        self.last_shock: float = 0.0
        # Mean-reversion target. Starts at the MarketDef baseline but shifts
        # permanently when a structural event (EventDef.baseline_shift != 0)
        # fires — the mechanism for durable multi-year price regimes.
        self.baseline: float = mdef.fundamental_baseline

        # Post-clearing resting book (the *unmatched* portion of the auction).
        # best_bid / best_ask form a proper spread (best_bid < best_ask); the
        # top_bids / top_asks ladders are aggregated from unmatched units so
        # the UI shows what a fresh order would actually land into, not the
        # already-cleared matched region.
        self.best_bid: Optional[float] = None       # highest unmatched bid
        self.best_ask: Optional[float] = None       # lowest unmatched ask
        self.top_bids: List[Tuple[float, int]] = [] # top 5 unmatched bid levels, descending
        self.top_asks: List[Tuple[float, int]] = [] # top 5 unmatched ask levels, ascending

    @property
    def name(self) -> str:
        return self.mdef.name


class World:
    def __init__(self, config: SimConfig):
        self.cfg = config
        self.rng = random.Random(config.seed)
        self.tick: int = 0

        if not config.markets:
            raise ValueError("SimConfig.markets is empty — need at least one MarketDef")
        names = [m.name for m in config.markets]
        if len(set(names)) != len(names):
            raise ValueError("duplicate market names in SimConfig.markets")

        self.markets: Dict[str, Market] = {m.name: Market(m) for m in config.markets}

        self.trader_defs: Dict[str, TraderDef] = {t.name: t for t in config.traders}
        if len(self.trader_defs) != len(config.traders):
            raise ValueError("duplicate trader archetype names in SimConfig.traders")

        # Merge rival archetypes into trader_defs so _decide can find their
        # parameters. Each rival must have a unique archetype name and
        # initial_count=1 (rivals are singletons, not populations).
        self.rival_defs: Dict[str, RivalDef] = {}
        for rdef in config.rivals:
            aname = rdef.trader.name
            if aname in self.trader_defs:
                raise ValueError(
                    f"rival archetype {aname!r} collides with an existing "
                    f"trader archetype"
                )
            if rdef.trader.initial_count != 1:
                raise ValueError(
                    f"rival {rdef.full_name!r} must have initial_count=1"
                )
            self.trader_defs[aname] = rdef.trader
            self.rival_defs[aname] = rdef

        self.traders: List[Trader] = []
        # Filled during _populate(): archetype name → the single named Trader.
        self.rivals: Dict[str, Trader] = {}
        self.last_report: Optional[TickReport] = None

        # Events
        self.event_defs: Dict[str, EventDef] = {e.name: e for e in config.events}
        self.active_events: List[ActiveEvent] = []
        self.pending_events: List[PendingEvent] = []  # scheduled but not yet fired
        self.event_history: List[ActiveEvent] = []    # persistent log of every event that fired
        self._next_pending_id: int = 0                # monotonic, for rumour tracking
        self.rumours: List[Rumour] = []
        # Per (source, pending_id) dedup so the same source doesn't leak the
        # same pending event repeatedly. Cleared when the pending promotes.
        self._rumour_emitted_keys: Set[Tuple[str, int]] = set()

        # Rival commentary state.
        self.rival_quips: List[RivalQuip] = []
        # Last tick each (rival_archetype, trigger) fired — enforces cooldown.
        self._quip_cooldown: Dict[Tuple[str, str], int] = {}
        # Previous-tick snapshot: which rivals were ahead of the player, used
        # to detect overtakes.
        self._rivals_ahead_of_player: Set[str] = set()
        self._prev_player_peak: float = 0.0
        self._prev_player_equity: float = 0.0

        # Tier ladder state. Tiers are sorted ascending by threshold; the
        # player's current tier is the highest tier whose threshold their
        # equity equals or exceeds. Crossings into a new tier are queued
        # on `pending_tier_unlocks` for the UI to pop up.
        self._tiers_sorted: List[Tier] = sorted(
            config.tiers, key=lambda t: t.threshold
        )
        self._current_tier_idx: int = 0
        self.pending_tier_unlocks: List[TierUnlock] = []
        self._maint_spike_this_tick: float = 0.0   # raised by panic events on start

        # Player (optional)
        self.player: Optional[Trader] = None
        self.player_ledger: Optional[PlayerLedger] = None
        # Per-commodity queue of orders placed by the player between ticks.
        # Drained into the per-market auctions during step(); unfilled orders
        # expire at the end of the tick.
        self.player_orders: Dict[str, List[Order]] = {}

        self._next_tid: int = 0
        self._populate()

    # ------------------------------------------------------------------ setup

    def _populate(self) -> None:
        for tdef in self.cfg.traders:
            for _ in range(tdef.initial_count):
                inv = {name: tdef.start_inventory for name in self.markets}
                self.traders.append(Trader(
                    tid=self._issue_tid(),
                    archetype=tdef.name,
                    capital=tdef.start_capital,
                    inventory=inv,
                ))
        # Rivals: exactly one named trader per RivalDef, tracked separately
        # so the leaderboard / commentary system can reference them by name.
        for rdef in self.cfg.rivals:
            tdef = rdef.trader
            inv = {name: tdef.start_inventory for name in self.markets}
            t = Trader(
                tid=self._issue_tid(),
                archetype=tdef.name,
                capital=tdef.start_capital,
                inventory=inv,
            )
            self.traders.append(t)
            self.rivals[tdef.name] = t

    def _issue_tid(self) -> int:
        tid = self._next_tid
        self._next_tid += 1
        return tid

    # ------------------------------------------------------------ player API

    def create_player(self, starting_capital: float = 10000.0) -> Trader:
        """Spawn the player as a Trader with archetype='player'. Skipped by
        the AI decision loop; orders come via queue_player_order()."""
        inv = {name: 0 for name in self.markets}
        p = Trader(
            tid=self._issue_tid(),
            archetype="player",
            capital=starting_capital,
            inventory=inv,
        )
        self.traders.append(p)
        self.player = p
        self.player_ledger = PlayerLedger(
            starting_capital=starting_capital,
            current_equity=starting_capital,
            peak_equity=starting_capital,
        )
        return p

    def _player_equity(self) -> float:
        """Mark-to-market equity of the player: cash + inventory at last_price.
        Used for bankroll-scaled sizing; returns 0 if no player."""
        if self.player is None:
            return 0.0
        return self._trader_equity(self.player)

    def _trader_equity(self, t: Trader) -> float:
        total = t.capital
        for n, qty in t.inventory.items():
            total += qty * self.markets[n].last_price
        return total

    def current_tier(self) -> Tier:
        """Tier the player is currently in — highest tier whose equity
        threshold they've met."""
        return self._tiers_sorted[self._current_tier_idx]

    def next_tier(self) -> Optional[Tier]:
        """The next tier up, if any remain. For UI progress displays."""
        if self._current_tier_idx + 1 >= len(self._tiers_sorted):
            return None
        return self._tiers_sorted[self._current_tier_idx + 1]

    def tier_grants(self, grant: str) -> bool:
        """True if the player's current tier includes the given capability."""
        return grant in self.current_tier().grants

    def _check_tier_unlocks(self) -> None:
        """Called after player equity is updated each tick. Any threshold
        crossed since the last check emits a TierUnlock onto the pending
        queue. The UI drains this queue as it shows pop-ups."""
        if self.player_ledger is None:
            return
        equity = self.player_ledger.current_equity
        idx = self._current_tier_idx
        while (idx + 1 < len(self._tiers_sorted)
               and equity >= self._tiers_sorted[idx + 1].threshold):
            idx += 1
            tier = self._tiers_sorted[idx]
            self.pending_tier_unlocks.append(TierUnlock(
                tier_index=idx,
                label=tier.label,
                description=tier.description,
                grants=tier.grants,
                color=tier.color,
                unlocked_at_tick=self.tick,
                unlocked_at_equity=equity,
            ))
        self._current_tier_idx = idx

    def leaderboard(self) -> List[Tuple[str, str, float, bool, Tuple[int, int, int]]]:
        """Rivals + player ranked by mark-to-market equity, richest first.
        Returns tuples of (short_name, full_name, equity, is_player, color)."""
        rows: List[Tuple[str, str, float, bool, Tuple[int, int, int]]] = []
        for aname, trader in self.rivals.items():
            rdef = self.rival_defs[aname]
            rows.append((
                rdef.short_name, rdef.full_name,
                self._trader_equity(trader), False,
                rdef.trader.color,
            ))
        if self.player is not None and self.player in self.traders:
            rows.append((
                self.cfg.player_short_name, self.cfg.player_full_name,
                self._trader_equity(self.player), True,
                (240, 200, 120),                       # gold for Theo
            ))
        rows.sort(key=lambda r: r[2], reverse=True)
        return rows

    def _player_size_cap(self, price_ref: float) -> int:
        """Max qty the player may submit in a single order given their equity.
        At low equity the player is near-price-taker; influence grows smoothly
        to `bankroll_max_size_frac` of equity at/above `bankroll_influence_scale`.
        Tier "whale_size" grant raises the ceiling from the baseline max to
        30% of equity once the player reaches the appropriate threshold."""
        scale = self.cfg.bankroll_influence_scale
        if scale <= 0:
            return 10**9                                    # cap disabled
        equity = max(0.0, self._player_equity())
        influence = min(1.0, equity / scale)
        max_frac = self.cfg.bankroll_max_size_frac
        if self.tier_grants("whale_size"):
            max_frac = max(max_frac, 0.30)
        size_frac = (
            self.cfg.bankroll_min_size_frac
            + (max_frac - self.cfg.bankroll_min_size_frac) * influence
        )
        notional_cap = equity * size_frac
        return max(1, int(notional_cap / max(price_ref, 1e-6)))

    def queue_player_order(self, side: str, commodity: str, qty: int,
                            price: float) -> Tuple[bool, str]:
        """Queue a player order for the next tick's auction.

        Returns (accepted, message). `side` is 'bid' or 'ask'. V1 is long-only:
        sells are clamped to current inventory; buys are clamped to what the
        cash balance can afford.
        """
        if self.player is None:
            return False, "no player"
        if self.player_ledger is not None and self.player_ledger.bankrupt:
            return False, "player bankrupt"
        if commodity not in self.markets:
            return False, f"unknown commodity {commodity!r}"
        if side not in ("bid", "ask"):
            return False, f"side must be bid/ask"
        if qty <= 0 or price <= 0:
            return False, "qty and price must be positive"

        last = max(self.markets[commodity].last_price, 1e-6)

        if side == "ask":
            available = self.player.inv(commodity)
            if self.tier_grants("short"):
                # Shorting unlocked: selling beyond inventory opens a short up
                # to the aggregate short_cap_mult * capital limit (shared
                # with AI traders). Budget across all 6 commodities equally.
                short_room = 0
                if self.cfg.enable_shorting and self.player.capital > 0:
                    max_short_notional = (
                        self.cfg.short_cap_mult * self.player.capital
                    )
                    current_short_notional = sum(
                        -qty2 * self.markets[n].last_price
                        for n, qty2 in self.player.inventory.items()
                        if qty2 < 0
                    )
                    remaining = max(
                        0.0, max_short_notional - current_short_notional
                    )
                    per_market = remaining / max(1, len(self.markets))
                    short_room = int(per_market / last)
                max_sellable = max(0, available) + short_room
                if max_sellable <= 0:
                    return False, "no capacity to sell (margin exhausted)"
                if qty > max_sellable:
                    qty = max_sellable
            else:
                if available <= 0:
                    return False, f"no {commodity} to sell \u2014 shorting unlocks at Tier 1"
                if qty > available:
                    qty = available

        if side == "bid":
            # Worst-case cost is the submitted limit, but cap at a slippage
            # multiple of last_price so intentionally-aggressive "market"
            # bids (limit set 10× above last) aren't starved to 0 qty by an
            # overestimate of cost. Passive limits (price < last_price) still
            # use last_price as the reference.
            slippage_cap = last * self.cfg.player_bid_slippage_cap
            reference = min(max(price, last), slippage_cap)
            max_affordable = int(self.player.capital / reference)
            if max_affordable <= 0:
                return False, "insufficient cash"
            if qty > max_affordable:
                qty = max_affordable

        # Bankroll-scaled single-order cap (applies to bids and asks). Keeps
        # small-equity players as price-takers; only significant bankrolls
        # can submit size large enough to meaningfully move the auction.
        size_cap = self._player_size_cap(last)
        if qty > size_cap:
            qty = size_cap

        self.player_orders.setdefault(commodity, []).append(
            Order(self.player.tid, side, price, qty)
        )
        return True, "queued"

    def cancel_player_orders(self) -> int:
        """Cancel all pending player orders. Returns count cancelled."""
        n = sum(len(v) for v in self.player_orders.values())
        self.player_orders.clear()
        return n

    def pending_player_orders(self) -> List[Tuple[str, Order]]:
        """Flat list of (commodity, Order) for UI display."""
        out: List[Tuple[str, Order]] = []
        for name, orders in self.player_orders.items():
            for o in orders:
                out.append((name, o))
        return out

    def _record_player_trade(self, commodity: str, delta: int, price: float,
                              inv_before: int) -> None:
        """Update the player's cost-basis and realised P&L after a fill.
        Handles long and short positions symmetrically — cost_basis[commodity]
        always holds the weighted-average entry price of the current
        position (long or short), and realized_pnl accrues on any closing
        volume. `delta` is signed: +N bought, -N sold."""
        ledger = self.player_ledger
        if ledger is None:
            return
        inv_after = inv_before + delta

        # 1) Buying while long (or flat) — extend/open a long at price.
        if delta > 0 and inv_before >= 0:
            old_total = ledger.cost_basis.get(commodity, 0.0) * inv_before
            ledger.cost_basis[commodity] = (
                (old_total + price * delta) / inv_after
            )
            side = "buy"

        # 2) Selling while short (or flat) — extend/open a short at price.
        elif delta < 0 and inv_before <= 0:
            short_before = -inv_before               # qty already short
            short_added = -delta
            new_short = short_before + short_added
            old_avg = ledger.cost_basis.get(commodity, 0.0)
            ledger.cost_basis[commodity] = (
                (old_avg * short_before + price * short_added) / new_short
            )
            side = "sell"

        # 3) Selling into a long — realize PnL; possibly flip to short.
        elif delta < 0 and inv_before > 0:
            sold = -delta
            long_avg = ledger.cost_basis.get(commodity, price)
            closed = min(sold, inv_before)
            ledger.realized_pnl += (price - long_avg) * closed
            extra_short = sold - closed
            if extra_short > 0:
                # Position flipped long → short; new basis = fill price.
                ledger.cost_basis[commodity] = price
            elif inv_after == 0:
                ledger.cost_basis.pop(commodity, None)
            side = "sell"

        # 4) Buying to cover a short — realize PnL; possibly flip to long.
        else:   # delta > 0 and inv_before < 0
            bought = delta
            short_avg = ledger.cost_basis.get(commodity, price)
            short_before = -inv_before
            closed = min(bought, short_before)
            ledger.realized_pnl += (short_avg - price) * closed
            extra_long = bought - closed
            if extra_long > 0:
                # Position flipped short → long; new basis = fill price.
                ledger.cost_basis[commodity] = price
            elif inv_after == 0:
                ledger.cost_basis.pop(commodity, None)
            side = "buy"

        ledger.trade_log.append(FillRecord(
            tick=self.tick, commodity=commodity,
            side=side, qty=abs(delta), price=price,
        ))

    # --------------------------------------------------------------- tick loop

    def step(self) -> TickReport:
        """Advance every market by one trading day."""
        # 0. Reset per-tick transient flags (incl. margin spike from events).
        self._maint_spike_this_tick = 0.0
        for t in self.traders:
            t.margin_called = False
        for m in self.markets.values():
            m.last_shock = 0.0

        # 1. Event lifecycle. Expire old ones, schedule any new arrivals,
        #    emit rumours against the current pending set, then promote
        #    pending events whose lead time has matured. Must happen before
        #    fundamental updates so shocks bake in this tick.
        events_ended = self._expire_events()
        self._maybe_schedule_event()
        self._expire_rumours()
        self._emit_rumours()
        events_started = self._promote_pending_events()

        # 2. Update each market's fundamental (with effective vol from events).
        for m in self.markets.values():
            self._update_fundamental(m)

        # 3. Aggregate margin-call scan BEFORE any clearings. Uses last-tick
        #    prices so the trigger is deterministic from end-of-previous-tick
        #    state. Panic events raise the maintenance threshold this tick.
        margin_called_tids = self._margin_calls_aggregate()

        # 4. Per-market auction pass. Shuffle order just to avoid the first
        #    market always being "first" even though clearings are independent.
        market_names = list(self.markets.keys())
        self.rng.shuffle(market_names)

        market_reports: Dict[str, MarketReport] = {}
        for name in market_names:
            m = self.markets[name]
            market_reports[name] = self._tick_market(m, margin_called_tids)

        # 5. Post-clearing forced covers. Happens at each market's fresh
        #    clearing price, no feedback into auction pricing.
        if margin_called_tids:
            self._execute_forced_covers(margin_called_tids)

        # 6. Age traders.
        for t in self.traders:
            t.age += 1

        # 7. Mark-to-market reap.
        self._reap()

        # 7b. Player equity / bankruptcy bookkeeping.
        if self.player_ledger is not None:
            if self.player is not None and self.player in self.traders:
                inv_val = sum(
                    qty * self.markets[n].last_price
                    for n, qty in self.player.inventory.items()
                )
                self.player_ledger.current_equity = self.player.capital + inv_val
                self.player_ledger.peak_equity = max(
                    self.player_ledger.peak_equity, self.player_ledger.current_equity
                )
            elif not self.player_ledger.bankrupt:
                self.player_ledger.bankrupt = True
                self.player_ledger.bankrupt_at = self.tick

        # 7c. Any unqueued player orders (for markets with no auction this
        # tick, shouldn't happen, but defensive) are dropped.
        self.player_orders.clear()

        # 7c2. Tier ladder check. Detect any equity threshold crossings and
        # queue TierUnlock events for the UI pop-up.
        self._check_tier_unlocks()

        # 7d. Rival commentary. Check triggers against the updated player
        # state, emit quips (with cooldown + probability gating), and age out
        # stale ones. Skipped entirely when there's no player.
        self._expire_quips()
        if self.player is not None and self.player_ledger is not None:
            triggers = self._detect_player_triggers()
            self._emit_rival_quips(triggers)

        # 8. Aggregate telemetry and build report.
        short_notional = 0.0
        total_equity = 0.0
        for t in self.traders:
            inv_val = sum(qty * self.markets[n].last_price
                          for n, qty in t.inventory.items())
            total_equity += t.capital + inv_val
            for n, qty in t.inventory.items():
                if qty < 0:
                    short_notional += -qty * self.markets[n].last_price

        report = TickReport(
            tick=self.tick,
            markets=market_reports,
            margin_calls=len(margin_called_tids),
            short_notional_total=short_notional,
            total_equity=total_equity,
            active_events=list(self.active_events),
            events_started=events_started,
            events_ended=events_ended,
        )
        self._fill_trader_stats(report)
        self.last_report = report
        self.tick += 1
        return report

    # --------------------------------------------------- per-market tick

    def _tick_market(self, m: Market, skip_tids: set) -> MarketReport:
        bids: List[Order] = []
        asks: List[Order] = []

        supply_q = self._producer_orders(m, asks)
        demand_q = self._consumer_orders(m, bids)

        # Drain player's queued orders for this market. Unfilled orders
        # expire at end of tick (same rule as all other traders).
        for o in self.player_orders.pop(m.name, []):
            if o.side == "bid":
                bids.append(o)
            else:
                asks.append(o)

        # AI traders in randomised order. Player is skipped — their orders
        # arrive via the queue above.
        order = list(self.traders)
        self.rng.shuffle(order)
        for t in order:
            if t.tid in skip_tids:
                continue
            if t is self.player:
                continue
            self._decide(t, m, bids, asks)

        # Snapshot player inventory before clearing so we can detect fills.
        player_inv_before = self.player.inv(m.name) if self.player is not None else 0

        clearing_price, volume = self._clear(m, bids, asks)

        # If the player filled any units, update their ledger.
        if clearing_price is not None and self.player is not None \
                and self.player_ledger is not None:
            delta = self.player.inv(m.name) - player_inv_before
            if delta != 0:
                self._record_player_trade(m.name, delta, clearing_price, player_inv_before)

        if clearing_price is not None:
            self._update_momentum(m, clearing_price)
            m.last_price = clearing_price
        else:
            m.momentum *= (1.0 - m.mdef.momentum_alpha)

        # Update castle AFTER clearing. Target is a blend of realised price
        # and fundamental (not pure price) so the narrative has a permanent
        # gravity term toward truth. Stops castle from decohering unboundedly
        # over multi-year horizons.
        a = m.mdef.castle_alpha
        beta = m.mdef.castle_truth_beta
        target = beta * m.last_price + (1.0 - beta) * m.fundamental
        m.castle = (1.0 - a) * m.castle + a * target

        return MarketReport(
            name=m.name,
            fundamental=m.fundamental,
            castle=m.castle,
            clearing_price=clearing_price,
            volume=volume,
            momentum=m.momentum,
            shock=m.last_shock,
            supply_offered=supply_q,
            demand_offered=demand_q,
            bids_submitted=len(bids),
            asks_submitted=len(asks),
            best_bid=m.best_bid,
            best_ask=m.best_ask,
            top_bids=list(m.top_bids),
            top_asks=list(m.top_asks),
        )

    # ---------------------------------------------------- fundamental + moves

    def _update_fundamental(self, m: Market) -> None:
        md = m.mdef
        log_pull = md.fundamental_reversion * math.log(
            max(m.baseline, 1e-6) / max(m.fundamental, 1e-6)
        )
        vol = md.fundamental_vol * self._event_mult(m.name, "fundamental_vol_mult")
        shock = self.rng.gauss(0.0, vol)
        # NB: don't clobber m.last_shock here if an event already wrote to it
        # this tick (fundamental_shock on event start). We clear it in the
        # event pipeline at the start of each tick.
        if md.shock_prob > 0 and self.rng.random() < md.shock_prob:
            big = self.rng.gauss(0.0, md.shock_sigma)
            shock += big
            m.last_shock = big                      # natural news-shock
        m.fundamental *= math.exp(log_pull + shock)
        m.fundamental = max(m.fundamental, 1e-6)

    def _update_momentum(self, m: Market, new_price: float) -> None:
        ret = math.log(max(new_price, 1e-6) / max(m.last_price, 1e-6))
        a = m.mdef.momentum_alpha
        m.momentum = (1.0 - a) * m.momentum + a * ret

    # ------------------------------------------------------------ pseudo-sides

    # Producer supply curve — 3 tiers with rising marginal cost. Realistic
    # (marginal producers at higher cost levels) AND populates the "above
    # clearing" ask book with a standing reserve, so the resting book
    # almost always shows sell interest above the current market even when
    # no trader has bearish conviction.
    _PRODUCER_TIERS: Tuple[Tuple[float, float], ...] = (
        (1.00, 0.58),    # (cost multiplier, fraction of total supply)
        (1.35, 0.22),
        (1.90, 0.12),    # marginal producers
        (3.00, 0.06),    # deep reserve — almost never clears
        (4.50, 0.02),    # disaster-price ceiling — keeps book alive in shocks
    )

    def _producer_orders(self, m: Market, asks: List[Order]) -> int:
        md = m.mdef
        supply_mean = md.supply_mean * self._event_mult(m.name, "supply_mean_mult")
        supply_sigma = md.supply_sigma * self._event_mult(m.name, "supply_sigma_mult")
        supply_cost = md.supply_cost * self._event_mult(m.name, "supply_cost_mult")
        total = int(round(self.rng.gauss(supply_mean, supply_sigma)))
        total = max(0, total)
        if total <= 0:
            return 0
        for mult, frac in self._PRODUCER_TIERS:
            tier_q = int(total * frac)
            if tier_q > 0:
                asks.append(Order(PRODUCER_ID, "ask", supply_cost * mult, tier_q))
        return total

    def _consumer_orders(self, m: Market, bids: List[Order]) -> int:
        md = m.mdef
        intercept = md.demand_intercept * self._event_mult(m.name, "demand_intercept_mult")
        total = 0
        prev_cum = 0.0
        for p in range(int(md.demand_max_price), 0, -1):
            demand_at_p = intercept - md.demand_slope * p
            if demand_at_p <= 0:
                continue
            cum = demand_at_p
            bracket = int(cum) - int(prev_cum)
            if bracket > 0:
                bids.append(Order(CONSUMER_ID, "bid", float(p), bracket))
                total += bracket
            prev_cum = cum
        return total

    def _event_mult(self, market_name: str, field: str) -> float:
        """Compose multiplicative event effects on a named field for the
        given market. Multipliers from every currently-active event that
        affects this market are multiplied together."""
        mult = 1.0
        for ae in self.active_events:
            if market_name not in ae.affected:
                continue
            mult *= getattr(ae.edef, field, 1.0)
        return mult

    # -------------------------------------------------- trader decision func

    def _decide(self, t: Trader, m: Market,
                bids: List[Order], asks: List[Order]) -> None:
        """Compute this trader's belief for commodity `m` and submit an
        order if perceived mispricing exceeds trade_threshold. Capital is
        shared across markets — per-market decisions can overcommit and the
        reap rule cleans up insolvency at end of tick."""
        tdef = self.trader_defs[t.archetype]

        # Skip bankrupt traders — reap will cull them.
        total_equity = t.capital + sum(
            qty * self.markets[n].last_price for n, qty in t.inventory.items()
        )
        if total_equity <= self.cfg.bankruptcy_capital and \
           all(qty == 0 for qty in t.inventory.values()):
            return

        # Perceived fundamental blends exogenous truth with narrative castle.
        aw = tdef.anchor_weight
        perceived_fund = aw * m.fundamental + (1.0 - aw) * m.castle

        value_pull = tdef.value_weight * (
            perceived_fund / max(m.last_price, 1e-6) - 1.0
        )
        momentum_drive = (tdef.momentum_weight + tdef.mood_sensitivity) * m.momentum
        noise = self.rng.gauss(0.0, tdef.noise_sigma)

        belief = m.last_price * (1.0 + value_pull + momentum_drive + noise)
        belief = max(belief, 1e-3)

        gap = (belief - m.last_price) / max(m.last_price, 1e-6)
        conviction = min(1.0, abs(gap) * 20.0)

        # Per-market budget = risk_tolerance / sqrt(N) across commodities
        # (Markowitz-style diversification scaling). For N=1 this is the full
        # risk_tolerance; for N=4 it's half per market (total potential
        # commitment ≈ 2× risk_tolerance across portfolio). Keeps per-market
        # activity thick enough for meaningful price discovery without
        # letting a trader go 4× leveraged by accident.
        n_markets = len(self.markets)
        per_market_frac = tdef.risk_tolerance / max(1.0, math.sqrt(n_markets))

        # How much inventory / short capacity is available for an ask.
        def ask_pool() -> int:
            long_avail = max(0, t.inv(m.name))
            short_cap = 0
            if self.cfg.enable_shorting and t.capital > 0:
                max_short_notional = self.cfg.short_cap_mult * t.capital
                current_short_notional = sum(
                    -qty * self.markets[n].last_price
                    for n, qty in t.inventory.items() if qty < 0
                )
                remaining_notional = max(0.0, max_short_notional - current_short_notional)
                per_market_short = remaining_notional / max(1, n_markets)
                short_cap = int(per_market_short / max(m.last_price, 1e-6))
            return long_avail + short_cap

        hs = tdef.quote_half_spread
        pf = tdef.passive_size_frac

        # Tight market-making quote near last_price. Fires every tick for
        # dedicated market-makers (tdef.always_quote = True, typically
        # jobbers); for everyone else only when inside trade_threshold
        # (i.e. no directional conviction). Keeps the near-clearing book
        # populated so the displayed spread stays tight even when active
        # traders' beliefs and passive quotes sit far from the market.
        if hs > 0 and pf > 0 and (
            tdef.always_quote or abs(gap) <= tdef.trade_threshold
        ):
            # Market-makers quote tighter; other quiet quoters sit wider so
            # they're not eaten by normal daily noise.
            tight_floor = 0.012 if tdef.always_quote else 0.02
            quiet_spread = max(hs * 3.0, tight_floor)
            quiet_qty = max(1, int(tdef.max_order_size * 0.10))
            quiet_ask_price = max(m.last_price * (1.0 + quiet_spread), 1e-3)
            quiet_bid_price = max(m.last_price * (1.0 - quiet_spread), 1e-3)
            pool_now = ask_pool()
            ask_qty = min(quiet_qty, pool_now)
            if ask_qty >= 1:
                asks.append(Order(t.tid, "ask", quiet_ask_price, ask_qty))
            budget_q = max(t.capital, 0.0) * per_market_frac
            if budget_q > 0:
                bid_qty = min(quiet_qty, int(budget_q / quiet_bid_price))
                if bid_qty >= 1:
                    bids.append(Order(t.tid, "bid", quiet_bid_price, bid_qty))

        if gap > tdef.trade_threshold:
            # Aggressive bid at belief, passive ask a half-spread above.
            budget = max(t.capital, 0.0) * per_market_frac
            if budget <= 0 or belief <= 0:
                return
            max_qty_affordable = int(budget / belief)
            if max_qty_affordable < 1:
                return
            qty = min(tdef.max_order_size, max_qty_affordable)
            qty = max(1, int(round(qty * conviction)))
            bids.append(Order(t.tid, "bid", belief, qty))

            if hs > 0 and pf > 0:
                passive_qty = max(1, int(qty * pf))
                pool = ask_pool()
                passive_qty = min(passive_qty, pool)
                if passive_qty >= 1:
                    asks.append(Order(t.tid, "ask", belief * (1.0 + hs), passive_qty))

        elif gap < -tdef.trade_threshold:
            # Aggressive ask at belief, passive bid a half-spread below.
            pool = ask_pool()
            if pool < 1:
                return
            # Sell qty ties to this commodity's pool, not portfolio capital —
            # no sqrt(N) scaling needed on the sell side.
            max_qty = max(1, int(pool * tdef.risk_tolerance))
            qty = min(tdef.max_order_size, max_qty, pool)
            qty = max(1, int(round(qty * conviction)))
            asks.append(Order(t.tid, "ask", belief, qty))

            if hs > 0 and pf > 0:
                passive_bid_price = belief * (1.0 - hs)
                budget = max(t.capital, 0.0) * per_market_frac
                if budget > 0 and passive_bid_price > 0:
                    passive_qty = max(1, int(qty * pf))
                    max_afford = int(budget / passive_bid_price)
                    passive_qty = min(passive_qty, max_afford)
                    if passive_qty >= 1:
                        bids.append(Order(t.tid, "bid", passive_bid_price, passive_qty))

    # --------------------------------------------------------- call auction

    def _clear(self, m: Market, bids: List[Order], asks: List[Order]
               ) -> Tuple[Optional[float], int]:
        """Uniform-price call auction. Same rule as single-commodity V1."""
        if not bids or not asks:
            return None, 0

        bid_units: List[Tuple[float, int]] = []
        for o in bids:
            for _ in range(o.qty):
                bid_units.append((o.price, o.trader_id))
        ask_units: List[Tuple[float, int]] = []
        for o in asks:
            for _ in range(o.qty):
                ask_units.append((o.price, o.trader_id))

        bid_units.sort(key=lambda x: (-x[0], x[1]))
        ask_units.sort(key=lambda x: (x[0], x[1]))

        n = 0
        last_bid = None
        last_ask = None
        for i in range(min(len(bid_units), len(ask_units))):
            bp, _ = bid_units[i]
            ap, _ = ask_units[i]
            if bp >= ap:
                n = i + 1
                last_bid = bp
                last_ask = ap
            else:
                break

        if n == 0 or last_bid is None or last_ask is None:
            m.top_bids = []
            m.top_asks = []
            m.best_bid = None
            m.best_ask = None
            return None, 0

        # Snap to fundamental when the marginal pair is producer↔consumer
        # only (no real trader in the last matched units). Prevents the
        # wide-spread trap where the midpoint freezes the market above truth.
        trader_in_marginal = False
        for i in range(n):
            _, bid_tid = bid_units[i]
            _, ask_tid = ask_units[i]
            if bid_tid >= 0 or ask_tid >= 0:
                trader_in_marginal = True
                break

        if trader_in_marginal:
            clearing_price = 0.5 * (last_bid + last_ask)
        else:
            clearing_price = max(last_ask, min(last_bid, m.fundamental))

        # Top-of-book centred on clearing. Bids at or below clearing show as
        # the "bid book" (green, below), asks at or above show as the "ask
        # book" (red, above) — a standard order-book layout. This works
        # regardless of match status: even when one side is fully consumed
        # by the auction, we still surface price levels on both sides of
        # clearing so the player sees real depth rather than an empty side.
        def top_levels(units: List[Tuple[float, int]], descending: bool,
                       top_n: int = 5) -> List[Tuple[float, int]]:
            if not units:
                return []
            levels: Dict[float, int] = {}
            for p, _ in units:
                levels[p] = levels.get(p, 0) + 1
            return sorted(
                levels.items(), key=lambda x: -x[0] if descending else x[0]
            )[:top_n]

        bids_below = [u for u in bid_units if u[0] <= clearing_price]
        asks_above = [u for u in ask_units if u[0] >= clearing_price]
        # On sharp price moves, quiet quotes can fall outside the
        # clearing-based filter — fall back to the unmatched portion on
        # that side so the book never goes visually empty.
        if not asks_above:
            asks_above = ask_units[n:]
        if not bids_below:
            bids_below = bid_units[n:]
        m.top_bids = top_levels(bids_below, descending=True)
        m.top_asks = top_levels(asks_above, descending=False)
        m.best_bid = m.top_bids[0][0] if m.top_bids else None
        m.best_ask = m.top_asks[0][0] if m.top_asks else None

        # Execute trades.
        traders_by_id: Dict[int, Trader] = {t.tid: t for t in self.traders}
        for _, tid in bid_units[:n]:
            if tid == CONSUMER_ID:
                continue
            t = traders_by_id.get(tid)
            if t is None:
                continue
            t.capital -= clearing_price
            t.inventory[m.name] = t.inv(m.name) + 1
            t.trades_done += 1

        for _, tid in ask_units[:n]:
            if tid == PRODUCER_ID:
                continue
            t = traders_by_id.get(tid)
            if t is None:
                continue
            t.capital += clearing_price
            t.inventory[m.name] = t.inv(m.name) - 1
            t.trades_done += 1

        return clearing_price, n

    # ------------------------------------------------------ margin calls

    def _margin_calls_aggregate(self) -> set:
        """Cross-margined margin-call scan. Aggregate equity and short notional
        across all markets. A panic event active this tick can elevate the
        maintenance threshold, triggering mass squeeze."""
        called = set()
        if not self.cfg.enable_shorting:
            return called
        maint = max(self.cfg.maintenance_margin, self._maint_spike_this_tick)
        # The player, when they hold the "thin_margin" tier grant, is checked
        # against a reduced maintenance threshold — halved from the default.
        player_tid = self.player.tid if self.player is not None else None
        player_maint = maint
        if self.tier_grants("thin_margin"):
            player_maint = max(
                self._maint_spike_this_tick, self.cfg.maintenance_margin * 0.5,
            )
        for t in self.traders:
            inv_val = 0.0
            short_notional = 0.0
            for n, qty in t.inventory.items():
                p = self.markets[n].last_price
                inv_val += qty * p
                if qty < 0:
                    short_notional += -qty * p
            if short_notional <= 0:
                continue
            equity = t.capital + inv_val
            threshold = player_maint if t.tid == player_tid else maint
            if equity / short_notional < threshold:
                t.margin_called = True
                called.add(t.tid)
        return called

    def _execute_forced_covers(self, called_tids: set) -> None:
        """Post-clearing partial cover of every short position in a
        margin-called trader's portfolio. Each short is reduced by
        force_cover_fraction at that commodity's fresh clearing price."""
        frac = self.cfg.force_cover_fraction
        traders_by_id = {t.tid: t for t in self.traders}
        for tid in called_tids:
            t = traders_by_id.get(tid)
            if t is None:
                continue
            for n, qty in list(t.inventory.items()):
                if qty >= 0:
                    continue
                m = self.markets[n]
                if m.last_price <= 0:
                    continue
                cover_qty = max(1, int(math.ceil(-qty * frac)))
                cover_qty = min(cover_qty, -qty)
                t.capital -= cover_qty * m.last_price
                t.inventory[n] = qty + cover_qty

    # ------------------------------------------------------------ event lifecycle

    def _expire_events(self) -> List[str]:
        """Remove events whose duration has run out. Trigger on_expire_spawn
        for each. Returns names of expired events (for telemetry)."""
        ended: List[str] = []
        still_active: List[ActiveEvent] = []
        spawned: List[EventDef] = []
        for ae in self.active_events:
            if self.tick >= ae.ends:
                ended.append(ae.edef.name)
                # Clear per-market last_shock markers that this event wrote on
                # start? No — shocks are point-in-time, renderer already showed them.
                if ae.edef.on_expire_spawn:
                    spawn_edef = self.event_defs.get(ae.edef.on_expire_spawn)
                    if spawn_edef is not None:
                        spawned.append(spawn_edef)
            else:
                still_active.append(ae)
        self.active_events = still_active
        # Apply spawned follow-ups immediately so they're in active_events
        # before this tick's fundamental update runs.
        for edef in spawned:
            self._start_event(edef, via_spawn=True)
        return ended

    def _maybe_schedule_event(self) -> None:
        """Poisson-ish arrival. If an event rolls, commit its affected markets
        and duration now (so the rumour mill can reference them during the
        lead-up), then append to `pending_events`. With rumour_lead_max == 0
        the event fires same tick via `_promote_pending_events` — identical
        to the legacy immediate-fire path (same RNG sequence)."""
        if self.cfg.event_rate_per_tick <= 0:
            return
        if self.rng.random() >= self.cfg.event_rate_per_tick:
            return
        eligible = self._eligible_events()
        if not eligible:
            return
        edef = self._weighted_pick(eligible)
        if edef is None:
            return

        # Resolve affected markets now (locks in the rumour's target).
        market_names = list(self.markets.keys())
        if edef.system_wide:
            affected: Tuple[str, ...] = tuple(market_names)
        else:
            pool = ([c for c in edef.applicable_commodities if c in self.markets]
                    if edef.applicable_commodities else market_names)
            if not pool:
                return
            affected = (self.rng.choice(pool),)

        # Optional lead time. Skip the randint call entirely when disabled
        # so the RNG sequence matches legacy behaviour for lead-0 events.
        if edef.rumour_lead_max > 0:
            lead = self.rng.randint(
                max(0, edef.rumour_lead_min), max(0, edef.rumour_lead_max)
            )
        else:
            lead = 0

        duration = self.rng.randint(
            max(1, edef.duration_min), max(1, edef.duration_max)
        )

        pe_id = self._next_pending_id
        self._next_pending_id += 1
        self.pending_events.append(PendingEvent(
            edef=edef, affected=affected, duration=duration,
            scheduled_at=self.tick, fires_at=self.tick + lead,
            pending_id=pe_id,
        ))

    def _promote_pending_events(self) -> List[str]:
        """Fire any pending events whose lead time has matured. Reuses the
        affected markets and duration committed at schedule time — no fresh
        RNG. Returns the names of events fired this tick."""
        fired: List[str] = []
        still_pending: List[PendingEvent] = []
        confirmed_ids: set = set()
        for pe in self.pending_events:
            if pe.fires_at <= self.tick:
                ae = self._start_event(
                    pe.edef, affected=pe.affected, duration=pe.duration,
                )
                if ae is not None:
                    fired.append(pe.edef.name)
                    confirmed_ids.add(pe.pending_id)
            else:
                still_pending.append(pe)
        self.pending_events = still_pending
        # Mark any extant rumours that pointed to these pending events as
        # confirmed — the UI recolours them from "rumoured" to "confirmed".
        if confirmed_ids:
            for r in self.rumours:
                if r.pending_id in confirmed_ids and not r.confirmed:
                    r.confirmed = True
                    r.confirmed_at = self.tick
        return fired

    # ----------------------------------------------------------- rumour mill

    def _expire_rumours(self) -> None:
        """Drop rumours past their claimed validity window and prune dedup
        keys for pending events that no longer exist."""
        self.rumours = [r for r in self.rumours if self.tick <= r.expires_at]
        pending_ids = {pe.pending_id for pe in self.pending_events}
        self._rumour_emitted_keys = {
            k for k in self._rumour_emitted_keys if k[1] in pending_ids
        }

    def _emit_rumours(self) -> None:
        """For each rumour source, maybe leak truths about pending events and
        maybe fabricate plausible falsehoods. Both are limited per source per
        tick: at most one true rumour per (source, pending event) pair ever,
        and at most one false rumour per source per tick.

        RNG is consumed only when a source has hit_rate>0 (loop over pending
        events) or false_rate>0 (single fabricate roll) — so sources set to
        zero rates are inert and don't perturb the RNG sequence."""
        # Tier "better_rumours" grant: boost every source's hit_rate and
        # shrink its timing_noise by a small factor so the player's intel
        # flow improves without adding new sources.
        hit_bonus = 1.6 if self.tier_grants("better_rumours") else 1.0
        noise_shrink = 0.6 if self.tier_grants("better_rumours") else 1.0
        for src in self.cfg.rumour_sources:
            eff_hit = src.hit_rate * hit_bonus
            eff_noise = max(0, int(round(src.timing_noise * noise_shrink)))
            # TRUE rumours: leak pending events not yet firing this tick.
            if eff_hit > 0:
                for pe in self.pending_events:
                    if pe.fires_at <= self.tick:
                        continue                        # already firing, not rumour-able
                    key = (src.name, pe.pending_id)
                    if key in self._rumour_emitted_keys:
                        continue
                    if self.rng.random() < eff_hit:
                        lead_true = pe.fires_at - self.tick
                        lo = max(1, lead_true - eff_noise)
                        hi = max(lo, lead_true + eff_noise)
                        self.rumours.append(Rumour(
                            source=src.name,
                            event_name=pe.edef.name,
                            event_display=pe.edef.display,
                            affected=pe.affected,
                            fires_in_min=lo, fires_in_max=hi,
                            is_true=True, pending_id=pe.pending_id,
                            emitted_at=self.tick,
                        ))
                        self._rumour_emitted_keys.add(key)

            # FALSE rumours: fabricate against the event library.
            if src.false_rate > 0 and self.rng.random() < src.false_rate:
                eligible_fakes = [e for e in self.event_defs.values() if e.weight > 0]
                if not eligible_fakes:
                    continue
                edef = self.rng.choice(eligible_fakes)
                market_names = list(self.markets.keys())
                if edef.system_wide:
                    affected: Tuple[str, ...] = tuple(market_names)
                else:
                    pool = ([c for c in edef.applicable_commodities if c in self.markets]
                            if edef.applicable_commodities else market_names)
                    if not pool:
                        continue
                    affected = (self.rng.choice(pool),)
                fake_lead = self.rng.randint(2, 15)
                lo = max(1, fake_lead - eff_noise)
                hi = max(lo, fake_lead + eff_noise)
                self.rumours.append(Rumour(
                    source=src.name,
                    event_name=edef.name,
                    event_display=edef.display,
                    affected=affected,
                    fires_in_min=lo, fires_in_max=hi,
                    is_true=False, pending_id=None,
                    emitted_at=self.tick,
                ))

    # ----------------------------------------------------- rival commentary

    QUIP_COOLDOWN_TICKS = 50        # per (rival, trigger) — ~2 months
    QUIP_EMIT_PROB = 0.35           # chance each rival who *can* quip does

    def _expire_quips(self) -> None:
        self.rival_quips = [q for q in self.rival_quips
                             if self.tick <= q.expires_at]

    def _top_mover_commodity(self) -> str:
        """Commodity with the largest abs price change on the last tick — used
        to flavour quips. Falls back to "the market" when unknown."""
        if self.last_report is None:
            return "the market"
        best_name = None
        best_abs = -1.0
        for name, mr in self.last_report.markets.items():
            if mr.clearing_price is None:
                continue
            m = self.markets[name]
            # Rough proxy: |shock| + |momentum| — cheap and stable.
            score = abs(mr.shock) + abs(mr.momentum)
            if score > best_abs:
                best_abs = score
                best_name = name
        return best_name or "the market"

    def _emit_rival_quips(self, triggers: Dict[str, Dict[str, object]]) -> None:
        """For each trigger that fired this tick, roll each rival that has a
        matching commentary entry. Emissions gated by per-(rival,trigger)
        cooldown and a small random probability so not every rival piles on.

        `triggers` maps trigger_name → context_dict (e.g. {"commodity": "..."}).
        Context keys are substituted via .format() into the chosen quip."""
        if not triggers:
            return
        for aname, rdef in self.rival_defs.items():
            for trigger, ctx in triggers.items():
                quips = rdef.commentary.get(trigger)
                if not quips:
                    continue
                last = self._quip_cooldown.get((aname, trigger), -10**9)
                if self.tick - last < self.QUIP_COOLDOWN_TICKS:
                    continue
                if self.rng.random() >= self.QUIP_EMIT_PROB:
                    continue
                raw = self.rng.choice(list(quips))
                # Best-effort format — missing keys render literally.
                try:
                    text = raw.format(**ctx)
                except (KeyError, IndexError):
                    text = raw
                self.rival_quips.append(RivalQuip(
                    rival_archetype=aname,
                    rival_short_name=rdef.short_name,
                    text=text,
                    color=rdef.trader.color,
                    emitted_at=self.tick,
                    trigger=trigger,
                ))
                self._quip_cooldown[(aname, trigger)] = self.tick

    def _detect_player_triggers(self) -> Dict[str, Dict[str, object]]:
        """Compare current player/rival state against the previous snapshot
        to detect things worth commenting on. Returns trigger_name → context."""
        triggers: Dict[str, Dict[str, object]] = {}
        if self.player is None or self.player_ledger is None:
            return triggers
        cur_eq = self.player_ledger.current_equity
        cur_peak = self.player_ledger.peak_equity
        prev_eq = self._prev_player_equity or cur_eq
        prev_peak = self._prev_player_peak or cur_peak
        commodity = self._top_mover_commodity()
        ctx_base = {"commodity": commodity, "amount": _fmt_money(cur_eq)}

        # Player margin-call this tick.
        if self.player.margin_called:
            triggers["player_margin_call"] = dict(ctx_base)

        # New all-time-high: peak strictly rose this tick.
        if cur_peak > prev_peak + 1e-9:
            triggers["player_ath"] = dict(ctx_base)

        # Significant drawdown from peak (and peak is non-trivial).
        if cur_peak > 0 and cur_eq / cur_peak < 0.95 and cur_peak > 500:
            triggers["player_drawdown"] = dict(ctx_base)

        # Big single-tick win.
        if prev_eq > 0 and (cur_eq - prev_eq) / prev_eq > 0.10:
            triggers["player_big_win"] = dict(ctx_base)

        # Overtake detection vs each rival.
        new_ahead: Set[str] = set()
        for aname, trader in self.rivals.items():
            r_eq = self._trader_equity(trader)
            if r_eq > cur_eq:
                new_ahead.add(aname)
        # Rivals that newly overtook Theo this tick.
        rivals_overtaking = new_ahead - self._rivals_ahead_of_player
        # Rivals Theo newly overtook.
        rivals_passed = self._rivals_ahead_of_player - new_ahead

        if rivals_overtaking:
            triggers["rival_overtakes"] = dict(ctx_base,
                                                rivals=tuple(rivals_overtaking))
        if rivals_passed:
            triggers["player_overtakes"] = dict(ctx_base,
                                                 rivals=tuple(rivals_passed))

        self._rivals_ahead_of_player = new_ahead
        self._prev_player_equity = cur_eq
        self._prev_player_peak = cur_peak
        return triggers

    def _eligible_events(self) -> List[EventDef]:
        """Events whose requires_active prerequisites are satisfied and which
        aren't already active. Zero-weight events are excluded (spawn-only)."""
        active_contexts = set()
        for ae in self.active_events:
            active_contexts.update(ae.edef.contributes)
        active_names = {ae.edef.name for ae in self.active_events}
        out: List[EventDef] = []
        for edef in self.event_defs.values():
            if edef.weight <= 0:
                continue
            if edef.name in active_names:
                continue
            if not all(c in active_contexts for c in edef.requires_active):
                continue
            out.append(edef)
        return out

    def _weighted_pick(self, pool: List[EventDef]) -> Optional[EventDef]:
        total = sum(e.weight for e in pool)
        if total <= 0:
            return None
        r = self.rng.random() * total
        acc = 0.0
        for e in pool:
            acc += e.weight
            if r < acc:
                return e
        return pool[-1]

    def _start_event(self, edef: EventDef, via_spawn: bool = False,
                     affected: Optional[Tuple[str, ...]] = None,
                     duration: Optional[int] = None,
                     ) -> Optional[ActiveEvent]:
        """Select affected markets for `edef`, apply one-off effects, register
        as active. When `affected` / `duration` are supplied (by the scheduler
        promoting a pending event), they're used directly — no fresh RNG.
        Returns the ActiveEvent, or None if unschedulable."""
        # Cancel conflicting events.
        if edef.cancels:
            self.active_events = [
                ae for ae in self.active_events if ae.edef.name not in edef.cancels
            ]

        # Pick affected markets (unless pre-committed by the scheduler).
        if affected is None:
            market_names = list(self.markets.keys())
            if edef.system_wide:
                affected = tuple(market_names)
            else:
                pool = ([c for c in edef.applicable_commodities if c in self.markets]
                        if edef.applicable_commodities else market_names)
                if not pool:
                    return None
                affected = (self.rng.choice(pool),)

        # One-off fundamental shock to each affected market.
        if edef.fundamental_shock != 0.0:
            for name in affected:
                m = self.markets[name]
                m.fundamental *= math.exp(edef.fundamental_shock)
                m.fundamental = max(m.fundamental, 1e-6)
                m.last_shock = edef.fundamental_shock

        # Structural paradigm shift: permanently moves the mean-reversion
        # target. Even after this event expires, price mean-reverts around
        # the new baseline rather than the old one.
        if edef.baseline_shift != 0.0:
            for name in affected:
                m = self.markets[name]
                m.baseline *= math.exp(edef.baseline_shift)
                m.baseline = max(m.baseline, 1e-6)

        # One-off margin-maintenance spike for this tick.
        if edef.maintenance_margin_override > 0:
            self._maint_spike_this_tick = max(
                self._maint_spike_this_tick, edef.maintenance_margin_override
            )

        if duration is None:
            duration = self.rng.randint(
                max(1, edef.duration_min), max(1, edef.duration_max)
            )
        ae = ActiveEvent(
            edef=edef, affected=affected,
            started=self.tick, ends=self.tick + duration,
        )
        self.active_events.append(ae)
        self.event_history.append(ae)
        return ae

    # ---------------------------------------------------------------- reaping

    def _reap(self) -> None:
        """Mark-to-market reap: if aggregate equity (capital + inventory
        value across all commodities) drops to or below the bankruptcy
        threshold, the trader is insolvent and removed."""
        survivors = []
        floor = self.cfg.bankruptcy_capital
        for t in self.traders:
            inv_val = sum(
                qty * self.markets[n].last_price for n, qty in t.inventory.items()
            )
            equity = t.capital + inv_val
            if equity > floor:
                survivors.append(t)
        self.traders = survivors

    # ---------------------------------------------------------------- readout

    def _fill_trader_stats(self, report: TickReport) -> None:
        for name in self.trader_defs:
            report.trader_counts[name] = 0
            report.trader_capital[name] = 0.0
            report.trader_inv_value[name] = 0.0
        for t in self.traders:
            arch = t.archetype
            if arch not in report.trader_counts:
                continue                            # e.g. 'player' — skip from ecology roll-up
            report.trader_counts[arch] += 1
            report.trader_capital[arch] += t.capital
            report.trader_inv_value[arch] += sum(
                qty * self.markets[n].last_price
                for n, qty in t.inventory.items()
            )

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for name in self.trader_defs:
            out[name] = 0
        for t in self.traders:
            out[t.archetype] += 1
        return out

    def total_wealth(self) -> float:
        """Capital + mark-to-market inventory, summed across all markets."""
        total = 0.0
        for t in self.traders:
            total += t.capital
            for n, qty in t.inventory.items():
                total += qty * self.markets[n].last_price
        return total
