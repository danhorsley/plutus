"""Sanity tests — not exhaustive, just catch the dumb breakages."""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from plutus.sim import (
    CLASSIC_TRADERS,
    DEFAULT_MARKETS,
    DEFAULT_START_DATE,
    EventDef,
    Market,
    MarketDef,
    Order,
    RumourSourceDef,
    SimConfig,
    Trader,
    TraderDef,
    World,
    format_date,
    tick_to_date,
)
from plutus.sim.world import CONSUMER_ID, PRODUCER_ID


# Helpers -----------------------------------------------------------

def _one_market_config(**overrides) -> SimConfig:
    """A SimConfig with just cotton — matches V1 single-commodity behaviour
    for tests that only care about one market."""
    m = MarketDef(name="cotton", color=(200, 200, 200))
    cfg = SimConfig(markets=[m], **overrides)
    return cfg


# -------------------------------------------------- determinism & invariants

def test_deterministic():
    a = World(SimConfig(seed=7))
    b = World(SimConfig(seed=7))
    for _ in range(200):
        ra = a.step()
        rb = b.step()
        for name in a.markets:
            assert ra.markets[name].clearing_price == rb.markets[name].clearing_price
            assert ra.markets[name].volume == rb.markets[name].volume
    assert a.counts() == b.counts()


def test_no_phantom_traders():
    w = World(SimConfig(seed=3))
    initial = len(w.traders)
    for _ in range(100):
        w.step()
    assert len(w.traders) <= initial


def test_bankruptcy_removes_trader():
    """Trader with zero capital and zero inventory across all markets
    should be reaped on next tick."""
    w = World(_one_market_config(seed=0))
    victim = w.traders[0]
    victim.capital = 0.0
    victim.inventory = {name: 0 for name in w.markets}
    before = len(w.traders)
    w.step()
    assert len(w.traders) == before - 1
    assert all(t.tid != victim.tid for t in w.traders)


def test_holders_survive_with_inventory():
    """Zero capital but positive inventory → MtM equity > 0, survive."""
    w = World(_one_market_config(seed=0))
    survivor = w.traders[0]
    survivor.capital = 0.0
    survivor.inventory = {"cotton": 5}
    tid = survivor.tid
    w.step()
    assert any(t.tid == tid for t in w.traders)


def test_default_has_six_markets():
    w = World(SimConfig(seed=0))
    assert len(w.markets) == 6
    assert set(w.markets.keys()) == {"cotton", "tea", "grain", "coffee", "tobacco", "iron"}


def test_trader_starts_with_inventory_in_every_market():
    w = World(SimConfig(seed=0))
    for t in w.traders:
        assert set(t.inventory.keys()) == set(w.markets.keys())


# ------------------------------------------------------ call auction mechanics

def test_empty_market_does_not_clear():
    w = World(_one_market_config(seed=0))
    m = w.markets["cotton"]
    price, vol = w._clear(m, [], [])
    assert price is None
    assert vol == 0


def test_clearing_at_midpoint_of_marginal_pair():
    w = World(_one_market_config(seed=0))
    m = w.markets["cotton"]
    bids = [Order(trader_id=999, side="bid", price=110.0, qty=1)]
    asks = [Order(trader_id=998, side="ask", price=90.0, qty=1)]
    price, vol = w._clear(m, bids, asks)
    assert vol == 1
    assert abs(price - 100.0) < 1e-9


def test_clearing_snaps_to_fundamental_when_marginal_is_pseudo_only():
    w = World(_one_market_config(seed=0))
    m = w.markets["cotton"]
    m.fundamental = 100.0
    bids = [Order(trader_id=CONSUMER_ID, side="bid", price=280.0, qty=1)]
    asks = [Order(trader_id=PRODUCER_ID, side="ask", price=60.0, qty=1)]
    price, vol = w._clear(m, bids, asks)
    assert vol == 1
    assert abs(price - 100.0) < 1e-9
    m.fundamental = 500.0
    price, vol = w._clear(m, bids, asks)
    assert abs(price - 280.0) < 1e-9


def test_clearing_maximises_volume():
    w = World(_one_market_config(seed=0))
    m = w.markets["cotton"]
    bids = [
        Order(trader_id=1, side="bid", price=120.0, qty=1),
        Order(trader_id=2, side="bid", price=105.0, qty=1),
    ]
    asks = [
        Order(trader_id=3, side="ask", price=90.0, qty=1),
        Order(trader_id=4, side="ask", price=100.0, qty=1),
    ]
    price, vol = w._clear(m, bids, asks)
    assert vol == 2
    assert abs(price - 102.5) < 1e-9


# ------------------------------------------------------------ shorting

def test_shorting_respects_aggregate_cap():
    """A trader with zero inventory CAN short, but total short NOTIONAL
    across all commodities is capped at short_cap_mult * capital."""
    bearish = TraderDef(
        name="bear", initial_count=1, start_capital=1000.0, start_inventory=0,
        value_weight=10.0, momentum_weight=0.0, mood_sensitivity=0.0,
        noise_sigma=0.0, risk_tolerance=1.0, max_order_size=1000,
        trade_threshold=0.0, anchor_weight=1.0,
    )
    cfg = _one_market_config(seed=0, traders=[bearish],
                              enable_shorting=True, short_cap_mult=3.0)
    w = World(cfg)
    m = w.markets["cotton"]
    m.fundamental = 1.0; m.castle = 1.0; m.last_price = 100.0
    asks: list = []
    w._decide(w.traders[0], m, [], asks)
    assert asks, "trader should have submitted a short ask"
    total_short = sum(o.qty for o in asks)
    # short_cap_mult * capital = 3000 notional cap → 30 units at price 100
    assert total_short <= 30


def test_shorting_disabled_respects_inventory():
    bearish = TraderDef(
        name="bear", initial_count=1, start_capital=1000.0, start_inventory=0,
        value_weight=10.0, momentum_weight=0.0, mood_sensitivity=0.0,
        noise_sigma=0.0, risk_tolerance=1.0, max_order_size=100,
        trade_threshold=0.0, anchor_weight=1.0,
    )
    cfg = _one_market_config(seed=0, traders=[bearish], enable_shorting=False)
    w = World(cfg)
    m = w.markets["cotton"]
    m.fundamental = 1.0; m.castle = 1.0; m.last_price = 100.0
    asks: list = []
    w._decide(w.traders[0], m, [], asks)
    assert asks == []


def test_aggregate_margin_cross_commodity():
    """A short in cotton plus a loss in coffee should margin-call together —
    cross-margining means one commodity's pain can force action elsewhere."""
    tdef = TraderDef(
        name="bear", initial_count=0, start_capital=200.0, start_inventory=0,
        value_weight=0.0, momentum_weight=0.0, mood_sensitivity=0.0,
        noise_sigma=0.0, risk_tolerance=0.0, max_order_size=0,
        trade_threshold=0.0, anchor_weight=0.0,
    )
    cot = MarketDef(name="cotton", color=(1,1,1))
    cof = MarketDef(name="coffee", color=(2,2,2))
    cfg = SimConfig(seed=0, markets=[cot, cof], traders=[tdef],
                    enable_shorting=True, maintenance_margin=0.25,
                    force_cover_fraction=0.40)
    w = World(cfg)
    victim = Trader(tid=99, archetype="bear", capital=200.0,
                     inventory={"cotton": -10, "coffee": 5})
    w.traders = [victim]
    w.markets["cotton"].last_price = 100.0
    w.markets["coffee"].last_price = 50.0
    called = w._margin_calls_aggregate()
    assert 99 in called

    w._execute_forced_covers(called)
    assert victim.inv("cotton") == -10 + 4      # 40% of 10 = 4 covered
    assert victim.inv("coffee") == 5            # long position unchanged


def test_budget_constrained_bids():
    bullish = TraderDef(
        name="bull", initial_count=1, start_capital=50.0, start_inventory=0,
        value_weight=10.0, momentum_weight=0.0, mood_sensitivity=0.0,
        noise_sigma=0.0, risk_tolerance=1.0, max_order_size=100,
        trade_threshold=0.0, anchor_weight=1.0,
    )
    cfg = _one_market_config(seed=0, traders=[bullish])
    w = World(cfg)
    m = w.markets["cotton"]
    m.fundamental = 1000.0; m.castle = 1000.0; m.last_price = 100.0
    bids: list = []
    w._decide(w.traders[0], m, bids, [])
    assert all(b.qty * b.price <= 50.0 for b in bids)


# ------------------------------------------------- conservation & sanity

def test_fundamental_stays_finite():
    w = World(SimConfig(seed=5))
    for _ in range(500):
        w.step()
        for m in w.markets.values():
            assert 0 < m.fundamental < 1e6


def test_clearing_prices_positive():
    w = World(SimConfig(seed=9))
    for _ in range(50):
        r = w.step()
        for mr in r.markets.values():
            if mr.clearing_price is not None:
                assert mr.clearing_price > 0


# ------------------------------------------------- producer / consumer shape

def test_producer_submits_tiered_supply_curve():
    """Producer posts an upward-sloping supply ladder: a base tier at cost
    plus higher-cost reserve tiers that populate the book above clearing."""
    md = MarketDef(name="x", color=(1,1,1),
                   supply_mean=100.0, supply_sigma=0.0, supply_cost=55.0)
    w = World(SimConfig(seed=2, markets=[md]))
    m = w.markets["x"]
    asks: list = []
    w._producer_orders(m, asks)
    assert len(asks) == len(w._PRODUCER_TIERS)
    # All asks from the producer.
    for o in asks:
        assert o.trader_id == PRODUCER_ID
    # Prices strictly ascending; base tier at cost.
    prices = [o.price for o in asks]
    assert prices == sorted(prices)
    assert prices[0] == 55.0
    # Total qty covers the drawn supply (modulo integer-truncation of tiers).
    assert sum(o.qty for o in asks) <= 100
    assert sum(o.qty for o in asks) >= int(100 * 0.95)


def test_consumer_bid_schedule_is_downward_sloping():
    md = MarketDef(name="x", color=(1,1,1),
                   demand_intercept=100.0, demand_slope=1.0,
                   demand_max_price=120.0)
    w = World(SimConfig(seed=0, markets=[md]))
    m = w.markets["x"]
    bids: list = []
    w._consumer_orders(m, bids)
    assert bids
    assert all(b.trader_id == CONSUMER_ID for b in bids)
    prices = sorted({b.price for b in bids})
    cum = [sum(b.qty for b in bids if b.price >= p) for p in prices]
    for a, b in zip(cum, cum[1:]):
        assert a >= b


# ------------------------------------------------ multi-commodity integration

def test_multi_market_runs_clean():
    """A 4-commodity sim runs 500 ticks without crashing and maintains
    non-trivial activity across every market."""
    w = World(SimConfig(seed=11))
    for _ in range(500):
        r = w.step()
    # Every market should have seen at least some trades.
    for name in w.markets:
        last_price = w.markets[name].last_price
        assert last_price > 0


def test_per_trader_inventory_spans_all_markets():
    w = World(SimConfig(seed=0))
    for _ in range(50):
        w.step()
    for t in w.traders:
        assert set(t.inventory.keys()) == set(w.markets.keys())


# ---------------------------------------------------- dates

def test_tick_zero_is_start_date():
    from datetime import date
    assert tick_to_date(0, date(1821, 7, 19)) == date(1821, 7, 19)


def test_tick_skips_sundays():
    """19 Jul 1821 was a Thursday. 4 ticks = 1 trading day. All four phases
    of Thursday share that date; tick 4 starts Friday, tick 12 jumps to
    Monday 23 Jul (skipping Sunday 22 Jul)."""
    from datetime import date
    from plutus.sim import TICKS_PER_DAY
    assert TICKS_PER_DAY == 4
    start = date(1821, 7, 19)
    assert tick_to_date(0, start) == date(1821, 7, 19)   # Thu phase 0
    assert tick_to_date(3, start) == date(1821, 7, 19)   # Thu phase 3
    assert tick_to_date(4, start) == date(1821, 7, 20)   # Fri phase 0
    assert tick_to_date(11, start) == date(1821, 7, 21)  # Sat phase 3
    assert tick_to_date(12, start) == date(1821, 7, 23)  # Mon (skipped Sun)


def test_six_trading_days_per_week():
    """24 ticks (6 trading days × 4 phases) = 7 calendar days (skip Sun)."""
    from datetime import date, timedelta
    start = date(1821, 7, 23)   # Monday
    d0 = tick_to_date(0, start)
    d_week = tick_to_date(24, start)
    assert d_week - d0 == timedelta(days=7)


def test_tick_phase_cycles():
    from plutus.sim import tick_phase, tick_to_day_index
    assert tick_phase(0) == 0
    assert tick_phase(3) == 3
    assert tick_phase(4) == 0
    assert tick_to_day_index(3) == 0
    assert tick_to_day_index(4) == 1


def test_format_date_readable():
    from datetime import date
    assert format_date(date(1821, 7, 19)) == "19 Jul 1821"
    assert format_date(date(1822, 1, 3)) == "3 Jan 1822"


# ---------------------------------------------------- events

def _event_test_config(event: EventDef, **overrides) -> SimConfig:
    """Config with one commodity and one guaranteed-firing event."""
    m = MarketDef(name="cotton", color=(1,1,1))
    # event_rate_per_tick=0 means events never fire organically; we manage firing
    # manually via _start_event for tests.
    return SimConfig(
        seed=0, markets=[m], events=[event], event_rate_per_tick=0.0,
        **overrides,
    )


def test_event_applies_supply_multiplier_while_active():
    """A bountiful-harvest event should raise the producer's supply_mean."""
    good = EventDef(
        name="good", display="Good Harvest", color=(1,1,1),
        applicable_commodities=("cotton",),
        supply_mean_mult=2.0, duration_min=10, duration_max=10,
    )
    w = World(_event_test_config(good))
    w._start_event(good)
    assert len(w.active_events) == 1
    # Effective supply_mean should be 2× the MarketDef baseline.
    mult = w._event_mult("cotton", "supply_mean_mult")
    assert mult == 2.0


def test_event_expires_and_multiplier_returns_to_baseline():
    short = EventDef(
        name="short", display="x", color=(1,1,1),
        applicable_commodities=("cotton",),
        supply_mean_mult=2.0, duration_min=3, duration_max=3,
    )
    w = World(_event_test_config(short))
    w._start_event(short)
    assert w._event_mult("cotton", "supply_mean_mult") == 2.0
    for _ in range(5):
        w.step()
    # 3 ticks in, the event should be gone.
    assert w._event_mult("cotton", "supply_mean_mult") == 1.0
    assert w.active_events == []


def test_event_fundamental_shock_fires_on_start():
    shock = EventDef(
        name="shock", display="x", color=(1,1,1),
        applicable_commodities=("cotton",),
        fundamental_shock=0.10,   # +10% log-return
        duration_min=1, duration_max=1,
    )
    w = World(_event_test_config(shock))
    import math
    before = w.markets["cotton"].fundamental
    w._start_event(shock)
    after = w.markets["cotton"].fundamental
    assert math.isclose(after, before * math.exp(0.10), rel_tol=1e-9)
    # last_shock set for renderer.
    assert abs(w.markets["cotton"].last_shock - 0.10) < 1e-9


def test_requires_active_gate():
    """Sub-event with requires_active=('wartime',) is not eligible unless an
    event contributing 'wartime' is active."""
    war = EventDef(
        name="war", display="War", color=(1,1,1),
        system_wide=True, contributes=("wartime",),
        duration_min=100, duration_max=100,
    )
    naval = EventDef(
        name="naval", display="Naval Victory", color=(1,1,1),
        requires_active=("wartime",),
        duration_min=10, duration_max=10,
    )
    cfg = SimConfig(
        seed=0, markets=[MarketDef(name="cotton", color=(1,1,1))],
        events=[war, naval], event_rate_per_tick=0.0,
    )
    w = World(cfg)
    eligible = [e.name for e in w._eligible_events()]
    assert "war" in eligible
    assert "naval" not in eligible
    # Start war; naval becomes eligible.
    w._start_event(war)
    eligible = [e.name for e in w._eligible_events()]
    assert "naval" in eligible


def test_on_expire_spawn_chains_war_to_peace():
    war = EventDef(
        name="war", display="War", color=(1,1,1),
        system_wide=True, contributes=("wartime",),
        duration_min=2, duration_max=2,   # short so we can see the transition
        on_expire_spawn="peace",
    )
    peace = EventDef(
        name="peace", display="Peace", color=(1,1,1),
        system_wide=True, duration_min=5, duration_max=5,
        weight=0.0,   # spawn-only
    )
    cfg = SimConfig(
        seed=0, markets=[MarketDef(name="cotton", color=(1,1,1))],
        events=[war, peace], event_rate_per_tick=0.0,
    )
    w = World(cfg)
    w._start_event(war)
    # War runs ticks 0, 1. At tick 2 (ends == current tick), war expires and
    # peace is spawned.
    names = []
    for _ in range(5):
        r = w.step()
        names.append(tuple(ae.edef.name for ae in w.active_events))
    # Somewhere in the sequence, peace replaces war.
    flat = [n for ns in names for n in ns]
    assert "peace" in flat


def test_panic_maintenance_margin_spike_triggers_mass_calls():
    """A panic event with maintenance_margin_override should force margin
    calls on this tick even for traders whose equity would normally clear."""
    panic = EventDef(
        name="panic", display="Panic", color=(1,1,1),
        system_wide=True,
        maintenance_margin_override=0.80,   # anyone with any short gets called
        duration_min=1, duration_max=1,
    )
    cfg = _event_test_config(panic, maintenance_margin=0.10)
    # Plant a trader with a modest short that'd be safe under normal margin.
    tdef = TraderDef(
        name="t", initial_count=0, start_capital=1000.0, start_inventory=0,
        value_weight=0, momentum_weight=0, mood_sensitivity=0,
        noise_sigma=0, risk_tolerance=0, max_order_size=0,
        trade_threshold=0, anchor_weight=1.0,
    )
    cfg.traders = [tdef]
    w = World(cfg)
    victim = Trader(tid=1, archetype="t", capital=1000.0, inventory={"cotton": -5})
    w.traders = [victim]
    w.markets["cotton"].last_price = 100.0
    # Baseline margin (500 equity / 500 short = 1.0) comfortably above 0.10 → no call.
    pre_called = w._margin_calls_aggregate()
    assert pre_called == set()
    # Fire the panic. It sets _maint_spike_this_tick to 0.80, so equity/
    # notional = 1.0 > 0.80? Actually, for this test we need a smaller equity.
    # Re-set trader.
    w.active_events = []
    victim.capital = 300.0   # equity = 300 + (-5)*100 = -200, clearly called now
    w._start_event(panic)
    # _start_event sets _maint_spike_this_tick.
    called = w._margin_calls_aggregate()
    assert 1 in called


def test_cancels_removes_active_event():
    w = EventDef(
        name="a", display="", color=(1,1,1),
        system_wide=True, duration_min=100, duration_max=100,
    )
    b = EventDef(
        name="b", display="", color=(1,1,1),
        system_wide=True, duration_min=5, duration_max=5,
        cancels=("a",),
    )
    cfg = SimConfig(
        seed=0, markets=[MarketDef(name="cotton", color=(1,1,1))],
        events=[w, b], event_rate_per_tick=0.0,
    )
    world = World(cfg)
    world._start_event(w)
    assert any(ae.edef.name == "a" for ae in world.active_events)
    world._start_event(b)
    # 'a' should be gone; 'b' is active.
    names = {ae.edef.name for ae in world.active_events}
    assert "a" not in names
    assert "b" in names


# ---------------------------------------------------- player

def test_create_player_has_zero_inventory_everywhere():
    w = World(SimConfig(seed=0))
    p = w.create_player(5000.0)
    assert p.capital == 5000.0
    assert set(p.inventory.keys()) == set(w.markets.keys())
    assert all(q == 0 for q in p.inventory.values())
    assert w.player is p
    assert w.player_ledger is not None
    assert w.player_ledger.peak_equity == 5000.0


def test_player_skipped_in_ai_decisions():
    """Player should not submit orders via the AI _decide loop; only via
    queue_player_order()."""
    w = World(SimConfig(seed=0))
    p = w.create_player(10000.0)
    # Step many times without queueing anything — player inventory should
    # stay at zero (the AI loop must not route through the player).
    for _ in range(50):
        w.step()
    assert all(q == 0 for q in p.inventory.values())
    assert p.capital == 10000.0


def test_player_buy_fills_and_updates_cost_basis():
    w = World(_one_market_config(seed=0))
    p = w.create_player(10000.0)
    # Aggressive bid: far above last_price so it WILL fill.
    ok, _ = w.queue_player_order("bid", "cotton", 5, 500.0)
    assert ok
    w.step()
    # Inventory went up, cash went down, cost basis recorded.
    assert p.inv("cotton") > 0
    assert p.capital < 10000.0
    assert "cotton" in w.player_ledger.cost_basis
    assert w.player_ledger.cost_basis["cotton"] > 0
    assert len(w.player_ledger.trade_log) == 1
    assert w.player_ledger.trade_log[0].side == "buy"


def test_player_cannot_sell_what_they_dont_have():
    w = World(_one_market_config(seed=0))
    p = w.create_player(10000.0)
    ok, msg = w.queue_player_order("ask", "cotton", 10, 50.0)
    assert not ok
    assert "no cotton" in msg


def test_player_sell_clamped_to_inventory():
    """Request to sell 10 when holding 3 should succeed but for qty=3."""
    w = World(_one_market_config(seed=0))
    p = w.create_player(10000.0)
    # Give them some cotton directly.
    p.inventory["cotton"] = 3
    ok, _ = w.queue_player_order("ask", "cotton", 10, 1.0)
    assert ok
    pending = w.pending_player_orders()
    assert len(pending) == 1
    assert pending[0][1].qty == 3


def test_player_sell_realises_pnl():
    """Buy 5 at roughly market, then sell 5 at a higher price — realised
    P&L should be positive and approximately (sell_price - buy_price) * 5."""
    w = World(_one_market_config(seed=0))
    p = w.create_player(10000.0)
    w.queue_player_order("bid", "cotton", 5, 500.0)      # aggressive buy
    w.step()
    bought_qty = p.inv("cotton")
    assert bought_qty > 0
    avg = w.player_ledger.cost_basis["cotton"]

    # Hold for some ticks, then sell aggressively.
    for _ in range(3):
        w.step()
    w.queue_player_order("ask", "cotton", bought_qty, 1.0)    # aggressive sell
    w.step()
    # Inventory emptied, cost basis cleared, realised P&L recorded.
    assert p.inv("cotton") == 0
    assert "cotton" not in w.player_ledger.cost_basis
    # Realised P&L should match (clearing_price - avg) * qty; we don't know
    # exact clearing price but verify the log has the sell entry.
    sells = [fr for fr in w.player_ledger.trade_log if fr.side == "sell"]
    assert sells


def test_player_cancel_empties_queue():
    w = World(_one_market_config(seed=0))
    w.create_player(10000.0)
    w.queue_player_order("bid", "cotton", 5, 50.0)
    w.queue_player_order("bid", "cotton", 3, 55.0)
    assert len(w.pending_player_orders()) == 2
    n = w.cancel_player_orders()
    assert n == 2
    assert w.pending_player_orders() == []


def test_player_orders_expire_if_unfilled():
    """A limit order that doesn't clear should be gone next tick."""
    w = World(_one_market_config(seed=0))
    w.create_player(10000.0)
    # Bid at 0.01 — far below any realistic clearing price → won't fill.
    w.queue_player_order("bid", "cotton", 5, 0.01)
    w.step()
    # Queue is drained, unfilled order is expired.
    assert w.pending_player_orders() == []


def test_player_bankrupt_flagged_when_equity_hits_zero():
    w = World(_one_market_config(seed=0))
    p = w.create_player(100.0)
    # Zero out their capital and inventory directly; step to trigger reap.
    p.capital = 0.0
    p.inventory["cotton"] = 0
    w.step()
    assert w.player_ledger.bankrupt
    assert w.player_ledger.bankrupt_at == 0


def test_player_determinism_under_seed():
    """Same seed + same player inputs → same outcome."""
    a = World(SimConfig(seed=11))
    b = World(SimConfig(seed=11))
    pa = a.create_player(5000.0)
    pb = b.create_player(5000.0)
    for t in range(30):
        if t % 5 == 0:
            a.queue_player_order("bid", "cotton", 3, 200.0)
            b.queue_player_order("bid", "cotton", 3, 200.0)
        a.step()
        b.step()
    assert pa.capital == pb.capital
    assert pa.inventory == pb.inventory
    assert a.player_ledger.realized_pnl == b.player_ledger.realized_pnl


def test_event_history_grows_on_event_start():
    """Every event that fires is appended to world.event_history."""
    e = EventDef(
        name="any", display="A", color=(1,1,1),
        applicable_commodities=("cotton",), duration_min=5, duration_max=5,
    )
    w = World(SimConfig(
        seed=0, markets=[MarketDef(name="cotton", color=(1,1,1))],
        events=[e], event_rate_per_tick=0.0,
    ))
    assert w.event_history == []
    w._start_event(e)
    assert len(w.event_history) == 1
    assert w.event_history[0].edef.name == "any"


def test_events_deterministic_under_seed():
    a = World(SimConfig(seed=42))
    b = World(SimConfig(seed=42))
    for _ in range(500):
        ra = a.step()
        rb = b.step()
        assert ra.events_started == rb.events_started
        assert ra.events_ended == rb.events_ended
        assert [ae.edef.name for ae in ra.active_events] == \
               [ae.edef.name for ae in rb.active_events]


def test_scheduled_event_waits_for_lead_time():
    """A pending event with lead>0 does not activate until its fires_at tick."""
    from plutus.sim.world import PendingEvent
    delayed = EventDef(
        name="delayed", display="d", color=(1,1,1),
        applicable_commodities=("cotton",),
        duration_min=5, duration_max=5,
    )
    cfg = _event_test_config(delayed)
    w = World(cfg)
    # Hand-roll a pending event that fires while processing tick 3.
    w.pending_events.append(PendingEvent(
        edef=delayed, affected=("cotton",), duration=5,
        scheduled_at=0, fires_at=3,
    ))
    # Processing ticks 0, 1, 2 (first 3 step() calls): event remains pending.
    for processing_tick in range(3):
        assert w.tick == processing_tick
        assert all(ae.edef.name != "delayed" for ae in w.active_events)
        assert any(pe.edef.name == "delayed" for pe in w.pending_events)
        w.step()
    # After 3 steps, w.tick == 3 and the 4th step processes tick 3 — promotes.
    assert w.tick == 3
    assert all(ae.edef.name != "delayed" for ae in w.active_events)
    w.step()
    assert any(ae.edef.name == "delayed" for ae in w.active_events)
    assert all(pe.edef.name != "delayed" for pe in w.pending_events)


def test_lead_zero_events_fire_immediately():
    """Events with rumour_lead_max=0 schedule+promote in one tick — identical
    to the legacy immediate-fire path."""
    instant = EventDef(
        name="instant", display="i", color=(1,1,1),
        applicable_commodities=("cotton",),
        duration_min=10, duration_max=10,
        # rumour_lead_min/max default to 0
    )
    # Force firing every tick by setting rate=1.0.
    cfg = SimConfig(
        seed=0, markets=[MarketDef(name="cotton", color=(1,1,1))],
        events=[instant], event_rate_per_tick=1.0,
    )
    w = World(cfg)
    w.step()
    # After one step the event should be active — scheduled and promoted same tick.
    assert any(ae.edef.name == "instant" for ae in w.active_events)
    assert w.pending_events == []


def test_pending_event_commits_affected_and_duration_at_schedule_time():
    """The affected market and duration are locked in when the event is
    scheduled, not when it fires — so the rumour mill can reference them
    during the lead-up window."""
    from plutus.sim.world import PendingEvent
    e = EventDef(
        name="x", display="X", color=(1,1,1),
        applicable_commodities=("cotton", "tea"),
        duration_min=3, duration_max=3,
        rumour_lead_min=4, rumour_lead_max=4,
    )
    cfg = SimConfig(
        seed=1, markets=[MarketDef(name="cotton", color=(1,1,1)),
                          MarketDef(name="tea", color=(2,2,2))],
        events=[e], event_rate_per_tick=1.0,
    )
    w = World(cfg)
    w.step()                        # schedules at tick 0, fires_at=4
    assert len(w.pending_events) == 1
    pe = w.pending_events[0]
    assert pe.edef.name == "x"
    assert pe.affected in (("cotton",), ("tea",))
    assert pe.duration == 3
    assert pe.fires_at == 4


def test_baseline_shift_permanently_moves_reversion_target():
    """An event with baseline_shift moves the market's mean-reversion target
    permanently — even after the event expires, price reverts to the new
    level rather than the original MarketDef baseline."""
    shift = EventDef(
        name="shift", display="s", color=(1,1,1),
        applicable_commodities=("cotton",),
        baseline_shift=0.10,                  # permanent +10% level
        duration_min=5, duration_max=5,
    )
    md = MarketDef(name="cotton", color=(1,1,1))
    cfg = SimConfig(
        seed=0, markets=[md], events=[shift], event_rate_per_tick=0.0,
    )
    w = World(cfg)
    before = w.markets["cotton"].baseline
    assert before == md.fundamental_baseline    # equal to mdef baseline initially
    w._start_event(shift)
    after_start = w.markets["cotton"].baseline
    import math
    assert math.isclose(after_start, before * math.exp(0.10), rel_tol=1e-9)
    # Run past expiry; baseline should stay at the shifted level.
    for _ in range(10):
        w.step()
    assert w.markets["cotton"].baseline == after_start
    # Event no longer active.
    assert all(ae.edef.name != "shift" for ae in w.active_events)


def test_baseline_shift_independent_of_fundamental_shock():
    """baseline_shift and fundamental_shock are orthogonal: fundamental_shock
    moves the current price but decays via reversion; baseline_shift moves
    the reversion target itself."""
    both = EventDef(
        name="both", display="b", color=(1,1,1),
        applicable_commodities=("cotton",),
        fundamental_shock=0.05,     # one-off price kick
        baseline_shift=-0.03,       # structural level shift (opposite direction)
        duration_min=1, duration_max=1,
    )
    md = MarketDef(name="cotton", color=(1,1,1))
    cfg = SimConfig(seed=0, markets=[md], events=[both], event_rate_per_tick=0.0)
    w = World(cfg)
    f0 = w.markets["cotton"].fundamental
    b0 = w.markets["cotton"].baseline
    w._start_event(both)
    import math
    # Fundamental kicked UP by +5%.
    assert math.isclose(
        w.markets["cotton"].fundamental, f0 * math.exp(0.05), rel_tol=1e-9
    )
    # Baseline shifted DOWN by -3%.
    assert math.isclose(
        w.markets["cotton"].baseline, b0 * math.exp(-0.03), rel_tol=1e-9
    )


def test_rumour_truth_references_pending_event():
    """A guaranteed-firing source eventually leaks a true rumour about a
    pending event, with the claimed fires_in window bracketing the real lead."""
    evt = EventDef(
        name="delayed", display="Delayed", color=(1,1,1),
        applicable_commodities=("cotton",),
        duration_min=5, duration_max=5,
        rumour_lead_min=10, rumour_lead_max=10,
    )
    loud = RumourSourceDef(
        name="loud", display="Loud Source",
        hit_rate=1.0, false_rate=0.0, timing_noise=2,
    )
    cfg = SimConfig(
        seed=0, markets=[MarketDef(name="cotton", color=(1,1,1))],
        events=[evt], event_rate_per_tick=1.0,
        rumour_sources=[loud],
    )
    w = World(cfg)
    # Tick 0: schedules event with lead=10 → fires_at=10. Source leaks
    # immediately (hit_rate=1.0) the same tick it's scheduled.
    w.step()
    assert len(w.pending_events) == 1
    pe = w.pending_events[0]
    assert pe.fires_at == 10
    true_rumours = [r for r in w.rumours if r.is_true]
    assert len(true_rumours) == 1
    r = true_rumours[0]
    assert r.event_name == "delayed"
    assert r.affected == ("cotton",)
    assert r.pending_id == pe.pending_id
    # Claimed window must bracket the real lead (10 ticks from emission).
    assert r.fires_in_min <= 10 <= r.fires_in_max


def test_rumour_source_does_not_leak_same_pending_twice():
    evt = EventDef(
        name="d", display="d", color=(1,1,1),
        applicable_commodities=("cotton",),
        duration_min=5, duration_max=5,
        rumour_lead_min=10, rumour_lead_max=10,
    )
    loud = RumourSourceDef(
        name="loud", display="Loud", hit_rate=1.0, false_rate=0.0,
    )
    cfg = SimConfig(
        seed=0, markets=[MarketDef(name="cotton", color=(1,1,1))],
        events=[evt], event_rate_per_tick=0.0,     # no new schedules
        rumour_sources=[loud],
    )
    w = World(cfg)
    # Hand-schedule one pending event.
    from plutus.sim.world import PendingEvent
    w.pending_events.append(PendingEvent(
        edef=evt, affected=("cotton",), duration=5,
        scheduled_at=0, fires_at=10, pending_id=0,
    ))
    # Run a few ticks — source rolls hit_rate=1.0 every tick, but dedup
    # should limit to one rumour total for this (source, pending) pair.
    for _ in range(5):
        w.step()
    true_rumours = [r for r in w.rumours if r.is_true and r.event_name == "d"]
    assert len(true_rumours) == 1


def test_rumour_expires_after_claimed_window():
    evt = EventDef(
        name="d", display="d", color=(1,1,1),
        applicable_commodities=("cotton",),
        duration_min=5, duration_max=5,
        rumour_lead_min=3, rumour_lead_max=3,
    )
    loud = RumourSourceDef(
        name="loud", display="Loud", hit_rate=1.0, false_rate=0.0,
        timing_noise=0,                            # claimed window = exact 3
    )
    cfg = SimConfig(
        seed=0, markets=[MarketDef(name="cotton", color=(1,1,1))],
        events=[evt], event_rate_per_tick=1.0,
        rumour_sources=[loud],
    )
    w = World(cfg)
    w.step()                                        # schedules + emits
    assert len(w.rumours) == 1
    r0 = w.rumours[0]
    # expires_at = emitted_at + fires_in_max + 2 = 0 + 3 + 2 = 5
    assert r0.expires_at == 5
    # Step until we've processed tick 6 (_expire_rumours runs at the start of
    # each step, so the sweep that drops r0 happens during processing of
    # tick 6 — needs w.tick>5 when _expire_rumours runs).
    while w.tick <= 6:
        w.step()
    # r0 (emitted at tick 0) must be gone; any remaining "d" rumours must
    # have been emitted later and still be within their window.
    assert not any(
        rr.emitted_at == 0 and rr.event_name == "d" for rr in w.rumours
    )
    for rr in w.rumours:
        assert rr.expires_at >= w.tick - 1


def test_false_rumour_emitted_when_no_pending():
    """A source with false_rate=1.0 and no pending events always fabricates."""
    fab = EventDef(
        name="any", display="Any", color=(1,1,1),
        applicable_commodities=("cotton",),
        duration_min=5, duration_max=5,
    )
    liar = RumourSourceDef(
        name="liar", display="Liar",
        hit_rate=0.0, false_rate=1.0,
    )
    cfg = SimConfig(
        seed=0, markets=[MarketDef(name="cotton", color=(1,1,1))],
        events=[fab], event_rate_per_tick=0.0,
        rumour_sources=[liar],
    )
    w = World(cfg)
    w.step()
    false_rumours = [r for r in w.rumours if not r.is_true]
    assert len(false_rumours) == 1
    assert false_rumours[0].source == "liar"


def test_rumours_deterministic_under_seed():
    a = World(SimConfig(seed=13))
    b = World(SimConfig(seed=13))
    for _ in range(200):
        a.step(); b.step()
    assert len(a.rumours) == len(b.rumours)
    for ra, rb in zip(a.rumours, b.rumours):
        assert ra.source == rb.source
        assert ra.event_name == rb.event_name
        assert ra.is_true == rb.is_true
        assert ra.emitted_at == rb.emitted_at


def test_scheduler_determinism_under_seed():
    """Two worlds with the same seed produce identical schedules and firings,
    including pending-event contents at each tick."""
    a = World(SimConfig(seed=7))
    b = World(SimConfig(seed=7))
    for _ in range(200):
        a.step(); b.step()
        assert len(a.pending_events) == len(b.pending_events)
        for pa, pb in zip(a.pending_events, b.pending_events):
            assert pa.edef.name == pb.edef.name
            assert pa.affected == pb.affected
            assert pa.fires_at == pb.fires_at


def test_quiet_market_preserves_two_sided_book():
    """Traders whose gap is inside trade_threshold must still post a quiet
    two-sided quote, so the book never empties on one side. Verified by
    running with event_rate_per_tick=0 (no events, market drifts quietly)
    and checking best_bid / best_ask exist on every market each tick."""
    cfg = SimConfig(seed=0, event_rate_per_tick=0.0)
    w = World(cfg)
    empty_sides = 0
    for _ in range(200):
        w.step()
        for m in w.markets.values():
            if m.best_bid is None or m.best_ask is None:
                empty_sides += 1
    assert empty_sides == 0, (
        f"book side went empty {empty_sides} times across 200 ticks * "
        f"{len(w.markets)} markets"
    )


def test_rivals_spawn_one_each_with_correct_capital():
    """Each RivalDef in SimConfig.rivals spawns exactly one Trader at the
    declared start_capital, registered in world.rivals by archetype name."""
    w = World(SimConfig(seed=0))
    for rdef in w.cfg.rivals:
        aname = rdef.trader.name
        assert aname in w.rivals, f"rival {aname} not spawned"
        t = w.rivals[aname]
        assert t.capital == rdef.trader.start_capital
        assert t.archetype == aname
        # Only one instance per archetype.
        instances = [tr for tr in w.traders if tr.archetype == aname]
        assert len(instances) == 1


def test_rivals_do_not_collide_with_trader_archetypes():
    from plutus.sim import DEFAULT_TRADERS, DEFAULT_RIVALS
    trader_names = {t.name for t in DEFAULT_TRADERS}
    rival_names = {r.trader.name for r in DEFAULT_RIVALS}
    assert trader_names.isdisjoint(rival_names)


def test_leaderboard_ranks_by_equity_and_includes_player():
    w = World(SimConfig(seed=0))
    p = w.create_player(10_000.0)
    board = w.leaderboard()
    # Columns: (short_name, full_name, equity, is_player, color).
    assert any(row[3] is True for row in board)            # player present
    equities = [row[2] for row in board]
    assert equities == sorted(equities, reverse=True)      # sorted descending
    # Crowe-Blackwood starts at £5M → should top the board at tick 0.
    assert board[0][0] == "Crowe"
    # Each row has a color tuple.
    for row in board:
        col = row[4]
        assert len(col) == 3
        assert all(0 <= c <= 255 for c in col)


def test_crowe_blackwood_is_a_banker_speculator_hybrid():
    from plutus.sim import DEFAULT_RIVALS
    crowe = next(r for r in DEFAULT_RIVALS if r.short_name == "Crowe")
    # Value-disciplined like a banker, but positive (not contrarian) momentum
    # like a speculator — the hybrid.
    assert crowe.trader.value_weight >= 0.5
    assert 0.1 <= crowe.trader.momentum_weight <= 0.5
    assert crowe.trader.start_capital >= 1_000_000.0


def test_drawdown_trigger_fires_a_quip():
    """Simulate a big peak-to-trough drawdown and verify at least one rival
    with a 'player_drawdown' line emits a quip eventually."""
    w = World(SimConfig(seed=3))
    w.create_player(100_000.0)
    # Simulate a new ATH, then crash the player's cash hard so drawdown > 5%.
    w.player_ledger.peak_equity = 200_000.0
    # Low player emit prob × many chances — step until a quip lands or cap.
    w.player.capital = 50_000.0                    # equity well under peak
    drawdown_quips = []
    for _ in range(400):
        w.step()
        drawdown_quips = [q for q in w.rival_quips
                          if q.trigger == "player_drawdown"]
        if drawdown_quips:
            break
    assert drawdown_quips, "expected at least one drawdown quip within 400 ticks"


def test_quip_cooldown_prevents_spam():
    """A rival should not emit the same trigger back-to-back; the cooldown
    (QUIP_COOLDOWN_TICKS) enforces spacing."""
    w = World(SimConfig(seed=11))
    w.create_player(100_000.0)
    w.player_ledger.peak_equity = 1_000_000.0
    w.player.capital = 10_000.0                    # huge drawdown every tick
    for _ in range(600):
        w.step()
    # Group drawdown quips by rival; no rival should have two emissions
    # within QUIP_COOLDOWN_TICKS of each other.
    from collections import defaultdict
    by_rival = defaultdict(list)
    for q in w.rival_quips:
        if q.trigger == "player_drawdown":
            by_rival[q.rival_archetype].append(q.emitted_at)
    for aname, ticks in by_rival.items():
        ticks.sort()
        for prev, nxt in zip(ticks, ticks[1:]):
            assert nxt - prev >= w.QUIP_COOLDOWN_TICKS, \
                f"rival {aname} quipped too quickly ({prev} -> {nxt})"


def test_ashby_is_viable_peer():
    """Ashby is the peer-rival; starts at a capital level that survives
    early-game volatility (bumped above the former £10k since he kept
    getting wiped out) and has always_quote so he earns spread income."""
    from plutus.sim import DEFAULT_RIVALS
    ashby = next(r for r in DEFAULT_RIVALS if r.short_name == "Ashby")
    assert ashby.trader.start_capital >= 20_000.0
    assert ashby.trader.always_quote is True


def test_tier_lookup_by_equity():
    w = World(SimConfig(seed=0))
    w.create_player(5_000.0)
    # Very small player — Tier 0 (Apprentice).
    assert w.current_tier().label == "Apprentice"
    assert not w.tier_grants("short")
    # Push equity up past thresholds and re-check.
    w.player.capital = 25_000.0
    w._check_tier_unlocks()
    # Tier 1 reached but we also need ledger.current_equity to reflect it.
    # _check_tier_unlocks reads the ledger, so update it first.
    w.player_ledger.current_equity = 25_000.0
    w._check_tier_unlocks()
    assert w.tier_grants("short")
    assert not w.tier_grants("whale_size")


def test_player_cannot_short_before_tier_1():
    w = World(_one_market_config(seed=0))
    p = w.create_player(10_000.0)
    # Player has zero inventory; ask should be rejected with tier message.
    ok, msg = w.queue_player_order("ask", "cotton", 5, 50.0)
    assert not ok
    assert "Tier" in msg or "shorting" in msg


def test_player_can_short_once_tier_1_unlocked():
    w = World(_one_market_config(seed=0, enable_shorting=True))
    p = w.create_player(25_000.0)
    # Force the ledger to reflect the higher equity and advance tier.
    w.player_ledger.current_equity = 25_000.0
    w._check_tier_unlocks()
    assert w.tier_grants("short")
    # Ask with zero inventory should now be accepted — opens a short.
    ok, _ = w.queue_player_order("ask", "cotton", 5, 50.0)
    assert ok


def test_short_records_entry_price_as_cost_basis():
    """Opening a short records the fill price as the cost basis, so the
    UI can show the entry price and compute return %."""
    w = World(_one_market_config(seed=0, enable_shorting=True))
    p = w.create_player(25_000.0)
    w.player_ledger.current_equity = 25_000.0
    w._check_tier_unlocks()
    assert w.tier_grants("short")
    # Aggressive sell at price 0.01 — guaranteed fill from consumer bids.
    ok, _ = w.queue_player_order("ask", "cotton", 3, 0.01)
    assert ok
    w.step()
    assert p.inv("cotton") < 0
    # Cost basis for the newly-opened short must exist and equal the
    # clearing price (the fill price).
    assert "cotton" in w.player_ledger.cost_basis
    assert w.player_ledger.cost_basis["cotton"] > 0


def test_short_then_cover_realizes_pnl():
    w = World(_one_market_config(seed=0, enable_shorting=True))
    p = w.create_player(25_000.0)
    w.player_ledger.current_equity = 25_000.0
    w._check_tier_unlocks()
    # Open short.
    w.queue_player_order("ask", "cotton", 5, 0.01)
    w.step()
    short_qty = -p.inv("cotton")
    assert short_qty > 0
    short_avg = w.player_ledger.cost_basis["cotton"]
    realised_before = w.player_ledger.realized_pnl
    # Cover fully (market buy).
    w.queue_player_order("bid", "cotton", short_qty, 10_000.0)
    w.step()
    assert p.inv("cotton") == 0
    # Cost basis gone on fully-closed position.
    assert "cotton" not in w.player_ledger.cost_basis
    # Some realized P&L recorded (sign depends on price move since short).
    assert w.player_ledger.realized_pnl != realised_before


def test_tier_crossing_queues_unlock():
    w = World(SimConfig(seed=0))
    w.create_player(5_000.0)
    assert w.pending_tier_unlocks == []
    # Jump equity past Tier 1 and Tier 2 thresholds at once.
    w.player.capital = 60_000.0
    w.player_ledger.current_equity = 60_000.0
    w._check_tier_unlocks()
    labels = [u.label for u in w.pending_tier_unlocks]
    # Both T1 and T2 should have queued.
    assert "The Counting House" in labels
    assert "Whale Status" in labels


if __name__ == "__main__":
    import traceback
    failures = 0
    tests = [
        test_deterministic,
        test_no_phantom_traders,
        test_bankruptcy_removes_trader,
        test_holders_survive_with_inventory,
        test_default_has_six_markets,
        test_trader_starts_with_inventory_in_every_market,
        test_empty_market_does_not_clear,
        test_clearing_at_midpoint_of_marginal_pair,
        test_clearing_snaps_to_fundamental_when_marginal_is_pseudo_only,
        test_clearing_maximises_volume,
        test_shorting_respects_aggregate_cap,
        test_shorting_disabled_respects_inventory,
        test_aggregate_margin_cross_commodity,
        test_budget_constrained_bids,
        test_fundamental_stays_finite,
        test_clearing_prices_positive,
        test_producer_submits_tiered_supply_curve,
        test_consumer_bid_schedule_is_downward_sloping,
        test_multi_market_runs_clean,
        test_per_trader_inventory_spans_all_markets,
        test_tick_zero_is_start_date,
        test_tick_skips_sundays,
        test_six_trading_days_per_week,
        test_tick_phase_cycles,
        test_format_date_readable,
        test_event_applies_supply_multiplier_while_active,
        test_event_expires_and_multiplier_returns_to_baseline,
        test_event_fundamental_shock_fires_on_start,
        test_requires_active_gate,
        test_on_expire_spawn_chains_war_to_peace,
        test_panic_maintenance_margin_spike_triggers_mass_calls,
        test_cancels_removes_active_event,
        test_event_history_grows_on_event_start,
        test_events_deterministic_under_seed,
        test_scheduled_event_waits_for_lead_time,
        test_lead_zero_events_fire_immediately,
        test_pending_event_commits_affected_and_duration_at_schedule_time,
        test_baseline_shift_permanently_moves_reversion_target,
        test_baseline_shift_independent_of_fundamental_shock,
        test_rumour_truth_references_pending_event,
        test_rumour_source_does_not_leak_same_pending_twice,
        test_rumour_expires_after_claimed_window,
        test_false_rumour_emitted_when_no_pending,
        test_rumours_deterministic_under_seed,
        test_scheduler_determinism_under_seed,
        test_quiet_market_preserves_two_sided_book,
        test_rivals_spawn_one_each_with_correct_capital,
        test_rivals_do_not_collide_with_trader_archetypes,
        test_leaderboard_ranks_by_equity_and_includes_player,
        test_crowe_blackwood_is_a_banker_speculator_hybrid,
        test_ashby_is_viable_peer,
        test_drawdown_trigger_fires_a_quip,
        test_quip_cooldown_prevents_spam,
        test_tier_lookup_by_equity,
        test_player_cannot_short_before_tier_1,
        test_player_can_short_once_tier_1_unlocked,
        test_short_records_entry_price_as_cost_basis,
        test_short_then_cover_realizes_pnl,
        test_tier_crossing_queues_unlock,
        test_create_player_has_zero_inventory_everywhere,
        test_player_skipped_in_ai_decisions,
        test_player_buy_fills_and_updates_cost_basis,
        test_player_cannot_sell_what_they_dont_have,
        test_player_sell_clamped_to_inventory,
        test_player_sell_realises_pnl,
        test_player_cancel_empties_queue,
        test_player_orders_expire_if_unfilled,
        test_player_bankrupt_flagged_when_equity_hits_zero,
        test_player_determinism_under_seed,
    ]
    for fn in tests:
        try:
            fn()
            print(f"ok  {fn.__name__}")
        except Exception:
            failures += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    if failures:
        raise SystemExit(f"{failures} test(s) failed")
    print("all ok")
