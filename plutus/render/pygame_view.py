"""Pygame observer view for the multi-commodity headless sim.

Layout (N commodities, default 4):

  +--- 2x2 grid of price mini-charts -----+--- MARKET MOOD ----+
  |                                       |  (aggregate gauge  |
  |  cotton       tea                     |   driven by mean   |
  |                                       |   momentum across  |
  |  sugar        grain                   |   all commodities) |
  |                                       +--- STATUS ---------+
  +--- ARCHETYPE CAPITAL (full width) ----+   tick / metrics   |
  |                                       |   per-commodity    |
  |                                       |   snapshot         |
  +---------------------------------------+--------------------+

Each mini price panel shows: clearing price (gold), truth/fundamental
(blue), castle EMA (pink), shock markers (red/blue), squeeze markers (gold
verticals - these are aggregate margin-call events; shown on every panel).

Interaction:
  SPACE       pause / resume
  LEFT/RIGHT  decrease / increase sim speed
  R           reset world with same config
  Q or ESC    quit
"""
from __future__ import annotations

import asyncio
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pygame
import pygame.freetype

from plutus.sim import (
    PHASE_LABELS,
    SimConfig,
    TICKS_PER_DAY,
    TickReport,
    World,
    format_date,
    tick_phase,
    tick_to_date,
)


# Palette
COL_BG          = (32, 30, 28)
COL_PANEL       = (50, 46, 42)
COL_PANEL_EDGE  = (80, 74, 66)
COL_GRID        = (70, 65, 58)
COL_TEXT        = (220, 210, 190)
COL_TEXT_DIM    = (160, 150, 130)
COL_PRICE       = (240, 200, 120)
COL_FUND        = (130, 160, 200)
COL_CASTLE      = (200, 130, 180)
COL_GREED       = (210, 90, 60)
COL_FEAR        = (60, 120, 170)
COL_CRASH       = (220, 70, 60)
COL_SQUEEZE     = (255, 220, 80)
COL_NEUTRAL     = (140, 140, 130)
COL_RUMOUR      = (255, 127, 100)       # coral — unconfirmed rumours
COL_SHOCK_UP    = (90, 190, 130)        # green — positive price shock
COL_SHOCK_DN    = (220, 90, 80)         # red   — negative price shock

WIN_W, WIN_H    = 1280, 800
SIDEBAR_W       = 260
PAD             = 10

HISTORY_WINDOW  = 500

SPEEDS = [1, 2, 5, 10]
DEFAULT_SPEED_IDX = 2    # 5 tps — comfortable for reading the tape


class _FTFont:
    """Thin wrapper around ``pygame.freetype.Font`` that mirrors the two
    ``pygame.font.Font`` methods the renderer actually uses (``render``
    and ``size``). FreeType's hinted, anti-aliased output produces
    consistent glyph heights at small sizes in both native and browser
    builds — the legacy bitmap path (`pygame.font`) had jagged digits."""

    def __init__(self, size: int, bold: bool = False):
        f = pygame.freetype.Font(None, size)
        f.antialiased = True
        f.strong = bold                     # synthetic bold
        # Pad origin so render() output doesn't clip the top of tall glyphs.
        f.pad = True
        self._f = f

    def render(self, text: str, antialias: bool = True,
               color: Tuple[int, int, int] = (255, 255, 255)) -> pygame.Surface:
        surf, _rect = self._f.render(text, fgcolor=color)
        return surf

    def size(self, text: str) -> Tuple[int, int]:
        rect = self._f.get_rect(text)
        return (rect.width, rect.height)


@dataclass
class MarketFrame:
    price: Optional[float]
    fundamental: float
    castle: float
    volume: int
    momentum: float
    shock: float
    best_bid: Optional[float] = None
    best_ask: Optional[float] = None
    top_bids: List[Tuple[float, int]] = field(default_factory=list)
    top_asks: List[Tuple[float, int]] = field(default_factory=list)


@dataclass
class ActiveEventFrame:
    """Immutable per-tick snapshot of an active event for the renderer."""
    name: str
    display: str
    color: Tuple[int, int, int]
    affected: Tuple[str, ...]
    ticks_remaining: int
    started_tick: int = 0
    ends_tick: int = 0


@dataclass
class Frame:
    tick: int
    margin_calls: int
    short_notional: float
    total_equity: float
    markets: Dict[str, MarketFrame] = field(default_factory=dict)
    capital: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    active_events: List[ActiveEventFrame] = field(default_factory=list)
    events_started: List[str] = field(default_factory=list)


class App:
    def __init__(self, config: SimConfig, roster_name: str = "classic",
                 play: bool = False, starting_capital: float = 10000.0):
        pygame.init()
        title = f"PLUTUS — {roster_name} seed={config.seed}"
        if play:
            title += " — PLAYER"
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.clock = pygame.time.Clock()

        # Text rendering uses pygame.freetype (LCD-subpixel, hinted) rather
        # than pygame.font. The legacy bitmap path renders inconsistent
        # glyph heights at small sizes — especially visible in the browser
        # where digit strings like dates looked jagged.
        pygame.freetype.init()
        self.font       = _FTFont(16)
        self.font_big   = _FTFont(21, bold=True)
        self.font_tiny  = _FTFont(13)

        self._config = config
        self._roster_name = roster_name
        self._play = play
        self._starting_capital = starting_capital
        self._init_world()

        # Player order draft state. Only meaningful in play mode.
        self._active_commodity_idx = 0          # index into config.markets
        self._lot_size = 5
        self._limit_offset_pct = 0.0            # 0 = market
        self._market_mode = True                # True = market, False = limit
        self._last_order_msg: str = ""          # most recent status message for HUD
        # Text-entry mode for the lot-size box. Click the box to toggle on;
        # digits append, backspace deletes, Enter commits, Escape reverts.
        self._editing_lot_size: bool = False
        self._lot_size_buffer: str = ""
        self._lot_size_rect: Optional[pygame.Rect] = None

        # Mouse interaction state — populated each frame by draw methods,
        # consumed by _handle_click.
        self._commodity_rects: Dict[str, pygame.Rect] = {}
        self._buttons: List[Tuple[pygame.Rect, str, object]] = []

        self.speed_idx = DEFAULT_SPEED_IDX
        self.paused = False
        self._accum = 0.0

        # News history overlay state.
        self._news_overlay_open: bool = False
        self._news_overlay_scroll: int = 0           # pixel offset for scrolling
        self._news_ticker_rect: Optional[pygame.Rect] = None
        self._news_overlay_rect: Optional[pygame.Rect] = None

        # Welcome / About screens. `_welcome_open` is True on startup; PLAY
        # dismisses to the running game, ABOUT toggles `_about_open` and
        # shows credits / how-to-play info. Both block sim stepping.
        self._welcome_open: bool = True
        self._about_open: bool = False
        self._welcome_play_rect: Optional[pygame.Rect] = None
        self._welcome_about_rect: Optional[pygame.Rect] = None
        self._about_back_rect: Optional[pygame.Rect] = None

    def _init_world(self) -> None:
        self.world = World(self._config)
        if self._play:
            self.world.create_player(self._starting_capital)
        self.history: List[Frame] = []
        self.last_report: Optional[TickReport] = None
        self._record_frame()

    # ---------------------------------------------------------- main loop

    async def run(self) -> None:
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    # About screen: ESC/ENTER returns to welcome.
                    if self._about_open:
                        if ev.key in (pygame.K_ESCAPE, pygame.K_RETURN,
                                       pygame.K_SPACE):
                            self._about_open = False
                        continue
                    # Welcome screen: ENTER/SPACE = PLAY; ESC quits.
                    if self._welcome_open:
                        if ev.key in (pygame.K_RETURN, pygame.K_SPACE):
                            self._welcome_open = False
                        elif ev.key == pygame.K_ESCAPE:
                            running = False
                        continue
                    # Tier unlock pop-up: any dismiss key pops the next one.
                    if self.world.pending_tier_unlocks:
                        if ev.key in (pygame.K_RETURN, pygame.K_SPACE,
                                       pygame.K_ESCAPE):
                            self.world.pending_tier_unlocks.pop(0)
                        continue
                    # ESC closes the news overlay if open; otherwise quits.
                    if ev.key == pygame.K_ESCAPE and self._news_overlay_open:
                        self._news_overlay_open = False
                        continue
                    self._handle_key(ev.key)
                    if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    if ev.button == 1:
                        # About: click back button, else ignore.
                        if self._about_open:
                            if (self._about_back_rect
                                and self._about_back_rect.collidepoint(ev.pos)):
                                self._about_open = False
                            continue
                        # Welcome: PLAY or ABOUT button.
                        if self._welcome_open:
                            if (self._welcome_play_rect
                                and self._welcome_play_rect.collidepoint(ev.pos)):
                                self._welcome_open = False
                            elif (self._welcome_about_rect
                                  and self._welcome_about_rect.collidepoint(ev.pos)):
                                self._about_open = True
                            continue
                        # Tier pop-up swallows the click.
                        if self.world.pending_tier_unlocks:
                            self.world.pending_tier_unlocks.pop(0)
                            continue
                        self._handle_click(ev.pos)
                    elif ev.button == 4:            # scroll up
                        if self._news_overlay_open:
                            self._news_overlay_scroll = max(
                                0, self._news_overlay_scroll - 30,
                            )
                    elif ev.button == 5:            # scroll down
                        if self._news_overlay_open:
                            self._news_overlay_scroll += 30

            # Tier unlocks and welcome/about screens all block the sim
            # until the player acknowledges / dismisses.
            blocking_popup = bool(self.world.pending_tier_unlocks) \
                             or self._welcome_open or self._about_open
            if not self.paused and not blocking_popup:
                self._accum += dt * SPEEDS[self.speed_idx]
                steps = min(int(self._accum), 50)
                self._accum -= steps
                for _ in range(steps):
                    self._do_step()

            self._draw()
            pygame.display.flip()
            await asyncio.sleep(0)

        pygame.quit()

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_SPACE:
            self.paused = not self.paused
            return
        elif key == pygame.K_s or key == pygame.K_LEFT:
            # "S" for slower. Arrows kept as a legacy binding for native
            # users, but browsers often claim arrow keys for page scroll
            # so S / F are the canonical bindings now.
            self.speed_idx = max(0, self.speed_idx - 1)
            return
        elif key == pygame.K_f or key == pygame.K_RIGHT:
            self.speed_idx = min(len(SPEEDS) - 1, self.speed_idx + 1)
            return
        elif key == pygame.K_r:
            self._init_world()
            return
        elif key == pygame.K_n:
            # Advance one tick, stay paused. Useful for testing limit orders.
            self._do_step()
            self.paused = True
            return

        if not self._play:
            return

        # Text entry for lot-size box takes over all keyboard input while
        # active — must come BEFORE commodity-selection digit shortcuts so
        # typing 1..9 goes to the buffer instead of switching markets.
        if self._editing_lot_size:
            if key == pygame.K_RETURN or key == pygame.K_KP_ENTER:
                self._commit_lot_size_edit()
                return
            if key == pygame.K_ESCAPE:
                self._editing_lot_size = False
                self._lot_size_buffer = ""
                return
            if key == pygame.K_BACKSPACE:
                self._lot_size_buffer = self._lot_size_buffer[:-1]
                return
            # Digit keys 0-9 (both top row and numpad).
            digit = None
            if pygame.K_0 <= key <= pygame.K_9:
                digit = chr(ord("0") + (key - pygame.K_0))
            elif pygame.K_KP0 <= key <= pygame.K_KP9:
                digit = chr(ord("0") + (key - pygame.K_KP0))
            if digit is not None and len(self._lot_size_buffer) < 6:
                self._lot_size_buffer += digit
            return

        # Commodity selection — number keys 1..N (only when not editing).
        if pygame.K_1 <= key <= pygame.K_9:
            idx = key - pygame.K_1
            if 0 <= idx < len(self._config.markets):
                self._active_commodity_idx = idx
            return

        # Lot size adjustment.
        if key == pygame.K_MINUS:
            self._lot_size = max(1, self._lot_size - 1)
            return
        if key == pygame.K_EQUALS:
            self._lot_size += 1
            return

        # Limit-price offset adjustment (only matters when not in market mode).
        if key == pygame.K_LEFTBRACKET:
            self._limit_offset_pct -= 1.0
            self._market_mode = False
            return
        if key == pygame.K_RIGHTBRACKET:
            self._limit_offset_pct += 1.0
            self._market_mode = False
            return

        # Toggle market / limit mode.
        if key == pygame.K_m:
            self._market_mode = not self._market_mode
            if self._market_mode:
                self._limit_offset_pct = 0.0
            return

        # Buy / sell.
        if key == pygame.K_b:
            self._submit_order("bid")
            return
        if key == pygame.K_a:
            self._submit_order("ask")
            return

        # Cancel all pending.
        if key == pygame.K_c:
            n = self.world.cancel_player_orders()
            self._last_order_msg = f"cancelled {n} pending" if n else "no pending"
            return

    def _do_step(self) -> None:
        """Advance one tick and report any fills/expirations to the status bar."""
        before = 0
        pending_before = 0
        if self.world.player_ledger is not None:
            before = len(self.world.player_ledger.trade_log)
            pending_before = sum(len(v) for v in self.world.player_orders.values())
        r = self.world.step()
        self.last_report = r
        self._record_frame()
        if self.world.player_ledger is not None:
            new_fills = self.world.player_ledger.trade_log[before:]
            if new_fills:
                # Aggregate fills per (commodity, side) for one compact message.
                agg: Dict[Tuple[str, str], Tuple[int, float]] = {}
                for fr in new_fills:
                    key = (fr.commodity, fr.side)
                    prev_qty, prev_notional = agg.get(key, (0, 0.0))
                    agg[key] = (prev_qty + fr.qty, prev_notional + fr.price * fr.qty)
                parts = []
                for (com, side), (qty, notional) in agg.items():
                    verb = "bought" if side == "buy" else "sold"
                    parts.append(f"{verb} {qty} {com} @ {notional / qty:.1f}")
                self._last_order_msg = " | ".join(parts)
            elif pending_before > 0:
                # Orders were on the book but nothing filled — limit too tight.
                self._last_order_msg = f"no fill — {pending_before} order(s) expired"

    def _handle_click(self, pos: Tuple[int, int]) -> None:
        # News overlay takes priority when open. Click outside closes it.
        if self._news_overlay_open:
            if self._news_overlay_rect and not self._news_overlay_rect.collidepoint(pos):
                self._news_overlay_open = False
            return

        # News ticker is always clickable (play or observer mode).
        if self._news_ticker_rect and self._news_ticker_rect.collidepoint(pos):
            self._news_overlay_open = True
            self._news_overlay_scroll = 0
            self.paused = True
            return

        if not self._play:
            return
        # Lot-size editing: clicking the size box toggles text-entry mode.
        # Clicking anywhere else while editing commits the current buffer.
        if self._lot_size_rect is not None and self._lot_size_rect.collidepoint(pos):
            if not self._editing_lot_size:
                self._editing_lot_size = True
                self._lot_size_buffer = ""
            return
        if self._editing_lot_size:
            self._commit_lot_size_edit()
            # Fall through so the click can still select a commodity etc.
        # Buttons (registered by draft-bar drawing) — check first, they sit
        # on top of everything.
        for rect, action, arg in self._buttons:
            if rect.collidepoint(pos):
                self._dispatch_button(action, arg)
                return
        # Commodity panels — click to select + auto-pause.
        for name, rect in self._commodity_rects.items():
            if rect.collidepoint(pos):
                idx = next((i for i, m in enumerate(self._config.markets)
                             if m.name == name), 0)
                self._active_commodity_idx = idx
                self.paused = True
                self._last_order_msg = f"selected {name} — paused"
                return

    def _commit_lot_size_edit(self) -> None:
        """Parse the current edit buffer and apply it as the new lot size.
        Empty / invalid input leaves the prior value intact."""
        if self._lot_size_buffer:
            try:
                n = int(self._lot_size_buffer)
                if n >= 1:
                    self._lot_size = n
            except ValueError:
                pass
        self._editing_lot_size = False
        self._lot_size_buffer = ""

    def _dispatch_button(self, action: str, arg: object) -> None:
        if action == "lot_delta":
            self._lot_size = max(1, self._lot_size + int(arg))
        elif action == "offset_set":
            self._limit_offset_pct = float(arg)
            self._market_mode = False
        elif action == "mode_toggle":
            self._market_mode = not self._market_mode
            if self._market_mode:
                self._limit_offset_pct = 0.0
        elif action == "buy":
            self._submit_order("bid")
        elif action == "sell":
            self._submit_order("ask")
        elif action == "cancel":
            n = self.world.cancel_player_orders()
            self._last_order_msg = f"cancelled {n} pending" if n else "no pending orders"
        elif action == "step":
            self._do_step()
            self.paused = True

    def _submit_order(self, side: str) -> None:
        """Compute price from current draft state, submit to the world.

        In a uniform-price call auction, a true "market" order is a bid/ask
        aggressive enough to always land in the top N — the actual fill
        happens at the tick's clearing price regardless of the submitted
        limit. So for MKT we submit at 10× last_price (buy) or 0.1× (sell),
        which guarantees the order ranks top of the book and fills fully
        (up to the player's budget and available supply)."""
        if not self._play or self.world.player is None:
            return
        name = self._config.markets[self._active_commodity_idx].name
        market = self.world.markets[name]
        last = market.last_price
        if self._market_mode:
            price = last * 10.0 if side == "bid" else last * 0.1
        else:
            price = last * (1.0 + self._limit_offset_pct / 100.0)
        ok, msg = self.world.queue_player_order(side, name, self._lot_size, price)
        verb = "BUY" if side == "bid" else "SELL"
        mode_tag = "MKT" if self._market_mode else f"LMT @ {price:.1f}"
        if ok:
            # queue_player_order may have clamped the qty; report actual qty queued.
            actual_qty = self.world.player_orders.get(name, [])[-1].qty \
                if name in self.world.player_orders and self.world.player_orders[name] \
                else self._lot_size
            self._last_order_msg = (
                f"{verb} {actual_qty} {name} {mode_tag} — queued"
                + (f" (clamped from {self._lot_size})"
                    if actual_qty != self._lot_size else "")
            )
        else:
            self._last_order_msg = f"{verb} rejected: {msg}"

    def _record_frame(self) -> None:
        r = self.last_report
        if r is None:
            markets = {
                name: MarketFrame(
                    price=m.last_price, fundamental=m.fundamental,
                    castle=m.castle, volume=0, momentum=0.0, shock=0.0,
                    best_bid=m.best_bid, best_ask=m.best_ask,
                    top_bids=list(m.top_bids), top_asks=list(m.top_asks),
                )
                for name, m in self.world.markets.items()
            }
            self.history.append(Frame(
                tick=0, margin_calls=0, short_notional=0.0,
                total_equity=self.world.total_wealth(),
                markets=markets,
                capital={t.name: sum(tr.capital for tr in self.world.traders
                                      if tr.archetype == t.name)
                          for t in self._config.traders},
                counts={t.name: sum(1 for tr in self.world.traders
                                     if tr.archetype == t.name)
                         for t in self._config.traders},
                active_events=[],
                events_started=[],
            ))
            return
        markets = {
            name: MarketFrame(
                price=mr.clearing_price,
                fundamental=mr.fundamental,
                castle=mr.castle,
                volume=mr.volume,
                momentum=mr.momentum,
                shock=mr.shock,
                best_bid=mr.best_bid,
                best_ask=mr.best_ask,
                top_bids=list(mr.top_bids),
                top_asks=list(mr.top_asks),
            )
            for name, mr in r.markets.items()
        }
        events = [
            ActiveEventFrame(
                name=ae.edef.name, display=ae.edef.display,
                color=ae.edef.color, affected=ae.affected,
                ticks_remaining=max(0, ae.ends - r.tick),
                started_tick=ae.started, ends_tick=ae.ends,
            )
            for ae in r.active_events
        ]
        self.history.append(Frame(
            tick=r.tick,
            margin_calls=r.margin_calls,
            short_notional=r.short_notional_total,
            total_equity=r.total_equity,
            markets=markets,
            capital=dict(r.trader_capital),
            counts=dict(r.trader_counts),
            active_events=events,
            events_started=list(r.events_started),
        ))
        if len(self.history) > HISTORY_WINDOW * 4:
            self.history = self.history[-HISTORY_WINDOW * 2:]

    # ---------------------------------------------------------- drawing

    def _draw(self) -> None:
        self.screen.fill(COL_BG)

        ticker_h = 28
        draft_h = 36 if self._play else 0
        draft_gap = PAD if self._play else 0
        main_w = WIN_W - SIDEBAR_W - PAD * 3

        available_h = WIN_H - PAD * 4 - ticker_h - draft_h - draft_gap
        top_h = int(available_h * 0.60)
        bot_h = available_h - top_h

        # Top: news ticker spanning the full main area.
        ticker_rect = pygame.Rect(PAD, PAD, main_w, ticker_h)
        self._draw_event_ticker(ticker_rect)

        # Sidebar panels.
        gauge_h = 220
        gauge_rect  = pygame.Rect(PAD * 2 + main_w, PAD, SIDEBAR_W, gauge_h)
        status_rect = pygame.Rect(PAD * 2 + main_w, PAD * 2 + gauge_h,
                                    SIDEBAR_W, WIN_H - gauge_h - PAD * 3)

        # Main area: price grid + lower panel (capital chart OR player ledger).
        price_grid_rect = pygame.Rect(PAD, PAD * 2 + ticker_h, main_w, top_h)
        lower_rect      = pygame.Rect(PAD, PAD * 3 + ticker_h + top_h, main_w, bot_h)

        self._draw_price_grid(price_grid_rect)
        if self._play:
            self._draw_player_ledger(lower_rect)
            draft_rect = pygame.Rect(
                PAD, PAD * 3 + ticker_h + top_h + bot_h + draft_gap - PAD,
                main_w + SIDEBAR_W + PAD, draft_h,
            )
            # Actually place draft at the bottom edge of the window, full width.
            draft_rect = pygame.Rect(PAD, WIN_H - draft_h - PAD,
                                      WIN_W - PAD * 2, draft_h)
            self._draw_order_draft(draft_rect)
        else:
            self._draw_capital_chart(lower_rect)
        self._draw_fear_greed_gauge(gauge_rect)
        self._draw_status_panel(status_rect)

        # Overlay on top of everything.
        if self._news_overlay_open:
            self._draw_news_overlay()
        # Tier unlock pop-up sits on top of the news overlay and blocks
        # the sim until dismissed.
        if self.world.pending_tier_unlocks:
            self._draw_tier_popup(self.world.pending_tier_unlocks[0])
        # Welcome / About take precedence over everything — rendered last
        # so they sit on top.
        if self._welcome_open:
            self._draw_welcome_screen()
        if self._about_open:
            self._draw_about_screen()

    # ---- event ticker ------------------------------------------------

    def _draw_event_ticker(self, rect: pygame.Rect) -> None:
        """Thin bar at the top: a unified feed of active events (in event
        colour) + recent unconfirmed rumours (coral). Clickable — opens
        the full news overlay."""
        self._news_ticker_rect = rect           # register for click hit-testing
        pygame.draw.rect(self.screen, COL_PANEL, rect, border_radius=4)
        pygame.draw.rect(self.screen, COL_PANEL_EDGE, rect, width=1, border_radius=4)

        label = self.font.render("NEWS", True, COL_TEXT_DIM)
        self.screen.blit(label, (rect.x + 8, rect.y + rect.h // 2 - 8))
        hint = self.font_tiny.render("> click for history",
                                      True, COL_TEXT_DIM)
        self.screen.blit(hint,
                         (rect.x + rect.w - hint.get_width() - 8,
                          rect.y + rect.h - hint.get_height() - 3))

        frames = self._recent()
        f = frames[-1] if frames else None

        # Build ticker items: active events first (left-most, persistent),
        # then most-recent unconfirmed rumours (right, speculative). Capped
        # to keep the bar legible.
        ticker_items: List[Tuple[str, object]] = []
        if f is not None:
            for ev in f.active_events[:3]:
                ticker_items.append(("event", ev))
        rumours = sorted(
            (r for r in self.world.rumours if not r.confirmed),
            key=lambda r: r.emitted_at, reverse=True,
        )
        for r in rumours[:3]:
            ticker_items.append(("rumour", r))
        quips = sorted(self.world.rival_quips,
                        key=lambda q: q.emitted_at, reverse=True)
        for q in quips[:2]:
            ticker_items.append(("quip", q))

        if not ticker_items:
            ph = self.font_tiny.render("— no news —", True, COL_TEXT_DIM)
            self.screen.blit(ph, (rect.x + 60, rect.y + rect.h // 2 - 5))
            return

        x = rect.x + 58
        y = rect.y + 4
        h = rect.h - 8
        # Reserve space on the far right for the "click for history" hint
        # plus a potential "+N more" marker. Pills that would overflow this
        # limit are dropped from the visible set BEFORE rendering (previous
        # logic painted them first, which caused clipping and overlap).
        right_limit = rect.x + rect.w - 140
        for idx, (kind, item) in enumerate(ticker_items):
            if kind == "event":
                ev = item
                col = ev.color
                label_text = ev.display
                if ev.affected and len(ev.affected) <= 3:
                    label_text += f" ({','.join(ev.affected)})"
                # Don't reveal time-remaining — traders don't know exactly
                # when a regime will end. Sub-line reserved for the source
                # tag on rumours / quips only.
                sub_text = ""
            elif kind == "rumour":
                r = item
                col = COL_RUMOUR
                lo_d = max(1, r.fires_in_min // TICKS_PER_DAY)
                hi_d = max(lo_d, r.fires_in_max // TICKS_PER_DAY)
                # All info inline — source, event, commodities, timing —
                # so nothing lands on a sub-line that would collide with
                # the main label inside a 20px pill.
                label_text = f"~ [{r.source}] {r.event_display}"
                if r.affected and len(r.affected) <= 3:
                    label_text += f" ({','.join(r.affected)})"
                label_text += f"  in {lo_d}-{hi_d}d"
                sub_text = ""
            else:                                       # quip
                q = item
                col = q.color
                # Truncate long quips in the ticker.
                label_text = q.text if len(q.text) <= 64 else q.text[:61] + "..."
                # No sub-line — the rival name is already inside q.text
                # (e.g. "Ashby, neutral: ...") and a second "[Ashby]" tag
                # overlays the main label at this pill height.
                sub_text = ""

            lab = self.font.render(label_text, True, col)
            sub = self.font_tiny.render(sub_text, True, COL_TEXT_DIM)
            advance = max(lab.get_width(), sub.get_width()) + 26

            # Skip this pill AND stop rendering further ones if it would
            # overrun the reserved right-edge space. Show "+N more" in the
            # gap instead.
            if x + advance > right_limit:
                extra = len(ticker_items) - idx
                if extra > 0:
                    more = self.font_tiny.render(f"+{extra} more",
                                                  True, COL_TEXT_DIM)
                    self.screen.blit(more, (x, y + h // 2 - 5))
                break

            # Paint the pill.
            pygame.draw.rect(self.screen, _shade(col, 0.35), (x, y, 1, h))
            self.screen.blit(lab, (x + 6, y + 2))
            self.screen.blit(sub, (x + 6, y + h - 12))
            x += advance

    def _panel(self, rect: pygame.Rect, title: str) -> pygame.Rect:
        pygame.draw.rect(self.screen, COL_PANEL, rect, border_radius=4)
        pygame.draw.rect(self.screen, COL_PANEL_EDGE, rect, width=1, border_radius=4)
        label = self.font.render(title, True, COL_TEXT_DIM)
        self.screen.blit(label, (rect.x + 8, rect.y + 5))
        return pygame.Rect(
            rect.x + 8, rect.y + 22,
            rect.w - 16, rect.h - 30,
        )

    def _draw_welcome_screen(self) -> None:
        """Full-screen intro. PLAY starts the sim, ABOUT toggles the
        credits/how-to overlay, ESC/ENTER acts as PLAY."""
        dim = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 220))
        self.screen.blit(dim, (0, 0))

        # Title.
        title = self.font_big.render("P L U T U S", True, COL_PRICE)
        self.screen.blit(title, ((WIN_W - title.get_width()) // 2, 80))
        tag = self.font.render(
            "An 1820s London commodity-market simulator",
            True, COL_TEXT_DIM,
        )
        self.screen.blit(tag, ((WIN_W - tag.get_width()) // 2, 120))

        # Flavour blurb.
        blurb_lines = [
            "You are Theo Pennyworth \u2014 a newcomer at the Exchange with \u00a310,000",
            "and ambition. Six commodities. Six named rivals. Rumours, trends,",
            "and the occasional panic. Climb the tier ladder and see whether",
            "you can topple Silas Crowe-Blackwood off the top of the book.",
        ]
        y = 180
        for line in blurb_lines:
            lab = self.font.render(line, True, COL_TEXT)
            self.screen.blit(lab, ((WIN_W - lab.get_width()) // 2, y))
            y += 22

        # Buttons.
        btn_w, btn_h = 160, 48
        gap = 24
        total = btn_w * 2 + gap
        btn_x = (WIN_W - total) // 2
        btn_y = y + 40

        self._welcome_play_rect = pygame.Rect(btn_x, btn_y, btn_w, btn_h)
        pygame.draw.rect(self.screen, _shade(COL_PRICE, 0.7),
                          self._welcome_play_rect, border_radius=6)
        pygame.draw.rect(self.screen, COL_PRICE,
                          self._welcome_play_rect, width=2, border_radius=6)
        lab = self.font_big.render("PLAY", True, COL_TEXT)
        self.screen.blit(lab,
                         (self._welcome_play_rect.x +
                          (btn_w - lab.get_width()) // 2,
                          self._welcome_play_rect.y +
                          (btn_h - lab.get_height()) // 2))

        self._welcome_about_rect = pygame.Rect(
            btn_x + btn_w + gap, btn_y, btn_w, btn_h,
        )
        pygame.draw.rect(self.screen, COL_PANEL,
                          self._welcome_about_rect, border_radius=6)
        pygame.draw.rect(self.screen, COL_PANEL_EDGE,
                          self._welcome_about_rect, width=2, border_radius=6)
        lab = self.font_big.render("ABOUT", True, COL_TEXT_DIM)
        self.screen.blit(lab,
                         (self._welcome_about_rect.x +
                          (btn_w - lab.get_width()) // 2,
                          self._welcome_about_rect.y +
                          (btn_h - lab.get_height()) // 2))

        hint = self.font_tiny.render(
            "ENTER / SPACE to play   \u00b7   ESC to quit",
            True, COL_TEXT_DIM,
        )
        self.screen.blit(hint,
                         ((WIN_W - hint.get_width()) // 2,
                          btn_y + btn_h + 24))

    def _draw_about_screen(self) -> None:
        """Credits + quick how-to-play."""
        dim = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 230))
        self.screen.blit(dim, (0, 0))

        title = self.font_big.render("About Plutus", True, COL_PRICE)
        self.screen.blit(title, ((WIN_W - title.get_width()) // 2, 60))

        paras = [
            "SETTING",
            "1820s London. The Exchange is open from early morning to late",
            "afternoon \u2014 four trading phases per day, six days a week. You start",
            "with \u00a310,000 and trade alongside named rivals whose styles define",
            "the market.",
            "",
            "HOW TO PLAY",
            "Click a commodity panel to select it. Use the order bar to set",
            "size (click the number to type directly) and BUY / SELL. Watch",
            "the NEWS ticker at the top \u2014 coral entries are rumours (truth",
            "unknown), event-coloured entries are confirmed.",
            "",
            "TIERS & UNLOCKS",
            "Growing equity unlocks capabilities \u2014 short-selling at Tier 1,",
            "larger influence at Tier 2, better rumour quality at Tier 3, and",
            "thin-margin shorts at Tier 4. Each unlock pops up as you reach",
            "the threshold.",
            "",
            "RIVALS",
            "Silas Crowe-Blackwood, Thomas Ashby, Obadiah Fenwick, Lady Kitty",
            "Ashborne, Dr Elias Thorne, Jago Wren \u2014 each trades differently.",
            "Beat them on the leaderboard. Expect snark in the news feed.",
        ]
        y = 110
        for line in paras:
            col = COL_PRICE if (line and line == line.upper()
                                  and not line.startswith(" ")) else COL_TEXT
            lab = self.font.render(line, True, col)
            self.screen.blit(lab, ((WIN_W - lab.get_width()) // 2, y))
            y += 20

        # Back button.
        btn_w, btn_h = 140, 36
        self._about_back_rect = pygame.Rect(
            (WIN_W - btn_w) // 2, y + 20, btn_w, btn_h,
        )
        pygame.draw.rect(self.screen, COL_PANEL,
                          self._about_back_rect, border_radius=6)
        pygame.draw.rect(self.screen, COL_PRICE,
                          self._about_back_rect, width=2, border_radius=6)
        lab = self.font.render("BACK", True, COL_TEXT)
        self.screen.blit(lab,
                         (self._about_back_rect.x +
                          (btn_w - lab.get_width()) // 2,
                          self._about_back_rect.y +
                          (btn_h - lab.get_height()) // 2))

    def _draw_tier_popup(self, unlock) -> None:
        """Celebratory pop-up announcing a new tier unlock. Blocks the sim
        (no stepping happens while pending_tier_unlocks is non-empty) and
        dismisses on click, Enter, or Space. One panel per unlock; queued
        unlocks show in sequence."""
        ow = min(560, WIN_W - 160)
        oh = 230
        ox = (WIN_W - ow) // 2
        oy = (WIN_H - oh) // 2
        rect = pygame.Rect(ox, oy, ow, oh)
        self._tier_popup_rect = rect

        # Darken background so the focus is on the popup.
        dim = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 140))
        self.screen.blit(dim, (0, 0))

        # Panel.
        pygame.draw.rect(self.screen, COL_PANEL, rect, border_radius=8)
        pygame.draw.rect(self.screen, unlock.color, rect, width=3, border_radius=8)

        # Title: tier number + label.
        banner = self.font_big.render("UNLOCKED", True, unlock.color)
        self.screen.blit(banner,
                         (rect.x + (rect.w - banner.get_width()) // 2,
                          rect.y + 16))
        tier_lab = self.font_big.render(
            f"Tier {unlock.tier_index}  \u00b7  {unlock.label}",
            True, COL_TEXT,
        )
        self.screen.blit(tier_lab,
                         (rect.x + (rect.w - tier_lab.get_width()) // 2,
                          rect.y + 42))

        # Description (word-wrapped).
        desc_y = rect.y + 90
        line_w = rect.w - 40
        words = unlock.description.split()
        line = ""
        for w in words:
            trial = (line + " " + w).strip()
            if self.font.size(trial)[0] > line_w:
                surf = self.font.render(line, True, COL_TEXT_DIM)
                self.screen.blit(surf,
                                 (rect.x + (rect.w - surf.get_width()) // 2, desc_y))
                desc_y += 18
                line = w
            else:
                line = trial
        if line:
            surf = self.font.render(line, True, COL_TEXT_DIM)
            self.screen.blit(surf,
                             (rect.x + (rect.w - surf.get_width()) // 2, desc_y))
            desc_y += 18

        # Equity line.
        eq_lab = self.font.render(
            f"equity at unlock: {_human(unlock.unlocked_at_equity)}",
            True, COL_PRICE,
        )
        self.screen.blit(eq_lab,
                         (rect.x + (rect.w - eq_lab.get_width()) // 2,
                          rect.y + rect.h - 60))

        # Dismiss hint.
        hint = self.font_tiny.render(
            "click anywhere  \u00b7  press ENTER to dismiss",
            True, COL_TEXT_DIM,
        )
        self.screen.blit(hint,
                         (rect.x + (rect.w - hint.get_width()) // 2,
                          rect.y + rect.h - 24))

    def _draw_news_overlay(self) -> None:
        """Scrollable unified news feed — confirmed events in their event
        colour, unconfirmed rumours in coral, commodity names rendered in
        per-market colour. Most recent first."""
        ow = min(900, WIN_W - 80)
        oh = min(560, WIN_H - 80)
        ox = (WIN_W - ow) // 2
        oy = (WIN_H - oh) // 2
        rect = pygame.Rect(ox, oy, ow, oh)
        self._news_overlay_rect = rect

        dim = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 120))
        self.screen.blit(dim, (0, 0))

        pygame.draw.rect(self.screen, COL_PANEL, rect, border_radius=6)
        pygame.draw.rect(self.screen, COL_PANEL_EDGE, rect, width=2, border_radius=6)

        title = self.font_big.render("NEWS  —  events & rumours", True, COL_TEXT)
        self.screen.blit(title, (rect.x + 16, rect.y + 10))
        close_hint = self.font_tiny.render("ESC or click outside to close",
                                            True, COL_TEXT_DIM)
        self.screen.blit(close_hint,
                         (rect.x + rect.w - close_hint.get_width() - 16,
                          rect.y + 14))

        content_top = rect.y + 44
        content_bot = rect.y + rect.h - 12
        pygame.draw.line(self.screen, COL_PANEL_EDGE,
                         (rect.x + 12, content_top - 6),
                         (rect.x + rect.w - 12, content_top - 6), 1)

        # Build a combined list of (sort_tick, kind, payload) items, newest
        # first. "event" items come from event_history; "rumour" items are
        # unconfirmed rumours (confirmed ones appear as events in the
        # history instead, so we skip them to avoid duplicates). "quip"
        # items are rival one-liners triggered by player performance.
        mkt_colors = {m.name: m.color for m in self._config.markets}
        items: List[Tuple[int, str, object]] = []
        for ae in self.world.event_history:
            items.append((ae.started, "event", ae))
        for r in self.world.rumours:
            if r.confirmed:
                continue
            items.append((r.emitted_at, "rumour", r))
        for q in self.world.rival_quips:
            items.append((q.emitted_at, "quip", q))
        items.sort(key=lambda x: x[0], reverse=True)

        start_date = self._config.start_date
        y = content_top - self._news_overlay_scroll
        last_year = None
        clip = pygame.Rect(rect.x + 8, content_top,
                           rect.w - 16, content_bot - content_top)
        self.screen.set_clip(clip)

        for sort_tick, kind, payload in items:
            d = tick_to_date(sort_tick, start_date)
            if d.year != last_year:
                last_year = d.year
                ylab = self.font_big.render(str(d.year), True, COL_PRICE)
                self.screen.blit(ylab, (rect.x + 20, y))
                y += 26

            date_lab = self.font.render(format_date(d)[:6], True, COL_TEXT_DIM)
            self.screen.blit(date_lab, (rect.x + 28, y + 2))

            if kind == "event":
                ae = payload
                row_color = ae.edef.color
                affected = ae.affected
                display = ae.edef.display
                dur_days = max(1, (ae.ends - ae.started) // TICKS_PER_DAY)
                tail = f"{dur_days}d \u2192 " \
                       f"{format_date(tick_to_date(ae.ends, start_date))[:11]}"
            elif kind == "rumour":
                r = payload
                row_color = COL_RUMOUR
                affected = r.affected
                display = f"~ {r.event_display}"       # tilde marks rumour
                lo_d = max(1, r.fires_in_min // TICKS_PER_DAY)
                hi_d = max(lo_d, r.fires_in_max // TICKS_PER_DAY)
                tail = f"[{r.source}]  in {lo_d}-{hi_d}d"
            else:                                       # quip
                q = payload
                row_color = q.color
                affected = ()
                display = q.text
                tail = ""

            # Render the right-side tail first so we know exactly how much
            # horizontal space the display + commodity list have without
            # overlapping. Rumour / quip lines can be long; we truncate the
            # display to whatever fits in the reserved zone.
            tail_lab = self.font_tiny.render(tail, True, COL_TEXT_DIM)
            tail_x = rect.x + rect.w - tail_lab.get_width() - 28
            display_start_x = rect.x + 112
            display_max_w = max(60, tail_x - display_start_x - 8)

            pygame.draw.rect(self.screen, row_color, (rect.x + 96, y + 5, 10, 10))

            # Ellipsize display to fit display_max_w.
            display_txt = display
            if self.font.size(display_txt)[0] > display_max_w:
                while display_txt and self.font.size(display_txt + "\u2026")[0] > display_max_w:
                    display_txt = display_txt[:-1]
                display_txt = display_txt.rstrip() + "\u2026"
            name_lab = self.font.render(display_txt, True, row_color)
            self.screen.blit(name_lab, (display_start_x, y))

            # Commodity names inline in per-market colour — only if there's
            # room left after the (possibly truncated) display.
            aff_x = display_start_x + name_lab.get_width() + 8
            if affected and aff_x < tail_x - 20:
                open_paren = self.font_tiny.render("(", True, COL_TEXT_DIM)
                self.screen.blit(open_paren, (aff_x, y + 3))
                aff_x += open_paren.get_width()
                shown = list(affected[:3])
                extra = max(0, len(affected) - len(shown))
                for i, cname in enumerate(shown):
                    col = mkt_colors.get(cname, COL_TEXT_DIM)
                    cl = self.font_tiny.render(cname, True, col)
                    if aff_x + cl.get_width() > tail_x - 12:
                        break
                    self.screen.blit(cl, (aff_x, y + 3))
                    aff_x += cl.get_width()
                    if i < len(shown) - 1:
                        sep = self.font_tiny.render(", ", True, COL_TEXT_DIM)
                        self.screen.blit(sep, (aff_x, y + 3))
                        aff_x += sep.get_width()
                if extra:
                    ex = self.font_tiny.render(f", +{extra}", True, COL_TEXT_DIM)
                    if aff_x + ex.get_width() < tail_x - 12:
                        self.screen.blit(ex, (aff_x, y + 3))
                        aff_x += ex.get_width()
                close_paren = self.font_tiny.render(")", True, COL_TEXT_DIM)
                self.screen.blit(close_paren, (aff_x, y + 3))

            self.screen.blit(tail_lab, (tail_x, y + 3))
            y += 18

        if not items:
            empty = self.font.render("— no news yet —", True, COL_TEXT_DIM)
            self.screen.blit(empty, (rect.x + (rect.w - empty.get_width())//2,
                                       rect.y + rect.h // 2 - 10))

        self.screen.set_clip(None)

        # Scroll bar indicator on the right edge.
        total_h = y + self._news_overlay_scroll - content_top
        view_h = content_bot - content_top
        if total_h > view_h and total_h > 0:
            bar_h = max(20, int(view_h * view_h / total_h))
            bar_y = content_top + int(
                self._news_overlay_scroll * (view_h - bar_h) / (total_h - view_h)
            ) if total_h > view_h else content_top
            pygame.draw.rect(self.screen, COL_TEXT_DIM,
                             (rect.x + rect.w - 8, bar_y, 4, bar_h),
                             border_radius=2)

    def _recent(self) -> List[Frame]:
        if len(self.history) <= HISTORY_WINDOW:
            return list(self.history)
        return self.history[-HISTORY_WINDOW:]

    def _x_for(self, i: int, n: int, inner: pygame.Rect) -> int:
        if n <= 1:
            return inner.x
        return inner.x + int((i / (n - 1)) * inner.w)

    # ---- grid of price charts ---------------------------------------

    def _draw_price_grid(self, rect: pygame.Rect) -> None:
        """Arrange per-commodity mini price charts in a grid that grows
        across 2 columns for up to 4 markets, 3 cols for up to 9."""
        names = [m.name for m in self._config.markets]
        n = len(names)
        cols = 2 if n <= 4 else 3 if n <= 9 else 4
        rows = math.ceil(n / cols)

        cell_w = (rect.w - PAD * (cols - 1)) // cols
        cell_h = (rect.h - PAD * (rows - 1)) // rows

        self._commodity_rects = {}
        for i, name in enumerate(names):
            row = i // cols
            col = i % cols
            r = pygame.Rect(
                rect.x + col * (cell_w + PAD),
                rect.y + row * (cell_h + PAD),
                cell_w, cell_h,
            )
            self._commodity_rects[name] = r
            self._draw_price_mini(r, name)
            # Highlight the currently-selected commodity in play mode.
            if self._play and i == self._active_commodity_idx:
                pygame.draw.rect(self.screen, COL_PRICE, r, width=2, border_radius=4)

    def _draw_price_mini(self, rect: pygame.Rect, market_name: str) -> None:
        """Single-commodity price chart with clearing/truth/castles lines and
        squeeze markers. Tinted subtly if any active event affects this
        commodity."""
        mdef = next((m for m in self._config.markets if m.name == market_name), None)
        title_color = mdef.color if mdef else COL_TEXT_DIM

        # Panel background is tinted toward the event colour if this commodity
        # is touched by any active event (strongest-colour event wins).
        frames = self._recent()
        tint = None
        if frames and frames[-1].active_events:
            for ev in frames[-1].active_events:
                if market_name in ev.affected:
                    tint = ev.color
                    break

        if tint is not None:
            # Very subtle tint — 12% event colour blended over the panel.
            tinted = _blend(COL_PANEL, tint, 0.18)
            pygame.draw.rect(self.screen, tinted, rect, border_radius=4)
            pygame.draw.rect(self.screen, _shade(tint, 0.7), rect, width=1, border_radius=4)
            label = self.font.render("", True, COL_TEXT_DIM)
            inner = pygame.Rect(rect.x + 8, rect.y + 22, rect.w - 16, rect.h - 30)
        else:
            inner = self._panel(rect, "")

        title = self.font.render(market_name.upper(), True, title_color)
        self.screen.blit(title, (rect.x + 8, rect.y + 5))

        frames = self._recent()
        if not frames:
            return
        prices  = [f.markets[market_name].price for f in frames
                    if f.markets[market_name].price is not None]
        funds   = [f.markets[market_name].fundamental for f in frames]
        castles = [f.markets[market_name].castle for f in frames]
        if not prices:
            return

        lo = min(min(prices), min(funds), min(castles))
        hi = max(max(prices), max(funds), max(castles))
        span = max(1e-6, hi - lo)
        pad = span * 0.12
        lo -= pad; hi += pad
        span = hi - lo

        def y_for(p: float) -> int:
            return int(inner.y + inner.h - (p - lo) / span * inner.h)

        # A couple of horizontal gridlines with labels.
        step = _nice_step(span / 3)
        y_tick = math.ceil(lo / step) * step
        while y_tick <= hi:
            y = y_for(y_tick)
            pygame.draw.line(self.screen, COL_GRID,
                             (inner.x, y), (inner.x + inner.w, y), 1)
            lab = self.font_tiny.render(f"{y_tick:.0f}", True, COL_TEXT_DIM)
            self.screen.blit(lab, (inner.x + 1, y - 10))
            y_tick += step

        n = len(frames)

        # Shock markers — per-market shock column.
        for i, f in enumerate(frames):
            sh = f.markets[market_name].shock
            if abs(sh) < 1e-9:
                continue
            x = self._x_for(i, n, inner)
            # Convention: up price move = green, down = red.
            col = COL_SHOCK_UP if sh > 0 else COL_SHOCK_DN
            mag = min(1.0, abs(sh) / 0.15)
            shade = tuple(int(c * (0.35 + 0.65 * mag)) for c in col)
            pygame.draw.line(self.screen, shade,
                             (x, inner.y), (x, inner.y + inner.h), 1)

        # Fundamental visibility is tier-gated. Observer mode sees truth;
        # in play mode the "fair value" is hidden until Tier 3 where an
        # intel-source estimate appears (±3% noise jitter), tightening to
        # ±1% at Tier 4+. No access to god-view in the early game — the
        # player has to read rumours, events, and rival behaviour instead.
        fund_sigma: Optional[float] = None
        if not self._play:
            fund_sigma = 0.0                                 # observer: exact
        else:
            tier_idx = self.world._current_tier_idx
            if tier_idx >= 4:
                fund_sigma = 0.01
            elif tier_idx >= 3:
                fund_sigma = 0.03

        if fund_sigma is not None:
            # Smooth deterministic noise — stable per trading day per
            # market, so the dotted line jitters gently rather than
            # flickering every frame.
            name_phase = (abs(hash(market_name)) % 10000) * 0.001
            def _fund_noise(tick: int) -> float:
                if fund_sigma <= 0:
                    return 1.0
                day = tick // TICKS_PER_DAY
                a = math.sin(name_phase + day * 0.73)
                b = math.sin(name_phase * 2.3 + day * 0.29 + 1.1)
                return 1.0 + fund_sigma * (a + 0.45 * b) / 1.45

            fund_pts = [
                (self._x_for(i, n, inner),
                 y_for(f.markets[market_name].fundamental * _fund_noise(f.tick)))
                for i, f in enumerate(frames)
            ]
            if len(fund_pts) > 1:
                pygame.draw.lines(self.screen, COL_FUND, False, fund_pts, 1)

        # Castle is "market consensus" — an EMA of realised price that
        # every trader can infer from the tape, so it's always visible.
        castle_pts = [(self._x_for(i, n, inner), y_for(f.markets[market_name].castle))
                      for i, f in enumerate(frames)]
        if len(castle_pts) > 1:
            pygame.draw.lines(self.screen, COL_CASTLE, False, castle_pts, 1)

        # Best bid / best ask from the resting (unmatched) book after the
        # last clearing. best_bid sits below the clearing price, best_ask
        # above — the spread a fresh order has to cross. Drawn as short
        # dashed lines on the right edge.
        latest = frames[-1].markets[market_name]
        if latest.best_bid is not None and lo <= latest.best_bid <= hi:
            yb = y_for(latest.best_bid)
            for dx in range(0, 80, 6):
                pygame.draw.line(self.screen, (80, 160, 100),
                                 (inner.x + inner.w - 80 + dx, yb),
                                 (inner.x + inner.w - 80 + dx + 3, yb), 1)
            lb = self.font_tiny.render(f"B {latest.best_bid:.0f}", True, (120, 200, 140))
            self.screen.blit(lb, (inner.x + inner.w - lb.get_width() - 4, yb + 1))
        if latest.best_ask is not None and lo <= latest.best_ask <= hi:
            ya = y_for(latest.best_ask)
            for dx in range(0, 80, 6):
                pygame.draw.line(self.screen, (180, 80, 80),
                                 (inner.x + inner.w - 80 + dx, ya),
                                 (inner.x + inner.w - 80 + dx + 3, ya), 1)
            la = self.font_tiny.render(f"A {latest.best_ask:.0f}", True, (220, 120, 120))
            self.screen.blit(la, (inner.x + inner.w - la.get_width() - 4, ya - 11))

        # Price — bold gold, handles gaps for None-clearing ticks.
        segment: List[Tuple[int, int]] = []
        for i, f in enumerate(frames):
            p = f.markets[market_name].price
            if p is None:
                if len(segment) > 1:
                    pygame.draw.lines(self.screen, COL_PRICE, False, segment, 2)
                segment = []
                continue
            segment.append((self._x_for(i, n, inner), y_for(p)))
        if len(segment) > 1:
            pygame.draw.lines(self.screen, COL_PRICE, False, segment, 2)

        # Current price readout, top right.
        if latest.price is not None:
            txt = f"{latest.price:.1f}"
            lab = self.font.render(txt, True, COL_PRICE)
            self.screen.blit(lab, (rect.x + rect.w - lab.get_width() - 8, rect.y + 5))

    # ---- capital chart ----------------------------------------------

    def _draw_capital_chart(self, rect: pygame.Rect) -> None:
        inner = self._panel(rect, "ARCHETYPE CAPITAL")
        frames = self._recent()
        if not frames:
            return

        names = [t.name for t in self._config.traders]
        colors = {t.name: t.color for t in self._config.traders}

        all_vals = [f.capital.get(n, 0.0) for f in frames for n in names]
        if not all_vals:
            return
        lo = min(all_vals); hi = max(all_vals)
        span = max(1.0, hi - lo)
        pad = span * 0.1
        lo -= pad; hi += pad
        span = hi - lo

        def y_for(v: float) -> int:
            return int(inner.y + inner.h - (v - lo) / span * inner.h)

        step = _nice_step(span / 4)
        y_tick = math.ceil(lo / step) * step
        while y_tick <= hi:
            y = y_for(y_tick)
            pygame.draw.line(self.screen, COL_GRID,
                             (inner.x, y), (inner.x + inner.w, y), 1)
            lab = self.font_tiny.render(_human(y_tick), True, COL_TEXT_DIM)
            self.screen.blit(lab, (inner.x + 1, y - 10))
            y_tick += step

        n = len(frames)
        for name in names:
            color = colors.get(name, COL_NEUTRAL)
            pts = [(self._x_for(i, n, inner), y_for(f.capital.get(name, 0.0)))
                   for i, f in enumerate(frames)]
            if len(pts) > 1:
                pygame.draw.lines(self.screen, color, False, pts, 2)

        lx = inner.x + inner.w - 200
        ly = inner.y + 2
        latest = frames[-1].capital
        for name in names:
            color = colors.get(name, COL_NEUTRAL)
            val = latest.get(name, 0.0)
            pygame.draw.rect(self.screen, color, (lx, ly + 3, 8, 8))
            txt = f"{name:<10}{_human(val):>7}"
            lab = self.font_tiny.render(txt, True, COL_TEXT)
            self.screen.blit(lab, (lx + 14, ly))
            ly += 13

    # ---- player ledger ----------------------------------------------

    def _draw_player_ledger(self, rect: pygame.Rect) -> None:
        inner = self._panel(rect, "PLAYER LEDGER")
        ledger = self.world.player_ledger
        player = self.world.player
        if ledger is None:
            return

        bankrupt = ledger.bankrupt
        col_pnl_up = (120, 200, 120)
        col_pnl_dn = (220, 100, 90)

        # --- Header line: cash / equity / realised / drawdown / peak -----
        hdr_y = inner.y + 2
        cash = player.capital if player is not None and not bankrupt else 0.0
        equity = ledger.current_equity
        rpnl = ledger.realized_pnl
        dd = ledger.drawdown
        peak = ledger.peak_equity

        def stat(x: int, key: str, val: str, color=COL_TEXT) -> int:
            kl = self.font_tiny.render(key, True, COL_TEXT_DIM)
            vl = self.font_big.render(val, True, color)
            self.screen.blit(kl, (x, hdr_y))
            self.screen.blit(vl, (x, hdr_y + 12))
            return x + max(kl.get_width(), vl.get_width()) + 24

        x = inner.x + 6
        x = stat(x, "cash", _human(cash))
        total_pnl = equity - ledger.starting_capital
        pnl_col = col_pnl_up if total_pnl >= 0 else col_pnl_dn
        x = stat(x, "equity", _human(equity), pnl_col)
        x = stat(x, "realised P&L",
                  f"{'+' if rpnl >= 0 else ''}{_human(rpnl)}",
                  col_pnl_up if rpnl >= 0 else col_pnl_dn)
        x = stat(x, "total P&L",
                  f"{'+' if total_pnl >= 0 else ''}{_human(total_pnl)}",
                  pnl_col)
        x = stat(x, "peak", _human(peak))
        x = stat(x, "drawdown", f"{dd*100:+.1f}%",
                  col_pnl_dn if dd < -0.05 else COL_TEXT_DIM)

        if bankrupt:
            game_over = self.font_big.render(
                f"BANKRUPT at tick {ledger.bankrupt_at}", True, COL_CRASH
            )
            self.screen.blit(game_over,
                             (inner.x + inner.w - game_over.get_width() - 8, hdr_y))

        # --- Positions table ---------------------------------------------
        y = hdr_y + 40
        pygame.draw.line(self.screen, COL_PANEL_EDGE,
                         (inner.x, y - 6), (inner.x + inner.w, y - 6), 1)
        cols = [
            ("commodity", 4), ("qty", 130), ("avg cost", 190),
            ("mkt", 260), ("open P&L", 320), ("% ret", 410),
        ]
        for title, off in cols:
            lab = self.font_tiny.render(title, True, COL_TEXT_DIM)
            self.screen.blit(lab, (inner.x + off, y))
        y += 14

        if player is not None:
            for mdef in self._config.markets:
                qty = player.inv(mdef.name)
                market_price = self.world.markets[mdef.name].last_price
                avg = ledger.cost_basis.get(mdef.name, 0.0) if qty != 0 else 0.0
                open_pnl = (market_price - avg) * qty if qty != 0 else 0.0
                # Return %: long = market/avg - 1; short = avg/market - 1
                # (sold at avg, covering at market → lower market = profit).
                if qty > 0 and avg > 0:
                    pct = (market_price / avg - 1.0) * 100.0
                elif qty < 0 and avg > 0 and market_price > 0:
                    pct = (avg / market_price - 1.0) * 100.0
                else:
                    pct = 0.0

                # Commodity swatch + name
                pygame.draw.rect(self.screen, mdef.color, (inner.x + 4, y + 4, 8, 8))
                nl = self.font.render(mdef.name, True, COL_TEXT)
                self.screen.blit(nl, (inner.x + 16, y))

                qty_col = COL_TEXT if qty == 0 else (col_pnl_up if qty > 0 else col_pnl_dn)
                qty_s = f"{qty:+d}" if qty != 0 else "—"
                self.screen.blit(self.font.render(qty_s, True, qty_col),
                                  (inner.x + 130, y))
                self.screen.blit(
                    self.font.render(f"{avg:.1f}" if qty != 0 else "—", True, COL_TEXT_DIM),
                    (inner.x + 190, y),
                )
                self.screen.blit(
                    self.font.render(f"{market_price:.1f}", True, COL_PRICE),
                    (inner.x + 260, y),
                )
                opc = col_pnl_up if open_pnl >= 0 else col_pnl_dn
                self.screen.blit(
                    self.font.render(
                        f"{'+' if open_pnl >= 0 else ''}{open_pnl:.0f}" if qty != 0 else "—",
                        True, opc
                    ),
                    (inner.x + 320, y),
                )
                self.screen.blit(
                    self.font.render(
                        f"{pct:+.1f}%" if qty != 0 and avg > 0 else "—",
                        True, opc,
                    ),
                    (inner.x + 410, y),
                )
                y += 16

        # --- Recent trades ------------------------------------------------
        log = ledger.trade_log[-6:]
        rx = inner.x + 490
        ry = hdr_y + 40
        self.screen.blit(self.font_tiny.render("last fills", True, COL_TEXT_DIM),
                          (rx, ry))
        ry += 14
        for fr in reversed(log):
            col = col_pnl_up if fr.side == "buy" else col_pnl_dn
            side = "BUY " if fr.side == "buy" else "SELL"
            txt = f"t{fr.tick:<4} {side} {fr.qty:>3} {fr.commodity[:6]:<6} @ {fr.price:.1f}"
            self.screen.blit(self.font_tiny.render(txt, True, col), (rx, ry))
            ry += 12

        # --- Pending orders (bottom right) --------------------------------
        pending = self.world.pending_player_orders()
        if pending:
            py = inner.y + inner.h - 14 - (len(pending) * 12)
            self.screen.blit(self.font_tiny.render("pending next tick", True, COL_TEXT_DIM),
                              (rx, py - 14))
            for cname, o in pending:
                col = col_pnl_up if o.side == "bid" else col_pnl_dn
                # Market orders submit at 10×/0.1× last_price as a "sweep"
                # limit. The raw limit is misleading as an expected fill
                # price — show it as approximate last_price instead.
                last = self.world.markets[cname].last_price
                is_market = (o.side == "bid" and o.price > last * 5.0) or \
                            (o.side == "ask" and o.price < last * 0.2)
                price_str = f"\u2248{last:.1f}" if is_market else f"@ {o.price:.1f}"
                txt = f"{('BUY' if o.side == 'bid' else 'SELL'):<4} {o.qty:>3} {cname[:6]} {price_str}"
                self.screen.blit(self.font_tiny.render(txt, True, col), (rx, py))
                py += 12

        # --- Depth ladder for selected commodity (far right) -------------
        # Shows top 5 ask levels above, 5 bid levels below, with the current
        # clearing in between. Lets the player see the actual order book
        # they're bidding/asking into rather than guessing from last_price.
        if self.history:
            sel_name = self._config.markets[self._active_commodity_idx].name
            sel_color = self._config.markets[self._active_commodity_idx].color
            mf = self.history[-1].markets.get(sel_name)
            if mf is not None:
                lx = inner.x + 820              # shift right to clear last-fills column
                ly = hdr_y + 40
                swatch = pygame.Rect(lx, ly + 2, 8, 8)
                pygame.draw.rect(self.screen, sel_color, swatch)
                title = self.font_tiny.render(
                    f"{sel_name} book", True, COL_TEXT_DIM,
                )
                self.screen.blit(title, (lx + 12, ly))
                ly += 14
                self.screen.blit(
                    self.font_tiny.render("asks (above clearing)", True, (210, 120, 110)),
                    (lx, ly),
                )
                ly += 12
                # Asks ascending — reverse for top-down ladder reading.
                for p, q in reversed(mf.top_asks[:5]):
                    row = self.font_tiny.render(
                        f"{p:>7.1f}  \u00d7 {q:>3}", True, (200, 110, 110))
                    self.screen.blit(row, (lx, ly))
                    ly += 11
                if mf.price is not None:
                    mid = self.font_tiny.render(
                        f"----- {mf.price:.1f} clr -----", True, COL_PRICE,
                    )
                    self.screen.blit(mid, (lx, ly))
                    ly += 12
                else:
                    ly += 4
                self.screen.blit(
                    self.font_tiny.render("bids (below clearing)", True, (120, 200, 140)),
                    (lx, ly),
                )
                ly += 12
                for p, q in mf.top_bids[:5]:
                    row = self.font_tiny.render(
                        f"{p:>7.1f}  \u00d7 {q:>3}", True, (110, 190, 130))
                    self.screen.blit(row, (lx, ly))
                    ly += 11

    def _draw_order_draft(self, rect: pygame.Rect) -> None:
        """Bottom bar with clickable buttons for the whole trading flow.

        Layout (left → right):
            [commodity pill] [lot − N +] [MKT] [−5% −2% +2% +5%]
            [SELL @ X]  [BUY @ X]  [CANCEL]  [STEP →]    | status
        """
        pygame.draw.rect(self.screen, COL_PANEL, rect, border_radius=4)
        pygame.draw.rect(self.screen, COL_PANEL_EDGE, rect, width=1, border_radius=4)

        self._buttons = []          # refreshed each frame

        mdef = self._config.markets[self._active_commodity_idx]
        market = self.world.markets[mdef.name]
        last = market.last_price
        if self._market_mode:
            # Expected fill price is the tick's clearing, ≈ last_price.
            buy_px = last
            sell_px = last
        else:
            buy_px = last * (1.0 + self._limit_offset_pct / 100.0)
            sell_px = buy_px

        btn_h = 26
        y = rect.y + (rect.h - btn_h) // 2
        x = rect.x + 6

        # Commodity pill (display only — selection is via click on the grid).
        pill_w = 75
        pill_rect = pygame.Rect(x, y, pill_w, btn_h)
        pygame.draw.rect(self.screen, _blend(COL_PANEL, mdef.color, 0.18),
                         pill_rect, border_radius=3)
        pygame.draw.rect(self.screen, mdef.color, pill_rect, width=1, border_radius=3)
        pygame.draw.rect(self.screen, mdef.color, (x + 6, y + btn_h // 2 - 4, 8, 8))
        lab = self.font.render(mdef.name, True, COL_TEXT)
        self.screen.blit(lab, (x + 18, y + (btn_h - lab.get_height()) // 2))
        x += pill_w + 8

        # Lot size: [−] [N] [+]
        self._draw_button(pygame.Rect(x, y, 22, btn_h), "-", COL_TEXT,
                          COL_PANEL_EDGE, action=("lot_delta", -1))
        x += 22
        size_rect = pygame.Rect(x, y, 48, btn_h)
        self._lot_size_rect = size_rect        # for click hit-testing
        # Highlight border while editing.
        edge_col = COL_PRICE if self._editing_lot_size else COL_PANEL_EDGE
        pygame.draw.rect(self.screen, COL_BG, size_rect)
        pygame.draw.rect(self.screen, edge_col, size_rect, 1)
        if self._editing_lot_size:
            text = self._lot_size_buffer or "_"
            col = COL_PRICE
        else:
            text = str(self._lot_size)
            col = COL_TEXT
        lsz = self.font_big.render(text, True, col)
        self.screen.blit(lsz, (size_rect.x + (size_rect.w - lsz.get_width()) // 2,
                                 size_rect.y + (size_rect.h - lsz.get_height()) // 2))
        x += size_rect.w
        self._draw_button(pygame.Rect(x, y, 22, btn_h), "+", COL_TEXT,
                          COL_PANEL_EDGE, action=("lot_delta", +1))
        x += 22 + 10

        # Mode toggle MKT/LMT
        mode_label = "MKT" if self._market_mode else "LMT"
        mode_bg = _shade(COL_PRICE, 0.45) if self._market_mode else _shade(COL_CASTLE, 0.55)
        self._draw_button(pygame.Rect(x, y, 42, btn_h), mode_label,
                          COL_TEXT, mode_bg, action=("mode_toggle", None))
        x += 42 + 6

        # Offset buttons (click switches to LMT with that offset).
        for pct in (-5, -2, +2, +5):
            label = f"{pct:+d}%"
            active = (not self._market_mode) and abs(self._limit_offset_pct - pct) < 1e-6
            bg = _shade(COL_CASTLE, 0.65) if active else COL_PANEL_EDGE
            self._draw_button(pygame.Rect(x, y, 36, btn_h), label,
                              COL_TEXT, bg, font=self.font_tiny,
                              action=("offset_set", float(pct)))
            x += 36 + 3
        x += 10

        # SELL and BUY big buttons. In MKT mode we label with the tilde price
        # (≈ what you'll pay/receive, not a hard limit). In LMT, exact price.
        col_sell = (180, 70, 80)
        col_buy  = (80, 160, 100)
        sell_label = f"SELL ~{sell_px:.0f}" if self._market_mode else f"SELL @ {sell_px:.1f}"
        buy_label  = f"BUY ~{buy_px:.0f}"  if self._market_mode else f"BUY @ {buy_px:.1f}"
        self._draw_button(pygame.Rect(x, y, 110, btn_h),
                          sell_label, (255, 240, 230), col_sell,
                          action=("sell", None))
        x += 110 + 6
        self._draw_button(pygame.Rect(x, y, 110, btn_h),
                          buy_label, (230, 245, 230), col_buy,
                          action=("buy", None))
        x += 110 + 10

        # CANCEL + STEP.
        pending = len(self.world.pending_player_orders())
        cancel_bg = _shade((160, 90, 90), 0.7) if pending else COL_PANEL_EDGE
        cancel_col = COL_TEXT if pending else COL_TEXT_DIM
        self._draw_button(pygame.Rect(x, y, 72, btn_h),
                          f"CANCEL {pending}" if pending else "CANCEL",
                          cancel_col, cancel_bg, font=self.font_tiny,
                          action=("cancel", None))
        x += 72 + 6
        self._draw_button(pygame.Rect(x, y, 62, btn_h), "STEP >",
                          COL_TEXT, _shade(COL_FUND, 0.65),
                          font=self.font_tiny, action=("step", None))
        x += 62 + 12

        # Status message fills the rest of the bar.
        if self._last_order_msg:
            msg = self.font_tiny.render(self._last_order_msg, True, COL_TEXT_DIM)
            self.screen.blit(msg, (x, y + (btn_h - msg.get_height()) // 2))

    def _draw_button(self, rect: pygame.Rect, label: str,
                      text_color: Tuple[int, int, int],
                      bg_color: Tuple[int, int, int],
                      font: Optional[pygame.font.Font] = None,
                      action: Optional[Tuple[str, object]] = None) -> None:
        font = font or self.font
        pygame.draw.rect(self.screen, bg_color, rect, border_radius=3)
        pygame.draw.rect(self.screen, _shade(bg_color, 1.3), rect, 1, border_radius=3)
        lab = font.render(label, True, text_color)
        self.screen.blit(lab, (rect.x + (rect.w - lab.get_width()) // 2,
                                rect.y + (rect.h - lab.get_height()) // 2))
        if action is not None:
            self._buttons.append((rect, action[0], action[1]))

    # ---- mood gauge -------------------------------------------------

    def _draw_fear_greed_gauge(self, rect: pygame.Rect) -> None:
        inner = self._panel(rect, "MARKET MOOD")
        frames = self._recent()
        if not frames:
            return

        # Aggregate mood = mean of per-market momentum values.
        latest = frames[-1]
        moms = [mf.momentum for mf in latest.markets.values()]
        mom = sum(moms) / len(moms) if moms else 0.0

        # Normalise against observed history.
        recent_abs = []
        for f in frames[-100:]:
            for mf in f.markets.values():
                recent_abs.append(abs(mf.momentum))
        scale = max(1e-4, max(recent_abs) if recent_abs else 0.02)
        v = max(-1.0, min(1.0, mom / scale))

        bar_w = 40
        cx = inner.x + inner.w // 2
        top = inner.y + 26
        bot = inner.y + inner.h - 35
        mid = (top + bot) // 2

        pygame.draw.rect(self.screen, COL_BG, (cx - bar_w // 2, top, bar_w, bot - top))
        pygame.draw.rect(self.screen, COL_PANEL_EDGE, (cx - bar_w // 2, top, bar_w, bot - top), 1)

        if v >= 0:
            h = int((mid - top) * v)
            pygame.draw.rect(self.screen, COL_GREED,
                             (cx - bar_w // 2 + 2, mid - h, bar_w - 4, h))
        else:
            h = int((bot - mid) * -v)
            pygame.draw.rect(self.screen, COL_FEAR,
                             (cx - bar_w // 2 + 2, mid, bar_w - 4, h))
        pygame.draw.line(self.screen, COL_TEXT_DIM,
                         (cx - bar_w // 2, mid), (cx + bar_w // 2, mid), 1)

        greed_lab = self.font.render("GREED", True, COL_GREED)
        fear_lab  = self.font.render("FEAR",  True, COL_FEAR)
        self.screen.blit(greed_lab, (cx - greed_lab.get_width() // 2, top - 20))
        self.screen.blit(fear_lab,  (cx - fear_lab.get_width() // 2,  bot + 4))
        val_lab = self.font.render(f"{mom:+.4f}", True, COL_TEXT)
        self.screen.blit(val_lab, (cx - val_lab.get_width() // 2, bot + 22))

    # ---- status panel -----------------------------------------------

    def _draw_status_panel(self, rect: pygame.Rect) -> None:
        inner = self._panel(rect, "STATUS")
        frames = self._recent()
        f = frames[-1] if frames else None

        y = inner.y + 4

        def put(key: str, val: str, color=COL_TEXT) -> int:
            nonlocal y
            key_lab = self.font.render(key, True, COL_TEXT_DIM)
            val_lab = self.font_big.render(val, True, color)
            self.screen.blit(key_lab, (inner.x + 2, y))
            self.screen.blit(val_lab, (inner.x + inner.w - val_lab.get_width() - 2, y - 3))
            y += 22
            return y

        # Date + phase-of-day is the primary time display.
        cur_tick = f.tick if f else 0
        cur_date = tick_to_date(cur_tick, self._config.start_date)
        put("date", format_date(cur_date), COL_PRICE)
        put("phase", PHASE_LABELS[tick_phase(cur_tick)], COL_TEXT_DIM)
        if f:
            put("equity", _human(f.total_equity))
            put("short not.", _human(f.short_notional))
            mc_col = COL_SQUEEZE if f.margin_calls > 0 else COL_TEXT_DIM
            put("margin calls", str(f.margin_calls), mc_col)
        put("speed", f"{SPEEDS[self.speed_idx]} tps")
        put("state", "PAUSED" if self.paused else "running",
            COL_CRASH if self.paused else COL_TEXT)

        # (Per-commodity snapshot removed — prices are visible on the
        # chart grid directly, so this duplicated info.)

        # Tier badge — player's current progression rank.
        if self._play and self.world.player_ledger is not None:
            y += 8
            cur_tier = self.world.current_tier()
            nxt_tier = self.world.next_tier()
            tier_idx = self.world._current_tier_idx
            tier_lab = self.font.render(
                f"TIER {tier_idx}  \u2014  {cur_tier.label}",
                True, cur_tier.color,
            )
            self.screen.blit(tier_lab, (inner.x + 2, y))
            y += 14
            if nxt_tier is not None:
                cur_eq = self.world.player_ledger.current_equity
                remaining = max(0.0, nxt_tier.threshold - cur_eq)
                prog = self.font_tiny.render(
                    f"next: {nxt_tier.label}  ({_human(remaining)} to go)",
                    True, COL_TEXT_DIM,
                )
                self.screen.blit(prog, (inner.x + 2, y))
                y += 12

        # Leaderboard: rivals + Theo ranked by mark-to-market equity.
        # Player row is highlighted. Shown after markets so players see where
        # they sit relative to the named rivals at a glance.
        y += 6
        hdr = self.font.render("leaderboard", True, COL_TEXT_DIM)
        self.screen.blit(hdr, (inner.x + 2, y))
        y += 15
        board = self.world.leaderboard()
        for rank, (short, _full, equity, is_player, color) in enumerate(board, start=1):
            row_rect = pygame.Rect(inner.x, y - 1, inner.w, 14)
            if is_player:
                pygame.draw.rect(self.screen, _shade(color, 0.18), row_rect)
            sw = pygame.Rect(inner.x + 2, y + 4, 8, 8)
            pygame.draw.rect(self.screen, color, sw)
            name_col = COL_TEXT if is_player else COL_TEXT
            rank_col = COL_PRICE if is_player else COL_TEXT_DIM
            rank_lab = self.font_tiny.render(f"{rank}.", True, rank_col)
            self.screen.blit(rank_lab, (inner.x + 14, y))
            name_lab = self.font_tiny.render(short[:11], True, name_col)
            self.screen.blit(name_lab, (inner.x + 30, y))
            eq_lab = self.font_tiny.render(_human(equity), True,
                                             COL_PRICE if is_player else COL_TEXT)
            self.screen.blit(eq_lab,
                             (inner.x + inner.w - eq_lab.get_width() - 2, y))
            y += 13

        # Chart colour legend + key hints, pinned to the bottom of the panel.
        legend: List[Tuple[Tuple[int, int, int], str]] = [
            (COL_PRICE, "price (clearing)"),
            (COL_CASTLE, "trader consensus"),
        ]
        # Fundamental entry only shown when the player can actually see it.
        if self._play:
            idx = self.world._current_tier_idx
            if idx >= 4:
                legend.append((COL_FUND, "fair value (estimate)"))
            elif idx >= 3:
                legend.append((COL_FUND, "fair value (noisy estimate)"))
        else:
            legend.append((COL_FUND, "fair value (truth)"))
        legend.append((COL_SHOCK_UP, "up shock"))
        legend.append((COL_SHOCK_DN, "down shock"))

        hints = [
            "SPACE  pause",
            "N  step 1 tick",
            "S / F  slower / faster",
            "R  reset    Q  quit",
        ]
        total_rows = len(legend) + len(hints) + 1     # +1 for "legend" header
        y = inner.y + inner.h - total_rows * 12 - 4
        self.screen.blit(
            self.font_tiny.render("chart legend", True, COL_TEXT_DIM),
            (inner.x + 2, y),
        )
        y += 12
        for col, label in legend:
            pygame.draw.line(self.screen, col,
                             (inner.x + 4, y + 5), (inner.x + 20, y + 5), 2)
            lab = self.font_tiny.render(label, True, COL_TEXT)
            self.screen.blit(lab, (inner.x + 26, y))
            y += 12
        for h in hints:
            lab = self.font_tiny.render(h, True, COL_TEXT_DIM)
            self.screen.blit(lab, (inner.x + 2, y))
            y += 12


# --------------------------------------------------------------- helpers

def _shade(c: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    """Multiply each channel by factor, clamp to [0,255]."""
    return tuple(max(0, min(255, int(ch * factor))) for ch in c)


def _blend(a: Tuple[int, int, int], b: Tuple[int, int, int], t: float
           ) -> Tuple[int, int, int]:
    """Linear blend: (1-t)*a + t*b."""
    return tuple(int((1 - t) * ac + t * bc) for ac, bc in zip(a, b))


def _nice_step(raw: float) -> float:
    if raw <= 0:
        return 1.0
    exp = math.floor(math.log10(raw))
    base = 10 ** exp
    for mlt in (1, 2, 5, 10):
        if mlt * base >= raw:
            return mlt * base
    return 10 * base


def _human(v: float) -> str:
    a = abs(v)
    if a >= 1_000_000:
        return f"{v/1_000_000:.1f}M"
    if a >= 1_000:
        return f"{v/1_000:.1f}k"
    return f"{v:.0f}"
