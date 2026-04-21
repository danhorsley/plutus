"""Generate itch.io cover + banner artwork for Plutus.

Run once to produce:
  - artwork/cover.png   (630x500, itch.io cover image)
  - artwork/banner.png  (960x540, itch.io profile banner)

Uses pygame surfaces exclusively — no external fonts required. The
visual language matches the in-game colour palette: warm tan/cream text
on a dark walnut background, gold for the gilded "$" in PLUTU$, with a
faint chart-candle motif behind the wordmark.
"""
from __future__ import annotations

import math
import os
import random

import pygame

# ---- Palette (matches in-game colours) --------------------------------
COL_BG       = (28, 25, 22)
COL_PANEL    = (50, 46, 42)
COL_PANEL_EDGE = (80, 74, 66)
COL_CREAM    = (240, 215, 170)       # main wordmark
COL_GOLD     = (240, 200, 120)       # leetspeak $ accent
COL_RED      = (200, 80, 80)
COL_GREEN    = (90, 180, 130)
COL_DIM      = (130, 115, 95)

ARTWORK_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "artwork",
)


def _init_pygame() -> None:
    pygame.init()
    pygame.display.init()
    # Headless surface mode — no window needed.
    pygame.display.set_mode((1, 1), flags=pygame.HIDDEN)


def _pick_font(size: int) -> pygame.font.Font:
    """Pick the best-looking serif-y font available on the system, falling
    back to pygame's default if nothing matches. Tries a few candidates
    that commonly ship on macOS / Linux / Windows."""
    for name in ("Didot", "Bodoni 72", "Georgia", "Times New Roman",
                 "Palatino", "DejaVu Serif", "Liberation Serif", "serif"):
        try:
            f = pygame.font.SysFont(name, size, bold=True)
            if f is not None:
                return f
        except Exception:
            pass
    return pygame.font.Font(None, size)


def _draw_background_candles(surf: pygame.Surface, seed: int = 3) -> None:
    """Faint random-walk candle stack behind the wordmark. Tinted low-alpha
    so it reads as atmosphere, not content."""
    rng = random.Random(seed)
    w, h = surf.get_size()
    layer = pygame.Surface((w, h), pygame.SRCALPHA)

    n_candles = 48
    cw = w / (n_candles + 4)
    mid = h // 2
    price = mid
    for i in range(n_candles):
        x = int((i + 2) * cw)
        open_p = price
        move = rng.gauss(0, 12)
        close_p = price + move
        hi = max(open_p, close_p) + abs(rng.gauss(0, 6))
        lo = min(open_p, close_p) - abs(rng.gauss(0, 6))
        col = (*COL_GREEN, 35) if close_p < open_p else (*COL_RED, 35)
        # Wick
        pygame.draw.line(
            layer, col,
            (x + int(cw / 2), int(lo)),
            (x + int(cw / 2), int(hi)),
            1,
        )
        # Body
        pygame.draw.rect(
            layer, col,
            (x, int(min(open_p, close_p)),
             max(2, int(cw - 2)), max(2, int(abs(close_p - open_p)))),
        )
        price = close_p
    surf.blit(layer, (0, 0))


def _draw_wordmark(surf: pygame.Surface, text: str, y: int,
                    font_size: int, special_char: str = "$",
                    tight: float = 1.0) -> None:
    """Render text centred on `surf`, colouring any occurrences of
    `special_char` in gold. `tight` < 1 compresses letter spacing."""
    font = _pick_font(font_size)
    # Render each glyph separately so we can colour the special chars.
    glyphs = [(c, font.render(c, True,
                                COL_GOLD if c == special_char else COL_CREAM))
              for c in text]
    total_w = int(sum(g[1].get_width() for g in glyphs) * tight)
    x = (surf.get_width() - total_w) // 2
    for c, g in glyphs:
        surf.blit(g, (x, y))
        x += int(g.get_width() * tight)


def _draw_border(surf: pygame.Surface) -> None:
    pygame.draw.rect(
        surf, COL_PANEL_EDGE,
        (6, 6, surf.get_width() - 12, surf.get_height() - 12),
        width=2, border_radius=6,
    )


def _flatten_and_save(surf: pygame.Surface, path: str) -> None:
    """Flatten any alpha to an opaque 24-bit RGB surface. Depth must be
    forced to 24 explicitly — pygame's default Surface under headless
    init can still carry a per-pixel alpha channel that PNG viewers
    interpret as fully transparent."""
    W, H = surf.get_size()
    flat = pygame.Surface((W, H), 0, 24)        # depth=24 → no alpha
    flat.blit(surf, (0, 0))
    pygame.image.save(flat, path)


def make_cover(path: str) -> None:
    """630x500 cover image. Title stack centred vertically."""
    W, H = 630, 500
    surf = pygame.Surface((W, H))
    surf.fill(COL_BG)

    _draw_background_candles(surf, seed=7)

    # Wordmark with leetspeak $ in gold. Font size tuned to sit comfortably
    # inside the border without touching the edges.
    _draw_wordmark(surf, "PLUTU$", y=165, font_size=125, tight=0.96)

    # Subtitle and flavour line.
    sub = _pick_font(24)
    s_lab = sub.render("An 1820s London commodity-market simulator",
                        True, COL_DIM)
    surf.blit(s_lab, ((W - s_lab.get_width()) // 2, 320))

    tag = _pick_font(19)
    t_lab = tag.render(
        "Trade the tape. Read the rumours. Dethrone Crowe-Blackwood.",
        True, COL_CREAM,
    )
    surf.blit(t_lab, ((W - t_lab.get_width()) // 2, 360))

    byline = _pick_font(17)
    b_lab = byline.render("\u00b7  six commodities  \u00b7  six rivals  "
                           "\u00b7  five tiers  \u00b7",
                           True, COL_GOLD)
    surf.blit(b_lab, ((W - b_lab.get_width()) // 2, 415))

    _draw_border(surf)
    _flatten_and_save(surf, path)
    print(f"wrote {path}")


def make_banner(path: str) -> None:
    """960x540 banner — wide aspect. Centred wordmark with a single row of
    tier badges underneath; no clash with the main title."""
    W, H = 960, 540
    surf = pygame.Surface((W, H))
    surf.fill(COL_BG)

    _draw_background_candles(surf, seed=11)

    # Centred wordmark.
    _draw_wordmark(surf, "PLUTU$", y=120, font_size=180, tight=0.96)

    # Subtitle.
    sub = _pick_font(30)
    s_lab = sub.render(
        "An 1820s London commodity-market simulator",
        True, COL_DIM,
    )
    surf.blit(s_lab, ((W - s_lab.get_width()) // 2, 330))

    tag = _pick_font(22)
    t_lab = tag.render(
        "Trade the tape.   Read the rumours.   Climb the tier ladder.",
        True, COL_CREAM,
    )
    surf.blit(t_lab, ((W - t_lab.get_width()) // 2, 375))

    # A single horizontal row of tier chips below the tagline.
    tier_font = _pick_font(18)
    tier_labels = [
        ("APPRENTICE",        (140, 140, 140)),
        ("COUNTING HOUSE",    (180, 140, 90)),
        ("WHALE",             (90, 150, 200)),
        ("SYNDICATE",         (180, 140, 210)),
        ("LENDER",            (220, 180, 80)),
    ]
    # Measure total row width, then centre.
    pad_x, gap = 12, 14
    chip_heights = 28
    chip_widths = []
    chip_surfs = []
    for label, col in tier_labels:
        ls = tier_font.render(label, True, col)
        chip_widths.append(ls.get_width() + pad_x * 2)
        chip_surfs.append((ls, col))
    total_w = sum(chip_widths) + gap * (len(chip_widths) - 1)
    cx = (W - total_w) // 2
    cy = 445
    for (ls, col), cw in zip(chip_surfs, chip_widths):
        rect = pygame.Rect(cx, cy, cw, chip_heights)
        pygame.draw.rect(surf, _darken(col, 0.35), rect, border_radius=4)
        pygame.draw.rect(surf, col, rect, width=1, border_radius=4)
        surf.blit(ls, (cx + pad_x,
                       cy + (chip_heights - ls.get_height()) // 2))
        cx += cw + gap

    _draw_border(surf)
    _flatten_and_save(surf, path)
    print(f"wrote {path}")


def _darken(c, factor):
    return tuple(max(0, min(255, int(ch * factor))) for ch in c)


def main() -> None:
    os.makedirs(ARTWORK_DIR, exist_ok=True)
    _init_pygame()
    make_cover(os.path.join(ARTWORK_DIR, "cover.png"))
    make_banner(os.path.join(ARTWORK_DIR, "banner.png"))


if __name__ == "__main__":
    main()
