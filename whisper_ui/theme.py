# Colours and spacing: the one place the look is set.
from __future__ import annotations

ACCENT = "#4fd1a5"
# fixed surfaces, so the look does not depend on the Material seed colour
BG, SIDE, CARD, LINE, MUTED = "#101216", "#15181d", "#1a1e24", "#272c34", "#98a0ac"
TEXT, SELECTED = "#e8eaee", "#222831"
# one look for every single-line input, so rows line up
FIELD = dict(dense=True)
GAP = 12   # one spacing for everything inside a card
NARROW = 720  # below this width the sidebar becomes a bottom bar
