"""High-resolution Unicode terminal charts (Braille plots, sparklines, ratio bars)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from rich.text import Text

SPARK_BLOCKS = "▁▂▃▄▅▆▇█"

# Braille dot bit positions for a 2x4 sub-pixel cell:
# col 0: rows 0..3 -> bits 0,1,2,6 (0x01, 0x02, 0x04, 0x40)
# col 1: rows 0..3 -> bits 3,4,5,7 (0x08, 0x10, 0x20, 0x80)
_BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def sparkline(values: Sequence[float], width: int = 24, vmin: Optional[float] = None, vmax: Optional[float] = None) -> str:
    """Render a compact single-line Unicode block sparkline."""
    if not values:
        return "─" * width
    arr = np.asarray(values, dtype=float)
    if len(arr) > width:
        idx = np.linspace(0, len(arr) - 1, width).astype(int)
        arr = arr[idx]
    lo = float(np.min(arr)) if vmin is None else vmin
    hi = float(np.max(arr)) if vmax is None else vmax
    span = max(hi - lo, 1e-8)
    chars = []
    for v in arr:
        norm = float(np.clip((v - lo) / span, 0.0, 1.0))
        chars.append(SPARK_BLOCKS[int(round(norm * (len(SPARK_BLOCKS) - 1)))])
    return "".join(chars)


def progress_bar(fraction: float, width: int = 28, color: str = "bright_green") -> Text:
    """Render a sleek horizontal progress bar with percentage."""
    frac = float(np.clip(fraction, 0.0, 1.0))
    filled = int(round(frac * width))
    txt = Text()
    txt.append("█" * filled, style=f"bold {color}")
    txt.append("░" * (width - filled), style="dim")
    txt.append(f" {frac * 100:5.1f}%", style=f"bold {color}")
    return txt


def stacked_ratio_bar(
    counts: Dict[str, int],
    order: Sequence[Tuple[str, str, str]],
    width: int = 34,
) -> Text:
    """Render a color-coded stacked ratio bar with inline percentage legend.

    `order` is a sequence of (key, short_label, rich_color).
    """
    total = max(sum(counts.get(k, 0) for k, _, _ in order), 1)
    txt = Text()
    used = 0
    for i, (key, _, color) in enumerate(order):
        c = counts.get(key, 0)
        if i == len(order) - 1:
            seg = max(0, width - used)
        else:
            seg = int(round((c / total) * width))
            seg = min(seg, width - used)
        used += seg
        if seg > 0:
            txt.append("█" * seg, style=color)
    txt.append("\n")
    for key, label, color in order:
        pct = 100.0 * counts.get(key, 0) / total
        txt.append("■", style=color)
        txt.append(f"{label}:{pct:2.0f}% ", style="dim")
    return txt


def render_braille_chart(
    series: Sequence[Tuple[str, Sequence[float], str]],
    width: int = 44,
    height: int = 6,
    ymin: float = 0.0,
    ymax: float = 1.0,
    y_format: str = "{:.0%}",
) -> Text:
    """Render a multi-series high-resolution Braille line chart with y-axis & legend.

    Each series is (label, values, rich_color).
    """
    px_w = width * 2
    px_h = height * 4
    span = max(ymax - ymin, 1e-8)

    # Track per-cell bitmask and dominant color (last series drawn wins on overlap)
    grid_bits = np.zeros((height, width), dtype=int)
    grid_color: List[List[Optional[str]]] = [[None for _ in range(width)] for _ in range(height)]

    for _, vals, color in series:
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        if len(arr) == 1:
            xs = np.array([0])
            ys_val = arr
        else:
            xs = np.linspace(0, px_w - 1, min(len(arr), px_w)).astype(int)
            idx = np.linspace(0, len(arr) - 1, len(xs)).astype(int)
            ys_val = arr[idx]

        prev_x, prev_y = None, None
        for x, v in zip(xs, ys_val):
            norm = float(np.clip((v - ymin) / span, 0.0, 1.0))
            y = int(round((1.0 - norm) * (px_h - 1)))
            # Connect consecutive points with simple linear interpolation for smooth curves
            if prev_x is not None and prev_y is not None:
                steps = max(abs(x - prev_x), abs(y - prev_y), 1)
                for s in range(steps + 1):
                    ix = int(round(prev_x + (x - prev_x) * s / steps))
                    iy = int(round(prev_y + (y - prev_y) * s / steps))
                    cx, sub_x = divmod(ix, 2)
                    cy, sub_y = divmod(iy, 4)
                    if 0 <= cy < height and 0 <= cx < width:
                        grid_bits[cy, cx] |= _BRAILLE_BITS[sub_y][sub_x]
                        grid_color[cy][cx] = color
            else:
                cx, sub_x = divmod(x, 2)
                cy, sub_y = divmod(y, 4)
                if 0 <= cy < height and 0 <= cx < width:
                    grid_bits[cy, cx] |= _BRAILLE_BITS[sub_y][sub_x]
                    grid_color[cy][cx] = color
            prev_x, prev_y = x, y

    out = Text()
    for row in range(height):
        # Y-axis labels at top, middle, bottom
        if row == 0:
            lbl = y_format.format(ymax).rjust(5)
        elif row == height // 2:
            lbl = y_format.format((ymin + ymax) * 0.5).rjust(5)
        elif row == height - 1:
            lbl = y_format.format(ymin).rjust(5)
        else:
            lbl = "     "
        out.append(f"{lbl} │", style="dim")
        for col in range(width):
            bits = int(grid_bits[row, col])
            ch = chr(0x2800 + bits) if bits else " "
            c = grid_color[row][col]
            out.append(ch, style=c if c else "dim")
        out.append("\n")

    out.append("      └" + "─" * width + "\n", style="dim")
    # Legend with latest value for each series
    out.append("      ")
    for label, vals, color in series:
        latest = vals[-1] if vals else 0.0
        out.append("●", style=f"bold {color}")
        out.append(f"{label}({y_format.format(latest)}) ", style="dim")
    return out
