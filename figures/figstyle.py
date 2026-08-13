"""
Shared figure style — enforces the publication-ready standard at AUTHORING time.

Most figure defects are cheaper to prevent than to detect. This module sets the
config that makes three of the QC gates unfailable by construction, and gives you
the two checks that no tool computes for you.

Gates handled here
------------------
F26a  symbol integrity   -> pdf.fonttype=42 / ps.fonttype=42 come from the canonical
                            rcParams, so matplotlib's default Type-3 output (which some
                            publishers' preflight rejects outright) cannot happen.
F17   type size          -> `check_type_floors` refuses sizes that land below the floor
                            once the figure is scaled to its printed width.
F18   one theme          -> a single colourblind-safe palette (Okabe-Ito), one accent
                            reserved for the key finding.

Gates you must still run
------------------------
F16 overlap, F27 clearance, F28 composition:
    python3 <skill>/scripts/figure_qc.py my_figure.py --placed-width-mm 85 --verbose

Checks NO tool computes — call them yourself, they are in here
--------------------------------------------------------------
F22  greyscale separation  -> `greyscale_separation`
F23  WCAG contrast         -> `contrast_ratio`
F24  size variation        -> `size_variation`
"""

from __future__ import annotations

import colorsys
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Palette — Okabe & Ito (2008), the colourblind-safe default.
# Deuteranopia, protanopia and tritanopia all preserve these as distinct hues.
# ACCENT is reserved for the key finding and used nowhere else, so a reader's eye
# lands on the result rather than on whichever series happened to be red.
# ---------------------------------------------------------------------------
OKABE_ITO = {
    "black":        "#000000",
    "orange":       "#E69F00",
    "sky":          "#56B4E9",
    "green":        "#009E73",
    "yellow":       "#F0E442",
    "blue":         "#0072B2",
    "vermillion":   "#D55E00",
    "purple":       "#CC79A7",
}
#: Accent for STROKES and FILLS — the key finding, used nowhere else.
ACCENT = OKABE_ITO["vermillion"]

#: Accent for TEXT. Measured: plain vermillion reaches only 3.87:1 on white, below the
#: WCAG 4.5:1 floor, so annotation text set in it fails F23 while looking perfectly
#: readable on a bright laptop screen. Darkened 9% in HLS to 4.54:1. Use ACCENT for the
#: arrow, ACCENT_TEXT for the label it points with.
ACCENT_TEXT = "#C25600"

MUTED = "#666666"
GRID = "#D9D9D9"

# ---------------------------------------------------------------------------
# MEASURED, not assumed. Okabe-Ito is the colourblind-safe standard, and it still
# fails greyscale separation: of its 28 colour pairs, 5 sit below a 0.10 relative-
# luminance floor, so they collapse toward one shade in print or on a photocopier.
# Worst pair: orange #E69F00 vs sky #56B4E9 at delta L = 0.011.
#
# Exhaustive search over all subsets gives a maximum of FIVE mutually separable
# colours (see `python3 -c "import figstyle; figstyle.audit_palette()"`):
#
#     black  #000000  L=0.000
#     blue   #0072B2  L=0.152
#     green  #009E73  L=0.257
#     orange #E69F00  L=0.416
#     yellow #F0E442  L=0.744
#
# Yellow reaches only 1.32:1 contrast on white, so it is unusable for a thin line
# even though it is separable. That leaves FOUR safe line colours. Beyond four
# series, colour alone cannot carry the distinction and the dash/marker ladders
# below must carry it redundantly — which is the F22 remedy, not a workaround.
# ---------------------------------------------------------------------------
CYCLE = [OKABE_ITO[k] for k in ("black", "blue", "green", "orange")]

#: All seven. Legitimate for FILLS with direct labels, where luminance is read as
#: area rather than as a line. Do NOT use for >4 overlapping line series.
CYCLE_FULL = [OKABE_ITO[k] for k in
              ("blue", "orange", "green", "purple", "sky", "vermillion", "black")]

#: WCAG 4.5:1 on white. Measured: only these two clear the bar for TEXT.
#: Every other Okabe-Ito colour is a fill/stroke colour, never a text colour.
TEXT_SAFE = [OKABE_ITO["black"], OKABE_ITO["blue"]]

#: Redundant encoding ladders — the F22 remedy. A distinction carried by colour
#: AND dash AND marker survives greyscale, colourblindness and a bad projector.
DASHES = [(0, ()), (0, (4, 1.5)), (0, (1, 1.2)), (0, (5, 1.5, 1, 1.5)),
          (0, (3, 1, 1, 1, 1, 1))]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def series_style(i: int, grey_safe: bool = True) -> dict:
    """
    Style for series `i`, with the distinction carried three ways at once.

    Redundant encoding is the default here rather than something you remember to
    add, because the failure it prevents is invisible on screen.
    """
    pal = CYCLE if grey_safe else CYCLE_FULL
    return {
        "color": pal[i % len(pal)],
        "linestyle": DASHES[i % len(DASHES)],
        "marker": MARKERS[i % len(MARKERS)],
    }

# Type floors, in points at PLACED width (not authored width).
TYPE_FLOOR = {"tick": 7.0, "other": 8.0}

# One weight ladder, reused everywhere, so no figure looks heavier than another.
LW = {"data": 1.6, "reference": 1.1, "axis": 0.8, "grid": 0.6}
MS = {"data": 4.5, "dense": 2.8}


def use(width_mm: float = 85.0) -> None:
    """
    Apply the house style. Call once at the top of a figure script.

    `width_mm` is the width the figure will be PLACED at in the final document —
    it drives the type floor, because a 7 pt tick authored at 90 mm arrives at
    6.6 pt when the figure is scaled down to an 85 mm column.
    """
    # Start from the canonical rcParams if the skill is importable, so this module
    # cannot drift from the checker's own single source of truth.
    base = {}
    try:  # pragma: no cover - environment dependent
        import sys
        # Optional: if the QC toolchain is on this machine, take its canonical
        # rcParams so this module cannot drift from the checker's own source of
        # truth. Absent, the explicit fallback below is used and nothing changes
        # for anyone cloning this repository.
        qc = os.environ.get("FIGURE_QC_SCRIPTS")
        if qc and os.path.isdir(qc):
            sys.path.insert(0, qc)
            import _symbols
            base = dict(_symbols.rcparams())
        else:
            raise ImportError("QC toolchain not present; using the explicit fallback")
    except Exception:
        base = {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": ["DejaVu Sans"],
            "font.size": 8.0,
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "it",
            "axes.unicode_minus": True,
        }

    scale = 85.0 / max(width_mm, 1.0)
    bump = max(1.0, 1.0 / scale) if width_mm > 85.0 else 1.0

    base.update({
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.constrained_layout.use": True,

        "font.size": 8.0 * bump,
        "axes.labelsize": 8.0 * bump,
        "axes.titlesize": 8.5 * bump,
        "xtick.labelsize": 7.0 * bump,
        "ytick.labelsize": 7.0 * bump,
        "legend.fontsize": 7.0 * bump,

        "axes.prop_cycle": mpl.cycler(color=CYCLE),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": LW["axis"],
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": LW["grid"],
        "grid.alpha": 0.9,
        "axes.axisbelow": True,

        "lines.linewidth": LW["data"],
        "lines.markersize": MS["data"],
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
    })
    mpl.rcParams.update(base)


# ---------------------------------------------------------------------------
# F22 — greyscale separation.
# A palette can pass every colourblind simulation and still collapse to one shade
# in print. This is the check that catches it, and no tool runs it for you.
# ---------------------------------------------------------------------------
def _luminance(hex_color: str) -> float:
    """Relative luminance per WCAG 2.1."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def greyscale_separation(colors, min_delta: float = 0.10):
    """
    F22. Every pair of series colours must differ in relative luminance by at least
    `min_delta`, so the figure survives being printed in greyscale or photocopied.

    Returns (ok, findings). A finding names the offending pair and its delta.
    """
    lums = [(c, _luminance(c)) for c in colors]
    findings = []
    for i in range(len(lums)):
        for j in range(i + 1, len(lums)):
            d = abs(lums[i][1] - lums[j][1])
            if d < min_delta:
                findings.append({
                    "pair": (lums[i][0], lums[j][0]),
                    "delta_luminance": round(d, 4),
                    "floor": min_delta,
                    "remedy": "vary lightness, or carry the distinction with a marker/dash pattern too",
                })
    return (not findings), findings


def contrast_ratio(fg: str, bg: str = "#FFFFFF") -> float:
    """F23. WCAG contrast ratio. Text must reach 4.5:1."""
    a, b = _luminance(fg), _luminance(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def size_variation(sizes_pt) -> float:
    """
    F24. Spread of same-role text sizes across a figure suite, as a fraction.
    Must stay <= 0.50, or one figure needs magnifying while another needs zooming out.
    """
    if not sizes_pt:
        return 0.0
    lo, hi = min(sizes_pt), max(sizes_pt)
    return (hi - lo) / hi if hi else 0.0


def check_type_floors(fig, placed_width_mm: float = 85.0):
    """
    F17 pre-check at authoring time. Reports any text that lands below the floor
    once the figure is scaled to its placed width. Cheaper than finding it in QC.
    """
    authored_mm = fig.get_size_inches()[0] * 25.4
    scale = placed_width_mm / authored_mm
    findings = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_text().strip():
            continue
        placed = t.get_fontsize() * scale
        role = "tick" if t in _tick_texts(fig) else "other"
        floor = TYPE_FLOOR[role]
        if placed < floor - 1e-6:
            findings.append({
                "text": t.get_text()[:40], "role": role,
                "size_pt_placed": round(placed, 2), "floor_pt": floor,
                "remedy": "type size outranks every clearance fix: remove content or enlarge the figure, never shrink text",
            })
    return (not findings), findings


def audit_palette(colors=None, min_delta: float = 0.10, verbose: bool = True):
    """
    Reproduce the palette measurement in the module header. Run it rather than
    trust the header — a palette edit that quietly breaks separation is exactly
    the defect this module exists to prevent.
    """
    import itertools
    pal = colors or OKABE_ITO
    if isinstance(pal, (list, tuple)):
        pal = {c: c for c in pal}
    lum = {k: _luminance(v) for k, v in pal.items()}

    best = ()
    names = list(pal)
    for r in range(len(names), 1, -1):
        hit = next((c for c in itertools.combinations(names, r)
                    if all(abs(lum[a] - lum[b]) >= min_delta
                           for a, b in itertools.combinations(c, 2))), None)
        if hit:
            best = hit
            break

    text_safe = [k for k in pal if contrast_ratio(pal[k]) >= 4.5]
    if verbose:
        print(f"palette audit — floor delta L >= {min_delta}, WCAG text >= 4.5:1")
        for k in sorted(pal, key=lambda k: lum[k]):
            print(f"  {k:12s} {pal[k]}  L={lum[k]:.3f}  contrast={contrast_ratio(pal[k]):5.2f}:1")
        print(f"  largest greyscale-separable subset: {len(best)} -> "
              f"{sorted(best, key=lambda k: lum[k])}")
        print(f"  text-safe: {text_safe}")
    return {"separable_subset": sorted(best, key=lambda k: lum[k]),
            "text_safe": text_safe,
            "luminance": {k: round(v, 4) for k, v in lum.items()}}


def _tick_texts(fig):
    out = set()
    for ax in fig.get_axes():
        out.update(ax.get_xticklabels())
        out.update(ax.get_yticklabels())
    return out


def panel_letters(axes, letters=None, weight="bold", size=9.0):
    """Row-major lowercase panel letters, placed outside the axes to keep clearance."""
    letters = letters or [chr(ord("a") + i) for i in range(len(axes))]
    for ax, L in zip(axes, letters):
        ax.set_title(L, loc="left", fontweight=weight, fontsize=size, pad=6)
    return letters


def finish(fig, path_stem: str, placed_width_mm: float = 85.0, verbose: bool = True):
    """
    Save vector + raster, and run the authoring-time checks. Returns the findings so a
    caller can fail its own build on them.
    """
    ok_type, type_findings = check_type_floors(fig, placed_width_mm)
    fig.savefig(f"{path_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{path_stem}.png", dpi=300, bbox_inches="tight")
    if verbose:
        status = "clean" if ok_type else f"{len(type_findings)} finding(s)"
        print(f"  saved {path_stem}.{{pdf,png}}   F17 pre-check: {status}")
        for f in type_findings:
            print(f"    - {f['text']!r} {f['size_pt_placed']} pt < {f['floor_pt']} pt floor ({f['role']})")
    return {"f17": type_findings}
