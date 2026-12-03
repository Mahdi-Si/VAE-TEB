r"""Static matplotlib primitives for the evaluation figures.

Three generic panels -- a histogram, a median-plus-IQR ribbon, and a heatmap with a colourbar --
plus the repository's figure conventions, re-exported so an analysis imports its plotting
surface from one place.

**The style is decided here once.** :func:`configure_figure_style` applies ``utils.style``'s
publication base and then :data:`STYLE_REFINEMENT` over it: an open frame in a tone lighter than
the ink (box frames on heatmaps), outward ticks, a 6.5-8.5 pt serif type scale with matching
``stix`` mathtext, borderless white-backed legends, a solid grid on the value axis only, and data lines about
twice the frame weight. The default width is :data:`FIGURE_WIDTH` inches (183 mm, the wide-column
width of the major journals), and :func:`panel_grid` lays panels out **two to a row** at that
width rather than as a stack of full-width strips, so a panel keeps an aspect a curve can be read
at. Every panel here reads its weights and sizes from the *active* ``rcParams`` rather than from
literals, which is what lets a package's own refinement reach inside them.

**The palette is the evaluation packages' own, and the forecast branches have fixed styles.**
:data:`COLOR_BLUE` and its siblings are six saturated hues checked as a set for colour-vision
separation (see :data:`LINE_PALETTE`); :data:`SERIES_STYLES` fixes the two forecast branches to
the convention of the per-recording sample pages -- target-only dashed slate, source-conditioned
solid vermillion -- so the two branches are the same marks on every figure. The names are kept so
every analysis keeps naming a colour by its job.

**Importing this module does not restyle anything.** ``apply_publication_style`` mutates global
``rcParams``, so calling it at import time would silently restyle any other figure produced in
the same process -- including a test's. The pipeline calls :func:`configure_figure_style` once
at startup instead.

**Every panel tolerates empty and all-``NaN`` input.** An analysis that legitimately found
nothing -- a fully masked split, a metric that is undefined for this checkpoint -- must produce
an empty, labelled figure rather than take down a multi-hour run at its final step.

**Every multi-panel figure gets panel letters, and every footnote gets its own room.**
:func:`render_figure` stamps bold lowercase letters on the data panels of a figure that has more
than one, and lays the figure out around the footnote :func:`footnote` reserved space for, so a
caveat printed under a figure never lands on the axis label above it.
"""
from __future__ import annotations

import string
import textwrap
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from cycler import cycler  # noqa: E402
from matplotlib import cbook  # noqa: E402
from matplotlib.backend_bases import FigureCanvasBase  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from teb_vae.lag_attn.figure_primitives import (  # noqa: E402
    attach_lag_seconds_axis,
    safe_vabs,
    shade_warmup,
    to_numpy,
)
from utils.style import (  # noqa: E402
    CLASS_COLORS_DEFAULT,
    SAVE_DPI,
    apply_publication_style,
    get_class_colors,
    save_figure,
)

__all__ = [
    "BODY_ALPHA",
    "CLASS_COLORS_DEFAULT",
    "COLOR_BLACK",
    "COLOR_BLUE",
    "COLOR_GRAY",
    "COLOR_GREEN",
    "COLOR_GRID",
    "COLOR_LIGHT_GRAY",
    "COLOR_MAGENTA",
    "COLOR_ORANGE",
    "COLOR_PURPLE",
    "COLOR_SPINE",
    "COLOR_VERMILLION",
    "DEFAULT_FIGURE_FORMAT",
    "EVAL_SAVE_DPI",
    "FIGURE_WIDTH",
    "FOOTNOTE_MAX_CHARS",
    "LINE_PALETTE",
    "PALETTE_SLOTS",
    "PANEL_HEIGHT",
    "SERIES_STYLES",
    "integer_counts",
    "panel_grid",
    "series_style",
    "SAVE_DPI",
    "STYLE_REFINEMENT",
    "SUPPORTED_FIGURE_FORMATS",
    "active_figure_format",
    "attach_lag_seconds_axis",
    "binned_violin_panel",
    "configure_figure_style",
    "figure_filename",
    "footnote",
    "frequency_scatter",
    "get_class_colors",
    "group_colors",
    "grouped_violin_figure",
    "heatmap_with_colorbar",
    "histogram_panel",
    "label_panels",
    "label_rows",
    "layout_rect",
    "legend_strip",
    "legend_with_headroom",
    "mark_laid_out",
    "multi_line_panel",
    "render_figure",
    "ribbon_plot",
    "safe_vabs",
    "save_figure",
    "set_figure_format",
    "shade_warmup",
    "significance_strip",
    "style_axes",
    "to_numpy",
    "use_palette",
    "violin_panel",
]

# =============================================================================
# The palette
# =============================================================================
#: The qualitative hues, named by the job each one does in the figures rather than by its number.
#:
#: Six saturated hues inside one OKLCH lightness band ($0.43 \le L \le 0.77$), chosen to read at a
#: glance on screen the way the per-recording sample pages do, and checked as a set rather than by
#: eye: in the order of :data:`LINE_PALETTE` every adjacent pair keeps an OKLab distance of at least
#: $8.9 \times 10^{-2}$ under the simulated deutan, protan and tritan deficiencies and at least
#: $0.22$ for normal vision. Orange, green and magenta sit below $3:1$ contrast on white, so a panel
#: that colours a series with one of them also names it in a legend or a direct label.
COLOR_BLUE = "#2A78D6"
COLOR_ORANGE = "#EDA100"
COLOR_GREEN = "#1BAF7A"
COLOR_PURPLE = "#6250D6"
COLOR_VERMILLION = "#E4572E"
#: A sixth hue, only for a panel with more series than the five above.
COLOR_MAGENTA = "#E87BA4"
#: Secondary ink and the reference series: tick labels, notes, the target-only forecast. A cool
#: slate rather than a neutral grey, so a reference line beside a saturated hue still reads as
#: "the comparison" and not as a faded copy of the data.
COLOR_GRAY = "#5C6370"
#: Primary ink: titles, axis labels, the truth trace. Near-black, because pure black next to the
#: saturated hues reads as a heavier weight than the line actually has.
COLOR_BLACK = "#1F2328"
#: Shaded spans behind data (structural regions, unscored cells) and the reference diagonal.
COLOR_LIGHT_GRAY = "#D9DCE1"
#: The value-axis grid: one step off white, so it is legible against an empty panel and vanishes
#: under a filled mark.
COLOR_GRID = "#E8EAED"
#: Frame and tick colour: lighter than the ink, so the data and the text carry the page rather
#: than the box around them.
COLOR_SPINE = "#6B7280"

#: The order :func:`multi_line_panel` draws its series in. This exact order is the one the
#: colour-vision checks above were run on: blue and vermillion first because they are the most
#: distinct pair, and no two adjacent slots share a lightness or a hue family.
LINE_PALETTE = (
    COLOR_BLUE, COLOR_VERMILLION, COLOR_GREEN, COLOR_ORANGE, COLOR_PURPLE, COLOR_MAGENTA,
    COLOR_GRAY,
)

#: Fixed styles for the series that have a **meaning** across the whole run, keyed by the label a
#: builder passes. :func:`multi_line_panel` applies them before it falls back to
#: :data:`LINE_PALETTE`, so the two forecast branches look the same on every figure of the run --
#: and the same as on the per-recording sample pages: the target-only reference in dashed slate,
#: the source-conditioned forecast in solid vermillion. Two branches that overlap therefore stay
#: two visible marks (a dash over a line) instead of one hue hiding the other.
#: The dashed reference is drawn **above** the solid forecast (``zorder``), so where the two
#: coincide the dashes still show over the vermillion line rather than vanishing under it.
SERIES_STYLES = {
    "target-only": {"color": COLOR_GRAY, "linestyle": "--", "zorder": 2.6},
    "base": {"color": COLOR_GRAY, "linestyle": "--", "zorder": 2.6},
    "source-conditioned": {"color": COLOR_VERMILLION, "linestyle": "-", "zorder": 2.4},
    "full": {"color": COLOR_VERMILLION, "linestyle": "-", "zorder": 2.4},
}

#: Face opacity of a filled distribution body (violin, density): enough to carry the cohort's hue,
#: light enough that the box drawn inside it and an overlapping body behind it stay readable.
BODY_ALPHA = 0.38

#: Colour of the inner box plot of a violin: dark ink rather than black, for the reason given at
#: :data:`COLOR_BLACK`.
INNER_BOX_COLOR = "#2B3036"

# =============================================================================
# The style
# =============================================================================
#: Default figure width in inches: 183 mm, the double-column width of Nature, Science, IEEE and
#: the major ML venues' two-column pages. A figure drawn at this width is read at the size it was
#: designed at rather than shrunk to fit. Two panels sit side by side at this width
#: (:func:`panel_grid`); a single full-width panel is reserved for a time axis that needs it.
FIGURE_WIDTH = 7.2

#: Height in inches of one row of a :func:`panel_grid`. With two columns at :data:`FIGURE_WIDTH`
#: this gives each panel an aspect near $1.4 : 1$, which is what a value panel reads best at; the
#: earlier full-width strips were $3.3 : 1$ and flattened every curve into a line.
PANEL_HEIGHT = 2.5

#: The refinement applied over ``utils.style.apply_publication_style``. That base is shared with
#: the training callbacks and the per-recording sample pages; this delta keeps its serif face and
#: its white background and changes what made the evaluation pages read as unfinished: type too
#: small for the panel, hairline marks that vanished, a full black frame and a grid on both axes.
STYLE_REFINEMENT = {
    # Type: 6.5-8.5 pt, the band the sample pages are read at. The title is the largest text on a
    # panel and the tick labels the smallest, so the hierarchy is legible without bold. Mathtext
    # in the STIX face so a symbol in a label matches the Times body around it.
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "normal",
    "axes.titlepad": 6.0,
    "axes.titlecolor": COLOR_BLACK,
    "axes.labelsize": 7.5,
    "axes.labelpad": 3.0,
    "axes.labelcolor": COLOR_BLACK,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.labelcolor": COLOR_GRAY,
    "ytick.labelcolor": COLOR_GRAY,
    "legend.fontsize": 6.5,
    "legend.title_fontsize": 6.5,
    "mathtext.fontset": "stix",
    "text.color": COLOR_BLACK,
    # Frame: left and bottom spines only, in a lighter tone than the ink, ticks outward. The box
    # frame heatmaps need is restored per axes by ``style_axes``.
    "axes.linewidth": 0.6,
    "axes.edgecolor": COLOR_SPINE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.xmargin": 0.02,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": COLOR_SPINE,
    "ytick.color": COLOR_SPINE,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    # Grid: solid, one step off white, on the value axis only (``style_axes``).
    "grid.color": COLOR_GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 1.0,
    # Legend: no visible border, but a white backing. A full-height interval band or a reference
    # line often crosses the legend corner, and without the backing it runs through the text.
    "legend.frameon": True,
    "legend.framealpha": 0.85,
    "legend.facecolor": "white",
    "legend.edgecolor": "none",
    "legend.fancybox": False,
    "legend.borderpad": 0.3,
    "legend.labelspacing": 0.35,
    "legend.handlelength": 1.8,
    "legend.handleheight": 0.7,
    "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.3,
    "legend.columnspacing": 1.2,
    # Data defaults for every artist drawn without an explicit weight. A data line is roughly
    # twice the frame weight, so the curve and not the box carries the panel.
    "lines.linewidth": 1.1,
    "lines.markersize": 3.5,
    "lines.markeredgewidth": 0.5,
    "patch.linewidth": 0.5,
    "hatch.linewidth": 0.5,
    "hatch.color": COLOR_LIGHT_GRAY,
    "axes.prop_cycle": cycler(color=list(LINE_PALETTE)),
    "image.cmap": "viridis",
    # Tick formatting: mathtext exponents rather than ``1e-3`` in a monospace face, and an offset
    # only when the axis really needs one.
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 4),
    "axes.formatter.useoffset": False,
    # Output: a tight bounding box with a small margin.
    "savefig.pad_inches": 0.04,
}

#: Drawn on an axes that has no finite data, in place of an empty frame that reads as a bug.
EMPTY_NOTE = "no finite values"

#: Weight in points of the delicate hairline ink edge outlining histogram and bar-chart bars, so
#: adjacent bins and light fills remain crisply separated at print resolution without overpowering
#: the fill.
HISTOGRAM_EDGE_WIDTH = 0.35

#: Weight in points of a violin body's outline: a fine edge, so the translucent body and the
#: inner box carry the shape and the outline does not read as a second, heavier mark.
VIOLIN_EDGE_WIDTH = 0.6

#: Panel letters, stamped by :func:`render_figure` on every figure with more than one data panel,
#: in the order the axes were created. Lowercase and bold -- the convention of Nature and of the
#: major ML venues' multi-panel figures.
PANEL_LETTERS = string.ascii_lowercase

#: The name matplotlib gives a colourbar's own axes, which is how :func:`label_panels` tells a
#: data panel from the colourbar hanging off it.
_COLORBAR_AXES_LABEL = "<colorbar>"

#: The attribute a figure carries once :func:`footnote` has reserved room under it, read back by
#: :func:`render_figure` so the layout leaves that room. Module-private state on the figure rather
#: than a threaded parameter, because the footnote is written by one caller and the layout is done
#: by another, and neither owns the other's signature.
_FOOTNOTE_ATTRIBUTE = "_eval_footnote_fraction"

#: The attribute a builder stamps on a figure it laid out itself (a gridspec with explicit
#: margins, a shared colour-axis column), read back by :func:`render_figure` so ``tight_layout``
#: does not undo that layout. Stamped through :func:`mark_laid_out`.
_LAYOUT_DONE_ATTRIBUTE = "_eval_layout_done"

#: Footnote type size and line spacing, in points. 6 pt is the smallest size the journals accept
#: and the caveats these figures carry are read, not decorative, so they are not set below it.
FOOTNOTE_SIZE = 6.0
_FOOTNOTE_LINE_HEIGHT = 1.35
#: The longest footnote a figure carries, in characters: one line at the double-column width. A
#: journal figure holds a short note and leaves the argument to its caption, which here is the
#: records and ``summary.json``; a caveat that needs a paragraph is written there, not under the
#: axes.
FOOTNOTE_MAX_CHARS = 120
#: Average advance of a serif glyph at 1 pt, used to wrap a footnote to the figure width.
_GLYPH_ADVANCE_EM = 0.47


#: Resolution every evaluation figure is written at, and deliberately **not** ``utils.style``'s
#: ``SAVE_DPI`` ($600$), which the training callbacks keep. It sets the pixel grid of a raster
#: format and of any rasterised artist inside a vector one; a heatmap drawn with
#: ``interpolation='none'`` is embedded in a PDF or SVG at its own cell resolution whatever this
#: says. PNG encoding and image resampling scale with the square of the resolution, and at this
#: value the text is still sharp at a reader's zoom.
EVAL_SAVE_DPI = 200

#: The format a run writes when its config names none. PDF because every committed
#: ``figure_manifest.json`` in this repository records ``.pdf`` names, and those are compared
#: against a real run: changing this default would invalidate all of them at once. A run that wants another format says so in ``eval_config.figure_format``.
DEFAULT_FIGURE_FORMAT = "pdf"

#: The formats a run may ask for, taken from the live matplotlib build rather than written out
#: here. A hardcoded list is a list that goes stale against the installed backend -- and the point
#: of validating the config key at all is to reject a typo against what this machine can actually
#: write, not against what was true when the constant was typed.
SUPPORTED_FIGURE_FORMATS = frozenset(FigureCanvasBase.get_supported_filetypes())

#: The active format, set once per run by :func:`configure_figure_style` and read by
#: :func:`render_figure`.
#:
#: **Module state rather than a threaded parameter**, and deliberately: the format is a property of
#: the *run*, not of any one figure, and threading it would mean a new argument on roughly a
#: hundred call sites and every ``build_*_figure`` between them -- for a value that is constant for
#: the whole pass. This is the same shape ``apply_publication_style`` already has, which mutates
#: global ``rcParams`` from the same one-call-at-run-start hook for the same reason.
_ACTIVE_FIGURE_FORMAT = DEFAULT_FIGURE_FORMAT


def active_figure_format() -> str:
    """Return the format :func:`render_figure` currently writes.

    Returns:
        A matplotlib filetype such as ``"pdf"`` or ``"svg"``, without the leading dot.
    """
    return _ACTIVE_FIGURE_FORMAT


def figure_filename(stem: str) -> str:
    """Return the on-disk filename ``stem`` gets under the active format.

    The counterpart to :func:`render_figure` for anything that needs to *name* a figure without
    drawing it -- an analysis recording what it wrote, a test asserting the file exists. Both
    would otherwise hardcode an extension that ``eval_config.figure_format`` can change.

    Args:
        stem: A figure-name constant, without an extension.

    Returns:
        ``"<stem>.<format>"``.
    """
    return f"{stem}.{_ACTIVE_FIGURE_FORMAT}"


def set_figure_format(figure_format: str) -> str:
    """Set the format every subsequent :func:`render_figure` writes.

    Args:
        figure_format: A matplotlib filetype, with or without a leading dot; case-insensitive.

    Returns:
        The normalised format that was set.

    Raises:
        ValueError: If the format is not one this matplotlib build can write. The message names
            the supported set, because the realistic error here is a typo in a config file.
    """
    global _ACTIVE_FIGURE_FORMAT
    normalised = str(figure_format).strip().lstrip(".").lower()
    if normalised not in SUPPORTED_FIGURE_FORMATS:
        raise ValueError(
            f"unsupported figure format {figure_format!r}; this matplotlib build writes "
            f"{sorted(SUPPORTED_FIGURE_FORMATS)}."
        )
    _ACTIVE_FIGURE_FORMAT = normalised
    return normalised


def configure_figure_style(figure_format: Optional[str] = None) -> None:
    """Apply the repository's publication rcParams and fix the run's figure format.

    Called once at pipeline start. Deliberately not an import side effect -- see the module
    docstring.

    Args:
        figure_format: The format every figure of this run is written in. ``None`` leaves the
            active format alone, which is :data:`DEFAULT_FIGURE_FORMAT` in a process that has not
            set one.

    Raises:
        ValueError: If ``figure_format`` is not a format this matplotlib build can write.
    """
    apply_publication_style()
    plt.rcParams.update(STYLE_REFINEMENT)
    # A package may have swapped the palette earlier in this process; a fresh configuration starts
    # from this module's own colours.
    use_palette(None)
    if figure_format is not None:
        set_figure_format(figure_format)


#: The colour names :func:`use_palette` may rebind. Each primitive here reads these module names
#: when it draws, so a swap reaches every panel without a second copy of any builder.
PALETTE_SLOTS: Tuple[str, ...] = (
    "COLOR_BLUE", "COLOR_ORANGE", "COLOR_GREEN", "COLOR_PURPLE", "COLOR_VERMILLION",
    "COLOR_MAGENTA", "COLOR_GRAY", "COLOR_BLACK", "COLOR_LIGHT_GRAY", "COLOR_GRID", "COLOR_SPINE",
    "INNER_BOX_COLOR",
)

#: This module's own colours, kept so :func:`use_palette` can restore them.
_DEFAULT_PALETTE = {name: globals()[name] for name in PALETTE_SLOTS}
_DEFAULT_LINE_PALETTE = LINE_PALETTE


def use_palette(palette: Optional[Dict[str, str]] = None,
                line_palette: Optional[Sequence[str]] = None) -> None:
    """Swap the colours every primitive here draws with, for the rest of the process.

    A package that wants its own palette calls this once at run start, after
    :func:`configure_figure_style`. The swap rebinds the module colour names, rebuilds
    :data:`LINE_PALETTE` and recolours :data:`SERIES_STYLES` in place, so a module that imported
    that dictionary sees the new colours too. ``use_palette(None)`` restores this module's own
    colours, and :func:`configure_figure_style` calls it, so a package that does not ask for a
    palette never inherits another package's.

    Args:
        palette: Slot name (a member of :data:`PALETTE_SLOTS`) -> hex colour. A slot not named
            keeps this module's own colour. ``None`` restores every slot.
        line_palette: The series order of :func:`series_style`. ``None`` keeps this module's own
            order, written with the new colours of the same slots.

    Raises:
        ValueError: If ``palette`` names a slot outside :data:`PALETTE_SLOTS`.
    """
    global LINE_PALETTE
    unknown = sorted(set(palette or {}) - set(PALETTE_SLOTS))
    if unknown:
        raise ValueError(f"unknown palette slots {unknown}; valid: {list(PALETTE_SLOTS)}")
    resolved = dict(_DEFAULT_PALETTE, **(palette or {}))
    globals().update(resolved)
    if line_palette is not None:
        LINE_PALETTE = tuple(str(colour) for colour in line_palette)
    else:
        # The default order, slot by slot, so a swapped hue keeps its position in the order.
        slot_of = {colour: name for name, colour in _DEFAULT_PALETTE.items()}
        LINE_PALETTE = tuple(resolved[slot_of[colour]] for colour in _DEFAULT_LINE_PALETTE)
    for key, style in SERIES_STYLES.items():
        style["color"] = resolved["COLOR_GRAY"] if style.get("linestyle") == "--" else resolved["COLOR_VERMILLION"]


def style_axes(ax: Any, *, grid: str = "major") -> None:
    """Style one axes the way every evaluation panel is styled.

    An open frame -- left and bottom spines, outward ticks -- for a panel that plots values, and a
    full box for one that does not draw a grid, which in these packages is always an image: a
    heatmap or a per-recording trace, whose extent the frame has to close. Every weight and colour
    comes from the active ``rcParams``, so a package's refinement reaches here without a second
    copy of the numbers.

    **The default grid is on the value axis only.** A value is read across to its axis, never down
    to the category or time axis, so vertical rules add a second texture without adding a reading;
    a panel whose $x$ is also a value (an agreement scatter) asks for ``"xy"``.

    Args:
        ax: Target axes.
        grid: ``"major"`` for a solid grid on the $y$ axis, ``"x"`` for a solid grid on the $x$
            axis (for horizontal bar or forest plots), ``"xy"`` for one on both axes, ``"both"``
            to add a dotted minor grid to ``"xy"``, or ``"none"`` for no grid and a boxed frame.
    """
    ax.set_axisbelow(True)
    width = float(plt.rcParams["axes.linewidth"])
    boxed = grid == "none"
    for name, spine in ax.spines.items():
        spine.set_linewidth(width)
        spine.set_color(plt.rcParams["axes.edgecolor"])
        if name in ("top", "right"):
            spine.set_visible(boxed)
    if boxed:
        ax.grid(False)
        return
    ax.grid(False)
    grid_axis = "y" if grid == "major" else ("x" if grid == "x" else "both")
    ax.grid(
        True, which="major", axis=grid_axis, linestyle="-",
        linewidth=plt.rcParams["grid.linewidth"], alpha=plt.rcParams["grid.alpha"],
        color=plt.rcParams["grid.color"],
    )
    if grid == "both":
        ax.minorticks_on()
        ax.grid(
            True, which="minor", linestyle=":",
            linewidth=plt.rcParams["grid.linewidth"], alpha=plt.rcParams["grid.alpha"] * 0.6,
            color=plt.rcParams["grid.color"],
        )


def integer_counts(ax: Any) -> None:
    """Put the $y$ ticks of a count axis on whole numbers.

    A histogram over a dozen recordings otherwise gets ticks at $0.5$, $1.5$, $2.5$ -- a count no
    bin can hold, and the first thing a reader notices.

    Args:
        ax: Target axes whose $y$ axis is a count.
    """
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def series_style(label: str, index: int, n_series: int) -> dict:
    """Return the colour and line style one series of a line panel is drawn with.

    Args:
        label: The series label. A label in :data:`SERIES_STYLES` gets its fixed style.
        index: The series position, for the palette fallback.
        n_series: How many series the panel carries; past :data:`LINE_PALETTE` an ordered
            sequential map takes over, where the order is the point.

    Returns:
        ``{'color': ..., 'linestyle': ..., 'zorder': ...}``.
    """
    fixed = SERIES_STYLES.get(str(label))
    if fixed is not None:
        return dict(fixed)
    if n_series <= len(LINE_PALETTE):
        return {"color": LINE_PALETTE[index], "linestyle": "-", "zorder": 2.0}
    return {
        "color": plt.get_cmap("viridis")(index / max(n_series - 1, 1)),
        "linestyle": "-", "zorder": 2.0,
    }


def footnote(fig: Any, text: str) -> float:
    """Print a wrapped footnote under a figure and reserve the room it needs.

    The one place a caveat is written under a figure, so every figure carries it at one size and
    in one position. Wrapped to the figure's own width rather than to a fixed character count, and
    the room reserved is computed from the lines that result, so a four-line qualification under a
    short figure pushes the axes up instead of landing on their x label. :func:`render_figure`
    reads the reservation back when it lays the figure out.

    Args:
        fig: The figure.
        text: The footnote, one paragraph.

    Returns:
        The fraction of the figure height reserved under the axes.

    Warns:
        UserWarning: If ``text`` is longer than :data:`FOOTNOTE_MAX_CHARS`. Warned rather than
            raised or truncated: a long caveat is a style fault, never a reason to lose a figure
            at the end of a multi-hour run, but it should be loud so the caveat moves to the
            records and the guide.
    """
    if len(str(text)) > FOOTNOTE_MAX_CHARS:
        warnings.warn(
            f"footnote of {len(str(text))} characters exceeds FOOTNOTE_MAX_CHARS="
            f"{FOOTNOTE_MAX_CHARS}: {str(text)[:60]!r}...",
            UserWarning,
            stacklevel=2,
        )
    width_in, height_in = (float(v) for v in fig.get_size_inches())
    # The line count is estimated here from the average glyph advance, for the reservation; the
    # wrapping itself is left to matplotlib, so the artist carries the caveat verbatim and a
    # reader of the figure's texts finds the sentence rather than a line-broken copy of it.
    per_line = max(int(width_in * 72.0 / (FOOTNOTE_SIZE * _GLYPH_ADVANCE_EM)), 20)
    n_lines = len(textwrap.wrap(str(text), width=per_line)) or 1
    line_in = FOOTNOTE_SIZE * _FOOTNOTE_LINE_HEIGHT / 72.0
    # The block plus a gap of one line above it, as a fraction of the figure.
    fraction = min((n_lines + 1) * line_in / height_in, 0.4)
    fig.text(
        0.0, 0.0, str(text), ha="left", va="bottom", wrap=True,
        fontsize=FOOTNOTE_SIZE, color=COLOR_GRAY, linespacing=_FOOTNOTE_LINE_HEIGHT,
    )
    setattr(fig, _FOOTNOTE_ATTRIBUTE, fraction)
    return fraction


def legend_with_headroom(
    ax: Any, *, ncol: int = 1, headroom: float = 0.3, below: bool = False, **kwargs: Any
) -> Any:
    """Place the legend in a strip of empty space made beside the data, not on top of it.

    A curve that spans the whole x axis leaves no corner for ``loc="best"`` to find, so the
    legend lands on the data wherever it goes. The room is made instead: the y range is extended
    by ``headroom`` on one side and the legend is put there. Above by default; below for a panel
    whose top strip is already in use, on data that cannot go under its own minimum.

    Args:
        ax: The axes, with everything already drawn.
        ncol: Legend columns.
        headroom: Fraction of the current y range added on the chosen side.
        below: Extend downward and place the legend at the bottom instead of the top.
        **kwargs: Passed to ``ax.legend``.

    Returns:
        The legend.
    """
    lo, hi = ax.get_ylim()
    room = (hi - lo) * float(headroom)
    if below:
        ax.set_ylim(lo - room, hi)
        return ax.legend(loc="lower right", ncol=ncol, **kwargs)
    ax.set_ylim(lo, hi + room)
    return ax.legend(loc="upper right", ncol=ncol, **kwargs)


def _data_axes(fig: Any) -> list:
    """The axes of ``fig`` that are panels a caption can refer to, in creation order.

    Excluded: colourbar axes -- whether ``fig.colorbar`` made them or a builder reserved a ``cax``
    and drew into it, which matplotlib marks with ``_colorbar`` rather than with a label --
    hidden and switched-off axes (the unused colour-axis slot of a line row), secondary axes and
    insets, which are children of a panel, and the twin of a panel (``twinx``), which draws on its
    host's frame and must not take a letter of its own.
    """
    panels = []
    for ax in fig.axes:
        if (
            ax.get_label() == _COLORBAR_AXES_LABEL
            or hasattr(ax, "_colorbar")
            or not ax.get_visible()
            or not ax.axison
        ):
            continue
        # A secondary axis or an inset is a child of a data axes rather than a panel of its own.
        if getattr(ax, "_secondary_axes_owner", None) is not None or any(
            ax in getattr(other, "child_axes", ()) for other in fig.axes if other is not ax
        ):
            continue
        # A twin is created after its host, so the host is already a panel when the twin is met.
        if any(other in panels for other in ax._twinned_axes.get_siblings(ax) if other is not ax):
            continue
        panels.append(ax)
    return panels


def _take_title(ax: Any) -> str:
    """Return a panel's title and clear it, wherever the builder put it.

    Builders set titles with a bare ``set_title``, which is the centred slot, and a reader of the
    in-memory figure -- a test, an assertion in an analysis -- finds them with a bare
    ``get_title``. The left-aligned journal placement is therefore applied only here, at render
    time, so that convention costs no builder and no reader anything.
    """
    for location in ("center", "left", "right"):
        title = ax.get_title(loc=location)
        if title:
            ax.set_title("", loc=location)
            return title
    return ""


def label_panels(fig: Any) -> int:
    """Left-align every data panel's title, prefixed with a bold letter on a multi-panel figure.

    Letters go in creation order, which for every grid this module builds is row-major. A figure
    with one data panel gets no letter: there is nothing to refer to. Called at render time, so
    the in-memory figure a builder returns still carries its plain, centred titles.

    The letter is written **into the title** rather than pinned to the axes corner, and the
    reason is the top axis: a panel carrying a secondary axis along its top has its title pushed
    up above that axis, and a letter anchored to the frame corner would then sit a line below its
    own title. Set in bold mathtext, which the ``stix`` font set renders in the serif face of the
    title beside it; a panel without a title carries the letter alone.

    Args:
        fig: The figure.

    Returns:
        How many letters were stamped.
    """
    panels = _data_axes(fig)
    lettered = len(panels) >= 2
    for index, ax in enumerate(panels):
        title = _take_title(ax)
        if lettered and index < len(PANEL_LETTERS):
            letter = f"$\\mathbf{{{PANEL_LETTERS[index]}}}$"
            title = f"{letter}  {title}" if title else letter
        if title:
            ax.set_title(title, loc="left")
    return min(len(panels), len(PANEL_LETTERS)) if lettered else 0


def _finite(values: Any) -> np.ndarray:
    """Return the finite entries of ``values`` as a flat float array.

    Args:
        values: Any array, tensor or sequence.

    Returns:
        A 1-D array of the finite entries, possibly empty.
    """
    array = np.asarray(to_numpy(values), dtype=np.float64).ravel()
    if array.size == 0:
        return array
    return array[np.isfinite(array)]


def _note_empty(ax: Any) -> None:
    """Mark an axes that had no finite data, so an empty panel is legible rather than puzzling."""
    ax.text(
        0.5,
        0.5,
        EMPTY_NOTE,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=plt.rcParams["axes.labelsize"],
        fontstyle="italic",
        color=COLOR_GRAY,
    )


def histogram_panel(
    ax: Any,
    values: Any,
    *,
    title: str = "",
    xlabel: str = "",
    bins: int = 40,
    color: Optional[str] = None,
    reference: Optional[float] = None,
    reference_label: str = "",
) -> int:
    """Draw a histogram with a median line, tolerating empty and all-``NaN`` input.

    Args:
        ax: Target axes.
        values: The sample, any shape. Non-finite entries are dropped.
        title: Panel title.
        xlabel: X-axis label.
        bins: Histogram bin count.
        color: Bar colour. ``None`` uses :data:`COLOR_BLUE` of the active palette.
        reference: Optional vertical reference line -- a threshold, or a null value the
            distribution should sit away from.
        reference_label: Legend label for the reference line.

    Returns:
        The number of finite values drawn, so a caller can record how much of a capped draw
        actually contributed rather than inferring it from the figure.
    """
    color = COLOR_BLUE if color is None else color
    finite = _finite(values)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    if finite.size == 0:
        _note_empty(ax)
        style_axes(ax)
        return 0

    # Thin ink border outlines each bin crisply so adjacent bars and light fills stay distinct.
    ax.hist(
        finite, bins=int(bins), color=color, alpha=0.88, edgecolor=COLOR_BLACK,
        linewidth=HISTOGRAM_EDGE_WIDTH,
    )
    median = float(np.median(finite))
    ax.axvline(median, color=COLOR_BLACK, linestyle="--", linewidth=plt.rcParams["lines.linewidth"],
               label=f"median {median:.3g}")
    if reference is not None and np.isfinite(reference):
        ax.axvline(float(reference), color=COLOR_GRAY, linestyle=":", linewidth=plt.rcParams["lines.linewidth"],
                   label=reference_label or "reference")
    integer_counts(ax)
    legend_strip(ax)
    style_axes(ax)
    return int(finite.size)


#: The attribute :func:`legend_strip` keeps a panel's data limits under, so a second call -- a
#: builder adding one more labelled artist after the panel drew its own key -- sizes the strip
#: from the data again rather than stacking a second strip on the first.
_LEGEND_BASE_YLIM = "_eval_legend_base_ylim"


def legend_strip(ax: Any, **kwargs: Any) -> Any:
    """Place a one-column legend in headroom sized to the entries it holds.

    The headroom :func:`legend_with_headroom` makes is a fixed fraction, which is enough for one
    row and too little for the three-entry key of a histogram (median, reference, an interval
    shading), whose last entry then lands on the tallest bar. Here the room grows with the entry
    count, so the key always sits over empty space. Safe to call again after another labelled
    artist is added: the strip is re-sized from the data limits of the first call.

    Args:
        ax: The axes, with every labelled artist already drawn.
        **kwargs: Passed to ``ax.legend``.

    Returns:
        The legend, or ``None`` when nothing on the axes carries a label.
    """
    handles, _ = ax.get_legend_handles_labels()
    if not handles:
        return None
    lo, hi = getattr(ax, _LEGEND_BASE_YLIM, None) or ax.get_ylim()
    setattr(ax, _LEGEND_BASE_YLIM, (lo, hi))
    ax.set_ylim(lo, hi + (hi - lo) * (0.1 + 0.11 * len(handles)))
    kwargs.setdefault("loc", "upper right")
    return ax.legend(ncol=1, **kwargs)


def ribbon_plot(
    ax: Any,
    x: Any,
    values: Any,
    *,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    color: Optional[str] = None,
    label: str = "",
) -> int:
    r"""Draw a median line with an inter-quartile ribbon over a stack of per-sample curves.

    Median and IQR rather than mean and standard deviation: these profiles are routinely
    right-skewed -- a handful of poorly forecast recordings sit far above the rest -- and a mean
    band would be pulled off the bulk of the distribution and could extend below zero on a
    quantity that cannot be negative.

    Args:
        ax: Target axes.
        x: The shared x coordinate, $(N,)$.
        values: Per-sample curves, $(B, N)$. Columns that are entirely non-finite are skipped.
        title: Panel title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        color: Line and ribbon colour. ``None`` uses :data:`COLOR_BLUE` of the active palette.
        label: Legend label for the median line.

    Returns:
        The number of x positions that had at least one finite value.
    """
    color = COLOR_BLUE if color is None else color
    curves = np.asarray(to_numpy(values), dtype=np.float64)
    if curves.ndim == 1:
        curves = curves[None, :]
    axis_x = np.asarray(to_numpy(x), dtype=np.float64).ravel()

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if curves.size == 0 or axis_x.size == 0 or not np.isfinite(curves).any():
        _note_empty(ax)
        style_axes(ax)
        return 0

    # An all-NaN column is legitimate -- the warm-up anchors are masked out by construction --
    # and nanpercentile warns on it rather than raising, so the warning is suppressed and the
    # column is left as NaN, which matplotlib renders as a gap.
    with np.errstate(invalid="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            low = np.nanpercentile(curves, 25, axis=0)
            median = np.nanpercentile(curves, 50, axis=0)
            high = np.nanpercentile(curves, 75, axis=0)

    ax.fill_between(axis_x, low, high, color=color, alpha=0.18, linewidth=0, label="IQR")
    ax.plot(axis_x, median, color=color, linewidth=plt.rcParams["lines.linewidth"] * 1.2, label=label or "median")
    # The ribbon spans the whole axis, so the legend gets headroom rather than a corner.
    legend_with_headroom(ax, ncol=2, headroom=0.2)
    style_axes(ax)
    return int(np.isfinite(median).sum())


def heatmap_with_colorbar(
    fig: Any,
    ax: Any,
    data: Any,
    *,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    cmap: Optional[str] = None,
    symmetric: bool = True,
    vlimits: Optional[Tuple[float, float]] = None,
    colorbar_label: str = "",
    separator_row: Optional[int] = None,
    extent: Optional[Tuple[float, float, float, float]] = None,
    interpolation: str = "none",
    norm: Any = None,
) -> Any:
    """Draw a heatmap with its colourbar, tolerating empty and all-``NaN`` input.

    Args:
        fig: The figure, needed to attach the colourbar.
        ax: Target axes.
        data: The field, $(\\mathrm{rows}, \\mathrm{cols})$.
        title: Panel title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        cmap: Colormap name. ``None`` follows ``symmetric``: diverging ``RdBu_r`` for a signed
            field, sequential ``viridis`` for a non-negative one -- both perceptually ordered and
            colour-blind safe, unlike ``bwr`` and ``jet``. Tying the choice to ``symmetric`` is
            what keeps them from disagreeing -- a non-negative field drawn on a diverging map
            renders its *smallest* values saturated and its mid-range white, so the best-forecast
            channel looks extreme and the mediocre one looks neutral. The colourbar stays
            correct throughout, so nothing in the numbers gives the inversion away; only the
            at-a-glance ranking, which is what a heatmap is for, is backwards.
        symmetric: Use a symmetric limit about zero, via
            :func:`~teb_vae.lag_attn.figure_primitives.safe_vabs`. Right for a signed field such
            as a residual; wrong for a non-negative one, which should pass ``False``.
        vlimits: Optional ``(vmin, vmax)``, overriding the limits this field alone would give and
            taking precedence over ``symmetric``. For a *family* of panels that must be read
            against one another: three per-cohort panels each scaled to its own extremes paint the
            same colour for three different values, and the comparison the panels exist for is
            then the one thing they cannot support -- while every colourbar stays correct, so
            nothing in the numbers gives it away. ``None`` derives the limits from the field,
            which is what a single panel wants.
        colorbar_label: Label for the colourbar.
        separator_row: Row index of the last row of the upper feature block. A horizontal rule is
            drawn at ``separator_row + 0.5``, which is where the two blocks actually meet.
        extent: Optional imshow extent, for a panel sharing a physical axis with another.
        norm: A matplotlib colour normaliser -- a ``LogNorm`` or ``SymLogNorm`` -- that replaces
            the limits above entirely, for a field whose values span orders of magnitude. ``None``
            keeps the linear scale the limits describe.
        interpolation: What ``imshow`` does between cells. The default ``'none'`` emits the
            cells themselves: in a PDF or SVG the array is embedded at its own resolution, so the
            file stays small and a cell boundary is where the data puts it, and in a raster format
            it is drawn as nearest-neighbour. ``'nearest'`` resamples to the renderer's pixel grid
            first, which in a vector output means an image at :data:`EVAL_SAVE_DPI` over the whole
            axes and a boundary that can land half a cell off.

    Returns:
        The image handle, or ``None`` when there was nothing to draw.
    """
    field = np.asarray(to_numpy(data), dtype=np.float64)
    # Resolved from ``symmetric`` so the colour scale and the value range can never disagree.
    colormap = cmap if cmap is not None else ("RdBu_r" if symmetric else "viridis")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if field.size == 0 or not np.isfinite(field).any():
        _note_empty(ax)
        style_axes(ax, grid="none")
        return None

    if vlimits is not None:
        # The caller's own limits, so a family of panels shares one scale rather than each being
        # scaled to its own extremes. Checked for collapse the same way a derived range is: a
        # caller computing its limits over panels that all turned out constant would otherwise
        # hand over vmin == vmax.
        vmin, vmax = float(vlimits[0]), float(vlimits[1])
        if vmin == vmax:
            vmin, vmax = vmin - 0.5, vmax + 0.5
    elif symmetric:
        limit = safe_vabs(field)
        vmin, vmax = -limit, limit
    else:
        finite = field[np.isfinite(field)]
        vmin, vmax = float(finite.min()), float(finite.max())
        if vmin == vmax:
            # A constant field would otherwise get a degenerate colour range, which matplotlib
            # renders as a single flat colour indistinguishable from an empty panel.
            vmin, vmax = vmin - 0.5, vmax + 0.5

    scale = {"norm": norm} if norm is not None else {"vmin": vmin, "vmax": vmax}
    image = ax.imshow(
        field, aspect="auto", origin="upper", cmap=colormap, interpolation=interpolation, extent=extent, **scale,
    )
    if separator_row is not None:
        ax.axhline(float(separator_row) + 0.5, color=COLOR_BLACK, linewidth=plt.rcParams["axes.linewidth"])
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, aspect=25)
    if colorbar_label:
        colorbar.set_label(colorbar_label, fontsize=plt.rcParams["axes.labelsize"])
    colorbar.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"], width=plt.rcParams["ytick.major.width"])
    # No outline: the colour ramp is its own edge, and a box round it is a second frame beside
    # the panel's.
    colorbar.outline.set_visible(False)
    style_axes(ax, grid="none")
    return image


#: The inner box plot's two marks, weighted in **points** as multiples of the active
#: ``lines.linewidth`` -- the inter-quartile bar first, then the whisker.
#:
#: Points rather than data units, which is the one geometric decision in this mark. A box drawn a
#: fixed fraction of a violin's width wide occupies a fixed share of the *data* axis, and the axis
#: holds one unit per group however many groups there are -- so the same box renders as a slab on
#: a three-cohort panel and as a sliver on an eight-subgroup one. Weighted in points it is the
#: same mark on both, which is what lets the two figures be read against each other.
#:
#: The multiples are chosen so that under the refined ``lines.linewidth`` of $1.1$ they come out
#: at about the cfs seam's ``LINE_HEAVY`` ($2.6$) and ``LINE_THIN`` ($0.8$) -- the weights its
#: ``distributions`` strip draws an inter-quartile span and a range with. One visual vocabulary
#: for "these are quartiles", across two figures built by different modules. The bar is narrow on
#: purpose: a slab of ink down the middle of every body was what made the violins read as heavy.
INNER_BOX_BAR_WEIGHT_RATIO = 2.4
INNER_BOX_WHISKER_WEIGHT_RATIO = 0.72

#: The median dot's diameter in points, and the weight of its outline as a multiple of the active
#: ``lines.linewidth``. Sized to sit just proud of the bar it marks.
INNER_BOX_MEDIAN_MARKERSIZE = 3.6
INNER_BOX_MEDIAN_EDGE_RATIO = 0.6

#: The whisker rule: the most extreme observation within $1.5 \times$ the inter-quartile range of
#: the quartiles -- Tukey's convention, and matplotlib's own default. Named rather than left
#: implicit because the alternative convention would be redundant here: matplotlib evaluates a
#: violin's kernel density between the data's own minimum and maximum, so the body already *is*
#: the full range and a whisker drawn to it would restate the outline it sits inside.
INNER_BOX_WHISKER_IQR = 1.5


def _draw_inner_box(ax: Any, centre: float, values: np.ndarray) -> None:
    """Draw one violin's interior box: the whisker, the quartile bar and the median dot.

    Extracted rather than inlined because **two** panels draw this mark -- the categorical
    :func:`violin_panel` and the binned :func:`binned_violin_panel` -- and the repository is
    better served by one visual vocabulary for "these are quartiles" than by two implementations
    that happen to agree today. The statistics come from the same function ``Axes.boxplot``
    computes its own from, so the whisker rule here and on any box plot elsewhere cannot drift
    apart; only the drawing is ours, and only because ``Axes.boxplot`` sizes its box in data
    units. See the weight constants above for why the marks are weighted in points.

    Args:
        ax: Target axes.
        centre: Where on the category or value axis the mark sits.
        values: That cell's values, already reduced to the finite ones -- ``boxplot_stats``
            propagates a ``NaN`` into every quantile it computes.
    """
    weight = float(plt.rcParams["lines.linewidth"])
    box = cbook.boxplot_stats(
        [np.asarray(values, dtype=np.float64)], whis=INNER_BOX_WHISKER_IQR
    )[0]
    ax.vlines(
        centre, box["whislo"], box["whishi"], color=INNER_BOX_COLOR,
        linewidth=weight * INNER_BOX_WHISKER_WEIGHT_RATIO, zorder=3,
    )
    ax.vlines(
        centre, box["q1"], box["q3"], color=INNER_BOX_COLOR,
        linewidth=weight * INNER_BOX_BAR_WEIGHT_RATIO, zorder=3,
    )
    ax.plot(
        [centre], [box["med"]], marker="o", markersize=INNER_BOX_MEDIAN_MARKERSIZE,
        markerfacecolor="white", markeredgecolor=INNER_BOX_COLOR,
        markeredgewidth=weight * INNER_BOX_MEDIAN_EDGE_RATIO, zorder=4,
    )


def _category_ticks(ax: Any, labels: Sequence[str]) -> None:
    """Label a category axis, rotating the labels only when they would collide.

    Three short cohort names at a slant read as a layout accident; eight subgroup stems flat on a
    half-width panel overprint. The rule is the space each label gets: rotate once the longest
    label needs more room than one slot of the axis gives it.

    Args:
        ax: Target axes, whose $x$ positions are ``1 .. len(labels)``.
        labels: One label per category.
    """
    text = [str(label) for label in labels]
    width_in = float(ax.get_position().width * ax.figure.get_size_inches()[0])
    slot_in = width_in / max(len(text), 1)
    size = plt.rcParams["xtick.labelsize"]
    points = float(size) if isinstance(size, (int, float)) else 6.5
    longest_in = max((len(label) for label in text), default=0) * points * _GLYPH_ADVANCE_EM / 72.0
    rotate = longest_in > 1.1 * slot_in
    ax.set_xticks(np.arange(len(text)) + 1.0)
    ax.set_xticklabels(
        text, rotation=25 if rotate else 0, ha="right" if rotate else "center",
        rotation_mode="anchor" if rotate else "default", fontsize=size,
    )
    ax.tick_params(axis="x", length=0)


def violin_panel(
    ax: Any,
    samples: Any,
    *,
    title: str = "",
    ylabel: str = "",
    color: Optional[str] = None,
    colors: Optional[Any] = None,
    reference: Optional[float] = None,
    reference_label: str = "",
) -> int:
    r"""Draw one violin per group, each with a thin box plot inside it.

    A violin rather than a box: these distributions are routinely bimodal -- a set of recordings
    the model forecasts well and a tail it does not -- and a box plot renders both as the same
    five numbers.

    **The interior is a box plot rather than a bare median line**, which is the usual pairing and
    the one these panels need. A median tick answers "where is the centre" and nothing else, so
    the two questions asked of every violin here -- how wide is the middle half, and how far past
    it does the cohort reach -- had to be estimated by eye off the body's outline, which is a
    kernel density and therefore smoothed past exactly the quartiles being read. The box states
    all three: the heavy bar is $Q_1$ to $Q_3$, the hairline through it runs to Tukey's adjacent
    values, and the dot is the median.

    Three choices in it are deliberate. The median dot is **white** because the bar it sits on is
    drawn over cohort hues that include a red, against which this package's accent colour has too
    little contrast to read; white on black reads on every cohort and needs no per-cohort rule.
    **No fliers** are drawn: matplotlib evaluates the kernel density between the data's own
    extremes, so every outlier is already on the page as the body's tail, and a second marker for
    it would read as a second observation. And **no caps**, which at this weight are
    indistinguishable from the whisker they terminate.

    A group with no finite value is kept in position with an empty slot rather than dropped, so
    the categories stay aligned with their labels; dropping it would silently shift every label
    after it onto the wrong violin.

    Args:
        ax: Target axes.
        samples: Ordered mapping from group label to that group's values.
        title: Panel title.
        ylabel: Y-axis label.
        color: Body colour, used when ``colors`` is not supplied. ``None`` uses
            :data:`COLOR_BLUE` of the active palette.
        colors: Optional label-to-colour mapping, for a grouped variant that must match a
            palette used elsewhere in the run.
        reference: Optional horizontal reference line.
        reference_label: Legend label for the reference line.

    Returns:
        The number of groups that had at least one finite value.
    """
    color = COLOR_BLUE if color is None else color
    groups = dict(samples)
    labels = list(groups)
    finite = [_finite(values) for values in groups.values()]
    populated = [index for index, values in enumerate(finite) if values.size > 0]

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    _category_ticks(ax, labels)
    ax.set_xlim(0.4, len(labels) + 0.6)

    if not populated:
        _note_empty(ax)
        style_axes(ax)
        return 0

    drawn = [finite[index] for index in populated]
    centres = [index + 1.0 for index in populated]
    parts = ax.violinplot(
        drawn,
        positions=centres,
        showmedians=False,
        showextrema=False,
        widths=0.7,
    )
    for position, body in zip(populated, parts["bodies"]):
        hue = (colors or {}).get(labels[position], color)
        # The translucency on the face colour only, so the outline in the cohort's own hue stays
        # at full strength and the body reads as one mark with a crisp edge. ``violinplot`` sets
        # an artist-level alpha, which would fade the edge with the face, so it is cleared first.
        body.set_alpha(None)
        body.set_facecolor(to_rgba(hue, BODY_ALPHA))
        body.set_edgecolor(hue)
        body.set_linewidth(VIOLIN_EDGE_WIDTH)

    # The interior, one mark per populated group, drawn by the helper the binned panel shares --
    # a convention with an edge case worth not owning twice.
    for centre, values in zip(centres, drawn):
        _draw_inner_box(ax, centre, values)

    if reference is not None and np.isfinite(reference):
        ax.axhline(float(reference), color=COLOR_GRAY, linestyle=":", linewidth=plt.rcParams["lines.linewidth"],
                   label=reference_label or "reference")
        ax.legend(loc="best")
    style_axes(ax)
    return len(populated)


#: How much of its slot a violin body occupies, leaving a gap between adjacent groups. The same
#: fraction :func:`violin_panel` uses for its categorical bodies, so the two figures read alike.
BINNED_BODY_FRACTION = 0.8


def binned_violin_panel(
    ax: Any,
    samples_by_window: Sequence[Any],
    centres: Sequence[float],
    *,
    groups: Sequence[str],
    bin_width: float,
    min_body_size: int,
    colors: Optional[Any] = None,
    color: Optional[str] = None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
) -> int:
    r"""Draw one violin per (window, group) cell on a **numeric** axis, dodged inside each window.

    :func:`violin_panel` puts one violin per group on a category axis; this puts $k$ of them
    inside every window of a continuous coordinate, which is what turns a trajectory of medians
    into a trajectory of *distributions*. The median line a trajectory figure draws is one number
    per cell, and three cohorts with the same median can be a uniform shift, a heavier tail, or a
    handful of recordings the model fails on completely -- three different findings that only the
    body shows.

    **The dodge is computed from the group count of the whole figure, not of the window.** Group
    $i$ of $k$ sits at

    $$x = c + \left(i - \frac{k - 1}{2}\right)\frac{w}{k + 1}$$

    with a body $0.8\,w/(k+1)$ wide. Taking $k$ from the figure is what makes a cohort absent from
    one window leave a **gap** there rather than shift its neighbours into its place -- the same
    rule :func:`violin_panel` follows when it keeps an empty group's slot, and for the same
    reason: a mark that moves between windows cannot be compared across them.

    **A cell too thin for a density draws its values instead.** Below ``min_body_size`` -- and
    whenever a cell's values are all equal, which is a singular covariance the kernel estimator
    cannot invert -- the points are plotted directly. matplotlib evaluates a violin's kernel
    density between the data's own extremes, so a "distribution" over two values is a shape the
    smoother invented; and the caller's test excludes exactly those cells, so the figure and the
    test agree about which cells carry evidence.

    **Every cell is annotated with its count.** That is what a violin hides at this size: a cell's
    body can move because the population changed rather than because the quantity did, and the
    only thing that says which is the number behind it.

    Args:
        ax: Target axes.
        samples_by_window: One ``{group: values}`` mapping per window, **positionally aligned**
            with ``centres`` -- the same per-window shape
            :func:`~teb_vae.lag_attn.eval.stats.windowed_group_comparisons` takes, so a caller
            builds it once and tests and draws the same cells.
        centres: The window centres, in the order they should be drawn.
        groups: The group labels in the order they should be dodged, left to right. A group with
            no data anywhere still occupies its slot.
        bin_width: Window width in the x coordinate's own units, which sets the dodge and the
            body width.
        min_body_size: Fewest values a cell may have and still be drawn as a density. **Required**
            rather than defaulted, because it has to be the same number the caller excludes a cell
            from its test at, and a default here would be a second definition of that threshold.
        colors: Optional label-to-colour mapping, so a caller's own cohort palette reaches the
            bodies rather than this module's default.
        color: Body colour for a label the mapping does not cover. ``None`` uses
            :data:`COLOR_BLUE` of the active palette.
        title: Panel title.
        xlabel: X-axis label.
        ylabel: Y-axis label.

    Returns:
        The number of cells that had at least one finite value. Zero draws :data:`EMPTY_NOTE`
        instead of an empty frame.

    Raises:
        ValueError: If ``samples_by_window`` and ``centres`` are of different lengths. Zipping the
            shorter of the two would silently drop windows off the figure while every axis label
            still said they were there.
    """
    color = COLOR_BLUE if color is None else color
    windows = list(samples_by_window)
    positions_x = [float(value) for value in centres]
    if len(windows) != len(positions_x):
        raise ValueError(
            f"binned_violin_panel got {len(windows)} window(s) of samples and "
            f"{len(positions_x)} centre(s); they are positionally aligned, so a mismatch would "
            f"draw one window's values at another window's coordinate."
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    order = [str(group) for group in groups]
    if not order or not windows:
        _note_empty(ax)
        style_axes(ax)
        return 0

    slot = float(bin_width) / float(len(order) + 1)
    palette = dict(colors or {})
    # Passed through rather than scaled: outside a styled run this rcParam is the string
    # ``'medium'``, which matplotlib resolves for itself and arithmetic cannot.
    label_size = plt.rcParams["xtick.labelsize"]
    populated = 0
    legend: list = []

    for index, group in enumerate(order):
        offset = (float(index) - (len(order) - 1) / 2.0) * slot
        colour = palette.get(group, color)
        bodies: list = []
        body_positions: list = []
        point_x: list = []
        point_y: list = []
        for centre, samples in zip(positions_x, windows):
            values = _finite((samples or {}).get(group, []))
            if values.size == 0:
                continue
            populated += 1
            x = centre + offset
            # A constant cell is not merely thin: ``gaussian_kde`` inverts a covariance that is
            # singular there and raises, which would take down the figure at its final step.
            if values.size >= int(min_body_size) and float(np.ptp(values)) > 0.0:
                bodies.append(values)
                body_positions.append(x)
            else:
                point_x.extend([x] * int(values.size))
                point_y.extend(values.tolist())
            ax.annotate(
                str(int(values.size)), (x, float(values.max())),
                textcoords="offset points", xytext=(0, 2), ha="center",
                fontsize=label_size, color=colour,
            )

        if bodies:
            parts = ax.violinplot(
                bodies,
                positions=body_positions,
                widths=BINNED_BODY_FRACTION * slot,
                showmedians=False,
                showextrema=False,
            )
            for body in parts["bodies"]:
                body.set_alpha(None)
                body.set_facecolor(to_rgba(colour, BODY_ALPHA))
                body.set_edgecolor(colour)
                body.set_linewidth(VIOLIN_EDGE_WIDTH)
            for position, values in zip(body_positions, bodies):
                _draw_inner_box(ax, position, values)
        if point_x:
            ax.plot(
                point_x, point_y, marker="o", linestyle="none",
                markersize=plt.rcParams["lines.markersize"], color=colour,
                markeredgewidth=0.0, alpha=0.85,
            )
        legend.append((group, colour))

    if populated == 0:
        _note_empty(ax)
        style_axes(ax)
        return 0

    # Proxy handles rather than the bodies themselves: a violin collection carries no usable
    # legend entry, and a group drawn only as points would otherwise be missing from the key.
    for group, colour in legend:
        ax.plot([], [], marker="s", linestyle="none", color=colour, label=group)
    ax.legend(loc="best")
    # Half a window of padding, so the outermost bodies are not clipped by the data limits.
    ax.set_xlim(min(positions_x) - float(bin_width), max(positions_x) + float(bin_width))
    style_axes(ax)
    return populated


#: Smallest $p$ the strip below will take a logarithm of. A rank test returns an exact zero at
#: large $n$, and $-\log_{10} 0$ is an infinite bar that rescales the axis until every other
#: window is a flat line -- so the one window with the strongest evidence would erase the evidence
#: everywhere else.
P_VALUE_FLOOR = 1e-300

#: How much of a window the significance bar occupies. Narrower than a violin body on purpose: the
#: strip is read against its own threshold line, not compared bar to bar.
SIGNIFICANCE_BAR_FRACTION = 0.4

#: Where an untestable window's cross sits, as a fraction of the strip's height: just inside the
#: frame, in axes coordinates. At $y = 0$ in data it sat on the bottom spine and vanished into it.
UNTESTABLE_MARK_HEIGHT = 0.08


def significance_strip(
    ax: Any,
    centres: Sequence[float],
    p_holm: Sequence[float],
    *,
    alpha: float,
    bin_width: float,
    title: str = "",
    xlabel: str = "",
) -> int:
    r"""Draw the corrected significance of each window as $-\log_{10} p$ against its threshold.

    $$-\log_{10}\tilde{p} \quad\text{against}\quad -\log_{10}\alpha$$

    A bar above the line is a window that survived the correction. This is the repository's
    established mark for "is there anything there" -- the cross-subgroup heatmap's upper panel and
    the ancestor's trajectory significance figure both draw it -- and it is preferred to asterisk
    codes because it shows *how far* past the threshold a window is, which a reader otherwise has
    to fetch from the CSV.

    **The adjusted $p$ is the one to pass.** The raw per-window $p$ drawn against $\alpha$ would
    report a family of one for every window of a family of twenty-five.

    Args:
        ax: Target axes.
        centres: The window centres, in drawing order.
        p_holm: The Holm-adjusted $p$ per window, positionally aligned with ``centres``.
            A non-finite entry is a window that could not be tested: it gets **no bar** -- a zero
            height would read as a window with no evidence -- and a grey cross just above the
            bottom of the frame instead (:data:`UNTESTABLE_MARK_HEIGHT`), so that "found
            nothing" and "never looked at" are distinguishable on the page and not only in the
            table.
        alpha: The family-wise error rate the correction controls; drawn as the threshold line.
        bin_width: Window width in the x coordinate's own units, which sets the bar width.
        title: Panel title.
        xlabel: X-axis label.

    Returns:
        The number of bars drawn -- the count of windows that were testable at all. Zero draws
        :data:`EMPTY_NOTE`.

    Raises:
        ValueError: If ``centres`` and ``p_holm`` are of different lengths, which would draw one
            window's evidence at another window's coordinate.
    """
    positions = [float(value) for value in centres]
    values = [float(value) for value in p_holm]
    if len(positions) != len(values):
        raise ValueError(
            f"significance_strip got {len(positions)} centre(s) and {len(values)} p-value(s); "
            f"they are positionally aligned, so a mismatch would draw one window's evidence at "
            f"another window's coordinate."
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    # The short form: the strip is a fraction of a panel's height on the windowed page, and the
    # long "Holm-adjusted" phrase ran past both ends of it. The subscript names the correction.
    ax.set_ylabel("$-\\log_{10}\\, p_{\\mathrm{Holm}}$")

    testable = [
        (position, value) for position, value in zip(positions, values) if np.isfinite(value)
    ]
    # The windows that could not be tested, marked rather than left blank. A window whose bar is
    # absent because its p is 1 and a window that was never tested are different statements, and
    # at any realistic window count they are otherwise the same empty stretch of axis: on a
    # twenty-two-window profile with eight surviving bars, a reader cannot tell whether the other
    # fourteen found nothing or were never looked at.
    untestable = [
        position for position, value in zip(positions, values) if not np.isfinite(value)
    ]
    if untestable:
        # x in data, y in axes coordinates: on the window, clear of the spine whatever the
        # strip's scale, and heavy enough to read beside the bars.
        ax.plot(
            untestable, np.full(len(untestable), UNTESTABLE_MARK_HEIGHT),
            transform=ax.get_xaxis_transform(), marker="x", linestyle="none",
            markersize=plt.rcParams["lines.markersize"] * 1.6, color=COLOR_GRAY,
            markeredgewidth=plt.rcParams["lines.linewidth"],
            label="not testable", zorder=3,
        )
    if not testable:
        if untestable:
            # Above the row of crosses rather than through it, so the note and the markers that
            # explain it do not overprint.
            ax.text(
                0.5, 0.75, EMPTY_NOTE, transform=ax.transAxes, ha="center", va="center",
                fontsize=plt.rcParams["axes.labelsize"], fontstyle="italic", color=COLOR_GRAY,
            )
            # No bar means no $-\log_{10} p$ scale: the default ticks would label a range nothing
            # on the panel lives on.
            ax.set_yticks([])
            ax.legend(loc="best")
        else:
            _note_empty(ax)
        style_axes(ax)
        return 0

    heights = -np.log10(
        np.clip(np.array([value for _, value in testable], dtype=np.float64), P_VALUE_FLOOR, 1.0)
    )
    # A surviving window is drawn in the accent hue and a non-surviving one in the light grey of
    # the structural shading, so the windows that matter are found by colour before the threshold
    # line is read; the threshold still decides, and the colour only restates it.
    threshold = -np.log10(float(alpha))
    ax.bar(
        [position for position, _ in testable],
        heights,
        width=SIGNIFICANCE_BAR_FRACTION * float(bin_width),
        color=[COLOR_BLUE if height > threshold else COLOR_LIGHT_GRAY for height in heights],
        edgecolor=COLOR_BLACK,
        linewidth=HISTOGRAM_EDGE_WIDTH,
    )
    ax.axhline(
        -np.log10(float(alpha)),
        color=COLOR_VERMILLION,
        linestyle="--",
        linewidth=plt.rcParams["lines.linewidth"],
        label=f"$\\alpha = {float(alpha):g}$",
    )
    ax.legend(loc="best")
    ax.set_xlim(min(positions) - float(bin_width), max(positions) + float(bin_width))
    style_axes(ax)
    return len(testable)


def group_colors(groups: Sequence[str]) -> dict:
    """Return a stable colour per group label.

    Delegates to ``utils.style.get_class_colors``, which already ships the healthy / acidosis /
    hie mapping and falls back to a palette for anything else -- which is what makes one function
    serve both the class axis, whose labels it knows, and the subgroup axis, whose it does not.
    Delegating rather than restating is also what keeps an eval figure the same colour as the
    training figure of the same cohort.

    Args:
        groups: The group labels appearing in a figure.

    Returns:
        Label to hex colour.
    """
    return get_class_colors([str(group) for group in groups])


def grouped_violin_figure(
    values_by_metric: Any,
    groups: Sequence[str],
    *,
    title_prefix: str = "",
    references: Optional[Any] = None,
    colors: Optional[Any] = None,
) -> Tuple[Any, Any]:
    r"""Build a figure with one violin panel per metric, each split across the same groups.

    One panel per metric rather than one figure per metric: the question a grouped variant answers
    is whether the *cohorts* differ, and that is read by scanning several metrics for the same
    group rather than by comparing two files. The panels are laid out by :func:`panel_grid`, two
    to a row on a short cohort axis, and each is titled with its metric so a panel read on its own
    still names what it shows.

    Args:
        values_by_metric: Ordered mapping from metric name to ``{group: values}``.
        groups: The group labels, in the order the violins should appear.
        title_prefix: Prepended to each panel title, typically the grouping axis.
        references: Optional metric-to-reference-value mapping for a horizontal line.
        colors: Optional label-to-colour mapping. ``None`` uses :func:`group_colors`; a caller
            supplies one when its package draws cohorts from a palette of its own, so that its
            grouped variants match the rest of its figures rather than this module's default.

    Returns:
        ``(fig, axes)``, unsaved and unclosed -- the caller owns both, so it can assert on the
        in-memory figure before it is written. ``axes`` is the 2-D grid of the panels drawn, in
        metric order row-major, with any unused trailing slot removed from the figure.
    """
    metrics = dict(values_by_metric)
    colors = dict(colors) if colors is not None else group_colors(groups)
    reference_table = dict(references or {})

    # One column for a long cohort axis: eight subgroup violins need the full width to stay
    # bodies rather than slivers.
    n_cols = 1 if len(groups) > 4 else 2
    fig, flat = panel_grid(max(len(metrics), 1), n_cols=n_cols, panel_height=PANEL_HEIGHT)
    for index, (metric, samples) in enumerate(metrics.items()):
        reference = reference_table.get(metric)
        violin_panel(
            flat[index],
            {group: samples.get(group, []) for group in groups},
            # The metric is the title, so the y label stays empty rather than printing it twice.
            title=f"{title_prefix}{metric}",
            ylabel="",
            colors=colors,
            reference=reference,
            reference_label="" if reference is None else f"{float(reference):g}",
        )
    return fig, np.asarray(flat, dtype=object).reshape(-1, 1)


def multi_line_panel(
    ax: Any,
    x: Any,
    curves: Any,
    labels: Sequence[str],
    *,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
) -> int:
    """Overlay one line per row of ``curves``, with a legend naming each when there are several.

    Used where a ribbon would not do: comparing several *groups* against each other on one axes,
    rather than showing the spread within a single group.

    Args:
        ax: Target axes.
        x: The shared x coordinate, $(N,)$.
        curves: One row per group, $(G, N)$. Rows that are entirely non-finite are skipped.
        labels: One label per row.
        title: Panel title.
        xlabel: X-axis label.
        ylabel: Y-axis label.

    Returns:
        The number of rows actually drawn.
    """
    field = np.asarray(to_numpy(curves), dtype=np.float64)
    if field.ndim == 1:
        field = field[None, :]
    axis_x = np.asarray(to_numpy(x), dtype=np.float64).ravel()

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if field.size == 0 or axis_x.size == 0 or not np.isfinite(field).any():
        _note_empty(ax)
        style_axes(ax)
        return 0

    drawn = 0
    # A label with a run-wide meaning takes its fixed style (``SERIES_STYLES``: the two forecast
    # branches); every other series takes the qualitative hues in their fixed order, so a two- or
    # three-line panel reads blue, vermillion, green. viridis runs out to a yellow that vanishes
    # on white; it is kept only for a stack of more series than the qualitative set holds, where
    # an ordered sequential map is the point.
    n_rows = int(field.shape[0])
    for row in range(n_rows):
        if not np.isfinite(field[row]).any():
            continue
        label = str(labels[row]) if row < len(labels) else f"group {row}"
        style = series_style(label, row, n_rows)
        ax.plot(
            axis_x, field[row], color=style["color"], linestyle=style["linestyle"],
            zorder=style["zorder"], linewidth=plt.rcParams["lines.linewidth"], label=label,
        )
        drawn += 1
    # Every curve spans the whole axis, so the legend gets headroom rather than a corner; the
    # column count grows with the group count so the strip stays one or two rows deep. A panel
    # with one curve has no legend: its title and y label already name it.
    if drawn > 1:
        legend_with_headroom(ax, ncol=min(drawn, 4), headroom=0.25)
    style_axes(ax)
    return drawn


def label_rows(ax: Any, labels: Sequence[str]) -> None:
    """Name a heatmap's rows, so a band heatmap does not read as anonymous row indices.

    Args:
        ax: Target axes, whose y-axis runs over the rows of an already-drawn heatmap.
        labels: One label per row, in row order.
    """
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels([str(label) for label in labels], fontsize=plt.rcParams["ytick.labelsize"])


def frequency_scatter(
    fig: Any,
    ax: Any,
    frequencies: Any,
    values: Any,
    *,
    colour_by: Optional[Any] = None,
    colour_label: str = "",
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
) -> Any:
    r"""Scatter a per-channel quantity against channel centre frequency, on a log frequency axis.

    Log-scaled in $x$ because the channels are a geometric filter bank: at the production
    geometry they span $5 \times 10^{-4}$ to $1.5$ Hz, so on a linear axis the entire slow half of
    the bank -- everything below the deceleration band -- collapses onto the left-hand tick.

    Channels with no centre frequency are omitted rather than drawn at $0$, which a log axis
    cannot represent and which would in any case assert a frequency the provenance does not
    determine. The count of omitted points is returned via the axes' legend so their absence is
    visible.

    Args:
        fig: The figure, needed to attach the colourbar.
        ax: Target axes.
        frequencies: Per-channel centre frequency in Hz, $(C,)$. Non-finite entries are dropped.
        values: The quantity to plot, $(C,)$.
        colour_by: Optional third quantity to colour the points by, $(C,)$.
        colour_label: Label for the colourbar.
        title: Panel title.
        xlabel: X-axis label.
        ylabel: Y-axis label.

    Returns:
        The scatter handle, or ``None`` when there was nothing to draw.
    """
    hz = np.asarray(to_numpy(frequencies), dtype=np.float64).ravel()
    quantity = np.asarray(to_numpy(values), dtype=np.float64).ravel()

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    usable = np.isfinite(hz) & (hz > 0.0) & np.isfinite(quantity)
    n_dropped = int((~usable).sum())
    if not usable.any():
        _note_empty(ax)
        style_axes(ax)
        return None

    shades = None
    if colour_by is not None:
        shades = np.asarray(to_numpy(colour_by), dtype=np.float64).ravel()[usable]
        if not np.isfinite(shades).any():
            shades = None

    handle = ax.scatter(
        hz[usable], quantity[usable],
        c=shades if shades is not None else COLOR_BLUE,
        cmap="viridis" if shades is not None else None,
        s=14, alpha=0.85, edgecolor=COLOR_BLACK, linewidth=HISTOGRAM_EDGE_WIDTH,
    )
    ax.set_xscale("log")
    if shades is not None:
        colorbar = fig.colorbar(handle, ax=ax, fraction=0.03, pad=0.015, aspect=30)
        if colour_label:
            colorbar.set_label(colour_label, fontsize=plt.rcParams["axes.labelsize"])
        colorbar.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"])
        colorbar.outline.set_linewidth(plt.rcParams["axes.linewidth"])
    if n_dropped:
        # In the legend rather than only in a CSV: a panel silently missing 14 of 43 channels
        # looks complete.
        ax.plot([], [], linestyle="none", label=f"{n_dropped} without frequency")
        ax.legend(loc="best")
    style_axes(ax)
    return handle


def new_figure(n_rows: int, n_cols: int = 1, *, height_per_row: float = 2.2,
               width: float = FIGURE_WIDTH) -> Tuple[Any, Any]:
    """Create a figure and its axes grid at the pipeline's standard proportions.

    Args:
        n_rows: Number of stacked panels.
        n_cols: Number of columns.
        height_per_row: Height in inches allotted to each row. The default gives a single
            full-width panel the 3.3 : 1 aspect of a wide journal panel.
        width: Total width in inches; :data:`FIGURE_WIDTH` -- a double column -- by default.

    Returns:
        ``(fig, axes)`` with ``axes`` always a 2-D array, so a caller indexes it the same way
        whatever the grid shape -- ``squeeze=False`` rather than a shape check at every site.
    """
    fig, axes = plt.subplots(
        int(n_rows), int(n_cols),
        figsize=(float(width), float(height_per_row) * int(n_rows)),
        squeeze=False,
    )
    return fig, axes


def panel_grid(
    n_panels: int,
    *,
    n_cols: int = 2,
    panel_height: float = PANEL_HEIGHT,
    width: float = FIGURE_WIDTH,
) -> Tuple[Any, list]:
    """Create a figure that wraps ``n_panels`` panels into rows of ``n_cols``.

    The layout for a set of panels that do not share an axis -- the metrics of a grouped variant,
    the distributions of one analysis -- and the replacement for stacking them as full-width
    strips. Panels fill row-major, so ``figure.axes`` and the panel letters keep the order the
    caller draws in; a trailing slot the last row does not need is removed rather than left as an
    empty frame.

    Args:
        n_panels: How many panels to create. At least one is always created.
        n_cols: Panels per row. Fewer panels than this give one row of that many.
        panel_height: Height in inches of each row.
        width: Total width in inches.

    Returns:
        ``(fig, axes)`` with ``axes`` a flat list of exactly ``max(n_panels, 1)`` axes.
    """
    count = max(int(n_panels), 1)
    columns = max(min(int(n_cols), count), 1)
    rows = int(np.ceil(count / columns))
    fig, grid = plt.subplots(
        rows, columns, figsize=(float(width), float(panel_height) * rows), squeeze=False
    )
    flat = list(grid.ravel())
    for spare in flat[count:]:
        fig.delaxes(spare)
    return fig, flat[:count]


def label_channel_blocks(ax: Any, n_scattering: int, n_total: int) -> None:
    """Mark the scattering / phase-harmonic boundary on a channel axis.

    Args:
        ax: Target axes, whose y-axis runs over feature channels.
        n_scattering: Width of the scattering block, from the batch rather than a literal.
        n_total: Total channel count $c_y$.
    """
    if 0 < int(n_scattering) < int(n_total):
        ax.axhline(float(n_scattering) - 0.5, color=COLOR_BLACK, linewidth=plt.rcParams["axes.linewidth"], linestyle="--")
        ax.text(
            0.005, float(n_scattering) - 0.5, " phase-harmonic below",
            transform=ax.get_yaxis_transform(), fontsize=plt.rcParams["ytick.labelsize"], va="bottom", color=COLOR_GRAY,
        )


def render_figure(fig: Any, path: Any, *, tight: bool = True, crop: bool = True) -> Any:
    """Save a figure in the run's configured format at :data:`EVAL_SAVE_DPI`, and close it.

    ``path`` is a **stem**: the extension is this run's, not the caller's. Every figure-name
    constant in the eval packages is therefore extension-less, and the one place that decides
    what is actually written is :func:`set_figure_format` -- so a run's format is a single config
    key rather than a hundred literals that can disagree with each other.

    Two finishing steps every figure gets on its way out, so no builder has to remember them:
    panel letters on a figure with more than one data panel (:func:`label_panels`), and a layout
    that leaves the room a :func:`footnote` reserved. Stacked panels also get their y labels
    aligned, which is the difference between a column of panels and a stack of separate plots.

    Args:
        fig: The figure. It is closed whether or not the save succeeds; matplotlib holds every
            unclosed figure in a global registry, and a production pass draws hundreds.
        path: Destination **without** an extension. A :class:`~pathlib.Path` or a string.
        tight: Apply ``tight_layout`` before saving. A builder that laid the figure out itself
            passes ``False`` or stamps the figure with :func:`mark_laid_out`; the footnote room
            is honoured either way, because the builder that wrote the footnote is the one that
            laid the figure out around it.
        crop: Crop the file to the drawn content (``bbox_inches='tight'``). ``False`` writes the
            figure at exactly its own size -- for a family of pages that must overlay pixel for
            pixel, whose builder keeps everything inside the figure -- and saves the extra
            layout pass the crop costs.

    Returns:
        The path actually written, extension included.

    Raises:
        ValueError: If ``path`` already carries a format extension. That means a hardcoded suffix
            survived somewhere, and appending to it would silently write ``figure.pdf.svg``;
            failing here names the file so the stray literal can be found.
    """
    destination = Path(str(path))
    suffix = destination.suffix.lstrip(".").lower()
    if suffix in SUPPORTED_FIGURE_FORMATS:
        raise ValueError(
            f"render_figure expects a stem without an extension, got {destination.name!r}. The "
            f"format is the run's ({active_figure_format()!r}), set from eval_config.figure_format."
        )
    destination = destination.with_name(f"{destination.name}.{_ACTIVE_FIGURE_FORMAT}")
    label_panels(fig)
    if tight and not getattr(fig, _LAYOUT_DONE_ATTRIBUTE, False):
        try:
            # Gutters wider than matplotlib's default, so a row of panels reads as a set of
            # separate panels and a title never touches the x label of the panel above it.
            fig.tight_layout(rect=layout_rect(fig), pad=0.6, h_pad=1.6, w_pad=2.0)
            fig.align_ylabels()
        except Exception:  # noqa: BLE001 - a layout warning must not lose a completed figure
            pass
    if crop:
        save_figure(fig, str(destination), dpi=EVAL_SAVE_DPI, close=True)
        return destination
    try:
        # The figure's own box, explicitly: the publication style sets ``savefig.bbox`` to
        # ``'tight'``, which a bare ``savefig`` would still apply.
        fig.savefig(str(destination), dpi=EVAL_SAVE_DPI, bbox_inches=fig.bbox_inches)
    finally:
        plt.close(fig)
    return destination


def layout_rect(fig: Any) -> Tuple[float, float, float, float]:
    """The ``tight_layout`` rectangle that keeps the axes clear of a footnote and a suptitle.

    ``tight_layout`` lays the axes out over the whole figure and knows nothing about a
    :func:`footnote` under them or a ``suptitle`` over them, so a page with either would have its
    first panel's title drawn through the suptitle and its x label through the footnote. The room
    for each is taken off the rectangle here instead.

    Args:
        fig: The figure, with or without a footnote or a suptitle.

    Returns:
        ``(left, bottom, right, top)`` in figure fractions.
    """
    bottom = float(getattr(fig, _FOOTNOTE_ATTRIBUTE, 0.0))
    top = 1.0
    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is not None and suptitle.get_text():
        height_in = float(fig.get_size_inches()[1])
        lines = suptitle.get_text().count("\n") + 1
        # The title block plus half a line of clearance, in figure fractions.
        top = 1.0 - (lines + 0.5) * float(suptitle.get_fontsize()) * _FOOTNOTE_LINE_HEIGHT / 72.0 / height_in
    return (0.0, bottom, 1.0, max(top, bottom + 0.1))


def mark_laid_out(fig: Any) -> None:
    """Record that a builder laid ``fig`` out itself, so :func:`render_figure` leaves it alone.

    For a figure built on an explicit gridspec -- one with a shared colour-axis column, say --
    ``tight_layout`` would recompute every margin from the artists and, on a tall page, fail and
    fall back to matplotlib's default spacing, which is how a carefully placed page ends up
    crushed into the middle of a blank sheet. The panel lettering still happens at render time.

    Args:
        fig: The figure.
    """
    setattr(fig, _LAYOUT_DONE_ATTRIBUTE, True)


def sequence_axis(length: int) -> np.ndarray:
    """Return ``arange(length)`` as float, for a ribbon's x coordinate.

    Args:
        length: Number of positions.

    Returns:
        A $(\\mathrm{length},)$ float array.
    """
    return np.arange(int(length), dtype=np.float64)


def as_columns(values: Any, names: Sequence[str]) -> dict:
    """Zip a $(B, N)$ array into ``{name: column}`` for a DataFrame.

    Args:
        values: The array, $(B, N)$.
        names: One name per column; must match ``values.shape[1]``.

    Returns:
        A mapping from name to a $(B,)$ array.

    Raises:
        ValueError: If the name count does not match the column count. Silently zipping the
            shorter of the two would drop columns off the end of every emitted CSV.
    """
    array = np.asarray(to_numpy(values))
    if array.ndim != 2 or array.shape[1] != len(names):
        raise ValueError(
            f"expected a (B, {len(names)}) array to match {len(names)} column name(s), got "
            f"shape {tuple(array.shape)}."
        )
    return {str(name): array[:, index] for index, name in enumerate(names)}
