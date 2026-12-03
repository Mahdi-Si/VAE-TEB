r"""The one plotting surface an analysis imports, and the one lag-axis label it may draw with.

The generic panels -- histogram, median-plus-IQR ribbon, heatmap with a colourbar, violin,
multi-line overlay -- are the shared ones, bound rather than forked. They already carry the two
properties that matter for an unattended multi-hour run, and both are asserted against this seam
rather than taken on trust:

**Two things here are this package's own rather than the sibling's**, and each is stated where
it is defined. The first is the cohort palette (:data:`CLINICAL_CLASS_COLORS` -- green, amber, red
by severity, not ``utils.style``'s blue-first mapping). The second is the paper style
(:data:`PAPER_STYLE` and :data:`PAPER_PALETTE`), which follows the conventions of the
``figures4papers`` repository (C. Liu): a sans-serif face, a heavier open frame and heavier data
lines, frameless legends, almost no grid, and a blue, green, red and neutral palette in which blue
marks the key result and red the contrast. :func:`configure_figure_style` applies the shared
layer's :data:`~teb_vae.lag_attn.eval.figures.STYLE_REFINEMENT` first and this style over it, so
the double-column width, the panel letters and the footnote layout stay the shared ones. The
weight and type constants below are named steps on the paper scale, kept here because the
analyses draw with them by name.

The shared panel primitives read their weights and sizes from the **active** ``rcParams`` rather
than from literals, which is what lets one style reach inside every builder without any package
owning a second copy of it.

* **Every panel tolerates empty and all-``NaN`` input.** An analysis that legitimately found
  nothing -- a fully masked split, a metric undefined for this checkpoint -- draws
  :data:`EMPTY_NOTE` on an otherwise empty axes instead of taking down the run at its final step.
* **Importing this module restyles nothing.** ``apply_publication_style`` mutates global
  ``rcParams``, so an import-time call would silently restyle every other figure in the process,
  including a test's. :func:`configure_figure_style` is called once at run start instead.

:func:`render_figure` *closes* the figure it saves. That is not tidiness: a production pass draws
one figure per analysis per grouping axis, and matplotlib holds every unclosed figure alive in
its global registry, so a leak is measured in hundreds of megabytes rather than in style.

**The lag axis is this package's own, and it is not the sibling's.** A lag index $\ell$ is not
seconds, and here it is not physiological time either: the axis is *stored-coefficient* time,
uncorrected for the one-sided bank's composed group delay. So the label bound here is
:data:`~teb_vae.lag_attn_cfs.eval.lag_axis.COEFFICIENT_LAG_AXIS_LABEL` rather than the raw cells'
``COMPENSATED_LAG_AXIS_LABEL``, and it is drawn from :mod:`~teb_vae.lag_attn_cfs.eval.lag_axis` so
that a figure drawn through this seam, the caveat travelling beside it and the number reported
under it all come from one place. Importing the sibling's label here is the single edit that would
put the wrong claim on every lag figure in this package while changing no arithmetic at all.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from teb_vae.lag_attn_cfs.eval._reuse import figures, labels
from teb_vae.lag_attn_cfs.eval.lag_axis import (
    COEFFICIENT_LAG_AXIS_LABEL,
    GROUP_DELAY_CAVEAT,
    GROUP_DELAY_NOTE,
)

#: Drawn on an axes that had no finite data, in place of an empty frame that reads as a bug.
EMPTY_NOTE = figures.EMPTY_NOTE

# =============================================================================
# The type and weight scale
# =============================================================================
#: Line weights, named by the job rather than by the number. Five steps, because a figure with
#: more than a handful of distinct weights reads as accidental: the eye takes a change of weight
#: as a change of meaning, so every weight has to mean something.
#:
#: Calibrated against the paper style's ``axes.linewidth`` of $1.0$ and ``lines.linewidth`` of
#: $1.6$: a hairline sits below the frame, the regular data weight is the rcParam default, and the
#: emphasis weight is a step above it. ``figures4papers`` draws its frame at about one sixth of its
#: type size and its data lines at about twice the frame; these steps keep both ratios at this
#: package's smaller type. Nothing here is heavier than :data:`LINE_HEAVY`, which exists for the
#: one mark that is a *bar* rather than a line -- the inter-quartile span of a per-recording strip.
LINE_HAIRLINE = 0.7
LINE_THIN = 1.0
LINE_REGULAR = 1.6
LINE_EMPHASIS = 2.1
LINE_HEAVY = 3.2

#: Marker diameter in points of a point estimate drawn on a curve or a strip: small enough that
#: a dense trajectory reads as a line with points on it rather than as a string of beads.
MARKER_SMALL = 4.0

#: Type sizes for text that is deliberately smaller than the axis labels: four steps, each with a
#: job. The body size comes from ``rcParams`` and is not restated here. Nothing sits below the
#: 6.5 pt floor a per-cell count or a band name is still legible at when the figure is read at
#: its designed width.
FONT_TINY = 6.5
FONT_SMALL = 7.0
FONT_LABEL = 7.5
FONT_NOTE = 8.5

# =============================================================================
# The paper style
# =============================================================================
#: The palette, after ``figures4papers``. Blue marks the key result, red the contrast, teal and
#: violet further series, and the neutrals the reference and the background. The gold is that
#: repository's highlight, darkened so that a line in it still reads on white. Each slot keeps the
#: name of its job, so an analysis that draws with ``COLOR_BLUE`` draws the key result.
PAPER_PALETTE: Dict[str, str] = {
    "COLOR_BLUE": "#0F4D92",
    "COLOR_VERMILLION": "#B64342",
    "COLOR_GREEN": "#42949E",
    "COLOR_ORANGE": "#C8961E",
    "COLOR_PURPLE": "#9A4D8E",
    "COLOR_MAGENTA": "#EA84DD",
    "COLOR_GRAY": "#767676",
    "COLOR_BLACK": "#272727",
    "COLOR_LIGHT_GRAY": "#CFCECE",
    "COLOR_GRID": "#EFEFEF",
    "COLOR_SPINE": "#272727",
    "INNER_BOX_COLOR": "#272727",
}

#: The series order of a multi-line panel: the two strongest hues first, then the accents, then
#: the neutral reference.
PAPER_LINE_PALETTE = (
    PAPER_PALETTE["COLOR_BLUE"], PAPER_PALETTE["COLOR_VERMILLION"], PAPER_PALETTE["COLOR_GREEN"],
    PAPER_PALETTE["COLOR_ORANGE"], PAPER_PALETTE["COLOR_PURPLE"], "#3775BA",
    PAPER_PALETTE["COLOR_GRAY"],
)

#: The rcParams applied over the shared refinement. ``figures4papers`` sets its type at 15-16 pt
#: and its frame at 2-2.5 pt for a compact panel of about 5 in; this package's panels are about
#: 3.5 in wide, so the same proportions give 8.5 pt type and a 1 pt frame.
PAPER_STYLE: Dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "normal",
    "axes.titlepad": 6.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.title_fontsize": 7.5,
    "text.color": PAPER_PALETTE["COLOR_BLACK"],
    "axes.titlecolor": PAPER_PALETTE["COLOR_BLACK"],
    "axes.labelcolor": PAPER_PALETTE["COLOR_BLACK"],
    "xtick.labelcolor": PAPER_PALETTE["COLOR_BLACK"],
    "ytick.labelcolor": PAPER_PALETTE["COLOR_BLACK"],
    # A heavier open frame in ink rather than in a lighter tone.
    "axes.linewidth": 1.0,
    "axes.edgecolor": PAPER_PALETTE["COLOR_SPINE"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": PAPER_PALETTE["COLOR_SPINE"],
    "ytick.color": PAPER_PALETTE["COLOR_SPINE"],
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.width": 0.7,
    "ytick.minor.width": 0.7,
    # Almost no grid: a faint line where a value has to be read across, nothing more.
    "grid.color": PAPER_PALETTE["COLOR_GRID"],
    "grid.linewidth": 0.6,
    # Frameless legends. The white backing stays, so that a band that crosses a legend corner
    # does not run through its text.
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "none",
    "lines.linewidth": LINE_REGULAR,
    "lines.markersize": MARKER_SMALL,
    "patch.edgecolor": PAPER_PALETTE["COLOR_BLACK"],
    "patch.linewidth": 0.35,
    "hatch.color": PAPER_PALETTE["COLOR_LIGHT_GRAY"],
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}

#: The shared layer's publication style, which :func:`configure_figure_style` applies before
#: :data:`PAPER_STYLE`. See :data:`teb_vae.lag_attn.eval.figures.STYLE_REFINEMENT` for what it sets.
STYLE_REFINEMENT = figures.STYLE_REFINEMENT


def configure_figure_style(figure_format: Optional[str] = None) -> None:
    """Apply the shared publication style, then this package's paper style and palette.

    Called once at run start by ``run.py``, and deliberately not an import side effect:
    ``rcParams`` are global to the process, so an import-time call would restyle every other figure
    drawn in it -- including a test's. The run's figure format rides along for the same reason.

    Args:
        figure_format: The format every figure of this run is written in, or ``None`` to keep the
            active one.
    """
    import matplotlib.pyplot as plt
    from cycler import cycler

    figures.configure_figure_style(figure_format)
    plt.rcParams.update(PAPER_STYLE)
    plt.rcParams["axes.prop_cycle"] = cycler(color=list(PAPER_LINE_PALETTE))
    figures.use_palette(PAPER_PALETTE, PAPER_LINE_PALETTE)

#: One axes styled the way every evaluation panel is: an open frame for a value panel, a box for
#: an image. Bound rather than wrapped, because every weight it draws with is read from the active
#: ``rcParams`` and there is nothing left to re-apply.
style_axes = figures.style_axes

#: Figure construction and output. ``render_figure`` letters the panels, tight-layouts, saves at
#: the evaluation's own ``EVAL_SAVE_DPI``, closes the figure and returns the path it wrote.
#: ``panel_grid`` wraps a set of independent panels two to a row; ``integer_counts`` puts a count
#: axis on whole numbers.
new_figure = figures.new_figure
panel_grid = figures.panel_grid
integer_counts = figures.integer_counts
PANEL_HEIGHT = figures.PANEL_HEIGHT
FIGURE_WIDTH = figures.FIGURE_WIDTH
SERIES_STYLES = figures.SERIES_STYLES
LINE_PALETTE = PAPER_LINE_PALETTE
BODY_ALPHA = figures.BODY_ALPHA
render_figure = figures.render_figure
figure_filename = figures.figure_filename


#: Stamps a figure a builder laid out itself, so ``render_figure`` keeps that layout rather than
#: re-running ``tight_layout`` over it.
mark_laid_out = figures.mark_laid_out

#: A legend placed in headroom made above (or below) the data, for a curve that spans the whole
#: axis and leaves ``loc="best"`` no corner to find.
legend_with_headroom = figures.legend_with_headroom

#: A one-column key in headroom sized to its entry count, re-sized rather than stacked when a
#: builder adds an entry after the panel drew its own.
legend_strip = figures.legend_strip


def caveat_note(figure, text: str = GROUP_DELAY_NOTE) -> float:
    """Print a one-line note under a figure, so a lag-resolved artifact carries its claim limit.

    A figure is the artifact most likely to be lifted out of a run directory and shown on its own,
    and a lag peak read off one without :data:`GROUP_DELAY_NOTE` beside it is read as a
    physiological latency -- which is the one claim this axis cannot support. Drawn rather than
    left to the guide, because the guide does not travel with the image; but kept to one line
    (:data:`~teb_vae.lag_attn.eval.figures.FOOTNOTE_MAX_CHARS`), because the argument for it is
    :data:`GROUP_DELAY_CAVEAT`, which lives in the records and the guide.

    Written through the shared :func:`~teb_vae.lag_attn.eval.figures.footnote`, which reserves the
    room it needs, so the note sits under the axes rather than across their x label;
    ``render_figure`` lays the figure out around it.

    Args:
        figure: The figure to annotate.
        text: The note. Defaults to the group-delay note, which is the one every lag-resolved
            artifact in this package carries.

    Returns:
        The fraction of the figure height the footnote reserved, for a builder that lays its
        own grid out above it.
    """
    return figures.footnote(figure, str(text))

#: The generic panels. Each takes an axes and draws into it, so a figure builder composes them
#: rather than each analysis owning a layout.
binned_violin_panel = figures.binned_violin_panel
heatmap_with_colorbar = figures.heatmap_with_colorbar
histogram_panel = figures.histogram_panel

#: The thin dark outline every histogram and bar carries, bound from the shared layer.
HISTOGRAM_EDGE_WIDTH = figures.HISTOGRAM_EDGE_WIDTH
#: The fine outline of every violin body, bound from the shared layer.
VIOLIN_EDGE_WIDTH = figures.VIOLIN_EDGE_WIDTH
multi_line_panel = figures.multi_line_panel
ribbon_plot = figures.ribbon_plot
significance_strip = figures.significance_strip
violin_panel = figures.violin_panel

#: The grouped violin figure the by-class and by-subgroup variants are drawn with. The colours it
#: uses come from :func:`group_colors` below rather than from the shared default.
grouped_violin_figure = figures.grouped_violin_figure

#: The palette. Bound here rather than imported per analysis so a quantity keeps one colour across
#: the run: these are the paper palette's hues (:data:`PAPER_PALETTE`), which
#: :func:`configure_figure_style` also hands to the shared primitives.
COLOR_BLACK = PAPER_PALETTE["COLOR_BLACK"]
COLOR_BLUE = PAPER_PALETTE["COLOR_BLUE"]
COLOR_GRAY = PAPER_PALETTE["COLOR_GRAY"]
COLOR_GREEN = PAPER_PALETTE["COLOR_GREEN"]
COLOR_LIGHT_GRAY = PAPER_PALETTE["COLOR_LIGHT_GRAY"]
COLOR_MAGENTA = PAPER_PALETTE["COLOR_MAGENTA"]
COLOR_ORANGE = PAPER_PALETTE["COLOR_ORANGE"]
COLOR_PURPLE = PAPER_PALETTE["COLOR_PURPLE"]
COLOR_VERMILLION = PAPER_PALETTE["COLOR_VERMILLION"]

# =============================================================================
# The cohort palette
# =============================================================================
#: Clinical class to hex colour: green for healthy, amber for acidosis, red for HIE -- the
#: severity reading a clinician already carries, so a figure needs no legend lookup to be read
#: the right way round.
#:
#: **Deliberately not ``utils.style.CLASS_COLORS_DEFAULT``**, which paints ``healthy`` blue. That
#: table is shared with the ``lag_attn`` sibling and with ``model/transformer_experiment``, so
#: repainting it there would restyle two other projects' figures to satisfy this one's convention.
#: The cost of owning it here is stated rather than hidden: an evaluation figure of a cohort is
#: **not** the same colour as a training-callback figure of that cohort, and a reader putting the
#: two side by side must read the legend rather than the hue.
#:
#: The three differ in relative luminance as well as in hue ($0.26$ / $0.44$ / $0.14$), so the
#: classes stay apart in a greyscale print, which a pure hue triple does not. Checked as a set,
#: since all three pairs appear side by side on every cohort figure: the closest pair under
#: simulated deuteranopia (HIE against healthy) keeps an OKLab distance of $8.8 \times 10^{-2}$,
#: and the closest pair for normal vision (acidosis against healthy) keeps $0.24$. The healthy
#: green is a step brighter and bluer than a forest green, which is what lifts the HIE pair clear
#: of the deutan confusion line.
CLINICAL_CLASS_COLORS: Dict[str, str] = {
    "healthy": "#1F9D6B",
    "acidosis": "#E8A33D",
    "hie": "#C0392B",
}

#: How far the first and last subgroup of a class are shaded off its class colour: positive blends
#: toward white, negative toward black. A subgroup is a *subdivision* of a class rather than a
#: cohort of its own, so it is drawn as a shade of that class -- on the eight-cohort figures that
#: keeps class membership legible, which eight unrelated hues do not.
SUBGROUP_TINT_RANGE = (0.45, -0.25)


def _blend(color: str, amount: float) -> str:
    """Blend a hex colour toward white or black.

    Args:
        color: ``'#rrggbb'``.
        amount: In $[-1, 1]$. Positive blends toward white, negative toward black, $0$ returns the
            colour unchanged.

    Returns:
        The blended colour as ``'#rrggbb'``.
    """
    channels = [int(color[index:index + 2], 16) for index in (1, 3, 5)]
    target = 255.0 if amount >= 0.0 else 0.0
    weight = abs(float(amount))
    return "#" + "".join(
        f"{int(round(value + (target - value) * weight)):02x}" for value in channels
    )


def _class_of(group: str) -> Optional[str]:
    """Return the clinical class a canonical subgroup belongs to.

    Args:
        group: A subgroup stem such as ``'healthy_bg_cs'``.

    Returns:
        The class name, or ``None`` when the stem names no known class. Matched on the class name
        as a prefix component rather than by a table, so the eight stems and the three classes
        cannot drift apart -- both come from ``labels``.
    """
    for name in CLINICAL_CLASS_COLORS:
        if group == name or group.startswith(f"{name}_"):
            return name
    return None


def _build_subgroup_colors() -> Dict[str, str]:
    """Shade each class's subgroups across :data:`SUBGROUP_TINT_RANGE`, in canonical order.

    Returns:
        Subgroup stem to hex colour. A class contributing one subgroup gets the class colour
        itself rather than an arbitrary end of the range.
    """
    members: Dict[str, List[str]] = {}
    for group in labels.CANONICAL_SUBGROUPS:
        name = _class_of(str(group))
        if name is not None:
            members.setdefault(name, []).append(str(group))

    lightest, darkest = SUBGROUP_TINT_RANGE
    colors: Dict[str, str] = {}
    for name, group_names in members.items():
        count = len(group_names)
        for index, group in enumerate(group_names):
            amount = (
                0.0 if count < 2
                else lightest + (darkest - lightest) * index / float(count - 1)
            )
            colors[group] = _blend(CLINICAL_CLASS_COLORS[name], amount)
    return colors


#: Subgroup stem to hex colour, built once from the two tables above.
SUBGROUP_COLORS: Dict[str, str] = _build_subgroup_colors()


def group_colors(groups: Sequence[str]) -> Dict[str, str]:
    """Return this package's colour for each cohort label.

    The mapping is a **table**, not an assignment pass, which is what makes it order-independent:
    a cohort asked for alone, or among others, or in another order, comes back the same colour, so
    two figures of overlapping cohorts can be put side by side. A label in neither table -- a
    non-canonical shard stem, an unknown class code -- falls back to the shared palette, which is
    an assignment pass and is therefore the only order-dependent part.

    Args:
        groups: The cohort labels appearing in a figure.

    Returns:
        Label to hex colour, covering every label given.
    """
    resolved: Dict[str, str] = {}
    unknown: List[str] = []
    for group in groups:
        name = str(group)
        colour = CLINICAL_CLASS_COLORS.get(name) or SUBGROUP_COLORS.get(name)
        if colour is None:
            unknown.append(name)
        else:
            resolved[name] = colour
    if unknown:
        resolved.update(figures.group_colors(unknown))
    return resolved


# =============================================================================
# The windowed comparison page
# =============================================================================
#: Width in inches of the page below, wider than every other figure this seam builds. Its x axis
#: carries one window per half hour of a whole labour, three violins deep; at the shared default of
#: $9$ in the bodies of a twenty-five-window profile come out narrower than the marks drawn inside
#: them, and the page stops being a distribution figure at all.
WINDOWS_FIGURE_WIDTH = 13.0

#: Height in inches of one violin row of that page. The other two row kinds are fractions of it
#: (:data:`WINDOWS_ROW_RATIOS`), because a significance strip carries one bar per window and an
#: effect heatmap a few rows of cells, and drawn at a violin row's height both were mostly empty.
WINDOWS_ROW_HEIGHT = 2.7

#: Height of a significance strip and of the effect heatmap, as fractions of a violin row.
WINDOWS_ROW_RATIOS = {"violins": 1.0, "strip": 0.42, "effects": 0.8}

#: Width in inches of the windowed comparison page itself, narrower than
#: :data:`WINDOWS_FIGURE_WIDTH`, which the multi-column attribution pages still use: at
#: $13$ in the page's $6.5$ pt type read as a caption under a poster, and $11$ in still leaves
#: every body of a twenty-five-window profile wider than the box drawn inside it.
WINDOWS_PAGE_WIDTH = 11.0


def windowed_comparison_figure(
    readouts: Sequence[Any],
    *,
    groups: Sequence[str],
    bin_width: float,
    min_body_size: int,
    xlabel: str,
    ylabel: str,
    delivery_orientation: bool,
    window_field: str = "time_bin",
) -> Any:
    r"""Build one clock's page: the distributions per window, their significance, and the effects.

    Three questions, one page and one $x$ axis, because they are read together and reading them
    across two files means holding a window's coordinate in mind while changing pages:

    * **What is the distribution** behind each point of the trajectory -- a violin per (window,
      cohort) cell over one value per recording;
    * **is it anything** -- the Holm-adjusted $p$ of that window's omnibus, against $\alpha$,
      directly beneath the violins it describes and on their coordinate;
    * **does it matter** -- Cliff's delta for every cohort pair that survived, in the bottom row.

    Built here rather than in an analysis because **both clocks draw it** and an analysis may not
    import another; and composed out of the shared panels rather than owning its own marks, so a
    violin here is the same mark as a violin anywhere else in the run.

    **The orientation is the caller's, and it is the difference between the two clocks.** Time
    before delivery decreases toward the event, so that axis is inverted and delivery sits at the
    right. Time relative to second-stage onset is signed and reads naturally left to right, with
    the onset marked where it falls.

    Args:
        readouts: One ``(name, cells, record)`` per readout. ``cells`` is that readout's
            ``{group: values}`` per window, **positionally aligned** with the record's own
            ``per_window`` list; ``record`` is the significance record the analysis produced.
        groups: Cohort labels in the order they should be dodged, left to right.
        bin_width: Window width in the x coordinate's units.
        min_body_size: Fewest recordings a cell may have and still be drawn as a density; the
            caller passes the same floor its test excludes a cell at.
        xlabel: X-axis label, naming the clock and its sign convention.
        ylabel: Y-axis label for the violin panels.
        delivery_orientation: ``True`` inverts the axis so delivery sits at the right; ``False``
            keeps the natural direction and marks $x = 0$.
        window_field: The key each per-window record carries its window identifier under, matching
            what the analysis passed to the shared inference.

    Returns:
        The figure, unsaved and unclosed -- the caller renders and closes it.

    Raises:
        ValueError: If a readout's cells and its record's windows are of different lengths, which
            would draw one window's distribution under another window's $p$-value.
    """
    ratios = [
        WINDOWS_ROW_RATIOS["violins"], WINDOWS_ROW_RATIOS["strip"]
    ] * max(len(readouts), 1) + [WINDOWS_ROW_RATIOS["effects"]]
    figure, axes = new_figure(
        len(ratios),
        height_per_row=WINDOWS_ROW_HEIGHT * sum(ratios) / len(ratios),
        width=WINDOWS_PAGE_WIDTH,
    )
    axes[0, 0].get_gridspec().set_height_ratios(ratios)
    order = list(groups)
    colours = group_colors(order)
    # Where each cohort sits on the axis. The effect rows below are laid out by it rather than by
    # the alphabetical order of their labels, so a row reads in the same direction as the pair it
    # names -- more severe against less severe. A cohort the order does not know sorts after one
    # it does, exactly as ``cohort.ordered_groups`` places it.
    position = {group: index for index, group in enumerate(order)}
    effects: List[Dict[str, Any]] = []
    # Whether any window of any readout could be tested at all, which is what the effect row says
    # when it has nothing to draw: "none survived" and "none was testable" are different findings.
    testable = False

    for index, (name, cells, record) in enumerate(readouts):
        per_window = list(record.get("per_window") or [])
        windows = list(cells)
        if len(windows) != len(per_window):
            raise ValueError(
                f"readout {name!r} carries {len(windows)} window(s) of values against "
                f"{len(per_window)} tested window(s); they are positionally aligned, so a "
                f"mismatch would draw one window's distribution under another window's p-value."
            )
        centres = [float(row["bin_center_h"]) for row in per_window]
        testable = testable or any(
            np.isfinite(float(row.get("p_holm", float("nan")))) for row in per_window
        )

        violins = axes[2 * index, 0]
        binned_violin_panel(
            violins, windows, centres,
            groups=order, bin_width=bin_width, min_body_size=min_body_size, colors=colours,
            title=str(name),
            # Every panel names the clock, not only the strip under it: a panel lifted out of the
            # page, or read on its own, is otherwise an unlabelled axis in hours.
            xlabel=xlabel,
            ylabel=ylabel,
        )
        strip = axes[2 * index + 1, 0]
        significance_strip(
            strip, centres, [row.get("p_holm", float("nan")) for row in per_window],
            alpha=float(record.get("alpha", 0.05)),
            bin_width=bin_width,
            # Untitled: the strip sits directly under the violins it tests, and its y label says
            # what the bars are; the test and the correction are in the record and the guide.
            xlabel=xlabel,
        )
        for axis in (violins, strip):
            if delivery_orientation:
                axis.invert_xaxis()
            else:
                axis.axvline(
                    0.0, color=COLOR_GRAY, linestyle=":", linewidth=LINE_REGULAR, zorder=0
                )

        centre_by_key = {
            str(row.get(window_field)): float(row["bin_center_h"]) for row in per_window
        }
        for key, comparisons in (record.get("pairwise") or {}).items():
            for item in comparisons:
                effects.append({
                    "row": f"{name}: {item['left']} vs {item['right']}",
                    # Readout first, then the two cohorts' places on the axis: the row order the
                    # heatmap draws, computed here because this is where both are known.
                    "rank": (
                        index,
                        position.get(str(item["left"]), len(order)),
                        position.get(str(item["right"]), len(order)),
                    ),
                    "centre": centre_by_key.get(str(key), float("nan")),
                    "delta": float(item.get("cliffs_delta", float("nan"))),
                })

    _draw_effect_heatmap(
        figure, axes[-1, 0], effects, xlabel=xlabel, descending=delivery_orientation,
        testable=testable,
    )
    return figure


def _draw_effect_heatmap(
    figure: Any,
    ax: Any,
    effects: Sequence[Dict[str, Any]],
    *,
    xlabel: str,
    descending: bool,
    testable: bool = True,
) -> None:
    """Draw Cliff's delta for every surviving cohort pair, windows across and pairs down.

    The column order follows the panels above rather than the natural sort, so a column of this
    heatmap sits under the window it describes; the ancestor's version does not, and reading it
    against its own bar panel means reversing one of the two by eye. The **row** order is the
    cohort order the pairs were tested in rather than the alphabetical order of their labels, so
    ``hie vs acidosis`` sits above ``acidosis vs healthy`` here as it does in the pairwise CSV,
    and the whole page -- violins, columns and rows alike -- runs worst to least severe.

    Args:
        figure: The parent figure, for the colourbar.
        ax: Target axes.
        effects: ``{'row', 'rank', 'centre', 'delta'}`` per surviving comparison, ``rank`` being
            the caller's own (readout, left cohort, right cohort) position tuple.
        xlabel: X-axis label, matching the panels above.
        descending: Whether the windows run right to left, as the delivery clock does.
        testable: Whether any window was testable at all. With nothing to draw, the panel says
            which of the two reasons it is -- in place of an empty heatmap on a meaningless
            $[0, 1]$ axis.
    """
    # Keyed on the smallest rank a row was seen with, because one pair can survive in several
    # windows and each of them carries the same rank anyway. A row the caller did not rank sorts
    # after every one it did and then by its label -- never dropped, the convention every cohort
    # order in this package follows for a label it does not know.
    rank_by_row: Dict[str, Any] = {}
    for item in effects:
        label = str(item["row"])
        rank = tuple(item.get("rank") or (float("inf"),))
        if label not in rank_by_row or rank < rank_by_row[label]:
            rank_by_row[label] = rank
    rows = sorted(rank_by_row, key=lambda label: (rank_by_row[label], label))
    columns = sorted(
        {float(item["centre"]) for item in effects if np.isfinite(item["centre"])},
        reverse=bool(descending),
    )
    if not rows or not columns:
        ax.set_title("Effect size")
        ax.set_xlabel(xlabel)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5, 0.5,
            "no pair significant" if testable else "not testable",
            transform=ax.transAxes, ha="center", va="center", fontstyle="italic",
            fontsize=FONT_NOTE, color=COLOR_GRAY,
        )
        style_axes(ax, grid="none")
        return

    field = np.full((len(rows), len(columns)), np.nan)
    for item in effects:
        if np.isfinite(item["centre"]):
            field[rows.index(str(item["row"])), columns.index(float(item["centre"]))] = item["delta"]
    heatmap_with_colorbar(
        figure, ax, field,
        title="Effect size",
        symmetric=True, colorbar_label="Cliff's $\\delta$",
    )
    figures.label_rows(ax, rows)
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels([f"{value:g}" for value in columns], fontsize=FONT_SMALL)
    ax.set_xlabel(xlabel)


__all__ = [
    "BODY_ALPHA",
    "CLINICAL_CLASS_COLORS",
    "PAPER_LINE_PALETTE",
    "PAPER_PALETTE",
    "PAPER_STYLE",
    "COLOR_MAGENTA",
    "FIGURE_WIDTH",
    "LINE_PALETTE",
    "PANEL_HEIGHT",
    "SERIES_STYLES",
    "integer_counts",
    "panel_grid",
    "COEFFICIENT_LAG_AXIS_LABEL",
    "GROUP_DELAY_CAVEAT",
    "GROUP_DELAY_NOTE",
    "COLOR_BLACK",
    "COLOR_BLUE",
    "COLOR_GRAY",
    "COLOR_GREEN",
    "COLOR_LIGHT_GRAY",
    "COLOR_ORANGE",
    "COLOR_PURPLE",
    "COLOR_VERMILLION",
    "EMPTY_NOTE",
    "FONT_LABEL",
    "FONT_NOTE",
    "FONT_SMALL",
    "FONT_TINY",
    "LINE_EMPHASIS",
    "LINE_HAIRLINE",
    "LINE_HEAVY",
    "LINE_REGULAR",
    "LINE_THIN",
    "STYLE_REFINEMENT",
    "SUBGROUP_COLORS",
    "SUBGROUP_TINT_RANGE",
    "WINDOWS_FIGURE_WIDTH",
    "WINDOWS_PAGE_WIDTH",
    "WINDOWS_ROW_HEIGHT",
    "WINDOWS_ROW_RATIOS",
    "binned_violin_panel",
    "caveat_note",
    "legend_strip",
    "legend_with_headroom",
    "mark_laid_out",
    "configure_figure_style",
    "figure_filename",
    "group_colors",
    "grouped_violin_figure",
    "heatmap_with_colorbar",
    "histogram_panel",
    "multi_line_panel",
    "new_figure",
    "render_figure",
    "ribbon_plot",
    "significance_strip",
    "style_axes",
    "violin_panel",
    "windowed_comparison_figure",
]
