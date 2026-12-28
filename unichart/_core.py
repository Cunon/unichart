import copy
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.colors as pcolors
import plotly.express as px
import plotly.io as pio
from plotly.subplots import make_subplots
from scipy.interpolate import interp1d
import warnings
import numbers
# Jupyter is optional: plain scripts and browser (Pyodide) environments import
# unichart without ipywidgets/IPython installed. `display` degrades to print;
# a shimmed IPython.display (e.g. the web terminal's) is used when present.
try:
    import ipywidgets as widgets
except ImportError:
    widgets = None
try:
    from IPython.display import display, clear_output, HTML
    _IPYTHON_DISPLAY, _FALLBACK_DISPLAY = display, None
except ImportError:
    def display(*objs, **kwargs):
        for obj in objs:
            print(getattr(obj, 'data', obj))
    _IPYTHON_DISPLAY, _FALLBACK_DISPLAY = None, display

    def clear_output(*args, **kwargs):
        pass

    class HTML:
        def __init__(self, data=''):
            self.data = data


def _display_renders():
    """Whether ``display(fig)`` would actually render rather than print a repr:
    a Jupyter kernel is live, or ``display`` has been rebound (the web
    terminal's capture shim). Lets optional displays — load_session's replay —
    stay quiet in plain scripts."""
    if display is _FALLBACK_DISPLAY:
        return False
    if display is _IPYTHON_DISPLAY:
        try:
            from IPython import get_ipython
            return get_ipython() is not None
        except ImportError:
            return False
    return True
import re
import inspect
from collections.abc import Mapping
from scipy.interpolate import griddata, RegularGridInterpolator
import functools
import itertools
import contextlib
import contextvars
import gc
import json
import keyword
import os
import sys
import base64
import html
import struct
import textwrap
import zlib
from datetime import datetime
from pathlib import Path

# -----------------------------------------------------------------------------
# Help coloring
# -----------------------------------------------------------------------------
# ``help()`` prints ANSI so one code path serves every front end: a real
# terminal renders it, the explorer's web terminal converts it to spans, and
# anything that can't gets plain text. The ~10 lines of gating are duplicated
# from unichart.cli rather than imported — the CLI depends on this module, not
# the other way around.
#
# _HELP_COLOR is the override the explorer terminal sets: it runs commands under
# redirect_stdout, so auto-detection there would always see "not a tty".
_HELP_COLOR = None                      # None = auto, True/False = forced

try:
    from IPython import get_ipython as _get_ipython
except ImportError:                     # plain script / Pyodide
    _get_ipython = None

_HELP_ANSI = {
    'head': '\033[1;33m',               # section headings
    'label': '\033[1m',                 # category / group labels
    'name': '\033[36m',                 # method and attribute names
    'sig': '\033[2m',                   # signatures, types, section underlines
    'lit': '\033[32m',                  # ``literals`` in a docstring
    'off': '\033[0m',
}

# Docstring structure, numpydoc-style: a heading is any line underlined with
# dashes, a parameter is `name : type` at the left margin, and ``...`` marks a
# literal. Painting is line-at-a-time and never nested — an inner reset would
# cut a heading's color short halfway through the line.
#
# A literal's backticks are dropped when it is painted: the color already says
# "this is code", and the markup is noise on screen. Uncolored output keeps
# them, so piped text stays the docstring as written.
_DOC_RULE_RE = re.compile(r'^-{3,}\s*$')
_DOC_PARAM_RE = re.compile(r'^([A-Za-z_*][\w, *]*) : (.+)$')
# Bounded so an unbalanced pair can't swallow half a docstring; [^`] spans
# newlines on purpose, because a literal often wraps across two lines.
_DOC_LITERAL_RE = re.compile(r'``[^`]{1,160}``')


def _color_docstring(text):
    """Paint a docstring's headings, parameter names/types and literals."""
    if not _help_color_on():
        return text
    def unmark(fragment):
        # Headings and parameter types carry their own color, so their
        # literals only need the markup dropped.
        return _DOC_LITERAL_RE.sub(lambda m: m.group(0)[2:-2], fragment)

    lines = text.split('\n')
    painted, body = [], []

    def flush():
        # Prose is painted a block at a time, not a line at a time: a literal
        # that wraps across two lines is one match only if the regex can see
        # both of them.
        if body:
            painted.append(_DOC_LITERAL_RE.sub(
                lambda m: _hc(m.group(0)[2:-2], 'lit'), '\n'.join(body)))
            body.clear()

    for i, line in enumerate(lines):
        following = lines[i + 1] if i + 1 < len(lines) else ''
        if line.strip() and _DOC_RULE_RE.match(following):
            flush()
            painted.append(_hc(unmark(line), 'head'))
        elif _DOC_RULE_RE.match(line):
            flush()
            painted.append(_hc(line, 'sig'))
        elif _DOC_PARAM_RE.match(line):
            flush()
            name, kind = _DOC_PARAM_RE.match(line).groups()
            painted.append(f"{_hc(name, 'name')} : {_hc(unmark(kind), 'sig')}")
        else:
            body.append(line)
    flush()
    return '\n'.join(painted)


def _help_color_on():
    """Whether ``help()`` should emit ANSI right now."""
    if _HELP_COLOR is not None:
        return bool(_HELP_COLOR)
    if os.environ.get('NO_COLOR'):      # set and non-empty, per no-color.org
        return False
    if os.environ.get('TERM') == 'dumb':
        return False
    try:
        if sys.stdout.isatty():
            return True
    except Exception:
        pass
    # A Jupyter kernel renders ANSI in stream output — IPython's own tracebacks
    # are colored the same way — so a notebook gets color even though its
    # stdout is not a tty. (_get_ipython is resolved at import: help() asks this
    # question once per painted fragment, a few hundred times a call.)
    if _get_ipython is None:
        return False
    try:
        shell = _get_ipython()
    except Exception:
        return False
    return shell is not None and type(shell).__name__ == 'ZMQInteractiveShell'


def _hc(text, key):
    """``text`` wrapped in the ANSI for ``key``, or unchanged when off."""
    if not _help_color_on():
        return text
    return f"{_HELP_ANSI[key]}{text}{_HELP_ANSI['off']}"


# -----------------------------------------------------------------------------
# Constants & Mappers (Translation Layer)
# -----------------------------------------------------------------------------

MARKER_MAP_MPL_TO_PLOTLY = {
    'o': 'circle', 's': 'square', 'D': 'diamond', 'd': 'diamond-tall',
    'v': 'triangle-down', '^': 'triangle-up', '<': 'triangle-left', '>': 'triangle-right',
    'p': 'pentagon', '*': 'star', 'h': 'hexagon', 'H': 'hexagon2',
    'x': 'x', 'X': 'x-thin', '+': 'cross', '|': 'line-ns', '_': 'line-ew', '.': 'circle-dot'
}

LINESTYLE_MAP_MPL_TO_PLOTLY = {
    '-': 'solid', '--': 'dash', '-.': 'dashdot', ':': 'dot',
    'None': None, ' ': None, '': None
}

# Dash patterns Plotly accepts for gridlines (axis.griddash). Matplotlib-style
# aliases ('-', '--', ...) are also accepted via LINESTYLE_MAP_MPL_TO_PLOTLY.
GRID_DASH_OPTIONS = ('solid', 'dot', 'dash', 'longdash', 'dashdot', 'longdashdot')

FONT_SIZE_MAP = {
    'xs':     8,
    'xsmall': 8,
    'sm':     10,
    'small':  10,
    'md':     12,
    'medium': 12,
    'base':   12,
    'lg':     14,
    'large':  14,
    'xl':     18,
    'xlarge': 18,
    'xxl':    24,
    '2xl':    24,
    'xxxl':   28,
    '3xl':    28,
    'huge':   32,
}

def get_plotly_marker(mpl_marker):
    # Pass through if already a Plotly-native name
    if mpl_marker in MARKER_MAP_MPL_TO_PLOTLY.values():
        return mpl_marker
    return MARKER_MAP_MPL_TO_PLOTLY.get(mpl_marker, 'circle')

def get_plotly_linestyle(mpl_style):
    # Pass through if already a Plotly-native name
    if mpl_style in LINESTYLE_MAP_MPL_TO_PLOTLY.values():
        return mpl_style
    return LINESTYLE_MAP_MPL_TO_PLOTLY.get(mpl_style, 'solid')

def validate_color(value):
    """Return True if value is a string (Plotly accepts named colors, hex, and rgb strings)."""
    if not isinstance(value, str):
        return False
    return True

def validate_marker(value):
    return value in MARKER_MAP_MPL_TO_PLOTLY or value is None

def validate_linestyle(value):
    return value in LINESTYLE_MAP_MPL_TO_PLOTLY or value is None

def marker_map(index):
    markers = list(MARKER_MAP_MPL_TO_PLOTLY.keys())
    return markers[index % len(markers)]


# -----------------------------------------------------------------------------
# Plot styles (Plotly look vs. Matplotlib look)
# -----------------------------------------------------------------------------
# unichart draws through Plotly, whose house style is recognizable: no axis
# spines, a drawn zero line, its own color cycle and font. Figures are styled to
# approximate Matplotlib's rcParams defaults instead, so they sit next to
# Matplotlib output without reading as foreign. ``uc.set_plot_style('plotly')``
# opts back into Plotly's native look.
#
# It takes two halves, because a Plotly template can only carry *layout*
# defaults:
#   * layout    — the templates below (backgrounds, spines, ticks, grid, fonts),
#                 applied to the finished figure in UnichartNotebook._finalize.
#   * per-trace — color and markersize live on each Dataset and are written
#                 explicitly into every trace, so no template can reach them;
#                 set_plot_style swaps color_map / default_format instead.

PLOT_STYLES = ('matplotlib', 'plotly')

# What a fresh UnichartNotebook starts with, and what reset_format('defaults')
# returns to.
DEFAULT_PLOT_STYLE = 'matplotlib'

_PLOT_STYLE_ALIASES = {
    'matplotlib': 'matplotlib', 'mpl': 'matplotlib',
    'pyplot': 'matplotlib', 'plt': 'matplotlib',
    'plotly': 'plotly',
    # 'default'/'reset' track DEFAULT_PLOT_STYLE, so they keep meaning "however
    # unichart ships" rather than naming one particular look.
    'default': DEFAULT_PLOT_STYLE, 'reset': DEFAULT_PLOT_STYLE,
}

# Matplotlib's default property cycle (rcParams['axes.prop_cycle'] — "tab10").
# Spelled out rather than pulled from px.colors.qualitative so the values are
# readable here and don't ride on Plotly's palette naming.
MPL_COLOR_CYCLE = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
]

# rcParams['font.family'] resolves to DejaVu Sans; the rest are fallbacks for
# machines without it (browsers render these figures, not Matplotlib).
MPL_FONT_FAMILY = 'DejaVu Sans, Verdana, Geneva, sans-serif'

# Matplotlib font sizes are points at the figure DPI; Plotly's are pixels.
# unichart maps one figsize inch to 100 px (see _base_layout), which is
# Matplotlib's own default DPI, so points convert as px = pt * 100 / 72.
_MPL_PT_TO_PX = 100.0 / 72.0


def _mpl_px(points):
    """Matplotlib points -> unichart pixels (at the 100 px/inch figure scale)."""
    return round(points * _MPL_PT_TO_PX, 1)


# rcParams sizes mapped onto unichart's font slots (see set_font_sizes):
# figure.titlesize and axes.titlesize are 'large' (12 pt), the rest 'medium'
# (10 pt) against font.size = 10. These are *style defaults* — an explicit
# set_font_sizes value always wins (resolved in _font_size).
MPL_FONT_SIZES = {
    'suptitle_size':      _mpl_px(12),
    'subplot_title_size': _mpl_px(12),
    'axes_title_size':    _mpl_px(10),
    'axes_tick_size':     _mpl_px(10),
    'legend_size':        _mpl_px(10),
    'footer_size':        _mpl_px(10),
    'colorbar_size':      _mpl_px(10),
    'hover_size':         _mpl_px(10),
}

# Per-dataset defaults the Matplotlib style overrides: rcParams['lines.markersize']
# is 6 pt (~8.3 px) against unichart's 10, and rcParams['image.cmap'] is viridis
# against unichart's Jet (contours and hue-colored scatters write the colorscale
# explicitly per trace, so no template can reach it). lines.linewidth (1.5 pt
# ~= 2.1 px) already rounds to unichart's default of 2, so linewidth is
# deliberately left alone rather than clobbered for nothing.
MPL_DATASET_FORMAT = {'markersize': _mpl_px(6), 'hue_palette': 'Viridis'}

_MPL_TEMPLATE = 'unichart_matplotlib'
_MPL_TEMPLATE_DARK = 'unichart_matplotlib_dark'


def _build_mpl_template(darkmode):
    """A Plotly template approximating Matplotlib's default rcParams (light) or
    its ``dark_background`` style (dark), layered over Plotly's own
    plotly_white / plotly_dark so unset attributes keep sane values.

    Faithful to Matplotlib: white/black figure and axes face colors, black/white
    spines on all four sides (axes.spines.* default True, axes.linewidth 0.8),
    outward ticks (xtick.direction 'out', major.size 3.5, width 0.8), *no* zero
    lines, the tab10 color cycle, viridis as the default colormap, DejaVu Sans,
    and a light-gray legend frame (legend.edgecolor '0.8').

    Deliberate departures:
      * Grid *visibility* is left to unichart's own ``grid=`` argument (default
        on) rather than Matplotlib's axes.grid=False, so the style can't fight
        an explicit per-plot choice; only its color/width is styled to match
        (linewidth 0.8, solid), at half the opacity of Matplotlib's grid.color
        '0.8' so the grid sits further behind the data. Override via uc.grid().
      * Dark mode keeps the tab10 cycle and dims the grid (a translucent gray
        rather than dark_background's white grid), with the pastel cycle also
        dropped.
    """
    tpl = copy.deepcopy(pio.templates['plotly_dark' if darkmode else 'plotly_white'])
    ink = 'white' if darkmode else 'black'          # axes.edgecolor / text.color
    face = 'black' if darkmode else 'white'         # figure/axes.facecolor
    # ~#b0b0b0 / #555555 at 50% alpha; translucency keeps the grid visually
    # behind dense data instead of competing with it.
    grid = 'rgba(85,85,85,0.5)' if darkmode else 'rgba(176,176,176,0.5)'
    viridis = list(pcolors.sequential.Viridis)      # rcParams['image.cmap']

    axis = dict(
        showline=True, linecolor=ink, linewidth=0.8, mirror=True,
        ticks='outside', tickcolor=ink, ticklen=3.5, tickwidth=0.8,
        zeroline=False,
        showgrid=True, gridcolor=grid, gridwidth=0.8, griddash='solid',
    )
    polar_grid = dict(showgrid=True, gridcolor=grid, gridwidth=0.8, griddash='solid')
    tpl.layout.update(
        font=dict(family=MPL_FONT_FAMILY, color=ink),
        paper_bgcolor=face,
        plot_bgcolor=face,
        colorway=MPL_COLOR_CYCLE,
        colorscale=dict(sequential=viridis, sequentialminus=viridis[::-1]),
        xaxis=axis,
        yaxis=axis,
        # Polar axes as Matplotlib draws them: the outer circle is the spine,
        # angle ticks point out of it, and the radius labels run along a
        # spoke-free line at 22.5 degrees (rlabel_position) with no line,
        # level and about five of them. Left to itself Plotly crowds a small
        # disc with ten labels and then turns them 90 degrees, which stacks
        # their digits into a column along the line.
        polar=dict(
            bgcolor=face,
            angularaxis=dict(showline=True, linecolor=ink, linewidth=0.8,
                             ticks='outside', tickcolor=ink, ticklen=3.5,
                             tickwidth=0.8, **polar_grid),
            radialaxis=dict(showline=False, ticks='', angle=22.5, tickangle=0,
                            nticks=5, **polar_grid),
        ),
        legend=dict(bgcolor=face, bordercolor='#cccccc', borderwidth=0.8),
    )
    return tpl


def _register_plot_style_templates():
    """Register the Matplotlib-flavored templates with Plotly (idempotent), so
    they can be referred to by name anywhere a template name is accepted."""
    pio.templates[_MPL_TEMPLATE] = _build_mpl_template(False)
    pio.templates[_MPL_TEMPLATE_DARK] = _build_mpl_template(True)


_register_plot_style_templates()


class CyclicList(list):
    """A ``list`` whose *integer* indexing wraps around (cycles) modulo its
    length, so a short map still answers any index:

        >>> CyclicList(['a', 'b'])[3]
        'b'

    Slicing and all other list behavior are unchanged. An empty CyclicList
    raises ``IndexError`` on integer access, like a normal empty list.
    """

    def __getitem__(self, index):
        if isinstance(index, int) and len(self):
            return super().__getitem__(index % len(self))
        return super().__getitem__(index)

def _generate_contour_grid(x_data, y_data, z_data, res=100, method='linear'):
    """
    Interpolates scattered x, y, z data into a uniform 2D grid for contour plotting.
    Leaves data outside the convex hull as NaN.
    """
    valid = ~(np.isnan(x_data) | np.isnan(y_data) | np.isnan(z_data))
    x_val = x_data[valid]
    y_val = y_data[valid]
    z_val = z_data[valid]

    if len(x_val) < 4:
        return x_val.values, y_val.values, z_val.values

    xi = np.linspace(x_val.min(), x_val.max(), res)
    yi = np.linspace(y_val.min(), y_val.max(), res)
    xi_grid, yi_grid = np.meshgrid(xi, yi)

    zi_grid = griddata((x_val, y_val), z_val, (xi_grid, yi_grid), method=method)

    return xi, yi, zi_grid

# -----------------------------------------------------------------------------
# Private Helpers
# -----------------------------------------------------------------------------

def _calc_grid(n, nrows, ncols):
    if nrows is None and ncols is None:
        ncols = min(3, max(1, int(np.ceil(np.sqrt(n)))))
        nrows = int(np.ceil(n / ncols))
    elif nrows is None:
        nrows = int(np.ceil(n / ncols))
    elif ncols is None:
        ncols = int(np.ceil(n / nrows))
    return nrows, ncols


# Subplot spacing. Plotly's make_subplots defaults are fractions of the paper
# area that shrink with the grid (0.3/(rows-1) vertically, 0.2/(cols-1)
# horizontally): a third of the figure on a 2-row grid, too little to fit a
# subplot title plus tick labels on a 6-row one. unichart instead budgets a
# fixed number of pixels per gap and converts that to the fraction
# make_subplots wants, so a gap is the same physical size whatever the grid.
_SUBPLOT_HSPACE_PX = 80   # y tick labels + y title of the panel to the right
_SUBPLOT_VSPACE_PX = 70   # x tick labels + x title above, subplot title below
# Paper-area estimate when nothing is pinned: figsize minus the default
# margins (80 left/right; a title/legend band plus 80 at the bottom).
_SUBPLOT_MARGIN_W_PX = 160
_SUBPLOT_MARGIN_H_PX = 180
# Never let the gaps eat more than this share of the paper, so a crowded grid
# degrades to cramped panels rather than a make_subplots ValueError.
_SUBPLOT_MAX_GAP_SHARE = 0.6


def _parse_spacing(name, val):
    """Normalize an ``hspace``/``vspace`` value to ``('px', n)`` or
    ``('frac', f)``; ``None`` passes through. Numbers below 1 are a fraction
    of the plot area (Plotly's convention); 1 and above are pixels. Strings
    may carry a ``px`` suffix (``'60px'``)."""
    if val is None:
        return None
    unit = None
    if isinstance(val, str):
        txt = val.strip().lower()
        if txt.endswith('px'):
            txt, unit = txt[:-2].strip(), 'px'
        try:
            val = float(txt)
        except ValueError:
            raise ValueError(
                f"{name} must be a number (fraction < 1, or pixels >= 1) or a "
                f"string like '60px', got {val!r}") from None
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise TypeError(f"{name} must be numeric, got {type(val).__name__}")
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    if unit == 'px' or val >= 1:
        return ('px', float(val))
    return ('frac', float(val))


def _subplot_spacing(nrows, ncols, figsize, hspace=None, vspace=None,
                     spacing_ref=None, h_px=None, v_px=None):
    """``make_subplots`` spacing kwargs for an ``nrows`` x ``ncols`` grid.

    ``hspace``/``vspace`` are the user values (see ``_parse_spacing``); a
    ``None`` falls back to the pixel budget ``h_px``/``v_px`` (a caller that
    needs extra room, e.g. for per-panel colorbars, raises it) or the module
    defaults. A pixel gap is converted against ``spacing_ref``, which says
    what the paper will be: ``{'panel': (w, h)}`` when ``set_plot_size`` pins
    each panel (the paper is then ``n`` panels plus ``n-1`` gaps),
    ``{'paper': (w, h)}`` when it pins the whole grid, or ``None`` to
    estimate from ``figsize``. Either entry may hold ``None`` for an unpinned
    dimension, which then also falls back to the ``figsize`` estimate.
    """
    ref = spacing_ref or {}
    fig_w = (figsize[0] * 100 if figsize else 1200) - _SUBPLOT_MARGIN_W_PX
    fig_h = (figsize[1] * 100 if figsize else 800) - _SUBPLOT_MARGIN_H_PX
    out = {}
    for key, n, val, default, ref_idx, fig_px in (
            ('horizontal_spacing', ncols, hspace, h_px or _SUBPLOT_HSPACE_PX, 0, fig_w),
            ('vertical_spacing', nrows, vspace, v_px or _SUBPLOT_VSPACE_PX, 1, fig_h)):
        if n < 2:
            continue
        kind, amount = _parse_spacing(key, val) or ('px', default)
        if kind == 'px':
            panel = (ref.get('panel') or (None, None))[ref_idx]
            paper = (ref.get('paper') or (None, None))[ref_idx]
            if panel is not None:
                # Plotly's spacing is per gap; the paper is n panels + n-1 gaps.
                frac = amount / (n * panel + (n - 1) * amount)
            else:
                frac = amount / max(paper or fig_px, 1.0)
        else:
            frac = amount
        cap = _SUBPLOT_MAX_GAP_SHARE / (n - 1)
        if frac > cap:
            warnings.warn(
                f"{key} of {frac:.3f} leaves too little room for {n} "
                f"{'columns' if ref_idx == 0 else 'rows'}; clamped to {cap:.3f}. "
                "Use a larger figsize, set_plot_size, or a smaller hspace/vspace.",
                UserWarning, stacklevel=3)
            frac = cap
        out[key] = frac
    return out

# Top-of-figure spacing estimates (px) used to reserve room for a (possibly
# multi-line) suptitle above a horizontal "above" legend so the legend can't
# grow up into the title. Per-line title height scales with the title font size:
# _base_layout assumes the default font, and _apply_fonts re-reserves the space
# once a custom suptitle size (set via set_font_sizes) is known.
_TITLE_TOP_PAD = 12             # gap above the first title line
_DEFAULT_TITLE_FONT_PX = 18     # approximates Plotly's default suptitle font
_TITLE_LINE_FACTOR = 1.45       # title line height = font size * this
# yanchor='top' lowers a title by Plotly's cap shift (dy=0.7em on the <text>)
# so its first line hangs below the anchor. A multi-line title is drawn as
# <tspan>s whose own dy overrides that, which leaves the first line's
# *baseline* on the anchor and its glyphs sticking out above the figure. So a
# multi-line title is anchored this many ems lower to land where one line does.
_TITLE_CAP_SHIFT = 0.7
_LEGEND_ROW_PX = 26             # space reserved per legend row
# Built-in gaps title→legend and legend→plot (or →the top row's subplot
# titles). set_default_format(title_gap=, legend_gap=) overrides each.
_LEGEND_GAP    = 12
# Subplot titles hang above their panel's top edge (make_subplots anchors them
# yanchor='bottom' there), so the top row's sit in the top margin and need
# room of their own. Plotly sets annotation lines 1.3 em apart and pads the
# text by borderpad (1 px) on each side.
_SUBPLOT_TITLE_LINE_FACTOR = 1.3
_SUBPLOT_TITLE_PAD_PX = 2
_DEFAULT_SUBPLOT_TITLE_FONT_PX = 16   # make_subplots' subplot-title font
# Extra top margin reserved only when set_plot_size is pinning the height:
# Plotly's rendered legend runs taller than _LEGEND_ROW_PX, and without the
# slack its autoexpand takes the difference out of the plot area.
_PINNED_TOP_SLACK = 12
_PINNED_ROW_SLACK = 4           # ...growing with each reserved legend row
# Legend height cap (px) that switches off Plotly's legend scrollbar. Left to
# itself Plotly caps a horizontal legend at 50% of the figure height and a side
# legend at the plot height, then scrolls — which an image can't do. See
# UnichartNotebook._fit_full_legend.
_FULL_LEGEND_MAXHEIGHT = 100_000
# Legend entry/column widths used only on the pinned path (see
# UnichartNotebook._legend_row_estimate). _legend_rows leans small on purpose —
# a little overlap is cheap when Plotly's autoexpand can absorb it — but here
# under-reserving shrinks the pinned plot area, so these are calibrated against
# the legend Plotly actually renders. A grouped legend's columns are narrower
# per character than a flowed entry but carry more fixed padding.
# Horizontal room (px) one extra right-hand y axis needs for its tick labels and
# its rotated title. Stacked extra axes were historically spaced by a fixed
# *fraction* of the plot area, so the room per axis shrank with the plot: at a
# small figsize — or under a set_plot_size pin — one axis's tick labels land on
# top of the next axis's title. 51px is exactly what a default-size figure
# already produces (and reads cleanly at), so the floor is invisible there and
# only bites where the plot has actually been squeezed.
_YAXIS_SLOT_PX = 51


def _yaxis_slot_fraction(default_fraction, plot_width_px):
    """Paper fraction to leave between stacked right-hand y axes.

    Widens the historical fraction only where it would fall below
    ``_YAXIS_SLOT_PX``, so wide figures keep exactly the layout they had and
    only the cramped ones move."""
    if not plot_width_px or plot_width_px <= 0:
        return default_fraction
    return max(default_fraction, _YAXIS_SLOT_PX / plot_width_px)


# Per-axis width estimate (_yaxis_content_px). Plotly draws tick digits at
# roughly 0.6 em, pads them ~3px off the tick, and sets a rotated axis title
# about one title line beyond the labels. A default axis title is 1.2x the
# figure font (Plotly's Lib.bigFont); the figure font defaults to 12px.
_YAXIS_CHAR_EM = 0.6
_YAXIS_TICK_TARGET = 8          # Plotly's auto nticks for a ~500px tall axis
_YAXIS_TITLE_GAP_PX = 12
_YAXIS_TRAILING_GAP_PX = 8


def _nice_tick_step(span, target=_YAXIS_TICK_TARGET):
    """The 1/2/2.5/5 x 10^k step Plotly would pick for about ``target`` ticks."""
    raw = span / max(target, 1)
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def _tick_label_chars(lo, hi):
    """Length of the widest tick label Plotly's default format gives ``lo..hi``:
    plain decimals, an SI suffix (``124k``, ``1.5M``) once the axis reaches
    1e4, and exponent form for very small magnitudes."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 4
    if hi < lo:
        lo, hi = hi, lo
    span = hi - lo
    if span <= 0:
        span = abs(hi) or 1.0
        lo, hi = lo - span / 2, hi + span / 2
    step = _nice_tick_step(span)
    big = max(abs(lo), abs(hi))
    if big >= 1e4:
        power = min(int(np.log10(big) // 3) * 3, 12)
        scale, suffix = 10.0 ** power, 1
    elif big < 1e-4:
        # "1.25e-5": mantissa digits plus the exponent
        mant = step / 10 ** np.floor(np.log10(big))
        dec = max(0, -int(np.floor(np.log10(mant) + 1e-9)))
        return 1 + (1 + dec if dec else 0) + 4 + (lo < 0)
    else:
        scale, suffix = 1.0, 0
    s = step / scale
    dec = max(0, -int(np.floor(np.log10(s) + 1e-9)))
    if abs(s / 10 ** -dec - round(s / 10 ** -dec)) > 1e-6:
        dec += 1                      # a 2.5 step needs one more digit
    first = np.ceil(lo / step) * step
    ticks = np.arange(first, hi + step * 1e-6, step)[:50] / scale
    if not len(ticks):
        ticks = np.array([lo, hi]) / scale
    return max(len(f"{t:.{dec}f}") for t in ticks) + suffix


def _resolved_size(*sizes, default=12):
    for s in sizes:
        if s is not None:
            return s
    return default


def _yaxis_content_px(fig, key):
    """Pixels a right-hand y axis needs beyond its axis line: outside ticks,
    its widest tick label, and its rotated title. Read off the finished figure
    (ranges, traces, the style template's ticks, the applied font sizes) so it
    agrees with what Plotly will draw. Floored at ``_YAXIS_SLOT_PX``."""
    ax = fig.layout[key]
    tpl_ax = fig.layout.template.layout.yaxis if fig.layout.template else None
    base_font = _resolved_size(fig.layout.font.size,
                               fig.layout.template.layout.font.size
                               if fig.layout.template else None)
    tick_px = _resolved_size(ax.tickfont.size, tpl_ax.tickfont.size if tpl_ax else None,
                             default=base_font)
    title_px = _resolved_size(ax.title.font.size,
                              tpl_ax.title.font.size if tpl_ax else None,
                              default=round(base_font * 1.2))
    ticks = ax.ticks if ax.ticks is not None else (tpl_ax.ticks if tpl_ax else None)
    ticklen = _resolved_size(ax.ticklen, tpl_ax.ticklen if tpl_ax else None, default=5)

    if ax.showticklabels is False:
        chars = 0
    elif ax.range is not None and ax.type != 'log':
        chars = _tick_label_chars(float(ax.range[0]), float(ax.range[1]))
    else:
        refs = _axis_followers(fig, 'y' + key[5:])
        vals, has_bar = [], False
        for tr in fig.data:
            if (getattr(tr, 'yaxis', None) or 'y') not in refs:
                continue
            y = getattr(tr, 'y', None)
            if y is None:
                continue
            arr = pd.to_numeric(pd.Series(np.asarray(y).ravel()), errors='coerce').dropna()
            if len(arr):
                vals += [arr.min(), arr.max()]
            has_bar = has_bar or tr.type == 'bar'
        if not vals:
            chars = 4
        else:
            lo, hi = min(vals), max(vals)
            if has_bar:
                lo, hi = min(lo, 0.0), max(hi, 0.0)
            if ax.type == 'log' and lo > 0:
                lo, hi = np.floor(np.log10(lo)), np.ceil(np.log10(hi))
                chars = _tick_label_chars(10 ** lo, 10 ** hi)
            else:
                pad = (hi - lo) * 0.05
                chars = _tick_label_chars(lo - pad, hi + pad)

    if ax.showticklabels is not False:
        chars += len(ax.ticksuffix or '')

    width = (ticklen if ticks == 'outside' else 0) + 3 + chars * tick_px * _YAXIS_CHAR_EM
    if ax.title.text:
        width += _YAXIS_TITLE_GAP_PX + title_px
    width += _YAXIS_TRAILING_GAP_PX
    return max(_YAXIS_SLOT_PX, int(np.ceil(width)))


_PINNED_ENTRY_BASE_PX = 40
_PINNED_ENTRY_CHAR_PX = 10
_PINNED_GROUP_BASE_PX = 46
_PINNED_GROUP_CHAR_PX = 7
# Full-legend size estimates (UnichartNotebook._fit_full_legend), calibrated
# against legends Plotly rendered. A legend row is the legend font's line
# height (with a floor) plus padding, and every legend group is followed by
# Plotly's default tracegroupgap. Across a horizontal legend an entry takes its
# glyph and padding plus ~0.5 font-px per character, and a group column ~0.45
# font-px per character of its title, both including Plotly's itemgap; they
# lean wide, since over-estimating only leaves whitespace.
_FULL_ROW_LINE_FACTOR = 1.3
_FULL_ROW_MIN_PX = 16
_FULL_ROW_PAD_PX = 3
_FULL_GROUP_GAP_PX = 10
_FULL_LEGEND_PAD_PX = 2
_FULL_ENTRY_BASE_PX = 50
_FULL_ENTRY_CHAR_EM = 0.5
_FULL_GROUP_BASE_PX = 30
_FULL_GROUP_CHAR_EM = 0.45


def _flow_rows(widths, usable):
    """Greedy wrap: how many rows a run of items of these pixel widths takes
    at ``usable`` px per row. Shared by both legend-layout estimates."""
    rows, cur = 1, 0
    for w in widths:
        if cur + min(w, usable) > usable:
            rows, cur = rows + 1, min(w, usable)
        else:
            cur += min(w, usable)
    return rows
_LEGEND_ENTRY_BASE_PX = 34      # legend glyph + inter-entry padding
_LEGEND_CHAR_PX = 7             # approx px per character of entry text


def _legend_rows(names, fig_width_px):
    """Estimate how many rows a horizontal legend with these entry names wraps
    to at the given figure width. Plotly does the real wrapping in JS, so this
    is a greedy approximation that leans slightly generous — under-reserving
    makes the legend overlap the subplot titles, over-reserving just adds a
    little whitespace."""
    if not names:
        return 1
    usable = max(200, (fig_width_px or 1200) - 40)
    rows, cur = 1, 0
    for n in names:
        w = min(_LEGEND_ENTRY_BASE_PX + _LEGEND_CHAR_PX * len(str(n)), usable)
        if cur + w > usable:
            rows, cur = rows + 1, w
        else:
            cur += w
    return rows


def _title_lines(text):
    """Number of rendered lines in a Plotly title string. Counts <br> and
    treats a literal newline as a line break too (it is normalized to <br>
    elsewhere before rendering)."""
    if not text:
        return 1
    return text.replace('\n', '<br>').count('<br>') + 1


def _subplot_title_px(fig):
    """Height (px) of the subplot titles over the top row of panels: 0 when
    it has none. They are the paper annotations ``make_subplots`` (and
    ``plot_marginal``'s block titles) hang from the top edge of the paper with
    ``yanchor='bottom'``, so the band sits in the top margin. Reference-line
    labels are skipped."""
    tallest = 0.0
    for ann in fig.layout.annotations or ():
        if ((getattr(ann, 'name', None) or '').startswith(_LINE_LABEL_NAME)
                or ann.yref != 'paper' or ann.yanchor != 'bottom'
                or ann.y is None or ann.y < 1 - 1e-6 or not ann.text):
            continue
        size = ann.font.size or _DEFAULT_SUBPLOT_TITLE_FONT_PX
        lines = _title_lines(ann.text)
        tallest = max(tallest, lines * size * _SUBPLOT_TITLE_LINE_FACTOR
                      + _SUBPLOT_TITLE_PAD_PX)
    return tallest


_LEGEND_PLACEMENTS = ('above', 'right', 'off')
_COLORBAR_PX = 80   # a colorbar's width in the right margin: bar, ticks, title


def _rightmost_colorbar_x(fig):
    """Paper x of the right-most colorbar sitting in the right margin
    (x >= 1), from a trace's ``showscale`` or a ``coloraxis``; None if none."""
    xs = []
    for tr in fig.data:
        if getattr(tr, 'showscale', None) is True:
            xs.append(tr.colorbar.x if tr.colorbar.x is not None else 1.02)
    for key, ca in fig.layout.to_plotly_json().items():
        if key.startswith('coloraxis') and ca.get('showscale', True) is not False:
            xs.append((ca.get('colorbar') or {}).get('x', 1.02))
    xs = [x for x in xs if x >= 1]
    return max(xs) if xs else None


def _check_legend(legend):
    """Raise ValueError unless ``legend`` is a placement plot methods take."""
    if legend not in _LEGEND_PLACEMENTS:
        raise ValueError(f"legend must be 'above', 'right', or 'off', got {legend!r}")
    return legend


def _has_above_legend(fig):
    """True when ``fig`` shows a horizontal legend pinned in the top band
    (the 'above' placement): one hidden with ``showlegend=False`` takes no
    room there."""
    leg = fig.layout.legend
    return (fig.layout.showlegend is not False
            and leg.orientation == 'h' and leg.yref == 'container')


def _suptitle_text(suptitle, default):
    """The suptitle a builder draws: none (None) for ``suptitle=False``, a
    given title as it is, else (None, '') the builder's ``default``."""
    if suptitle is False:
        return None
    return suptitle or default


def _top_space(title_text, figsize, has_above_legend, title_font_size=None,
               legend_rows=1, legend_px=None, subplot_title_px=0,
               title_gap=None, legend_gap=None):
    """Geometry that reserves vertical space for a (possibly multi-line)
    suptitle so a horizontal "above" legend can't cover it.

    ``title_font_size`` is the suptitle font size in px; when ``None`` the
    Plotly default is assumed. Per-line height scales with it so a large custom
    title font still gets enough room. ``legend_rows`` is the number of rows
    the above-legend is expected to wrap to (see ``_legend_rows``); the top
    margin reserves space for all of them so a wrapping legend can't spill
    over the subplot titles. ``legend_px``, when given, is the legend's
    measured height and is reserved instead.

    ``subplot_title_px`` is the height of the top row's subplot titles (see
    ``_subplot_title_px``), reserved between the legend — or the suptitle,
    without one — and the plot. ``title_gap`` and ``legend_gap`` (px; ``None``
    = ``_LEGEND_GAP``) are the clear space under the suptitle and under the
    legend, measured to whatever comes next.

    Returns ``(top_margin_px, title_pos, legend_pos)``. ``title_pos`` is merged
    into ``layout.title`` (pins it to the top of the figure container);
    ``legend_pos`` is merged into ``layout.legend`` when ``has_above_legend``
    (pins the legend's *top* just below the title, in container coords, so extra
    legend rows grow downward toward the plot rather than up into the title).
    ``legend_pos`` is ``None`` when there is no above-legend.
    """
    height = (figsize[1] * 100) if figsize else 800
    font = title_font_size or _DEFAULT_TITLE_FONT_PX
    # No title (suptitle=False): no title lines, and no gap under them.
    n_lines = _title_lines(title_text) if title_text else 0
    line_px = font * _TITLE_LINE_FACTOR
    # Headroom above the first line grows with the font so large titles aren't
    # clipped at the figure's top edge.
    top_pad = _TITLE_TOP_PAD + max(0.0, font - _DEFAULT_TITLE_FONT_PX) * 0.9
    title_gap = _LEGEND_GAP if title_gap is None else title_gap
    legend_gap = _LEGEND_GAP if legend_gap is None else legend_gap
    title_band = top_pad + (n_lines * line_px + title_gap if n_lines else 0.0)
    if has_above_legend:
        legend_band = (max(1, legend_rows) * _LEGEND_ROW_PX if legend_px is None
                       else legend_px)
        top_margin = title_band + legend_band + legend_gap + subplot_title_px
    else:
        # Subplot titles may use the pad under the title band; past that they
        # push the plot down, keeping title_gap clear under the suptitle.
        top_margin = title_band + max(_TITLE_TOP_PAD, subplot_title_px)

    anchor_px = top_pad + (_TITLE_CAP_SHIFT * font if n_lines > 1 else 0.0)
    title_pos = {'y': 1.0 - anchor_px / height, 'yanchor': 'top', 'yref': 'container'}
    legend_pos = None
    if has_above_legend:
        legend_pos = {'orientation': 'h', 'yanchor': 'top',
                      'y': 1.0 - title_band / height, 'yref': 'container'}
    return top_margin, title_pos, legend_pos


def _above_legend_layout(suptitle, figsize):
    """Ready ``(legend, top_margin)`` for a standalone horizontal above-legend,
    matching the geometry ``_base_layout`` applies. Used where the legend is set
    via a direct ``update_layout`` rather than through ``_base_layout``."""
    top_margin, _, legend_pos = _top_space(suptitle, figsize, True)
    legend = {'xanchor': 'left', 'x': 0, **legend_pos}
    return legend, top_margin


# Footer (bottom text box) spacing. Mirrors the suptitle math but reserves
# space at the *bottom*; the default font is Plotly's annotation default.
_FOOTER_PAD = 10              # gap below the last footer line / above the band
_DEFAULT_FOOTER_FONT_PX = 12  # Plotly's default annotation font size


def _bottom_space(footer_text, footer_font_size=None):
    """Bottom margin (px) to reserve for a (possibly multi-line) footer, *in
    addition* to the axis-label margin, so the footer sits below the labels
    without overlapping them. Per-line height scales with the footer font."""
    font = footer_font_size or _DEFAULT_FOOTER_FONT_PX
    n_lines = _title_lines(footer_text)
    return _FOOTER_PAD + n_lines * font * _TITLE_LINE_FACTOR + _FOOTER_PAD


def _base_layout(darkmode, suptitle, figsize, **extra):
    incoming_title = extra.pop('title', {})
    if isinstance(incoming_title, str):
        incoming_title = {'text': incoming_title}
    if 'text' not in incoming_title:
        incoming_title['text'] = suptitle
    # Normalize "\n" to Plotly's "<br>" so newline-style titles both render and
    # get counted as multiple lines for space reservation.
    if incoming_title.get('text'):
        incoming_title['text'] = incoming_title['text'].replace('\n', '<br>')

    incoming_legend = extra.pop('legend', None)
    legend_rows = extra.pop('legend_rows', 1)
    has_above = (isinstance(incoming_legend, dict)
                 and incoming_legend.get('orientation') == 'h')

    top_margin, title_pos, legend_pos = _top_space(
        incoming_title.get('text'), figsize, has_above, legend_rows=legend_rows)

    title_defaults = {'x': 0.5, 'xanchor': 'center'}
    merged_title = {**title_defaults, **incoming_title, **title_pos}

    default_margin = {'t': top_margin}
    incoming_margin = extra.pop('margin', {})
    merged_margin = {**default_margin, **incoming_margin}

    args = {
        'template': "plotly_dark" if darkmode else "plotly_white",
        'title': merged_title,
        'margin': merged_margin,
        **extra
    }
    if legend_pos is not None:
        # caller's x/xanchor/font win; vertical geometry (legend_pos) is forced.
        legend_defaults = {'xanchor': 'left', 'x': 0}
        args['legend'] = {**legend_defaults, **incoming_legend, **legend_pos}
    elif incoming_legend is not None:
        args['legend'] = incoming_legend
    if figsize:
        args['width'] = figsize[0] * 100
        args['height'] = figsize[1] * 100
    return args

def _build_xbins(bin_size, bin_start, bin_end):
    d = {}
    if bin_size is not None: d['size'] = bin_size
    if bin_start is not None: d['start'] = bin_start
    if bin_end is not None: d['end'] = bin_end
    return d or None

def _show_or_return(fig, return_axes):
    if return_axes:
        return fig
    fig.show()
    return fig

_AXIS_LABEL_MODES = ('all', 'auto', 'outer')


def _check_axis_labels(value):
    """``value`` as a ``labels`` setting; raises on anything else. 'all' puts
    every panel's axis titles on it, 'outer' keeps only the outer ones and
    'auto' does that where a column / row shares its title."""
    if value not in _AXIS_LABEL_MODES:
        raise ValueError(f"labels must be one of {', '.join(map(repr, _AXIS_LABEL_MODES))}; "
                         f"got {value!r}")
    return value


def _kept_axis_titles(titles, ncols, axis, mode, edge='first'):
    """Which panels of an ``ncols`` grid, in panel order, keep their ``axis``
    ('x' or 'y') title from ``titles`` (None for a panel without one, which
    neither keeps nor counts) under labels ``mode``. 'all' keeps every one.
    'outer' mirrors matplotlib's ``label_outer()``: an x title only on its
    column's bottom-most titled panel (the last grid row may have empty
    trailing cells), a y title only on its row's first — or, with
    ``edge='last'``, its last, for a right-hand secondary axis. 'auto' does the
    same for a column / row whose titles are all the same, and keeps every
    title of one where they differ."""
    keep = [bool(t) for t in titles]
    if mode == 'all':
        return keep
    groups = {}
    for i, t in enumerate(titles):
        if t:
            r, c = divmod(i, ncols)
            groups.setdefault(c if axis == 'x' else r, []).append(i)
    for idx in groups.values():
        if mode == 'auto' and len({titles[i] for i in idx}) > 1:
            continue
        outer = idx[-1] if axis == 'x' or edge == 'last' else idx[0]
        for i in idx:
            keep[i] = i == outer
    return keep


def _label_outer_axes(fig, n, ncols, xlabel=None, ylabel=None):
    """Axis titles for an ``n``-panel subplot grid without per-panel repetition:
    ``xlabel`` and ``ylabel`` placed as ``labels='outer'`` places them (see
    ``_kept_axis_titles``)."""
    for axis, label in (('x', xlabel), ('y', ylabel)):
        update = fig.update_xaxes if axis == 'x' else fig.update_yaxes
        for i, keep in enumerate(_kept_axis_titles([label] * n, ncols, axis, 'outer')):
            if keep:
                update(title_text=label, row=i // ncols + 1, col=i % ncols + 1)


def _subplot_refs(row, col, ncols):
    """Return the (xref, yref) axis name strings for a subplot at (row, col) in an ncols grid."""
    idx = (row - 1) * ncols + col
    xref = 'x' if idx == 1 else f'x{idx}'
    yref = 'y' if idx == 1 else f'y{idx}'
    return xref, yref


# -----------------------------------------------------------------------------
# Axis -> parameter map (see UnichartNotebook.freeze_scales)
# -----------------------------------------------------------------------------
# The plot methods tag each figure with the parameter shown on each of its
# Cartesian axes, keyed by layout name ('xaxis', 'yaxis3', ...), so
# freeze_scales can read the drawn ranges back without guessing from axis
# titles (which xlabel/ylabel rename, and which some axes don't have). Axes
# with no parameter (a histogram's count axis, a marginal strip's density
# axis) are left out. Polar and table figures carry no map.
_AXIS_PARAMS_ATTR = '_uc_axis_params'

# What the map above can't say but unit() needs: every parameter on an axis
# several of them share, a by='sets' category axis, and a polar subplot's
# radius, as {layout key: [parameters]}. Kept apart so freeze_scales never
# reads one parameter's range off a shared axis.
_AXIS_SHARED_ATTR = '_uc_axis_shared'


def _unit_suffix(unit):
    """``unit`` as it follows a tick number: ``50%``, but ``50 rpm``. A unit
    that starts with a space, or a lone degree sign, is used as it is."""
    return unit if unit[0] in ' %' or unit == '°' else f' {unit}'


def _ref_axis_key(ref):
    """An axis reference as its layout key: ``'x'`` -> ``'xaxis'``,
    ``'y3'`` -> ``'yaxis3'``."""
    return f'{ref[0]}axis{ref[1:]}'


def _layout_axis_keys(fig, letter):
    """The layout keys of ``fig``'s ``letter`` ('x' or 'y') axes, in order;
    ``['xaxis']`` / ``['yaxis']`` for a figure that never named one."""
    keys = [k for k in fig.layout.to_plotly_json() if re.fullmatch(rf'{letter}axis\d*', k)]
    return sorted(keys, key=lambda k: int(k[5:] or 1)) or [f'{letter}axis']


def _tidy_range(lo, hi):
    """``(lo, hi)`` as floats rounded to about five significant digits of the
    span: readable when printed, and well inside a pixel when drawn."""
    lo, hi = float(lo), float(hi)
    span = abs(hi - lo)
    if not span or not np.isfinite(span):
        return (lo, hi)
    digits = max(0, 4 - int(np.floor(np.log10(span))))
    return (round(lo, digits), round(hi, digits))


def _axis_followers(fig, ref):
    """``ref`` ('x', 'y2', ...) and the invisible overlaying axes that match
    it (``unibar_datasets_as_x`` puts overlay glyphs on one)."""
    keys = _layout_axis_keys(fig, ref[0])
    return {ref} | {k[0] + k[5:] for k in keys
                    if fig.layout[k].matches == ref and fig.layout[k].overlaying
                    and fig.layout[k].visible is False}


def _axis_extent_from_traces(fig, key):
    """Approximate the range Plotly autoranges ``fig``'s ``key`` axis to:
    the extent of the values its traces put on that axis, padded 5% a side
    as Plotly pads markers and boxes. Bars reach to 0, with no pad on that
    side; contours and histograms (which Plotly fits to the grid / bins)
    aren't padded. Returns None when the axis holds no numeric values
    (categories, dates, or nothing drawn)."""
    letter, ref = key[0], key[0] + key[5:]
    refs = _axis_followers(fig, ref)
    vals, has_bar, padded = [], False, False
    for tr in fig.data:
        try:
            on = getattr(tr, f'{letter}axis') or letter
        except AttributeError:      # polar, table: no Cartesian axes
            continue
        if on not in refs or tr.visible is False:
            continue
        data = getattr(tr, letter, None)
        if data is None:
            continue
        raw = pd.Series(np.asarray(data, dtype=object).ravel())
        arr = pd.to_numeric(raw, errors='coerce')
        if arr.notna().sum() < raw.notna().sum():
            return None             # some values aren't numbers: not a numeric axis
        arr = arr.dropna()
        if len(arr):
            vals += [float(arr.min()), float(arr.max())]
        has_bar = has_bar or tr.type == 'bar'
        padded = padded or tr.type not in ('contour', 'heatmap', 'histogram')
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    if has_bar:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    pad = ((hi - lo) * 0.05 or (abs(lo) * 0.05 or 0.5)) if padded else 0.0
    return (lo if (has_bar and lo == 0) else lo - pad,
            hi if (has_bar and hi == 0) else hi + pad)

# -----------------------------------------------------------------------------
# Reference-line labels (see UnichartNotebook.line)
# -----------------------------------------------------------------------------
# Labels are Plotly annotations tagged with _LINE_LABEL_NAME so _apply_fonts can
# tell them apart from subplot titles (which it restyles wholesale).
_LINE_LABEL_NAME = '_uc_line_label'
_LINE_LABEL_PAD = 4     # px gap between the text and the line / plot edge

# Position tokens, resolved at draw time because a column can be the x-var of one
# plot (vertical line) and the y-var of another (horizontal line). "Along" tokens
# slide the label along the line; "side" tokens pick which side of it the text
# sits on. The names mirror Plotly's own ``annotation_position`` vocabulary.
_LINE_LABEL_ALONG = {
    'vertical':   {'bottom': 0.0, 'middle': 0.5, 'center': 0.5, 'top': 1.0},
    'horizontal': {'left': 0.0, 'middle': 0.5, 'center': 0.5, 'right': 1.0},
}
_LINE_LABEL_SIDES = {
    'vertical':   {'left': 'left', 'right': 'right'},
    'horizontal': {'top': 'top', 'above': 'top', 'bottom': 'bottom', 'below': 'bottom'},
}
_LINE_LABEL_DEFAULT_SIDE = {'vertical': 'right', 'horizontal': 'top'}

# -----------------------------------------------------------------------------
# Watermarks (see UnichartNotebook.watermark)
# -----------------------------------------------------------------------------
# A watermark is a single Plotly layout image tagged with _WATERMARK_NAME so
# _apply_watermark can replace its own previous entry instead of stacking a new
# copy every time a figure is re-finalized.
_WATERMARK_NAME = '_uc_watermark'

# Built-in look, used for whatever the user hasn't set via uc.watermark().
# Deliberately faint and centered: the common case is a logo washed behind the
# data. 'contain' keeps the image's aspect ratio inside the size box, so the
# user never has to know the file's pixel dimensions.
_WATERMARK_DEFAULTS = {
    'source': None, 'opacity': 0.15, 'position': 'center',
    'size': 0.3, 'layer': 'below', 'sizing': 'contain',
}

# Position tokens -> (axis, value). 'c' means "center", which fills whichever
# axis the other tokens left free ('center' alone = dead center, 'center left'
# = vertically centered on the left edge). Mirrors the vocabulary of the
# reference-line labels above, plus the upper/lower aliases Matplotlib users type.
_WATERMARK_TOKENS = {
    'left': ('h', 'left'), 'right': ('h', 'right'),
    'top': ('v', 'top'), 'upper': ('v', 'top'),
    'bottom': ('v', 'bottom'), 'lower': ('v', 'bottom'),
    'center': ('c', None), 'centre': ('c', None), 'middle': ('c', None),
}
# Paper coordinate + matching anchor for each resolved token, so a corner
# watermark sits flush inside the plot area rather than half outside it.
_WATERMARK_H = {'left': (0.0, 'left'), 'center': (0.5, 'center'), 'right': (1.0, 'right')}
_WATERMARK_V = {'bottom': (0.0, 'bottom'), 'middle': (0.5, 'middle'), 'top': (1.0, 'top')}

_WATERMARK_MIME = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                   '.gif': 'image/gif', '.webp': 'image/webp', '.bmp': 'image/bmp',
                   '.svg': 'image/svg+xml'}
# Leading bytes -> mime, for raw-bytes sources where there's no filename to read.
_WATERMARK_MAGIC = ((b'\x89PNG\r\n\x1a\n', 'image/png'), (b'\xff\xd8\xff', 'image/jpeg'),
                    (b'GIF87a', 'image/gif'), (b'GIF89a', 'image/gif'),
                    (b'BM', 'image/bmp'), (b'<svg', 'image/svg+xml'),
                    (b'<?xml', 'image/svg+xml'))


def _parse_watermark_position(position):
    """Resolve a watermark ``position`` into ``(x, y, xanchor, yanchor)`` in
    paper coordinates (0-1 across the plot area).

    ``position`` is either a string of space-separated tokens ('center',
    'bottom right', 'top', 'center left', ...) or an explicit ``(x, y)`` pair
    of paper coordinates, which is anchored on the image's own center so the
    numbers name where the watermark's middle lands.
    """
    if isinstance(position, (list, tuple)):
        if len(position) != 2:
            raise ValueError("position tuple must be (x, y) in paper coords "
                             f"(0-1), got {len(position)} values")
        x, y = position
        for name, val in (('x', x), ('y', y)):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"position {name} must be numeric (paper coords), "
                                f"got {type(val).__name__}")
        return float(x), float(y), 'center', 'middle'

    if not isinstance(position, str):
        raise TypeError("position must be a position string or an (x, y) pair, "
                        f"got {type(position).__name__}")

    horiz = vert = None
    centers = 0
    for tok in position.replace(',', ' ').lower().split():
        entry = _WATERMARK_TOKENS.get(tok)
        if entry is None:
            valid = ', '.join(sorted(_WATERMARK_TOKENS))
            raise ValueError(f"position: unknown token {tok!r}. Valid tokens: "
                             f"{valid} (or an (x, y) pair in paper coords).")
        axis, val = entry
        if axis == 'h':
            horiz = val
        elif axis == 'v':
            vert = val
        else:
            centers += 1

    # 'center' fills the axes the explicit tokens left open; on its own (or with
    # nothing at all) that means dead center.
    if centers or (horiz is None and vert is None):
        if horiz is None:
            horiz = 'center'
        if vert is None:
            vert = 'middle'
    horiz = horiz or 'center'
    vert = vert or 'middle'

    x, xanchor = _WATERMARK_H[horiz]
    y, yanchor = _WATERMARK_V[vert]
    return x, y, xanchor, yanchor


def _watermark_data_uri(source):
    """Normalize a watermark ``source`` into something Plotly can actually draw.

    Plotly only renders ``layout.images`` sources it can fetch: a URL or a data
    URI. A bare file path fails *silently* — blank in the browser and blank in
    kaleido, with no exception — so local files are read here and inlined as
    base64 data URIs. Inlining is also what keeps the watermark in the PNGs
    produced by ``save_png``, ``set_static_images`` and the '⧉ copy' button,
    none of which can resolve an external reference.

    Accepts a path (str / Path), an existing ``data:`` URI or ``http(s)`` URL
    (both passed through untouched), raw image bytes, or a PIL Image.
    """
    if source is None:
        return None

    # PIL Image: re-encode as PNG so transparency survives.
    if hasattr(source, 'save') and hasattr(source, 'mode'):
        import io
        buf = io.BytesIO()
        source.save(buf, format='PNG')
        source = buf.getvalue()

    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        if raw[:4] == b'RIFF' and raw[8:12] == b'WEBP':
            mime = 'image/webp'      # bare 'RIFF' also matches WAV/AVI
        else:
            mime = next((m for magic, m in _WATERMARK_MAGIC if raw.startswith(magic)),
                        'image/png')
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

    if isinstance(source, os.PathLike):
        source = os.fspath(source)
    if not isinstance(source, str):
        raise TypeError("watermark source must be a file path, URL, data URI, "
                        f"bytes or a PIL Image, got {type(source).__name__}")

    text = source.strip()
    if text.startswith('data:') or text.startswith(('http://', 'https://')):
        return text                     # already fetchable by the browser

    path = os.path.expanduser(text)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"watermark image not found: {source!r}. Pass a readable file path, "
            "an http(s) URL, a data: URI, image bytes, or a PIL Image.")
    ext = os.path.splitext(path)[1].lower()
    if ext not in _WATERMARK_MIME:
        valid = ', '.join(sorted(_WATERMARK_MIME))
        raise ValueError(f"unsupported watermark image type {ext or '(none)'!r}. "
                         f"Supported extensions: {valid}.")
    with open(path, 'rb') as fh:
        data = fh.read()
    return f"data:{_WATERMARK_MIME[ext]};base64,{base64.b64encode(data).decode('ascii')}"



def _parse_line_label_position(position, orientation):
    """Resolve a ``label_position`` spec into ``(along_fraction, side)``.

    ``position`` is either a number (0-1 along the line) or a string of
    space-separated tokens, which may mix an along-token or bare number with a
    side-token — e.g. ``'top'``, ``'bottom left'``, ``0.25``, ``'0.25 left'``.
    ``orientation`` is 'vertical' or 'horizontal' and decides how each token
    reads: 'top' slides a vertical line's label but flips a horizontal one's to
    the upper side of the line.
    """
    along_map = _LINE_LABEL_ALONG[orientation]
    side_map = _LINE_LABEL_SIDES[orientation]
    along = side = None

    if position is None:
        tokens = []
    elif isinstance(position, bool):
        raise TypeError("label_position must be a number (0-1) or a position string, got bool")
    elif isinstance(position, (int, float)):
        along, tokens = float(position), []
    elif isinstance(position, str):
        tokens = position.replace(',', ' ').lower().split()
    elif isinstance(position, (list, tuple)):
        tokens = [str(t).lower() for t in position]
    else:
        raise TypeError("label_position must be a number (0-1) or a position string, "
                        f"got {type(position).__name__}")

    for tok in tokens:
        try:
            along = float(tok)
            continue
        except ValueError:
            pass
        if tok in along_map:
            along = along_map[tok]
        elif tok in side_map:
            side = side_map[tok]
        else:
            valid = ', '.join(sorted(set(along_map) | set(side_map)))
            raise ValueError(f"label_position: unknown token '{tok}' for a {orientation} "
                             f"reference line. Valid tokens: {valid} (or a 0-1 number).")

    if along is None:
        along = 1.0                                   # default: far end of the line
    if not 0.0 <= along <= 1.0:
        raise ValueError(f"label_position fraction must be between 0 and 1, got {along}")
    return along, side or _LINE_LABEL_DEFAULT_SIDE[orientation]


def _line_label_annotation(line_spec, orientation, default_size=None):
    """Build the annotation kwargs for a reference line's label, or None.

    Coordinates come back in the system Plotly uses for axis-spanning shapes:
    the along-line coordinate is a 0-1 axis-*domain* fraction and the
    across-line coordinate is the line's data ``level``. Callers pair that with
    the matching refs ('x' + 'y domain' for a vertical line, 'x domain' + 'y'
    for a horizontal one).
    """
    text = line_spec.get('label')
    if not text:
        return None

    along, side = _parse_line_label_position(line_spec.get('label_position'), orientation)
    level = line_spec['level']
    size = line_spec.get('label_size') or default_size
    color = line_spec.get('label_color') or line_spec.get('color')

    if orientation == 'vertical':
        # Slide along y (domain); the side picks which flank of the line the text
        # sits on. At the ends, anchor inward so the text stays in the plot area.
        anchor_along = 'top' if along > 0.9 else 'bottom' if along < 0.1 else 'middle'
        shift_along = -_LINE_LABEL_PAD if along > 0.9 else _LINE_LABEL_PAD if along < 0.1 else 0
        anns = dict(x=level, y=along,
                    xanchor='left' if side == 'right' else 'right',
                    yanchor=anchor_along,
                    xshift=_LINE_LABEL_PAD if side == 'right' else -_LINE_LABEL_PAD,
                    yshift=shift_along)
    else:
        anchor_along = 'right' if along > 0.9 else 'left' if along < 0.1 else 'center'
        shift_along = -_LINE_LABEL_PAD if along > 0.9 else _LINE_LABEL_PAD if along < 0.1 else 0
        anns = dict(x=along, y=level,
                    xanchor=anchor_along,
                    yanchor='bottom' if side == 'top' else 'top',
                    xshift=shift_along,
                    yshift=_LINE_LABEL_PAD if side == 'top' else -_LINE_LABEL_PAD)

    font = {k: v for k, v in (('size', size), ('color', color)) if v is not None}
    anns.update(text=str(text), showarrow=False, name=_LINE_LABEL_NAME, font=font)
    return anns


# legendgroup prefix for reference lines added to the legend (``line(legend=...)``).
_LINE_LEGEND_GROUP = '_uc_line'
_LINE_LEGEND_RANK = 10000

# Custom legend entries (``UnichartNotebook.legend_entry``). An entry is stored
# as these keys; None means "off" for marker and linestyle and "the notebook's
# default" for the rest. 'reset' on a field puts back the value here.
_LEGEND_ENTRY_DEFAULTS = {'color': None, 'marker': None, 'linestyle': 'solid',
                          'markersize': None, 'linewidth': None,
                          'position': 'end'}
# legendrank base per position. Data entries sit at 1000 + set index (bar
# overlay columns from 2000, unranked traces at Plotly's default 1000), so
# 'start' goes ahead of them all and 'end' after them, but still before the
# reference-line entries at _LINE_LEGEND_RANK.
_LEGEND_ENTRY_RANKS = {'start': 0, 'end': 9000}
# Strings that turn an entry's marker or line off, besides LINESTYLE_MAP's own.
_STYLE_OFF = ('none', 'None', '', ' ')


def _legend_entry_value(key, value):
    """Check one ``legend_entry`` style argument and return the value to store:
    Plotly's names for marker and linestyle (Matplotlib shorthand is
    translated), None where the field is off or left to the notebook default.
    ``'reset'`` returns the field's default. Raises on anything Plotly would
    reject, so a typo fails at the call instead of at the next plot."""
    if isinstance(value, str) and value == 'reset':
        return _LEGEND_ENTRY_DEFAULTS[key]
    if key == 'color':
        if not isinstance(value, str):
            raise TypeError(f"legend_entry: color must be a string, got {value!r}")
        try:
            go.scatter.Line(color=value)
        except ValueError:
            raise ValueError(f"legend_entry: {value!r} is not a color Plotly knows "
                             "(a name like 'red', '#1f77b4' or 'rgb(0,0,0)')") from None
        return value
    if key == 'marker':
        if not isinstance(value, str):
            raise TypeError(f"legend_entry: marker must be a string, got {value!r}")
        if value in _STYLE_OFF:
            return None
        symbol = MARKER_MAP_MPL_TO_PLOTLY.get(value, value)
        try:
            go.scatter.Marker(symbol=symbol)
        except ValueError:
            raise ValueError(
                f"legend_entry: unknown marker {value!r}. Use a Matplotlib marker "
                f"({' '.join(MARKER_MAP_MPL_TO_PLOTLY)}) or a Plotly symbol name "
                "('circle-open', 'star', ...), or 'none'") from None
        return symbol
    if key == 'linestyle':
        if not isinstance(value, str):
            raise TypeError(f"legend_entry: linestyle must be a string, got {value!r}")
        if value in _STYLE_OFF:
            return None
        dash = LINESTYLE_MAP_MPL_TO_PLOTLY.get(value, value)
        try:
            go.scatter.Line(dash=dash)
        except ValueError:
            raise ValueError(
                f"legend_entry: unknown linestyle {value!r}. Use '-', '--', '-.', "
                "':', a Plotly dash ('solid', 'dash', 'longdash', 'dot', ...), "
                "or 'none'") from None
        return dash
    if key in ('markersize', 'linewidth'):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"legend_entry: {key} must be a number, got {value!r}")
        if value < 0 or (key == 'markersize' and value == 0):
            raise ValueError(f"legend_entry: {key} must be "
                             f"{'positive' if key == 'markersize' else '>= 0'}, "
                             f"got {value}")
        return value
    if key == 'position':
        if value not in _LEGEND_ENTRY_RANKS:
            raise ValueError(f"legend_entry: position must be 'start' or 'end', "
                             f"got {value!r}")
        return value
    raise KeyError(key)


def _check_legend_entries(entries):
    """A validated copy of a whole ``legend_entries`` store (``{name: spec}``),
    as assigned to the attribute or restored from a session. A key this
    version doesn't know (a session from a newer one) is dropped."""
    if not isinstance(entries, dict):
        raise TypeError(f"legend_entries must be a dict of name -> style, "
                        f"got {type(entries).__name__}")
    checked = {}
    for name, spec in entries.items():
        if not isinstance(name, str) or not name or name == 'all':
            raise ValueError(f"legend entry names must be non-empty strings other "
                             f"than 'all', got {name!r}")
        if not isinstance(spec, dict):
            raise TypeError(f"legend entry {name!r} must be a dict, got {type(spec).__name__}")
        entry = dict(_LEGEND_ENTRY_DEFAULTS)
        if 'linestyle' not in spec and spec.get('marker') not in (None, *_STYLE_OFF):
            entry['linestyle'] = None          # a marker alone: no line, as in legend_entry
        for key, value in spec.items():
            if key in entry:
                # A stored None is already in stored form (off / notebook
                # default); only 'position' has no None.
                entry[key] = (_legend_entry_value(key, value) if value is not None
                              else _LEGEND_ENTRY_DEFAULTS['position'] if key == 'position'
                              else None)
        checked[name] = entry
    return checked


def _legend_entries(fig):
    """Objects that can put an entry in ``fig``'s legend: the traces not
    opted out with ``showlegend=False``, then the shapes opted in with
    ``showlegend=True`` (shapes default to off). Plotly lists shape entries
    after the trace entries."""
    for tr in fig.data:
        if getattr(tr, 'showlegend', None) is not False:
            yield tr
    for shp in fig.layout.shapes:
        if shp.showlegend:
            yield shp


def _prefix_annotation(annotation):
    """Turn ``_line_label_annotation`` output into ``annotation_*`` kwargs for
    ``add_vline``/``add_hline``. Empty dict when there is no label.

    Plotly derives an annotation's placement from the shape unless a property is
    already set, so every key here survives verbatim; the shape's own refs give
    us 'x' + 'y domain' (vline) / 'x domain' + 'y' (hline), which is the
    coordinate system ``_line_label_annotation`` returns.
    """
    return {f'annotation_{k}': v for k, v in (annotation or {}).items()}

# -----------------------------------------------------------------------------
# Variable Format Resolver (used by multi-y plot)
# -----------------------------------------------------------------------------
_VAR_FORMAT_KEYS = ('color', 'marker', 'linestyle', 'markersize', 'linewidth', 'alpha',
                    'alpha_marker', 'alpha_line', 'style', 'marker_interval')

# CSS named colors (the set Plotly accepts), for ``_color_with_alpha``. Plotly
# only validates names; it ships no name -> value table.
_CSS_NAMED_COLORS = dict(kv.split(':') for kv in (
    "aliceblue:f0f8ff antiquewhite:faebd7 aqua:00ffff aquamarine:7fffd4 azure:f0ffff "
    "beige:f5f5dc bisque:ffe4c4 black:000000 blanchedalmond:ffebcd blue:0000ff "
    "blueviolet:8a2be2 brown:a52a2a burlywood:deb887 cadetblue:5f9ea0 chartreuse:7fff00 "
    "chocolate:d2691e coral:ff7f50 cornflowerblue:6495ed cornsilk:fff8dc crimson:dc143c "
    "cyan:00ffff darkblue:00008b darkcyan:008b8b darkgoldenrod:b8860b darkgray:a9a9a9 "
    "darkgreen:006400 darkgrey:a9a9a9 darkkhaki:bdb76b darkmagenta:8b008b "
    "darkolivegreen:556b2f darkorange:ff8c00 darkorchid:9932cc darkred:8b0000 "
    "darksalmon:e9967a darkseagreen:8fbc8f darkslateblue:483d8b darkslategray:2f4f4f "
    "darkslategrey:2f4f4f darkturquoise:00ced1 darkviolet:9400d3 deeppink:ff1493 "
    "deepskyblue:00bfff dimgray:696969 dimgrey:696969 dodgerblue:1e90ff firebrick:b22222 "
    "floralwhite:fffaf0 forestgreen:228b22 fuchsia:ff00ff gainsboro:dcdcdc ghostwhite:f8f8ff "
    "gold:ffd700 goldenrod:daa520 gray:808080 green:008000 greenyellow:adff2f grey:808080 "
    "honeydew:f0fff0 hotpink:ff69b4 indianred:cd5c5c indigo:4b0082 ivory:fffff0 khaki:f0e68c "
    "lavender:e6e6fa lavenderblush:fff0f5 lawngreen:7cfc00 lemonchiffon:fffacd "
    "lightblue:add8e6 lightcoral:f08080 lightcyan:e0ffff lightgoldenrodyellow:fafad2 "
    "lightgray:d3d3d3 lightgreen:90ee90 lightgrey:d3d3d3 lightpink:ffb6c1 lightsalmon:ffa07a "
    "lightseagreen:20b2aa lightskyblue:87cefa lightslategray:778899 lightslategrey:778899 "
    "lightsteelblue:b0c4de lightyellow:ffffe0 lime:00ff00 limegreen:32cd32 linen:faf0e6 "
    "magenta:ff00ff maroon:800000 mediumaquamarine:66cdaa mediumblue:0000cd "
    "mediumorchid:ba55d3 mediumpurple:9370db mediumseagreen:3cb371 mediumslateblue:7b68ee "
    "mediumspringgreen:00fa9a mediumturquoise:48d1cc mediumvioletred:c71585 "
    "midnightblue:191970 mintcream:f5fffa mistyrose:ffe4e1 moccasin:ffe4b5 navajowhite:ffdead "
    "navy:000080 oldlace:fdf5e6 olive:808000 olivedrab:6b8e23 orange:ffa500 orangered:ff4500 "
    "orchid:da70d6 palegoldenrod:eee8aa palegreen:98fb98 paleturquoise:afeeee "
    "palevioletred:db7093 papayawhip:ffefd5 peachpuff:ffdab9 peru:cd853f pink:ffc0cb "
    "plum:dda0dd powderblue:b0e0e6 purple:800080 rebeccapurple:663399 red:ff0000 "
    "rosybrown:bc8f8f royalblue:4169e1 saddlebrown:8b4513 salmon:fa8072 sandybrown:f4a460 "
    "seagreen:2e8b57 seashell:fff5ee sienna:a0522d silver:c0c0c0 skyblue:87ceeb "
    "slateblue:6a5acd slategray:708090 slategrey:708090 snow:fffafa springgreen:00ff7f "
    "steelblue:4682b4 tan:d2b48c teal:008080 thistle:d8bfd8 tomato:ff6347 turquoise:40e0d0 "
    "violet:ee82ee wheat:f5deb3 white:ffffff whitesmoke:f5f5f5 yellow:ffff00 "
    "yellowgreen:9acd32"
).split())


def _color_with_alpha(color, alpha):
    """Return ``color`` as an ``rgba(...)`` string carrying ``alpha``.

    Plotly has no ``line.opacity``, so a line-only opacity has to ride in the
    line color itself. Accepts hex (``#rgb``, ``#rrggbb``, ``#rrggbbaa``),
    ``rgb()``/``rgba()`` strings (an existing alpha is replaced), and CSS
    named colors. Anything unrecognized is returned unchanged.
    """
    if not isinstance(color, str):
        return color
    c = color.strip().lower()
    rgb = None
    if c in _CSS_NAMED_COLORS:
        c = '#' + _CSS_NAMED_COLORS[c]
    if c.startswith('#'):
        h = c[1:]
        if len(h) in (3, 4):
            h = ''.join(ch * 2 for ch in h)
        if len(h) in (6, 8) and all(ch in '0123456789abcdef' for ch in h):
            rgb = tuple(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))
    elif c.startswith(('rgb(', 'rgba(')) and c.endswith(')'):
        parts = [x.strip() for x in c[c.index('(') + 1:-1].split(',')]
        if len(parts) >= 3:
            rgb = tuple(parts[:3])
    if rgb is None:
        return color
    return f'rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha:g})'


def _split_alpha(fmt, color, marker_dict, line_dict):
    """Resolve ``alpha`` / ``alpha_marker`` / ``alpha_line`` for one trace.

    ``alpha`` is the trace-level opacity and covers everything. When
    ``alpha_marker`` or ``alpha_line`` is set, the trace opacity drops to 1
    and each part carries its own value instead — markers through
    ``marker.opacity``, the line through an rgba color — with the part that
    has no value of its own keeping ``alpha``. Mutates ``marker_dict`` and
    ``line_dict`` in place and returns the trace-level opacity to use.
    """
    alpha = fmt.get('alpha')
    alpha = 1 if alpha is None else alpha
    a_m, a_l = fmt.get('alpha_marker'), fmt.get('alpha_line')
    if a_m is None and a_l is None:
        return alpha
    marker_dict['opacity'] = alpha if a_m is None else a_m
    line_dict['color'] = _color_with_alpha(color, alpha if a_l is None else a_l)
    return 1

# Rendering styles for bar-plot overlay columns (the ``markers=`` argument of
# ``unibar``/``unibar_per_dataset``). 'marker' is the classic symbol overlay;
# 'tick' draws a horizontal dash at the value (bullet-chart target); 'whisker'
# adds a stem connecting that dash to the top of its bar.
_OVERLAY_STYLES = ('marker', 'tick', 'whisker')

# Sentinel for ``default_format['marker']`` meaning "assign per-index from
# marker_map" (the historical behavior). A concrete marker string instead pins
# every future dataset to that symbol, and ``None`` turns markers off — distinct
# from "use the index map", which is why this needs its own sentinel object.
_MARKER_BY_INDEX = object()

# Sentinel for set_default_format's ``marker`` parameter meaning "not supplied,
# leave unchanged". Kept separate from _MARKER_BY_INDEX so that an explicit
# ``marker=None`` (markers off) is distinguishable from "caller passed nothing".
_UNSET = object()

# Built-in per-dataset style defaults applied to newly loaded sets. Each
# UnichartNotebook copies these into ``self.default_format``; ``set_default_format``
# overrides them so that *future* loaded datasets (and ``reset_format``) pick up
# the new styling — the markersize/linewidth analogue of color_map/marker_map.
# ``marker`` defaults to _MARKER_BY_INDEX (per-index from marker_map); setting it
# to a symbol or to None overrides that for future sets. Color stays index-only.
_DATASET_FORMAT_DEFAULTS = {
    'marker':     _MARKER_BY_INDEX,
    'markersize': 10,
    'linestyle':  None,
    'linewidth':  2,
    'edgewidth':  1,
    'edge_color': 'black',
    'alpha':      1,
    # Marker-only / line-only opacity; None means "same as alpha".
    'alpha_marker': None,
    'alpha_line':    None,
    'fill':       True,
    # Which markers a set shows (see _check_marker_interval); None = every one.
    'marker_interval':  None,
    # Precision used when a value is *displayed* — table/summary cells, plot
    # hover readouts. Two spellings of one knob, so at most one is ever set:
    # sig_figs counts significant figures, decimals counts places after the
    # point. Both None = every display keeps its own built-in precision
    # (.5g table cells, .4g statistics, .2g/.4g/.6g hover).
    'sig_figs':   None,
    'decimals':   None,
    # Colorscale for contours and hue-colored scatters. Lives here (rather than
    # only on Dataset) so a plot style can swap it — see MPL_DATASET_FORMAT.
    'hue_palette': 'Jet',
}

# Per-dataset *styling* a derived set copies from the set it was built from
# (see ``UnichartNotebook._inherit_set_format``). How a series is drawn — plus
# ``sig_figs``/``decimals``, how precisely its values are written out:
# the attributes ``_reset_set_attrs`` restores, minus the two that are not
# styling. ``reg_order`` is left out because a trendline is analysis, not
# appearance — a delta should not silently acquire the study set's fit — and
# ``plot_type`` because the repo treats it as structural (which is why the bulk
# reset sweep skips it too).
_INHERITED_FORMAT_ATTRS = (
    'color', 'marker', 'linestyle', 'markersize', 'marker_interval', 'linewidth', 'edgewidth',
    'alpha', 'alpha_marker', 'alpha_line', 'edge_color', 'fill', 'hue',
    'hue_palette', 'hue_order', 'style', 'display_parms', 'zorder',
    'sig_figs', 'decimals',
)

def _resolve_var_format(dataset, variable, variable_formats=None):
    """
    Per-attribute precedence: variable_formats wins, else dataset attr.

    Used by the multi-y-axis plot. Returns a flat dict containing the
    final color/marker/linestyle/markersize/linewidth/alpha/edgewidth/fill
    that should be applied for a given (dataset, variable) pair.
    """
    variable_formats = variable_formats or {}
    var_fmt = variable_formats.get(variable, {})
    return {
        'color':      var_fmt.get('color',      dataset.color),
        'marker':     var_fmt.get('marker',     dataset.marker),
        'linestyle':  var_fmt.get('linestyle',  dataset.linestyle),
        'markersize': var_fmt.get('markersize', dataset.markersize),
        'linewidth':  var_fmt.get('linewidth',  dataset.linewidth),
        'alpha':      var_fmt.get('alpha',      dataset.alpha),
        'alpha_marker': var_fmt.get('alpha_marker', getattr(dataset, 'alpha_marker', None)),
        'alpha_line':    var_fmt.get('alpha_line',    getattr(dataset, 'alpha_line', None)),
        'edge_color': getattr(dataset, 'edge_color', 'black'),
        'edgewidth':  var_fmt.get('edgewidth',  getattr(dataset, 'edgewidth', 1)),
        'fill':       var_fmt.get('fill',       getattr(dataset, 'fill', True)),
        'marker_interval': var_fmt.get('marker_interval',
                                       getattr(dataset, 'marker_interval', None)),
    }


_STYLE_BY_LINESTYLES = ['-', '--', '-.', ':']

_STYLE_BY_ALIASES = {
    'color': 'color', 'colors': 'color',
    'marker': 'marker', 'markers': 'marker',
    'linestyle': 'linestyle', 'linestyles': 'linestyle',
    'line': 'linestyle', 'ls': 'linestyle',
}


def _style_by_formats(y_list, style_by, variable_formats=None,
                      color_cycle=None, marker_cycle=None):
    """
    Expand ``style_by`` into per-variable formats, auto-cycling the requested
    attribute(s) by the variable's position in ``y_list``.

    ``style_by`` is one or more of 'color' / 'marker' / 'linestyle', given as
    a string ('marker', 'color+linestyle', 'color, marker') or a list. Any
    attribute already present in ``variable_formats`` for a variable wins over
    the auto-cycled value, so explicit ``var_format`` calls behave as usual.

    ``color_cycle`` / ``marker_cycle`` are the sequences to cycle — callers pass
    the notebook's ``color_map`` / ``marker_map`` so the auto-styling follows the
    active palette (and therefore the active plot style). Omitting them falls
    back to the built-in defaults, which is what those maps hold anyway.
    """
    variable_formats = variable_formats or {}
    if not style_by:
        return variable_formats
    tokens = (style_by.replace('+', ' ').replace(',', ' ').split()
              if isinstance(style_by, str) else list(style_by))
    attrs = []
    for t in tokens:
        key = _STYLE_BY_ALIASES.get(str(t).lower())
        if key is None:
            raise ValueError(
                f"style_by accepts 'color', 'marker', 'linestyle', or a "
                f"combination like 'color+marker'; got {t!r}")
        if key not in attrs:
            attrs.append(key)
    color_cycle = list(color_cycle) if color_cycle else px.colors.qualitative.Plotly
    marker_cycle = (list(marker_cycle) if marker_cycle
                    else list(MARKER_MAP_MPL_TO_PLOTLY.keys()))
    merged = dict(variable_formats)
    for idx, var in enumerate(y_list):
        auto = {}
        if 'color' in attrs:
            auto['color'] = color_cycle[idx % len(color_cycle)]
        if 'marker' in attrs:
            auto['marker'] = marker_cycle[idx % len(marker_cycle)]
        if 'linestyle' in attrs:
            auto['linestyle'] = _STYLE_BY_LINESTYLES[idx % len(_STYLE_BY_LINESTYLES)]
        auto.update(variable_formats.get(var, {}))
        merged[var] = auto
    return merged


def _overlay_marker_kw(style, symbol, color, size, alpha, edge_color,
                       values=None, bar_values=None,
                       stem_dash='solid', stem_width=2):
    """Marker (and, for 'whisker', error-bar) kwargs for a bar-overlay Scatter
    trace, per the _OVERLAY_STYLES contract. 'tick' and 'whisker' render a
    horizontal 'line-ew' dash at the value — line symbols only draw their
    outline, so the column color goes on ``marker.line``. 'whisker'
    additionally draws a stem spanning the gap between ``values`` (the overlay
    column) and ``bar_values`` (the bar column it sits on).

    The error-bar stem only exists for ``stem_dash='solid'`` (Plotly error
    bars cannot dash); dashed stems are drawn by a companion line trace built
    with ``_whisker_stem_kw``, and ``stem_dash=None`` means no stem at all."""
    if style not in ('tick', 'whisker'):
        return dict(marker=dict(
            symbol=symbol, size=size, color=color, opacity=alpha,
            line=dict(width=1.5, color=edge_color),
        ))
    kw = dict(marker=dict(
        symbol='line-ew', size=max(size, 16), opacity=alpha,
        color=color, line=dict(width=3, color=color),
    ))
    if style == 'whisker' and bar_values is not None and stem_dash == 'solid':
        delta = values - bar_values           # + when value sits above its bar
        kw['error_y'] = dict(
            type='data', symmetric=False,
            array=(-delta).clip(lower=0),     # stem up to a bar top above the value
            arrayminus=delta.clip(lower=0),   # stem down to a bar top below the value
            color=color, thickness=stem_width, width=0,
        )
    return kw


def _whisker_stem_kw(x, values, bar_values, color, alpha, dash, width):
    """Kwargs for a whisker stem drawn as explicit None-separated line
    segments (one vertical segment per bar, value -> bar top). Used instead of
    the error-bar stem when a dashed linestyle is requested."""
    xs, ys = [], []
    for xi, v, b in zip(x, values, bar_values):
        if pd.isna(v) or pd.isna(b):
            continue
        xs += [xi, xi, None]
        ys += [v, b, None]
    return dict(x=xs, y=ys, mode='lines',
                line=dict(color=color, dash=dash, width=width),
                opacity=alpha, hoverinfo='skip', showlegend=False)


def _overlay_set_frames(overlay_sets, x, y_list, agg_func, query=None, rows=None):
    """``(dataset, values, counts)`` per bar-chart overlay set (``bar(...,
    overlay_sets=)``), in draw order: each set's ``y`` columns reduced per
    ``x`` category exactly as its bars would be (see ``_bar_frame``), so the
    marker is the value the set's bar would have had. ``query`` (a panel's
    ``subplot_queries`` entry, run through the ``_PanelRows`` ``rows``)
    narrows the rows first, as it does the bars'. Sets without ``x``, or
    that can't evaluate ``query`` or have no rows matching it, are skipped."""
    rows = rows or _PanelRows()
    frames = []
    for ds in _in_draw_order(overlay_sets or ()):
        if x not in ds.columns:
            continue
        df = rows.frame(ds, [x] + y_list, query)
        if df is None or df.empty:
            continue
        df, n_df = _bar_frame(df, x, list(df.columns), agg_func)
        frames.append((ds, df, n_df))
    return frames


def _overlay_set_marker_kw(ds, edge_default):
    """``marker`` and ``opacity`` kwargs for a bar-chart overlay set: the set's
    own symbol, size, color, ``fill``, edge and alpha, as contour overlays
    draw them. The marker is all an overlay set draws, so a set whose markers
    are off (``marker=None`` / ``markersize=0``) falls back to its index's
    symbol and the default size instead of vanishing."""
    symbol = ds.marker if ds.marker is not None else marker_map(ds.index)
    size = ds.markersize or 10
    marker = dict(
        symbol=get_plotly_marker(symbol), size=size,
        color=ds.color if ds.fill else 'rgba(0,0,0,0)',
        line=dict(width=ds.edgewidth if ds.fill else _hollow_edgewidth(ds.edgewidth),
                  color=ds.color if not ds.fill else (ds.edge_color or edge_default)),
    )
    opacity = _split_alpha(ds.get_format_dict(), ds.color, marker, {})
    return dict(marker=marker, opacity=opacity)


def _overlay_set_glyph_kw(ds, var_fmt, edge_default, x_vals, values, bar_values=None):
    """``(trace kwargs, stem kwargs or None)`` for one overlay-set trace.

    The glyph follows the y variable's ``var_format``, as a ``markers=``
    column's does: ``style`` ('marker' / 'tick' / 'whisker'), and for a
    whisker ``linestyle`` (stem dash, 'None' hides it) and ``linewidth``.
    Everything that tells the overlay sets apart (color, symbol, size, fill,
    alpha) stays the set's own. A whisker stems from the value to
    ``bar_values`` (the bar it sits on, aligned to ``x_vals``); with no bar
    it is drawn as a bare tick. A dashed stem comes back as a companion line
    trace's kwargs, since error-bar stems can't dash."""
    style = var_fmt.get('style', 'marker')
    if style not in ('tick', 'whisker'):
        return _overlay_set_marker_kw(ds, edge_default), None
    dash = (get_plotly_linestyle(var_fmt['linestyle'])
            if var_fmt.get('linestyle') is not None else 'solid')
    width = var_fmt.get('linewidth', 2)
    alpha = ds.alpha_marker if ds.alpha_marker is not None else ds.alpha
    alpha = 1 if alpha is None else alpha
    kw = _overlay_marker_kw(style, None, ds.color, ds.markersize or 10, alpha,
                            edge_default, values=values, bar_values=bar_values,
                            stem_dash=dash, stem_width=width)
    stem = (_whisker_stem_kw(x_vals, values, bar_values, ds.color, alpha, dash, width)
            if style == 'whisker' and bar_values is not None
            and dash and dash != 'solid' else None)
    return kw, stem


def _bar_marker(ds, color, edge_default, edges=True):
    """``marker`` kwargs of a dataset's bars drawn in ``color``: hollow and
    outlined in it with ``fill=False``, else outlined in the set's edge style.
    ``edges=False`` leaves a filled bar bare unless the set's ``edgewidth`` or
    ``edge_color`` was changed from the built-in."""
    if not ds.fill:
        return dict(color='rgba(0,0,0,0)',
                    line=dict(color=color, width=_hollow_edgewidth(ds.edgewidth)))
    if not (edges or ds.edgewidth != _DATASET_FORMAT_DEFAULTS['edgewidth']
            or ds.edge_color not in (None, _DATASET_FORMAT_DEFAULTS['edge_color'])):
        return dict(color=color)
    return dict(color=color, line=dict(color=ds.edge_color or edge_default,
                                       width=ds.edgewidth))


def _bar_values_at(bar_df, x, col, x_vals):
    """The bar heights of ``bar_df[col]`` at each of ``x_vals`` (NaN where
    that bar set has no such category): what an overlay's whisker stems to.
    With ``agg=False`` a repeated category takes its first row's bar."""
    if bar_df is None or col not in bar_df.columns:
        return None
    heights = bar_df.groupby(x, sort=False, observed=True)[col].first()
    return x_vals.map(heights)          # keeps x_vals' index, aligned with values


# Added to a hollow (fill=False) marker's edgewidth: the outline is the whole
# marker then, and the stored width reads as too thin on its own.
_HOLLOW_EDGE_BOOST = 1


def _hollow_edgewidth(edgewidth):
    """Visible outline width for a hollow (fill=False) marker."""
    return (edgewidth if edgewidth is not None else 1) + _HOLLOW_EDGE_BOOST


def _fill_marker_kw(color, fill, edgewidth=1):
    """Marker color/outline keys honoring a fill toggle: a solid ``color`` fill
    when ``fill`` is True, or a hollow marker (transparent fill, ``color``
    outline) when False. Mirrors the hollow-marker handling in ``uniplot``."""
    if fill:
        return {'color': color}
    return {'color': 'rgba(0,0,0,0)',
            'line': dict(width=_hollow_edgewidth(edgewidth), color=color)}


def _union_ranges(ranges):
    """Union a list of (min, max) axis-range tuples into one spanning range.

    ``None`` entries are ignored. Returns ``None`` when nothing is supplied,
    the sole tuple unchanged when only one contributes (preserving a
    deliberately reversed axis), else the (min, max) spanning all endpoints.

    Used so a ``scale()`` set on a bar-overlay column (marker/tick/whisker),
    which shares the bar's y-axis, widens that axis to keep both the bars and
    the overlay in frame instead of being silently dropped."""
    ranges = [r for r in ranges if r is not None]
    if not ranges:
        return None
    if len(ranges) == 1:
        return tuple(ranges[0])
    pts = [p for r in ranges for p in r]
    return (min(pts), max(pts))

# -----------------------------------------------------------------------------
# Dataset Class
# -----------------------------------------------------------------------------

_SET_ID_COL = '_SET_ID'

# A row-stacked combined frame with more numpy blocks than this is copied
# into consolidated blocks (see _register_sets). pandas starts warning about
# fragmentation at 100.
_MAX_FRAME_BLOCKS = 32


# uc.float32 stores a float64 column as float32 only when the rounding stays
# under this fraction of the column's spread (its range, or its magnitude when
# constant): about 1/100,000, which no plot or table shows. Large offsets
# fail it — epoch-second timestamps would round to minutes — and stay float64.
FLOAT32_TOLERANCE = 1e-5

# float32 rounds to nearest within half a unit in its 24-bit significand.
_FLOAT32_ROUNDING = 2.0 ** -24


def _float32_safe(values):
    """Whether float64 ``values`` survive float32 within FLOAT32_TOLERANCE.
    NaN is ignored; a column holding nothing else is safe."""
    if not values.size:
        return True
    lo, hi = values.min(), values.max()     # NaN if any NaN: checked below
    if not (np.isfinite(lo) and np.isfinite(hi)):
        finite = values[np.isfinite(values)]
        if not finite.size:
            return True
        lo, hi = finite.min(), finite.max()
    size = max(abs(lo), abs(hi))
    spread = (hi - lo) or size
    return bool(size * _FLOAT32_ROUNDING <= FLOAT32_TOLERANCE * spread)


def _to_float32(df):
    """``df`` with every float64 column :func:`_float32_safe` allows stored as
    float32, and the labels of those it kept as float64.

    Rebuilt from its columns rather than cast in place, so the result comes
    back consolidated and in its column order; ``df`` itself is untouched. A
    frame with nothing to convert is returned as it is.
    """
    # Plain arrays into the constructor, and items() rather than iloc: on a
    # wide set the per-column pandas overhead was most of the cost.
    kept, columns, converted = [], {}, False
    for i, (label, col) in enumerate(df.items()):
        if col.dtype == np.float64:
            values = col.to_numpy()
            if _float32_safe(values):
                columns[i] = values.astype(np.float32)
                converted = True
                continue
            kept.append(label)
        columns[i] = col.array
    if not converted:
        return df, kept
    out = pd.DataFrame(columns, index=df.index)
    out.columns = df.columns
    return out, kept


def _consolidated(df):
    """``df``, or a consolidated copy when row-stacking fragmented it.

    Sets that share their columns stack into one block per dtype already, and
    copying those would hold a second copy of the whole frame for nothing. Each
    extension-dtype column (strings, categoricals) is its own block however the
    frame was built, so only numpy blocks count. A pandas without the block
    internals read here gets the copy, as before.
    """
    try:
        blocks = sum(not b.is_extension for b in df._mgr.blocks)
    except AttributeError:
        return df.copy()
    return df.copy() if blocks > _MAX_FRAME_BLOCKS else df

# Above this many points a scatter trace renders with WebGL (go.Scattergl)
# instead of SVG — SVG creates one DOM node per point and locks the browser
# on dense transient data. Set to None to always use SVG.
WEBGL_POINT_THRESHOLD = 10_000

# The styled HTML tables (table(), summary(), list_sets(), list_parms()) draw
# this many body rows up front and the rest on request: every row in the DOM
# at once froze the page for seconds on a table over every set's rows.
TABLE_CHUNK_ROWS = 500


def _scatter_cls(n_points):
    """Trace class for a scatter of ``n_points``: Scattergl past the WebGL
    threshold, plain Scatter below it (or when the threshold is disabled)."""
    if WEBGL_POINT_THRESHOLD is None:
        return go.Scatter
    return go.Scattergl if n_points > WEBGL_POINT_THRESHOLD else go.Scatter


def _data_col_indexer(cdf):
    """Integer positions of every combined-frame column except _SET_ID."""
    return np.flatnonzero(cdf.columns.to_numpy() != _SET_ID_COL)


def _compact_indices(indices):
    """Render set indices compactly, collapsing runs: [0, 1, 2, 5] -> '0-2, 5'."""
    runs = []
    for i in sorted(indices):
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


class _DatasetFrameView:
    """Mutable per-set view onto a UnichartNotebook's combined DataFrame.

    Reads return a per-set slice (with _SET_ID hidden). Writes scatter values
    back into the combined frame, NaN-filling other sets when a new column is
    introduced. Exists so that legacy `ds._df_full[col] = values` patterns
    continue to work after the storage refactor.

    Unlike ``Dataset.df``, reads here are ownership-agnostic: the slice spans
    every combined-frame column, including other sets' all-NaN phantoms.
    """

    def __init__(self, dataset):
        self._dataset = dataset

    def _slice(self):
        uc = self._dataset._notebook
        cdf = uc._combined_df
        pos = uc._set_positions(self._dataset._set_id)
        return cdf.iloc[pos, _data_col_indexer(cdf)]

    def __getitem__(self, key):
        return self._slice()[key]

    @staticmethod
    def _is_object_like(value):
        """True if value carries string/object (non-numeric) data."""
        if value is None:
            return False
        if isinstance(value, str):
            return True
        if isinstance(value, pd.Series):
            return not pd.api.types.is_numeric_dtype(value)
        if isinstance(value, np.ndarray):
            return value.dtype == object or value.dtype.kind in ('U', 'S')
        # scalar: numbers (incl. bool) are numeric-friendly, everything else isn't
        return not isinstance(value, numbers.Number)

    def __setitem__(self, key, value):
        self._assign(key, value)

    def _assign(self, key, value, reapply=True):
        """Body of ``__setitem__``. ``reapply=False`` skips the notebook-wide
        query refresh so a caller writing several sets in one logical operation
        can refresh once at the end instead of once per set."""
        notebook = self._dataset._notebook
        cdf = notebook._combined_df
        mask = (cdf[_SET_ID_COL] == self._dataset._set_id)
        target_idx = cdf.index[mask]

        # Normalize the value and validate length for array-likes.
        if isinstance(value, pd.Series):
            # Align by label; labels absent from this set are dropped,
            # missing target labels become NaN.
            assign_val = value.reindex(target_idx)
        elif hasattr(value, '__len__') and not isinstance(value, str):
            n = len(target_idx)
            if len(value) != n:
                raise ValueError(
                    f"Length mismatch assigning '{key}' to set "
                    f"{self._dataset.index}: {len(value)} values for {n} rows.")
            assign_val = np.asarray(value)
        else:
            assign_val = value

        # Choose/repair the column dtype. A masked .loc assignment cannot
        # upcast in place on modern pandas, so a string into a float64 column
        # raises. Create new columns — and widen existing numeric ones — to
        # object when the incoming value is non-numeric.
        incoming_object = self._is_object_like(assign_val)
        if key not in cdf.columns:
            cdf[key] = pd.Series(
                None if incoming_object else np.nan,
                index=cdf.index,
                dtype=object if incoming_object else float,
            )
        elif incoming_object and cdf[key].dtype != object:
            cdf[key] = cdf[key].astype(object)

        # Overwriting a column this set already owns changes values its
        # source file cannot reproduce.
        if key in self._dataset._own_cols:
            self._dataset._mark_source_modified()
        cdf.loc[mask, key] = assign_val
        # Writing through the view claims the column for this set — including
        # the case of filling NaNs into a column another set introduced.
        self._dataset._own_cols.add(key)
        if reapply:
            notebook._reapply_all_queries()

    @property
    def columns(self):
        return self._slice().columns

    @property
    def index(self):
        return self._slice().index

    @property
    def empty(self):
        return self._slice().empty

    def __len__(self):
        return len(self._slice())

    def __repr__(self):
        return repr(self._slice())

    def __getattr__(self, name):
        return getattr(self._slice(), name)


class Dataset:
    """Façade over a slice of a UnichartNotebook's combined DataFrame.

    Holds only formatting/state attributes plus a reference to the parent
    notebook and an internal set id. The actual row data lives in
    `notebook._combined_df`, keyed by the `_SET_ID` column.
    """

    def __init__(self, notebook, set_id, index=0, title=None, display_parms=None,
                 own_cols=None):
        if not hasattr(notebook, '_combined_df'):
            raise TypeError(
                "Dataset must be constructed by a UnichartNotebook; "
                "use UnichartNotebook.load_df(df, ...) instead.")
        self._notebook = notebook
        self._set_id = set_id
        self._query = None
        self._query_mask = None
        self._select = True

        # Columns this set actually owns. Other sets' columns exist in the
        # combined frame as all-NaN phantoms for this set; ownership keeps
        # them out of `df`/`columns`. None (legacy construction) means
        # "everything currently in the combined frame".
        if own_cols is None:
            own_cols = set(notebook._combined_df.columns)
        self._own_cols = {c for c in own_cols if c != _SET_ID_COL}

        if title:
            self.title = title
        else:
            cdf = notebook._combined_df
            pos = notebook._set_positions(set_id)
            if "TITLE" in cdf.columns and len(pos):
                self.title = str(cdf["TITLE"].iloc[pos[0]])
            else:
                self.title = "Untitled"

        self.index = index
        # "index: title" — matches how legends/trace names identify a set.
        self.title_format = f"{index}: {self.title}"

        self._color = notebook._color_at(index)

        # Per-dataset style defaults come from the notebook so set_default_format
        # controls how future loaded datasets look. Falls back to the built-ins.
        fmt = getattr(notebook, 'default_format', _DATASET_FORMAT_DEFAULTS)
        # Marker is per-index by default; a default marker (symbol or None=off)
        # set via set_default_format overrides the marker_map assignment.
        default_marker = fmt.get('marker', _MARKER_BY_INDEX)
        self._marker = (notebook._marker_at(index)
                        if default_marker is _MARKER_BY_INDEX else default_marker)
        self._edge_color = fmt.get('edge_color', 'black')
        self._fill = fmt.get('fill', True)
        self._linestyle = fmt.get('linestyle', None)
        self.markersize = fmt.get('markersize', 10)
        self.marker_interval = fmt.get('marker_interval', None)
        self.alpha = fmt.get('alpha', 1)
        self.alpha_marker = fmt.get('alpha_marker', None)
        self.alpha_line = fmt.get('alpha_line', None)
        self.hue = ""
        self.hue_palette = fmt.get('hue_palette', 'Jet')
        self.hue_order = None
        self.reg_order = None
        self.style = None
        self.linewidth = fmt.get('linewidth', 2)
        self.edgewidth = fmt.get('edgewidth', 1)
        # Mutually exclusive, and each setter clears the other, so the raw
        # attributes must exist before either is assigned.
        self._sig_figs = None
        self._decimals = None
        self.sig_figs = fmt.get('sig_figs', None)
        self.decimals = fmt.get('decimals', None)
        self.set_type = 1
        self.data_type = 'discrete'
        self.delta_sets = None
        # Data provenance, populated by the load paths. ``file_path`` is the
        # absolute source file (None for in-memory data); ``_source`` carries
        # everything needed to re-create this set from its source again
        # (read_kwargs, group split column/key, and the column set at load
        # time so save_session can tell when derived columns were added).
        # Cleared by df replacement, which severs the link to the source.
        self.file_path = None
        self._source = None
        self._display_parms = coerce_display_parms(display_parms)
        self._plot_type = 'scatter'
        self._order = None
        self._zorder = 0
        self._show_legend = True

    def _mark_source_modified(self):
        """Record that a column this set loaded from its source has since been
        overwritten. The source file no longer reproduces the set's values, so
        save_session must embed the rows instead of writing a file reference
        (added/removed columns are detected separately, via ``load_cols``)."""
        if self._source is not None:
            self._source['modified'] = True

    def _raw_df(self):
        """All rows for this set, unmasked, with _SET_ID stripped."""
        cdf = self._notebook._combined_df
        pos = self._notebook._set_positions(self._set_id)
        return cdf.iloc[pos, _data_col_indexer(cdf)]

    def _masked_positions(self):
        """Integer row positions of this set in the combined frame, with the
        query mask applied. Positions come from the notebook's per-set cache,
        so no full-column scan or full-width row copy is needed."""
        pos = self._notebook._set_positions(self._set_id)
        if self._query_mask is not None:
            cdf = self._notebook._combined_df
            qm = self._query_mask.reindex(cdf.index, fill_value=False).to_numpy()
            pos = pos[qm[pos]]
        return pos

    def _own_col_positions(self):
        """Integer positions of this set's own columns within the combined
        frame (reconciling ownership with any untracked column changes first)."""
        self._notebook._reconcile_columns()
        own = self._own_cols
        cols = self._notebook._combined_df.columns
        return [i for i, c in enumerate(cols) if c != _SET_ID_COL and c in own]

    @property
    def columns(self):
        """Column labels this set actually owns, in combined-frame order —
        without materializing any rows. All-NaN phantom columns introduced by
        *other* sets sharing the combined frame are excluded. Ownership is
        kept current by the write APIs and by automatic reconciliation of
        columns added/removed directly on ``uc.df``; after in-place value
        surgery on the live frame, call ``uc.refresh_own_columns(rescan=True)``.
        """
        cols = self._notebook._combined_df.columns
        return pd.Index([cols[i] for i in self._own_col_positions()])

    def cols(self, keys, masked=True):
        """Rows of just the requested column(s) — far cheaper than ``self.df[keys]``
        on wide frames, since only the named columns are copied. Missing keys are
        silently skipped; duplicated column labels keep their first occurrence
        (matching the plotters' dedup behavior). Returns a fresh copy.

        Explicitly requested keys are served from the combined frame whether or
        not this set owns them (a phantom column comes back all-NaN).
        """
        cdf = self._notebook._combined_df
        if not isinstance(keys, (list, tuple)):
            keys = [keys]
        col_pos = []
        for k in dict.fromkeys(keys):
            locs = cdf.columns.get_indexer_for([k])
            locs = locs[locs >= 0]
            if len(locs):
                col_pos.append(locs[0])
        pos = (self._masked_positions() if masked
               else self._notebook._set_positions(self._set_id))
        return cdf.iloc[pos, col_pos]

    def __getitem__(self, key):
        """Read a column (or columns) for this set, e.g. ``ds['FN']``.

        Copies only the requested column(s), not the full set width.
        """
        if isinstance(key, list):
            return self.cols(key)
        return self._notebook._combined_df[key].iloc[self._masked_positions()]

    def __setitem__(self, key, value):
        """Write a column back into the combined frame for this set.

        This is the supported way to add or modify columns, e.g.
        ``ds['NEW'] = ds['A'] * 2``. Writing through ``ds.df[...]`` does NOT
        persist, because ``df`` returns a fresh slice (a copy) each call.
        """
        self._df_full[key] = value

    @property
    def order(self):
        return self._order

    @order.setter
    def order(self, value):
        if value is None or value in self.columns:
            self._order = value
        else:
            raise ValueError(f"Invalid order column: {value}")

    @property
    def zorder(self):
        """Draw order: sets are plotted in ascending ``zorder`` (default 0),
        later traces on top; ties keep load order."""
        return self._zorder

    @zorder.setter
    def zorder(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid zorder (expected a number): {value!r}")
        self._zorder = value

    @property
    def df(self):
        """Read-only view of this set's rows (query mask applied), restricted
        to the columns this set owns — all-NaN phantom columns introduced by
        other sets are excluded (see :attr:`columns`).

        Returns a fresh copy each call, so assigning to it does NOT persist:
        use ``ds['col'] = ...`` (or ``uc.set_column``) to write back.
        """
        cdf = self._notebook._combined_df
        return cdf.iloc[self._masked_positions(), self._own_col_positions()]

    @df.setter
    def df(self, value):
        # _replace_set_rows reapplies every set's query mask (the global index
        # is rebuilt on replacement, which would otherwise stale other masks).
        self._notebook._replace_set_rows(self._set_id, value)

    @property
    def _df_full(self):
        return _DatasetFrameView(self)

    @_df_full.setter
    def _df_full(self, value):
        self._notebook._replace_set_rows(self._set_id, value)

    @property
    def query(self):
        return self._query

    @query.setter
    def query(self, value):
        self._query = value
        self._apply_query()

    def _apply_query(self):
        cdf = self._notebook._combined_df
        if not self._query:
            self._query_mask = None
            return
        set_rows = cdf.iloc[self._notebook._set_positions(self._set_id)]
        try:
            filtered = set_rows.query(self._query)
        except Exception as e:
            raise ValueError(f"Query error: {e}")
        if filtered.empty:
            print(f"No data in set {self.index} after query: {self._query}. Turning Set Off...")
            self._select = False
            self._query_mask = None
            return
        mask = pd.Series(False, index=cdf.index)
        mask.loc[filtered.index] = True
        self._query_mask = mask

    @property
    def color(self): return self._color

    @color.setter
    def color(self, value): self._color = value
        
    @property
    def select(self): return self._select

    @select.setter
    def select(self, value):
        if str(value).lower() in ['true', '1', 't', 'on']:
            self._select = True
        elif str(value).lower() in ['false', '0', 'f', 'off']:
            self._select = False
        else:
            raise ValueError(f"Invalid value for select: {value}")

    @property
    def edge_color(self): return self._edge_color

    @edge_color.setter
    def edge_color(self, value): self._edge_color = value

    @property
    def fill(self): return self._fill

    @fill.setter
    def fill(self, value):
        if str(value).lower() in ['true', '1', 't', 'on']:
            self._fill = True
        elif str(value).lower() in ['false', '0', 'f', 'off']:
            self._fill = False
        else:
            raise ValueError(f"Invalid value for fill: {value}")

    @property
    def show_legend(self):
        """Whether this set gets entries in plot legends (its data is drawn
        either way). See :meth:`UnichartNotebook.legend`."""
        return self._show_legend

    @show_legend.setter
    def show_legend(self, value):
        if str(value).lower() in ['true', '1', 't', 'on']:
            self._show_legend = True
        elif str(value).lower() in ['false', '0', 'f', 'off']:
            self._show_legend = False
        else:
            raise ValueError(f"Invalid value for show_legend: {value}")

    @property
    def plot_type(self): return self._plot_type

    @plot_type.setter
    def plot_type(self, value):
        valid_plot_types = ['scatter', 'contour', 'histogram']
        if value in valid_plot_types:
            self._plot_type = value
        else:
            raise ValueError(f"Invalid plot_type: {value}")
        
    @property
    def marker(self): return self._marker

    @marker.setter
    def marker(self, value): self._marker = value

    @property
    def marker_interval(self):
        """Which of the set's markers show (see
        :meth:`UnichartNotebook.marker_interval`); None shows every one."""
        return self._marker_interval

    @marker_interval.setter
    def marker_interval(self, value): self._marker_interval = _check_marker_interval(value)

    @property
    def linestyle(self): return self._linestyle

    @linestyle.setter
    def linestyle(self, value): self._linestyle = value

    @property
    def linewidth(self): return self._linewidth

    @linewidth.setter
    def linewidth(self, value):
        if isinstance(value, (int, float)) and value >= 0:
            self._linewidth = value
        else:
            raise ValueError(f"Invalid linewidth: {value}")

    @property
    def edgewidth(self): return self._edgewidth

    @edgewidth.setter
    def edgewidth(self, value):
        if isinstance(value, (int, float)) and value >= 0:
            self._edgewidth = value
        else:
            raise ValueError(f"Invalid edgewidth: {value}")

    @property
    def sig_figs(self): return self._sig_figs

    @sig_figs.setter
    def sig_figs(self, value):
        # None = unset: every display keeps its own built-in precision.
        if value is None or (isinstance(value, int) and not isinstance(value, bool)
                             and value >= 1):
            self._sig_figs = value
            if value is not None:
                self._decimals = None     # the two are alternatives
        else:
            raise ValueError(
                f"Invalid sig_figs: {value!r} (expected a positive integer or None)")

    @property
    def decimals(self): return self._decimals

    @decimals.setter
    def decimals(self, value):
        # The fixed-places spelling of sig_figs; 0 means whole numbers.
        if value is None or (isinstance(value, int) and not isinstance(value, bool)
                             and value >= 0):
            self._decimals = value
            if value is not None:
                self._sig_figs = None     # the two are alternatives
        else:
            raise ValueError(
                f"Invalid decimals: {value!r} (expected a non-negative integer or None)")

    @property
    def display_parms(self): return self._display_parms

    @display_parms.setter
    def display_parms(self, value):
        self._display_parms = coerce_display_parms(value)

    def sel_query(self, query):
        self.query = query

    def update_format_dict(self, format_options):
        for key, value in format_options.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Invalid format key: {key}")

    def get_format_dict(self):
        return {
            'title': self.title,
            'color': self.color,
            'marker': self.marker,
            'edge_color': self.edge_color,
            'fill': self.fill,
            'linestyle': self.linestyle,
            'markersize': self.markersize,
            'marker_interval': self.marker_interval,
            'alpha': self.alpha,
            'alpha_marker': self.alpha_marker,
            'alpha_line': self.alpha_line,
            'hue': self.hue,
            'hue_palette': self.hue_palette,
            'hue_order': self.hue_order,
            'reg_order': self.reg_order,
            'zorder': self.zorder,
            'show_legend': self.show_legend,
            'index': self.index,
            'style': self.style,
            'display_parms': self.display_parms,
            'plot_type': self.plot_type,
            'linewidth': self.linewidth,
            'edgewidth': self.edgewidth,
            'sig_figs': self.sig_figs,
            'decimals': self.decimals,
        }
    
    def set_format_option(self, key, value):
        if hasattr(self, key):
            setattr(self, key, value)
        else:
            raise ValueError(f"Invalid format key: {key}")

    def get_title(self):
        return self.title

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

def coerce_display_parms(value):
    """Normalize a ``display_parms`` value into a clean list of column names.

    Accepts ``None`` (-> ``[]``), a single string (-> ``[name]``), or any
    iterable of names (list, tuple, pandas.Index, numpy array, ...). Entries
    are stringified, stripped of blanks, and de-duplicated while preserving
    order. A non-iterable, non-string value raises ``ValueError`` so genuine
    mistakes still surface.
    """
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, dict):
        raise ValueError("display_parms must be a column name or list of names, not a dict")
    elif hasattr(value, '__iter__'):
        items = list(value)
    else:
        raise ValueError(f"display_parms must be a column name or list of names, got {type(value).__name__}")
    out = []
    for item in items:
        name = str(item).strip()
        if name and name not in out:
            out.append(name)
    return out


def _hover_fmt(sig_figs, default, decimals=None):
    """d3 number format for a hover readout: ``.<n>g`` when the dataset carries
    a ``sig_figs``, ``.<n>f`` when it carries ``decimals`` instead, else the
    call site's own built-in format."""
    if sig_figs:
        return f".{sig_figs}g"
    if decimals is not None:
        return f".{decimals}f"
    return default


def build_hover_data(df, parms, sig_figs=None, decimals=None):
    """Build robust hover ``customdata`` + template lines for ``display_parms``.

    Returns ``(customdata, lines)`` where ``customdata`` is an ndarray suitable
    for a trace's ``customdata`` (or ``None`` when there is nothing to show) and
    ``lines`` is a list of ``"<br>name: %{customdata[i]...}"`` template
    fragments to append to a hovertemplate.

    Each parm is formatted by dtype so that "certain data" renders cleanly:

    * datetimes are pre-rendered to readable strings (never raw epoch ints or
      ``...T00:00:00`` ISO blobs, and ``NaT`` shows blank);
    * booleans show ``True`` / ``False`` rather than ``1`` / ``0``;
    * integers print in full, without scientific notation;
    * floats use general precision (``.6g``, or the dataset's ``sig_figs`` /
      ``decimals`` when it has one);
    * anything else (categories, strings, objects) is shown as-is;
    * missing values render blank instead of ``NaN`` / ``None``.

    Parms missing from ``df`` are skipped. Building each column independently
    also avoids the mixed-dtype ``to_numpy()`` collapse that previously turned
    timestamps into opaque objects.
    """
    float_fmt = _hover_fmt(sig_figs, '.6g', decimals)
    cols = []
    lines = []
    for parm in parms:
        if parm not in df.columns:
            continue
        s = df[parm]
        i = len(cols)
        if pd.api.types.is_datetime64_any_dtype(s):
            # any non-midnight time component -> include H:M:S. The notna mask
            # is required because NaT != NaT is True in pandas.
            has_time = bool((s.notna() & (s != s.dt.normalize())).any())
            fmt = '%Y-%m-%d %H:%M:%S' if has_time else '%Y-%m-%d'
            col = s.dt.strftime(fmt).where(s.notna(), '')
            cols.append(col.to_numpy())
            lines.append(f"<br>{parm}: %{{customdata[{i}]}}")
        elif pd.api.types.is_bool_dtype(s):
            col = np.where(s.to_numpy(), 'True', 'False')
            cols.append(col)
            lines.append(f"<br>{parm}: %{{customdata[{i}]}}")
        elif pd.api.types.is_integer_dtype(s):
            cols.append(s.to_numpy())
            # plain %{customdata} prints integers in full (no .5g sci notation)
            lines.append(f"<br>{parm}: %{{customdata[{i}]}}")
        elif pd.api.types.is_numeric_dtype(s):
            cols.append(s.to_numpy())
            lines.append(f"<br>{parm}: %{{customdata[{i}]:{float_fmt}}}")
        else:
            col = s.astype(object).where(s.notna(), '')
            cols.append(col.to_numpy())
            lines.append(f"<br>{parm}: %{{customdata[{i}]}}")
    if not cols:
        return None, []
    customdata = np.column_stack(cols) if len(cols) > 1 else cols[0].reshape(-1, 1)
    return customdata, lines


def table_read(df, x_col, y_col, x_in, kind='linear', fill_value='extrapolate', bounds_error=False):
    """Interpolate values from a DataFrame column using 1-D interpolation.

    This function sorts the DataFrame by the x column, constructs a 1-D
    interpolator for the (x_col, y_col) pairs using scipy.interpolate.interp1d,
    and evaluates the interpolator at the provided x_in points.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the source data. Must contain columns named
        x_col and y_col.
    x_col : str
        Name of the column to use as the independent variable (x-axis).
    y_col : str
        Name of the column to use as the dependent variable (y-axis).
    x_in : array-like or scalar
        Points at which to evaluate the interpolator. Can be a scalar,
        list, or numpy array.
    kind : str or int, optional
        Specifies the kind of interpolation to use. Passed directly to
        scipy.interpolate.interp1d (e.g. 'linear', 'nearest', 'zero',
        'slinear', 'quadratic', 'cubic', or an integer for spline order).
        Default is 'linear'.
    fill_value : float or (float, float) or {'extrapolate'}, optional
        Value to use for points outside the interpolation range. Matches
        interp1d's fill_value behavior. Default is 'extrapolate'.
    bounds_error : bool, optional
        If True, raise a ValueError when attempting to interpolate outside
        the range of x values. If False, use fill_value. Default is False.

    Returns
    -------
    numpy.ndarray or scalar
        Interpolated y values corresponding to x_in. The type mirrors the
        output of scipy.interpolate.interp1d evaluated at x_in (scalar or
        array).

    Notes
    -----
    - The DataFrame is sorted by x_col before building the interpolator to
      ensure monotonic x values as expected by interp1d.
    - For best results, ensure x_col contains unique values; duplicate x
      values can lead to undefined behavior from interp1d.

    """
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns '{x_col}' and '{y_col}' must be present in the DataFrame.")

    df_sorted = df.sort_values(by=x_col)
    x_values = df_sorted[x_col].values
    y_values = df_sorted[y_col].values

    f = interp1d(
        x_values,
        y_values,
        kind=kind,
        fill_value=fill_value,
        bounds_error=bounds_error,
    )

    y_interp = f(x_in)
    return y_interp

def _parse_reg_spec(spec):
    """Normalize reg_order spec into (kind, param)."""
    if not spec:
        return None, None
    if isinstance(spec, bool):
        return None, None
    if isinstance(spec, numbers.Number):
        return ('poly', int(spec)) if spec > 0 else (None, None)

    aliases = {
        'linear': ('poly', 1), 'lin': ('poly', 1),
        'quadratic': ('poly', 2), 'cubic': ('poly', 3),
        'poly': ('poly', None),
        'log': ('log', None), 'logarithmic': ('log', None),
        'exp': ('exp', None), 'exponential': ('exp', None),
        'power': ('power', None), 'pow': ('power', None),
        'lowess': ('lowess', 0.3), 'loess': ('lowess', 0.3),
        'spline': ('spline', 3), 'cubic_spline': ('spline', 3),
        'ma': ('ma', None), 'moving_average': ('ma', None), 'rolling': ('ma', None),
    }

    if isinstance(spec, str):
        s = spec.lower().strip()
        if s in aliases: return aliases[s]
        if s.startswith('poly'):
            try: return 'poly', int(s[4:])
            except ValueError: pass
        raise ValueError(f"Unknown regression type: {spec!r}")

    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        kind, param = spec
        kind = str(kind).lower().strip()
        if kind in aliases:
            return aliases[kind][0], param
        raise ValueError(f"Unknown regression kind: {kind!r}")

    raise ValueError(f"Invalid reg_order spec: {spec!r}")


def _calculate_regression(df, x_col, y_col, spec):
    """
    Compute a regression curve. Returns (x_array, y_array, label).
    Returns (None, None, None) when spec is falsy or fit cannot be computed.
    """
    kind, param = _parse_reg_spec(spec)
    if kind is None:
        return None, None, None

    df_clean = df.dropna(subset=[x_col, y_col]).sort_values(by=x_col)
    x = df_clean[x_col].to_numpy(dtype=float)
    y = df_clean[y_col].to_numpy(dtype=float)
    if len(x) < 2:
        return None, None, None

    x_lin = np.linspace(x.min(), x.max(), 200)

    try:
        if kind == 'poly':
            order = int(param) if param else 1
            if len(x) < order + 1:
                return None, None, None
            p = np.poly1d(np.polyfit(x, y, order))
            label = 'Linear' if order == 1 else f'LS{order}'
            return x_lin, p(x_lin), label

        if kind == 'log':
            mask = x > 0
            if mask.sum() < 2: return None, None, None
            a, b = np.polyfit(np.log(x[mask]), y[mask], 1)
            y_lin = np.full_like(x_lin, np.nan)
            pos = x_lin > 0
            y_lin[pos] = a * np.log(x_lin[pos]) + b
            return x_lin, y_lin, 'Log'

        if kind == 'exp':
            mask = y > 0
            if mask.sum() < 2: return None, None, None
            b, log_a = np.polyfit(x[mask], np.log(y[mask]), 1)
            return x_lin, np.exp(log_a) * np.exp(b * x_lin), 'Exp'

        if kind == 'power':
            mask = (x > 0) & (y > 0)
            if mask.sum() < 2: return None, None, None
            b, log_a = np.polyfit(np.log(x[mask]), np.log(y[mask]), 1)
            y_lin = np.full_like(x_lin, np.nan)
            pos = x_lin > 0
            y_lin[pos] = np.exp(log_a) * np.power(x_lin[pos], b)
            return x_lin, y_lin, 'Power'

        if kind == 'lowess':
            try:
                from statsmodels.nonparametric.smoothers_lowess import lowess
            except ImportError:
                warnings.warn("LOWESS requires statsmodels. Install with `pip install \"unichart[trend]\"`.")
                return None, None, None
            frac = float(param) if param is not None else 0.3
            res = lowess(y, x, frac=frac, return_sorted=True)
            return res[:, 0], res[:, 1], f'LOWESS({frac:.2f})'

        if kind == 'spline':
            from scipy.interpolate import UnivariateSpline
            k = max(1, min(5, int(param) if param else 3))
            ux, idx = np.unique(x, return_index=True)
            uy = y[idx]
            if len(ux) < k + 1:
                return None, None, None
            spl = UnivariateSpline(ux, uy, k=k)
            return x_lin, spl(x_lin), f'Spline{k}'

        if kind == 'ma':
            window = int(param) if param else max(3, len(x) // 20)
            window = max(2, min(window, len(x)))
            ma = pd.Series(y).rolling(window=window, center=True, min_periods=1).mean().to_numpy()
            return x, ma, f'MA({window})'

    except Exception as e:
        warnings.warn(f"Regression '{kind}' failed: {e}")
        return None, None, None

    return None, None, None

# -----------------------------------------------------------------------------
# Main Plotting Functions
# -----------------------------------------------------------------------------
def _in_draw_order(datasets):
    """Datasets stable-sorted into draw order: ascending ``zorder`` (default
    0), ties keeping load order — so ``zorder=1`` lifts one set above the
    zorder-0 rest and negative values push a set behind. Plotly renders
    later-added traces on top, so the overlaid plot builders iterate this
    order; the per-dataset subplot variants keep panel order instead. Legend
    order is kept by set index via per-set ``legendrank`` stamps at the
    trace-add sites."""
    return sorted(datasets, key=lambda d: getattr(d, 'zorder', 0))


def _xy_pairs(x, y):
    """Pair up ``x`` and ``y`` (each a name or a list) the way the grid plots
    do: equal-length lists zip, a single value broadcasts against the list."""
    x_list = x if isinstance(x, list) else [x]
    y_list = y if isinstance(y, list) else [y]
    if len(x_list) == len(y_list):
        return list(zip(x_list, y_list))
    if len(x_list) == 1:
        return [(x_list[0], yi) for yi in y_list]
    if len(y_list) == 1:
        return [(xi, y_list[0]) for xi in x_list]
    raise ValueError(
        f"x and y must be the same length, or one must be a single value. "
        f"Got len(x)={len(x_list)}, len(y)={len(y_list)}."
    )


def _check_subplot_sets(value):
    """``value`` as a ``subplot_sets`` setting in its stored form; raises
    TypeError for one it isn't.

    A list (or tuple) with one entry per subplot: a dataset selector — anything
    ``select()`` takes — or None for the current selection. ``Dataset``
    objects are stored as their index, slices as range shorthand and ranges as
    lists, so the value comes back from a session's JSON meaning the same
    thing. An empty list is the same as None.
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError("subplot_sets takes a list with one dataset selector per "
                        f"subplot, e.g. ['0:3', '3:6'] or [[0, 1], 2]; got {value!r}")

    def stored(sel):
        if isinstance(sel, Dataset):
            return sel.index
        if _is_int(sel):
            return int(sel)
        if isinstance(sel, slice):
            return _slice_text(sel)
        if isinstance(sel, (list, tuple, set, range)):
            return [stored(s) for s in sel]
        return sel

    return [stored(entry) for entry in value] or None


def _check_subplot_queries(value):
    """``value`` as a ``subplot_queries`` setting in its stored form; raises
    TypeError for one it isn't.

    A list (or tuple) with one entry per subplot: a query string — anything
    :meth:`UnichartNotebook.query` takes — or None (or ``''``) for no query of
    its own. An empty list is the same as None.
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError("subplot_queries takes a list with one query per subplot, "
                        f"e.g. ['rpm > 3000', None]; got {value!r}")
    for q in value:
        if q is not None and not isinstance(q, str):
            raise TypeError(f"subplot_queries entries are query strings or None; got {q!r}")
    return [q or None for q in value] or None


def _check_subplot_scales(value):
    """``value`` as a ``subplot_scales`` setting in its stored form; raises
    TypeError for one it isn't.

    A list (or tuple) with one entry per subplot: None for the :meth:`scale`
    limits, or a dict of parameter -> range like ``scale()`` takes, each a
    ``(lo, hi)`` pair, None (the ``scale()`` limit) or ``'auto'`` (autorange,
    ignoring ``scale()``). Pairs are stored as lists, so the value comes back
    from a session's JSON meaning the same thing. An empty list is the same as
    None.
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError("subplot_scales takes a list with one entry per subplot, "
                        "e.g. [{'egt_c': (0, 900)}, {'time_s': (0, 60)}, None]; "
                        f"got {value!r}")

    def stored_range(param, r):
        if r is None or (isinstance(r, str) and r == 'auto'):
            return r
        if isinstance(r, (list, tuple)) and len(r) == 2:
            return list(r)
        raise TypeError(f"subplot_scales range for {param!r} must be a (lo, hi) "
                        f"pair, None or 'auto'; got {r!r}")

    def stored(entry):
        if entry is None:
            return None
        if not isinstance(entry, dict):
            raise TypeError("subplot_scales entries are dicts of parameter -> "
                            f"(lo, hi), e.g. {{'egt_c': (0, 900)}}, or None; got {entry!r}")
        return {param: stored_range(param, r) for param, r in entry.items()}

    return [stored(entry) for entry in value] or None


def _query_columns(query, columns):
    """The columns among ``columns`` that a query expression names — bare
    identifiers and backquoted names alike."""
    tokens = {m[0] or m[1] for m in re.findall(r"`([^`]+)`|([A-Za-z_]\w*)", query)}
    return [c for c in columns if c in tokens]


def _sets_label(indices):
    """Set indices as a subplot title: ``[0, 1, 2, 5]`` -> ``'Sets 0–2, 5'``."""
    idx = sorted(set(indices))
    if not idx:
        return "No sets"
    runs, start = [], idx[0]
    for prev, cur in zip(idx, idx[1:] + [None]):
        if cur == prev + 1:
            continue
        if prev - start >= 2:
            runs.append(f"{start}–{prev}")
        else:
            runs.extend(str(i) for i in range(start, prev + 1))
        start = cur
    return ("Set " if len(idx) == 1 else "Sets ") + ", ".join(runs)


def _numeric_hue_info(list_of_datasets, hue, axis_limits, selected_only=True):
    """The numeric hue columns among the selected datasets (all of
    ``list_of_datasets`` with ``selected_only=False``), each assigned its
    own layout coloraxis: ``{hue_col: {'ca_name', 'palette', 'lim'}}``. A
    dataset's own ``hue`` wins over the call-level one; categorical hues are
    left out (they color through a per-trace colorscale, with no colorbar)."""
    numeric_hue_info = {}
    for _ds in list_of_datasets:
        if selected_only and not _ds.select: continue
        _fmt = _ds.get_format_dict()
        _cur_hue = _fmt.get('hue') or hue
        if not _cur_hue or _cur_hue in numeric_hue_info: continue
        if _cur_hue in _ds.columns and pd.api.types.is_numeric_dtype(_ds[_cur_hue]):
            _idx = len(numeric_hue_info) + 1
            numeric_hue_info[_cur_hue] = {
                'ca_name': 'coloraxis' if _idx == 1 else f'coloraxis{_idx}',
                'palette': _fmt.get('hue_palette', 'Jet'),
                'lim': axis_limits.get(_cur_hue),
            }
    return numeric_hue_info


def _apply_hue_coloraxes(fig, numeric_hue_info):
    """Lay out one colorbar per numeric hue found by ``_numeric_hue_info``,
    stacked to the right of the plot area."""
    coloraxis_updates = {}
    for idx, (hue_col, info) in enumerate(numeric_hue_info.items()):
        ca_def = dict(
            colorscale=info['palette'],
            colorbar=dict(title=hue_col, x=1.02 + idx * 0.12, thickness=15),
        )
        if info['lim']:
            ca_def['cmin'] = info['lim'][0]
            ca_def['cmax'] = info['lim'][1]
        coloraxis_updates[info['ca_name']] = ca_def
    if coloraxis_updates:
        fig.update_layout(**coloraxis_updates)


# -----------------------------------------------------------------------------
# marker_interval: show only some of a trace's markers
# -----------------------------------------------------------------------------
# Plotly has no equivalent of Matplotlib's ``markevery``. The trace keeps every
# point (the line runs through all of them and hover reads all of them) and lists the points
# that keep a marker in ``selectedpoints``; the rest are "unselected" at
# opacity 0. Per-point marker size/opacity arrays would do the same, but Plotly
# draws the legend glyph from their mean, so every-other-marker would shrink or
# fade it; ``marker.maxdisplayed`` doesn't exist on Scattergl.
_MARKER_INTERVAL_HIDDEN = {'marker': {'opacity': 0}}

_MARKER_INTERVAL_FORMS = ("None, an int N (every Nth point), (start, N), a slice or "
                          "slice string ('1::2'), or a list of point numbers or booleans")


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _slice_from_text(text):
    """``'1::2'`` as ``slice(1, None, 2)``; ValueError for anything else."""
    parts = text.split(':')
    try:
        if not 2 <= len(parts) <= 3:
            raise ValueError
        return slice(*(int(p) if p.strip() else None for p in parts))
    except ValueError:
        raise ValueError(f"marker_interval={text!r} is not a slice string such as "
                         "'1::2' or '10:-10:5'") from None


def _slice_text(s):
    """A slice as the string that :func:`_slice_from_text` reads back."""
    if not all(v is None or _is_int(v) for v in (s.start, s.stop, s.step)):
        raise TypeError(f"marker_interval slice parts must be ints or None, got {s!r}")
    if s.step == 0:
        raise ValueError("marker_interval slice step cannot be zero")
    text = ':'.join('' if v is None else str(int(v)) for v in (s.start, s.stop))
    return text if s.step is None else f"{text}:{int(s.step)}"


def _check_marker_interval(value):
    """``value`` as a ``marker_interval`` setting in its stored form; raises
    TypeError / ValueError for one it isn't.

    The forms are Matplotlib's ``markevery``, minus its float one (spacing as a
    fraction of the plot's diagonal):

    * ``None`` — every marker (so does ``1``).
    * ``N`` (int >= 1) — every Nth point, from the first.
    * ``(start, N)`` — every Nth point, from point ``start``.
    * a ``slice``, or the same written as a string (``'1::2'``, ``'10:-10:5'``).
    * a list of point numbers; negative ones count from the end, and ones past
      the end are skipped, so one list fits sets of any length.
    * a list of booleans — a marker where True.

    Points are counted along the drawn trace (after the set's query and
    ``order``), leaving out rows with a missing x or y. ``(start, N)`` and a
    slice are stored as the slice string and booleans as their point numbers,
    so a stored value comes back from a session's JSON meaning the same thing:
    a tuple would come back as a list, which reads as two point numbers.
    """
    if value is None:
        return None
    if _is_int(value):
        if value < 1:
            raise ValueError("marker_interval must be 1 or more (1 shows every marker), "
                             f"got {value}")
        return int(value)
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"marker_interval takes {_MARKER_INTERVAL_FORMS}; got {value!r}")
    if isinstance(value, (float, np.floating)):
        raise TypeError(f"marker_interval={value!r}: a float (marker spacing as a fraction of "
                        "the plot) is not supported; use an int N for every Nth marker")
    if isinstance(value, str):
        text = value.strip()
        if _is_int_text(text):
            return _check_marker_interval(int(text))
        return _slice_text(_slice_from_text(text))
    if isinstance(value, slice):
        return _slice_text(value)
    if isinstance(value, tuple) and len(value) == 2 and all(map(_is_int, value)):
        start, step = value
        if step < 1:
            raise ValueError(f"marker_interval=(start, N) needs N >= 1, got {value!r}; for the "
                             f"points {list(value)} pass a list")
        return _slice_text(slice(start, None, step))
    if isinstance(value, (list, tuple, range, np.ndarray, pd.Series, pd.Index)):
        items = value.tolist() if hasattr(value, 'tolist') else list(value)
        if all(isinstance(v, (bool, np.bool_)) for v in items):
            return [i for i, keep in enumerate(items) if keep]
        if all(map(_is_int, items)):
            return [int(v) for v in items]
        raise TypeError("a marker_interval list must be all point numbers or all booleans, "
                        f"got {value!r}")
    raise TypeError(f"marker_interval takes {_MARKER_INTERVAL_FORMS}; got {type(value).__name__}")


def _is_int_text(text):
    return text.lstrip('+-').isdigit()


def _marker_interval_positions(spec, n):
    """Which of ``n`` points keep their marker under the stored ``marker_interval``
    ``spec``: their sorted point numbers, or None when all of them do."""
    if spec is None:
        return None
    if isinstance(spec, int):
        keep = np.arange(0, n, spec)
    elif isinstance(spec, str):
        keep = np.unique(np.arange(n)[_slice_from_text(spec)])
    else:
        nums = np.asarray(spec, dtype=int)
        nums = nums[(nums >= -n) & (nums < n)]
        keep = np.unique(np.where(nums < 0, nums + n, nums))
    return None if keep.size == n else keep


def _marker_interval_kw(spec, x, y, mode):
    """Trace keywords that show only the markers ``spec`` keeps on a trace of
    ``x`` against ``y``: ``selectedpoints`` with the rest unselected and
    invisible. Empty when it keeps them all or ``mode`` draws no markers.

    Points with a missing x or y draw nothing, so they are not counted: N=2 on
    a column filled every other row would otherwise keep all or none."""
    if spec is None or 'markers' not in mode:
        return {}
    drawn = np.flatnonzero(np.asarray(pd.notna(x)) & np.asarray(pd.notna(y)))
    keep = _marker_interval_positions(spec, drawn.size)
    if keep is None:
        return {}
    return {'selectedpoints': drawn[keep].tolist(), 'unselected': _MARKER_INTERVAL_HIDDEN}


def _marker_interval_for(call_value, dataset, variable, variable_formats=None):
    """The ``marker_interval`` a (dataset, variable) trace uses: the plot call's,
    else the variable's ``var_format``, else the dataset's."""
    if call_value is not None:
        return call_value
    var_fmt = (variable_formats or {}).get(variable, {})
    return var_fmt.get('marker_interval', getattr(dataset, 'marker_interval', None))


def _guard_marker_interval(fig):
    """Take box and lasso select off the modebar of a figure that thins its
    markers. A selection rewrites the traces' ``selectedpoints``, and clearing
    it brings every hidden marker back. unichart reads no point selections."""
    if fig is None or not any(getattr(tr, 'selectedpoints', None) is not None
                              for tr in fig.data):
        return
    remove = fig.layout.modebar.remove or []
    remove = [remove] if isinstance(remove, str) else list(remove)
    fig.update_layout(modebar_remove=remove + [b for b in ('select2d', 'lasso2d')
                                               if b not in remove])


def _markers_on(marker, markersize):
    """Whether a trace draws markers: ``marker=None`` or ``markersize=0``
    turns them off (Plotly would still draw a size-0 marker's outline)."""
    return marker is not None and markersize != 0


def _marker_line_style(fmt, color, marker, markersize, linewidth, linestyle,
                       hue, df, numeric_hue_info):
    """``marker`` / ``line`` dicts plus trace opacity for one dataset's scatter
    trace, from its format dict and the already-resolved call-level values.
    Hue, when active and present in ``df``, drives the per-point marker color
    and takes precedence over the set color / fill toggle."""
    marker_dict = dict(
        size=markersize, symbol=get_plotly_marker(marker),
        line=dict(width=fmt.get('edgewidth', 1), color=fmt.get('edge_color', 'black')),
    )
    line_dict = dict(width=linewidth, dash=get_plotly_linestyle(linestyle))
    if hue and hue in df.columns:
        hue_data = df[hue]
        if pd.api.types.is_numeric_dtype(hue_data):
            info = numeric_hue_info.get(hue, {})
            marker_dict['color'] = hue_data
            marker_dict['coloraxis'] = info.get('ca_name', 'coloraxis')
        else:
            hue_series = hue_data.astype('category')
            marker_dict['color'] = hue_series.cat.codes
            marker_dict['colorscale'] = fmt.get('hue_palette', 'Jet')
            marker_dict['showscale'] = False
    elif fmt.get('fill', True):
        marker_dict['color'] = color
    else:
        # No fill: hollow marker whose outline takes the set color.
        marker_dict['color'] = 'rgba(0,0,0,0)'
        marker_dict['line'] = dict(width=_hollow_edgewidth(fmt.get('edgewidth', 1)),
                                   color=color)
    line_dict['color'] = color
    opacity = _split_alpha(fmt, color, marker_dict, line_dict)
    return marker_dict, line_dict, opacity


def uniplot(list_of_datasets, x, y, z=None, plot_type=None, color=None, hue=None, marker=None,
            markersize=10, marker_edge_color="black", linestyle=None, hue_palette="Jet",
            hue_order=None, line=False, suppress_msg=False, return_axes=False, axes=None,
            suptitle=None, xlabel=None, ylabel=None, subplot_titles=None,
            darkmode=False, interactive=True, display_parms=None, grid=True,
            legend='above', legend_ncols=1, figsize=(12, 8), ncols=None, nrows=None, x_lim=None, y_lim=None,
            axis_limits=None, hspace=None, vspace=None, spacing_ref=None,
            marker_interval=None, variable_formats=None, subplot_sets=None,
            subplot_queries=None, labels='all'):
    # ``marker_interval`` (see _check_marker_interval) overrides every set's for this call;
    # of ``variable_formats`` only the marker_interval key is read here.
    # ``subplot_sets``: one entry per x/y pair — the datasets that subplot
    # draws, selected or not — or None (for the list or an entry) to draw the
    # selected sets.
    # ``subplot_queries``: one entry per x/y pair — a query string that
    # subplot's rows must also match, on top of each set's own query — or None.
    # ``labels``: which panels carry axis titles (see _kept_axis_titles).

    marker_interval = _check_marker_interval(marker_interval)
    axis_limits = axis_limits or {}
    x_list = x if isinstance(x, list) else [x]
    y_list = y if isinstance(y, list) else [y]
    pairs = _xy_pairs(x, y)

    n_plots = len(pairs)
    if n_plots == 0: raise ValueError("At least one x/y pair is required.")

    panel_ids = [None] * n_plots
    if subplot_sets is not None:
        if len(subplot_sets) != n_plots:
            raise ValueError(f"subplot_sets has {len(subplot_sets)} entries for "
                             f"{n_plots} subplots; give one per subplot.")
        panel_ids = [None if s is None else {id(d) for d in s} for s in subplot_sets]
    panel_queries = list(subplot_queries or [None] * n_plots)
    if len(panel_queries) != n_plots:
        raise ValueError(f"subplot_queries has {len(panel_queries)} entries for "
                         f"{n_plots} subplots; give one per subplot.")
    # Per query: whether any set could evaluate it, and the last error one
    # raised — a query no set can evaluate is a mistake, not an empty panel.
    query_ok, query_err = set(), {}

    def panels_of(ds):
        """The subplots (pair indices) that draw ``ds``."""
        return {i for i, ids in enumerate(panel_ids)
                if (ds.select if ids is None else id(ds) in ids)}

    nrows, ncols = _calc_grid(n_plots, nrows, ncols)

    if subplot_sets is None:
        numeric_hue_info = _numeric_hue_info(list_of_datasets, hue, axis_limits)
    else:
        numeric_hue_info = _numeric_hue_info(
            [d for d in list_of_datasets if panels_of(d)], hue, axis_limits,
            selected_only=False)

    # Match unicontour's r=100 per colorbar: 90 leaves the colorbar's tick
    # labels just wide enough to trip Plotly's margin autoexpand, which then
    # eats into the plot area and breaks a set_plot_size width pin.
    right_margin = max(80, len(numeric_hue_info) * 100)

    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=subplot_titles, shared_xaxes=False,
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref))
    fig.update_layout(**_base_layout(
        darkmode, None, figsize,
        title={'text': _suptitle_text(suptitle, f"{x} vs {[str(yi) for yi in dict.fromkeys(y_list)]}" if len(x_list) == 1 else f"{x_list} vs {y_list}"), 'x': 0.5, 'xanchor': 'center'},
        showlegend=(legend != 'off'),
        margin=dict(r=right_margin),
        **({'legend': dict(orientation="h")} if legend == 'above' else {}),
    ))

    for dataset in _in_draw_order(list_of_datasets):
        panels = panels_of(dataset)
        if not panels: continue

        fmt = dataset.get_format_dict()
        cur_title = fmt.get('title')
        cur_hue = fmt.get('hue') or hue
        cur_color = color or fmt.get('color')
        cur_marker = marker or fmt.get('marker')
        cur_linestyle = linestyle or fmt.get('linestyle')
        cur_markersize = fmt.get('markersize', markersize)
        cur_linewidth = fmt.get('linewidth', 2)
        cur_reg_order = fmt.get('reg_order')
        cur_idx = fmt.get('index')
        cur_sig = fmt.get('sig_figs')
        cur_dec = fmt.get('decimals')
        num_fmt = _hover_fmt(cur_sig, '.2f', cur_dec)
        hover_parms = display_parms or fmt.get('display_parms', [])

        base_cols = dataset.columns
        cols_upper = None  # built lazily on first case-insensitive miss
        valid_hover = [p for p in hover_parms if p in base_cols]
        hue_in_cols = bool(cur_hue) and cur_hue in base_cols
        ds_order = dataset.order
        order_in_cols = bool(ds_order) and ds_order != 'index' and ds_order in base_cols

        # Resolve every pair's columns up front so the set can be fetched —
        # and sorted — once as a narrow frame. Sorting the full set width to
        # plot a handful of columns dominated plot time on wide frames.
        resolved_pairs = []
        for idx_p, (x_name, yi) in enumerate(pairs):
            if idx_p not in panels or yi not in base_cols: continue
            if x_name in base_cols:
                x_col = x_name
            else:
                if cols_upper is None:
                    cols_upper = {c.upper(): c for c in base_cols}
                x_col = cols_upper.get(str(x_name).upper())
                if not x_col: continue
            resolved_pairs.append((idx_p, x_col, yi))
        if not resolved_pairs: continue

        needed = []
        for _, x_col, yi in resolved_pairs:
            needed.extend((x_col, yi))
        if hue_in_cols: needed.append(cur_hue)
        needed.extend(valid_hover)
        if order_in_cols: needed.append(ds_order)
        for idx_p, _, _ in resolved_pairs:
            if panel_queries[idx_p]:
                needed.extend(_query_columns(panel_queries[idx_p], base_cols))

        sorted_base_df = dataset.cols(list(dict.fromkeys(needed)))
        if order_in_cols:
            sorted_base_df = sorted_base_df.sort_values(by=ds_order)
        else:
            sorted_base_df = sorted_base_df.sort_index()

        queried = {}      # query -> this set's matching rows (None: it raised)
        listed = False    # legend entry goes on the set's first trace drawn
        for idx_p, x_col, yi in resolved_pairs:
            row = idx_p // ncols + 1
            col = idx_p % ncols + 1

            req_cols = [x_col, yi]
            if hue_in_cols: req_cols.append(cur_hue)
            req_cols.extend(valid_hover)

            q = panel_queries[idx_p]
            panel_df = sorted_base_df
            if q:
                if q not in queried:
                    try:
                        queried[q] = sorted_base_df.query(q)
                    except Exception as e:
                        # E.g. a column this set doesn't have: it sits this
                        # subplot out, like a set without the y column.
                        queried[q], query_err[q] = None, e
                    else:
                        query_ok.add(q)
                if queried[q] is None: continue
                panel_df = queried[q]
                if panel_df.empty: continue

            df = panel_df[list(dict.fromkeys(req_cols))]

            # x/y are already serialized as the trace's own arrays, so only the
            # hover parms ride in customdata (as a plain ndarray, not a frame) —
            # shipping x/y there as well doubled the figure payload.
            custom_data, hover_lines = build_hover_data(df, valid_hover,
                                                        cur_sig, cur_dec)

            ht = (f"<b><u>Set: {cur_idx}</u></b><br><b>{cur_title}</b><br>"
                  f"{x_col}: %{{x:{num_fmt}}}<br>{yi}: %{{y:{num_fmt}}}")
            ht += "".join(hover_lines)
            ht += "<extra></extra>"

            # A line shows when a linestyle is set (regression draws its own
            # trace, so the raw series stays point-only). Markers show unless
            # explicitly turned off with marker=None or markersize=0; if
            # neither is on, the trace draws nothing ('none').
            show_line = bool(cur_linestyle) and not cur_reg_order
            show_marker = _markers_on(cur_marker, cur_markersize)
            mode_parts = []
            if show_line: mode_parts.append('lines')
            if show_marker: mode_parts.append('markers')
            mode = "+".join(mode_parts) if mode_parts else 'none'

            marker_dict, line_dict, cur_opacity = _marker_line_style(
                fmt, cur_color, cur_marker, cur_markersize, cur_linewidth,
                cur_linestyle, cur_hue, df, numeric_hue_info)

            interval = _marker_interval_for(marker_interval, dataset, yi, variable_formats)
            fig.add_trace(_scatter_cls(len(df))(
                x=df[x_col], y=df[yi], mode=mode,
                name=f"{cur_idx}: {cur_title}",
                legendgroup=f"group_{cur_idx}",
                legendrank=1000 + cur_idx,
                marker=marker_dict, line=line_dict,
                opacity=cur_opacity,
                customdata=custom_data, hovertemplate=ht,
                # On the set's first drawn panel, which needn't be the first
                # subplot: it may lack that y column, leave the set out, or
                # query all of its rows away.
                showlegend=not listed,
                **_marker_interval_kw(interval, df[x_col], df[yi], mode),
            ), row=row, col=col)
            listed = True

            if cur_reg_order:
                rx, ry, fit_label = _calculate_regression(df, x_col, yi, cur_reg_order)
                if rx is not None:
                    fig.add_trace(go.Scatter(
                        x=rx, y=ry, mode='lines',
                        name=f"{cur_idx}: {cur_title} Fit ({fit_label})",
                        legendgroup=f"group_{cur_idx}",
                        line=dict(color=line_dict['color'], width=cur_linewidth,
                                  dash=get_plotly_linestyle(cur_linestyle)),
                        opacity=cur_opacity, hoverinfo='skip', showlegend=False
                    ), row=row, col=col)

    for q, err in query_err.items():
        if q not in query_ok:
            raise ValueError(f"subplot query {q!r} failed on every set: {err}")

    _apply_hue_coloraxes(fig, numeric_hue_info)

    y_titles = [ylabel if ylabel else yi for _, yi in pairs]
    x_titles = [xlabel if xlabel else x_name for x_name, _ in pairs]
    keep_y = _kept_axis_titles(y_titles, ncols, 'y', labels)
    keep_x = _kept_axis_titles(x_titles, ncols, 'x', labels)
    for idx_p in range(n_plots):
        row = idx_p // ncols + 1
        col = idx_p % ncols + 1
        if keep_y[idx_p]:
            fig.update_yaxes(title_text=y_titles[idx_p], title_standoff=15, row=row, col=col)
        if keep_x[idx_p]:
            fig.update_xaxes(title_text=x_titles[idx_p], title_standoff=15, row=row, col=col)

    for idx_p, (x_name, yi) in enumerate(pairs):
        row = idx_p // ncols + 1
        col = idx_p % ncols + 1
        if y_lim: fig.update_yaxes(range=y_lim, row=row, col=col)
        if x_lim: fig.update_xaxes(range=x_lim, row=row, col=col)
    if not grid:
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=False)

    return _show_or_return(fig, return_axes)

def uniplot_per_dataset(list_of_datasets, x, y, display_parms=None,
                        suptitle=None, figsize=(12, 8), ncols=None, nrows=None,
                        darkmode=False, x_lim=None, y_lim=None,
                        axis_limits=None, return_axes=False,
                        hspace=None, vspace=None, spacing_ref=None,
                        marker_interval=None, variable_formats=None, labels='all',
                        xlabel=None, ylabel=None):
    # ``marker_interval`` / ``labels``: as in uniplot.
    # The variables are the series here, so each takes its ``variable_formats``
    # attributes, else a color of the cycle and the dataset's own style.
    # ``xlabel`` / ``ylabel`` replace the axis titles; ``ylabel`` only with a
    # single y, since two y axes are told apart by their variables' names.
    marker_interval = _check_marker_interval(marker_interval)
    active_datasets = [d for d in list_of_datasets if d.select]
    if not active_datasets:
        return None

    y_list = y if isinstance(y, list) else [y]
    axis_limits = axis_limits or {}
    variable_formats = variable_formats or {}
    n_sets = len(active_datasets)
    nrows, ncols = _calc_grid(n_sets, nrows, ncols)

    use_secondary = len(y_list) >= 2
    if len(y_list) > 2:
        warnings.warn(
            f"{len(y_list)} y-variables requested; only the first 2 get dedicated "
            "axes per subplot. Variables 3+ will share the secondary axis."
        )

    specs = [[{'secondary_y': use_secondary} for _ in range(ncols)] for _ in range(nrows)]
    sp_titles = [ds.title_format for ds in active_datasets]
    sp_titles += [""] * (nrows * ncols - len(sp_titles))

    fig = make_subplots(
        rows=nrows, cols=ncols, specs=specs,
        subplot_titles=sp_titles,
        # A secondary y axis hangs its tick labels and title off the right of
        # each panel, so the column gap has to hold those too.
        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref,
                           h_px=150 if use_secondary else None),
    )
    fig.update_layout(**_base_layout(
        darkmode, _suptitle_text(suptitle, "Dataset Comparison"), figsize,
        showlegend=True, margin=dict(r=60),
    ))

    color_cycle = px.colors.qualitative.Plotly
    var_colors = [variable_formats.get(yi, {}).get('color') or color_cycle[i % len(color_cycle)]
                  for i, yi in enumerate(y_list)]

    def series_style(dataset, yi, color, symbol):
        """Mode, marker, line and opacity kwargs of ``yi``'s trace."""
        own = variable_formats.get(yi, {})
        fmt = _resolve_var_format(dataset, yi, variable_formats)
        mode = '+'.join(['lines'] * bool(fmt['linestyle'])
                        + ['markers'] * _markers_on(fmt['marker'], fmt['markersize'])) or 'none'
        marker = dict(size=fmt['markersize'] or 6,
                      **_fill_marker_kw(color, fmt['fill'], fmt['edgewidth']))
        symbol = get_plotly_marker(own['marker']) if own.get('marker') else symbol
        if symbol:
            marker['symbol'] = symbol
        line = dict(color=color, width=fmt['linewidth'])
        if fmt['linestyle']:
            line['dash'] = get_plotly_linestyle(fmt['linestyle'])
        return dict(mode=mode, marker=marker, line=line,
                    **({'opacity': own['alpha']} if own.get('alpha') is not None else {}))

    listed = set()    # legend entry goes on each variable's first trace drawn
    primary_y = y_list[0]
    secondary_ys = y_list[1:]
    # Each panel's axis titles, None where it has none; placed after the loop,
    # once every panel's are known (see _kept_axis_titles).
    x_titles, y_titles, y2_titles = ([None] * n_sets for _ in range(3))

    for idx_ds, dataset in enumerate(active_datasets):
        row = (idx_ds // ncols) + 1
        col = (idx_ds % ncols) + 1

        base_cols = dataset.columns
        if x in base_cols:
            x_col = x
        else:
            cols_upper = {c.upper(): c for c in base_cols}
            x_col = cols_upper.get(str(x).upper())
            if not x_col:
                continue

        valid_hover = [p for p in (display_parms or []) if p in base_cols]
        req_cols = list(dict.fromkeys(
            [x_col] + [yi for yi in y_list if yi in base_cols]
            + valid_hover
            + ([dataset.order] if dataset.order and dataset.order != 'index'
               and dataset.order in base_cols else [])
        ))
        df = dataset.cols(req_cols)
        if dataset.order == 'index':
            df = df.sort_index()
        elif dataset.order:
            df = df.sort_values(by=dataset.order)

        ds_sig, ds_dec = dataset.sig_figs, dataset.decimals
        num_fmt = _hover_fmt(ds_sig, '.2f', ds_dec)
        hover_cd, hover_lines = build_hover_data(df, valid_hover, ds_sig, ds_dec)
        hover_suffix = "".join(hover_lines)

        if primary_y in df.columns:
            color0 = var_colors[0]
            ht = (f"<b>{dataset.title}</b><br>{x_col}: %{{x:{num_fmt}}}"
                  f"<br>{primary_y}: %{{y:{num_fmt}}}{hover_suffix}<extra></extra>")
            style = series_style(dataset, primary_y, color0, None)
            fig.add_trace(
                _scatter_cls(len(df))(
                    x=df[x_col], y=df[primary_y],
                    name=primary_y, legendgroup=primary_y,
                    showlegend=primary_y not in listed,
                    **style,
                    customdata=hover_cd, hovertemplate=ht,
                    **_marker_interval_kw(
                        _marker_interval_for(marker_interval, dataset, primary_y,
                                             variable_formats),
                        df[x_col], df[primary_y], style['mode']),
                ),
                row=row, col=col,
                secondary_y=False if use_secondary else None,
            )
            listed.add(primary_y)
            y_titles[idx_ds] = primary_y if use_secondary else ylabel or primary_y
            kw = dict(title_font=dict(color=color0),
                      tickfont=dict(color=color0),
                      row=row, col=col)
            if primary_y in axis_limits:
                kw['range'] = axis_limits[primary_y]
            if use_secondary:
                fig.update_yaxes(secondary_y=False, **kw)
            else:
                fig.update_yaxes(**kw)

        for k, yi in enumerate(secondary_ys):
            if yi not in df.columns:
                continue
            color_k = var_colors[k + 1]
            ht = (f"<b>{dataset.title}</b><br>{x_col}: %{{x:{num_fmt}}}"
                  f"<br>{yi}: %{{y:{num_fmt}}}{hover_suffix}<extra></extra>")
            style = series_style(dataset, yi, color_k, 'circle' if k == 0 else 'diamond')
            fig.add_trace(
                _scatter_cls(len(df))(
                    x=df[x_col], y=df[yi],
                    name=yi, legendgroup=yi,
                    showlegend=yi not in listed,
                    **style,
                    customdata=hover_cd, hovertemplate=ht,
                    **_marker_interval_kw(
                        _marker_interval_for(marker_interval, dataset, yi, variable_formats),
                        df[x_col], df[yi], style['mode']),
                ),
                row=row, col=col, secondary_y=True,
            )
            listed.add(yi)

        if use_secondary and secondary_ys:
            color1 = var_colors[1]
            y2_titles[idx_ds] = secondary_ys[0]
            kw = dict(title_font=dict(color=color1),
                      tickfont=dict(color=color1),
                      showgrid=False, row=row, col=col)
            if secondary_ys[0] in axis_limits:
                kw['range'] = axis_limits[secondary_ys[0]]
            fig.update_yaxes(secondary_y=True, **kw)

        x_titles[idx_ds] = xlabel or x
        if x_lim:
            fig.update_xaxes(range=x_lim, row=row, col=col)

    for titles, axis, secondary, edge in ((x_titles, 'x', None, 'first'),
                                          (y_titles, 'y', False, 'first'),
                                          (y2_titles, 'y', True, 'last')):
        for idx_ds, keep in enumerate(_kept_axis_titles(titles, ncols, axis, labels, edge)):
            if not keep:
                continue
            row, col = (idx_ds // ncols) + 1, (idx_ds % ncols) + 1
            if axis == 'x':
                fig.update_xaxes(title_text=titles[idx_ds], row=row, col=col)
            else:
                fig.update_yaxes(title_text=titles[idx_ds], row=row, col=col,
                                 secondary_y=secondary if use_secondary else None)

    return _show_or_return(fig, return_axes)

def unibar(list_of_datasets, x, y, markers=None, variable_formats=None,
           barmode='group', color=None, agg='mean', categorical_x=True,
           suptitle=None, xlabel=None, ylabel=None, subplot_titles=None,
           darkmode=False, figsize=(12, 8), ncols=None, nrows=None,
           y_lim=None, return_axes=False, hspace=None, vspace=None, spacing_ref=None,
           overlay_sets=None, overlay_anchors=None, subplot_queries=None):
    """
    Grouped Bar Chart. Subplots are organized by Y-variable.

    Each dataset's rows are reduced to one value per ``x`` category with
    ``agg`` (see ``_resolve_agg``; ``agg=False`` draws the rows as they are),
    for the bar columns and the overlay columns alike. Hover text reports
    ``<agg> <column>: <value> (n=<rows>)``. ``categorical_x`` renders the
    x-axis as categories (evenly spaced bars even for numeric x).

    ``markers`` overlay columns pair positionally with the y variables — the
    i-th marker column draws on the subplot(s) of the i-th y variable,
    attached to that variable's bars (extras fall back to the first).
    Pairing keeps a high-valued limit column from stretching the y-scale of
    unrelated subplots. A variable filling several subplots (one per
    ``subplot_queries`` entry) gets its marker columns on each.

    ``subplot_queries`` gives one query string (or None) per subplot: each
    set's rows are narrowed by it before they are reduced, overlay sets'
    included. A set that can't evaluate a subplot's query sits it out; a
    query no set can evaluate raises.

    Bars take their set's ``color`` (or the call's), ``alpha`` and ``fill``
    (hollow, outlined in the color, when off); ``edge_color`` / ``edgewidth``
    outline them once either is changed from its default.

    The x-axis title appears only on each column's bottom-most panel. By
    default each panel names its own variable on the y-axis (no subplot
    titles); passing ``ylabel`` reverts to a single shared y title on the
    first column, and ``subplot_titles`` restores per-panel titles.

    ``overlay_sets`` (Datasets) draw each ``y`` as a marker in the set's own
    style instead of as bars, whether or not they are selected, and are never
    drawn as bars. With ``barmode='group'`` the markers sit at the category
    center (over the bar when a single set draws bars). Their ``markers``
    columns are not drawn. ``overlay_anchors`` maps ``id(overlay set)`` to the
    bar Datasets it is paired with: its markers then sit over each of those
    sets' bars instead of the category center.
    """
    y_list = y if isinstance(y, list) else [y]
    markers_list = markers if isinstance(markers, list) else ([markers] if markers else [])
    variable_formats = variable_formats or {}
    agg_func, agg_name = _resolve_agg(agg)
    n_y = len(y_list)
    nrows, ncols = _calc_grid(n_y, nrows, ncols)
    panel_queries = list(subplot_queries or [None] * n_y)
    if len(panel_queries) != n_y:
        raise ValueError(f"subplot_queries has {len(panel_queries)} entries for "
                         f"{n_y} subplots; give one per subplot.")
    rows = _PanelRows()
    # Marker column -> the panels it draws on: those of its paired variable
    # (the i-th distinct y; extras pair with the first).
    y_vars = list(dict.fromkeys(y_list))
    marker_panels = [
        (m_idx, m_col, [p for p, yi in enumerate(y_list)
                        if yi == y_vars[m_idx if m_idx < len(y_vars) else 0]])
        for m_idx, m_col in enumerate(markers_list)]
    overlay_ids = {id(d) for d in overlay_sets or ()}
    active_ds = _in_draw_order(d for d in list_of_datasets
                               if d.select and id(d) not in overlay_ids)
    # Overlay sets' reduced frames per distinct panel query:
    # {query: {id(set): (set, values, counts)}}.
    overlay_frames = {
        q: {id(d): (d, df, n_df) for d, df, n_df in
            _overlay_set_frames(overlay_sets, x, y_vars, agg_func, q, rows)}
        for q in dict.fromkeys(panel_queries)}
    overlay_listed = {id(d): d for frames in overlay_frames.values()
                      for d, _, _ in frames.values()}

    # Expected legend entries, for row estimation: one bar entry per set, one
    # figure-wide entry per styled marker column, one per (set, column) for
    # unstyled marker columns, one per overlay set. Mirrors the legend
    # bookkeeping below.
    legend_names = [f"{d.index}: {d.title}" for d in active_ds]
    for m_col in markers_list:
        if variable_formats.get(m_col):
            legend_names.append(m_col)
        else:
            legend_names += [f"{d.index}: {d.title} — {m_col}" for d in active_ds]
    legend_names += [f"{d.index}: {d.title}" for d in overlay_listed.values()]

    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=subplot_titles,
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref))
    # scattermode='group' makes the marker/tick/whisker overlays honor their
    # offsetgroup so they sit over their own bar instead of the category
    # center. Only valid when bars themselves are offset (barmode='group').
    fig.update_layout(**_base_layout(
        darkmode, _suptitle_text(suptitle, f"Bar Comparison: {x}"), figsize,
        barmode=barmode, showlegend=True,
        legend=dict(orientation="h"),
        legend_rows=_legend_rows(legend_names, figsize[0] * 100 if figsize else None),
        **({'scattermode': 'group'} if barmode == 'group' else {})
    ))

    edge_default = 'white' if darkmode else 'black'

    # Legend bookkeeping. An entry appears with the FIRST trace actually added
    # (not blindly the first subplot, which loses the entry when that panel
    # happens to lack the column):
    #   bars               -> one entry per set
    #   styled markers     -> ONE figure-wide entry per column, named the column
    #   unstyled markers   -> one entry per (set, column), grouped with the set
    # legendrank keeps sets contiguous with styled overlays trailing, however
    # the traces interleave.
    bar_legend_shown = set()
    marker_legend_shown = set()
    bar_frames = {}                     # (id(bar set), query) -> its reduced frame

    for ds in active_ds:
        if x not in ds.columns: continue
        offset_group = f"set_{ds.index}"
        # The set's reduced frame per distinct panel query (None: it sits
        # those panels out — no rows match, or it can't evaluate the query).
        frames = {}
        for q in dict.fromkeys(panel_queries):
            df = rows.frame(ds, [x] + y_list + markers_list, q)
            if df is None or df.empty:
                frames[q] = (None, None)
                continue
            frames[q] = _bar_frame(df, x, list(df.columns), agg_func)
            bar_frames[(id(ds), q)] = frames[q][0]  # overlay-set whiskers stem to these

        for idx_y, yi in enumerate(y_list):
            row, col = (idx_y // ncols) + 1, (idx_y % ncols) + 1
            df, n_df = frames[panel_queries[idx_y]]
            if df is None or yi not in df.columns: continue

            show_bar = ds.index not in bar_legend_shown
            if show_bar:
                bar_legend_shown.add(ds.index)
            fig.add_trace(go.Bar(
                x=df[x], y=df[yi],
                name=f"{ds.index}: {ds.title}",
                legendgroup=f"group_{ds.index}",
                legendrank=1000 + ds.index,
                # Distinct offsetgroups put the sets side by side, whatever
                # the layout's barmode says, so only a grouped chart gets them.
                **({'offsetgroup': offset_group, 'alignmentgroup': "bars"}
                   if barmode == 'group' else {}),
                marker=_bar_marker(ds, color or ds.color, edge_default, edges=False),
                opacity=ds.alpha,
                showlegend=show_bar,
                customdata=None if n_df is None else n_df[yi],
                hovertemplate=(f"<b>{ds.title}</b><br>{x}: %{{x}}<br>"
                               f"{_agg_hover(agg_name, yi, n_df, ds.sig_figs, ds.decimals)}"
                               f"<extra></extra>")
            ), row=row, col=col)

        # Overlay columns: positional pairing (see docstring). Each column is
        # drawn once per set on each of its paired variable's subplots.
        for m_idx, m_col, m_panels in marker_panels:
            var_fmt = variable_formats.get(m_col, {})
            styled = bool(var_fmt)              # styled = has any var_format override

            m_symbol = get_plotly_marker(var_fmt.get('marker') or marker_map(m_idx + 1))
            m_color  = var_fmt.get('color') or (color if color else ds.color)
            m_size   = var_fmt.get('markersize', max(ds.markersize, 10))
            m_alpha  = var_fmt.get('alpha', ds.alpha)
            m_style  = var_fmt.get('style', 'marker')
            # linestyle/linewidth drive the whisker stem: dash style and
            # thickness. 'None' linestyles suppress the stem entirely.
            m_dash   = (get_plotly_linestyle(var_fmt['linestyle'])
                        if var_fmt.get('linestyle') is not None else 'solid')
            m_lw     = var_fmt.get('linewidth', 2)

            if styled:
                legend_key = m_col
                trace_name = m_col
                legend_group = f"marker_{m_col}"
                legend_rank = 2000 + m_idx
            else:
                legend_key = (ds.index, m_col)
                trace_name = f"{ds.index}: {ds.title} — {m_col}"
                legend_group = f"group_{ds.index}"
                legend_rank = 1000 + ds.index

            for p in m_panels:
                df, n_df = frames[panel_queries[p]]
                anchor_y = y_list[p]
                if df is None or m_col not in df.columns or anchor_y not in df.columns:
                    continue
                row, col = (p // ncols) + 1, (p % ncols) + 1
                show = legend_key not in marker_legend_shown
                if show:
                    marker_legend_shown.add(legend_key)

                fig.add_trace(go.Scatter(
                    x=df[x], y=df[m_col],
                    mode='markers',
                    name=trace_name,
                    legendgroup=legend_group,
                    legendrank=legend_rank,
                    offsetgroup=offset_group,
                    alignmentgroup="bars",
                    **_overlay_marker_kw(m_style, m_symbol, m_color, m_size,
                                         m_alpha, edge_default,
                                         values=df[m_col], bar_values=df[anchor_y],
                                         stem_dash=m_dash, stem_width=m_lw),
                    showlegend=show,
                    customdata=None if n_df is None else n_df[m_col],
                    hovertemplate=(f"<b>{ds.title}</b><br>{x}: %{{x}}<br>"
                                   f"{_agg_hover(agg_name, m_col, n_df, ds.sig_figs, ds.decimals)}"
                                   f"<extra></extra>")
                ), row=row, col=col)

                # Dashed stems can't ride on the marker trace's error bars
                # (always solid), so they get a companion line trace tied to
                # the same legend group.
                if m_style == 'whisker' and m_dash and m_dash != 'solid':
                    fig.add_trace(go.Scatter(
                        name=f"{trace_name} (stem)",
                        legendgroup=legend_group,
                        legendrank=legend_rank,
                        offsetgroup=offset_group,
                        alignmentgroup="bars",
                        **_whisker_stem_kw(df[x], df[m_col], df[anchor_y],
                                           m_color, m_alpha, m_dash, m_lw),
                    ), row=row, col=col)

    # Overlay sets: one marker per category per y panel. An alignment group
    # of their own centers them on the category rather than over whichever
    # set's bar comes first; legend entries sit among the bar sets by index.
    overlay_group = ({'offsetgroup': 'overlay_sets', 'alignmentgroup': 'overlay_sets'}
                     if barmode == 'group' else {})
    # A paired overlay set (overlay_anchors) instead rides each of its bar
    # sets' offsetgroups, once per bar set, skipping a panel where that bar
    # set has no bar.
    # The glyph follows the y variable's var_format (style / linestyle /
    # linewidth); a whisker stems to the paired bar, or to the only bar set's
    # bar when an unpaired overlay sits over it, and is a bare tick otherwise.
    overlay_anchors = overlay_anchors or {}
    lone_bar_set = active_ds[0] if len(active_ds) == 1 else None
    for ds in _in_draw_order(overlay_listed.values()):
        anchors = overlay_anchors.get(id(ds))
        placements = ([(a, a, {'offsetgroup': f"set_{a.index}", 'alignmentgroup': "bars"}
                        if barmode == 'group' else {}) for a in anchors]
                      if anchors else [(None, lone_bar_set, overlay_group)])
        listed = False
        for idx_y, yi in enumerate(y_list):
            q = panel_queries[idx_y]
            if id(ds) not in overlay_frames[q]: continue
            _, df, n_df = overlay_frames[q][id(ds)]
            if yi not in df.columns: continue
            row, col = (idx_y // ncols) + 1, (idx_y % ncols) + 1
            for anchor, stem_to, group_kw in placements:
                # A paired set's markers need its bar set's bars on this
                # panel: skip where that set lacks the column or sits the
                # panel's query out.
                if anchor is not None and ((id(anchor), q) not in bar_frames
                                           or yi not in anchor.columns):
                    continue
                bar_vals = (_bar_values_at(bar_frames.get((id(stem_to), q)), x, yi, df[x])
                            if stem_to is not None else None)
                glyph_kw, stem_kw = _overlay_set_glyph_kw(
                    ds, variable_formats.get(yi, {}), edge_default,
                    df[x], df[yi], bar_vals)
                fig.add_trace(go.Scatter(
                    x=df[x], y=df[yi],
                    mode='markers',
                    name=f"{ds.index}: {ds.title}",
                    legendgroup=f"group_{ds.index}",
                    legendrank=1000 + ds.index,
                    **group_kw,
                    **glyph_kw,
                    showlegend=not listed,
                    customdata=None if n_df is None else n_df[yi],
                    hovertemplate=(f"<b>{ds.title}</b><br>{x}: %{{x}}<br>"
                                   f"{_agg_hover(agg_name, yi, n_df, ds.sig_figs, ds.decimals)}"
                                   f"<extra></extra>")
                ), row=row, col=col)
                listed = True
                if stem_kw:
                    fig.add_trace(go.Scatter(
                        name=f"{ds.index}: {ds.title} (stem)",
                        legendgroup=f"group_{ds.index}",
                        legendrank=1000 + ds.index,
                        **group_kw, **stem_kw,
                    ), row=row, col=col)

    rows.check()

    _label_outer_axes(fig, n_y, ncols, xlabel or x, ylabel)
    if not ylabel:
        # No shared ylabel: each panel names its own variable on the y-axis,
        # replacing the subplot titles that used to carry that information.
        for idx_y, yi in enumerate(y_list):
            fig.update_yaxes(title_text=yi,
                             row=(idx_y // ncols) + 1, col=(idx_y % ncols) + 1)
    if y_lim: fig.update_yaxes(range=y_lim)
    if categorical_x: fig.update_xaxes(type='category')

    return _show_or_return(fig, return_axes)


def unibar_per_dataset(list_of_datasets, x, y, markers=None, variable_formats=None,
                       barmode='group', agg='mean', categorical_x=True,
                       suptitle=None, xlabel=None, ylabel=None, subplot_titles=None,
                       figsize=(12, 8), ncols=None, nrows=None,
                       darkmode=False, y_lim=None, return_axes=False,
                       hspace=None, vspace=None, spacing_ref=None,
                       overlay_sets=None, overlay_anchors=None, subplot_queries=None):
    """
    Grouped Bar Chart. Subplots are organized by Dataset.

    Rows are reduced to one value per ``x`` category with ``agg`` exactly as
    in ``unibar`` (``agg=False`` for raw rows); hover reports the reducer and
    the row count. ``categorical_x`` renders the x-axis as categories.

    variable_formats applies to BOTH bar variables and marker columns in
    this view, since color encodes variable (not dataset) within each subplot.

    ``markers`` overlay columns pair positionally with the y variables: a
    tick/whisker glyph for the i-th marker column sits on (and, for
    'whisker', stems to) the i-th y variable's bar in each group. Marker
    columns beyond the number of y variables attach to the first y variable.

    The x-axis title appears only on each column's bottom-most panel;
    ``ylabel``, when given, only on the first column.

    ``overlay_sets`` (Datasets) get no panel of their own: each is drawn on
    every panel as markers in the set's own style, one per ``y`` variable over
    that variable's bar, whether or not the set is selected. One paired with
    bar sets in ``overlay_anchors`` (``id(overlay set)`` -> bar Datasets)
    appears only on those sets' panels.

    ``subplot_queries`` gives one query string (or None) per panel, i.e. per
    bar set; with a single bar set, each entry gets its own panel of it. A
    panel's query narrows its set's rows, and the overlay sets' drawn there,
    before they are reduced, and is added to the panel's title. A query no
    set can evaluate raises.
    """
    overlay_ids = {id(d) for d in overlay_sets or ()}
    active_ds = [d for d in list_of_datasets if d.select and id(d) not in overlay_ids]
    y_list = y if isinstance(y, list) else [y]
    markers_list = markers if isinstance(markers, list) else ([markers] if markers else [])
    variable_formats = variable_formats or {}
    agg_func, agg_name = _resolve_agg(agg)
    panels = _set_query_panels(active_ds, subplot_queries, 'bar set')
    n_panels = len(panels)
    nrows, ncols = _calc_grid(n_panels, nrows, ncols)
    rows = _PanelRows()
    overlay_frames = {q: _overlay_set_frames(overlay_sets, x, y_list, agg_func, q, rows)
                      for q in dict.fromkeys(q for _, q in panels)}
    overlay_names = list(dict.fromkeys(f"{d.index}: {d.title}"
                                       for frames in overlay_frames.values()
                                       for d, _, _ in frames))

    fig = make_subplots(rows=nrows, cols=ncols,
                        subplot_titles=subplot_titles or [
                            d.title_format + (f" · {q}" if q else "") for d, q in panels],
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref))
    color_cycle = px.colors.qualitative.Plotly
    fig.update_layout(**_base_layout(
        darkmode, _suptitle_text(suptitle, "Dataset Bar Comparison"), figsize,
        barmode=barmode,
        legend=dict(orientation="h"),
        legend_rows=_legend_rows(y_list + markers_list + overlay_names,
                                 figsize[0] * 100 if figsize else None),
        **({'scattermode': 'group'} if barmode == 'group' else {})
    ))

    edge_default = 'white' if darkmode else 'black'

    # One legend entry per variable / marker column, shown with the first
    # trace actually added (not blindly the first subplot, which loses the
    # entry when that particular set lacks the column). legendrank keeps bar
    # variables first and overlays trailing regardless of which set showed them.
    bar_legend_shown = set()
    marker_legend_shown = set()
    overlay_legend_shown = set()

    for idx_ds, (ds, query) in enumerate(panels):
        row, col = (idx_ds // ncols) + 1, (idx_ds % ncols) + 1
        if x not in ds.columns: continue
        df = rows.frame(ds, [x] + y_list + markers_list, query)
        if df is None or df.empty: continue
        df, n_df = _bar_frame(df, x, list(df.columns), agg_func)

        for idx_y, yi in enumerate(y_list):
            if yi not in df.columns: continue
            offset_group = f"var_{yi}"

            var_fmt = variable_formats.get(yi, {})
            bar_color = var_fmt.get('color') or color_cycle[idx_y % len(color_cycle)]
            bar_alpha = var_fmt.get('alpha', 1.0)

            show_bar = yi not in bar_legend_shown
            if show_bar:
                bar_legend_shown.add(yi)
            fig.add_trace(go.Bar(
                x=df[x], y=df[yi],
                name=yi,
                legendgroup=yi,
                legendrank=1000 + idx_y,
                # As in unibar: offsetgroups would defeat barmode='stack'.
                **({'offsetgroup': offset_group, 'alignmentgroup': "bars"}
                   if barmode == 'group' else {}),
                marker_color=bar_color,
                opacity=bar_alpha,
                showlegend=show_bar,
                customdata=None if n_df is None else n_df[yi],
                hovertemplate=(f"<b>{yi}</b><br>{x}: %{{x}}<br>"
                               f"{_agg_hover(agg_name, yi, n_df, ds.sig_figs, ds.decimals)}"
                               f"<extra></extra>")
            ), row=row, col=col)

        for m_idx, m_col in enumerate(markers_list):
            if m_col not in df.columns: continue

            var_fmt = variable_formats.get(m_col, {})
            m_symbol = get_plotly_marker(var_fmt.get('marker') or marker_map(m_idx))
            m_color  = var_fmt.get('color') or color_cycle[(len(y_list) + m_idx) % len(color_cycle)]
            m_size   = var_fmt.get('markersize', 12)
            m_alpha  = var_fmt.get('alpha', 1.0)
            m_style  = var_fmt.get('style', 'marker')
            m_dash   = (get_plotly_linestyle(var_fmt['linestyle'])
                        if var_fmt.get('linestyle') is not None else 'solid')
            m_lw     = var_fmt.get('linewidth', 2)

            # Positional pairing, as in unibar / unibar_datasets_as_x: the i-th
            # overlay column attaches its tick/whisker glyph to the i-th y
            # variable's bars (extras fall back to the first y). Classic
            # markers stay at the category center. If this set lacks the
            # paired bar column the glyph is drawn unattached (no stem) rather
            # than on some other variable's bar.
            anchor = y_list[m_idx if m_idx < len(y_list) else 0] if y_list else None
            attach = m_style in ('tick', 'whisker') and anchor in df.columns
            group_kw = ({'offsetgroup': f"var_{anchor}", 'alignmentgroup': "bars"}
                        if attach else {})

            show_marker = m_col not in marker_legend_shown
            if show_marker:
                marker_legend_shown.add(m_col)
            fig.add_trace(go.Scatter(
                x=df[x], y=df[m_col],
                mode='markers',
                name=m_col,
                legendgroup=f"marker_{m_col}",
                legendrank=2000 + m_idx,
                **group_kw,
                **_overlay_marker_kw(m_style, m_symbol, m_color, m_size,
                                     m_alpha, edge_default,
                                     values=df[m_col],
                                     bar_values=df[anchor] if attach else None,
                                     stem_dash=m_dash, stem_width=m_lw),
                showlegend=show_marker,
                customdata=None if n_df is None else n_df[m_col],
                hovertemplate=(f"<b>{m_col}</b><br>{x}: %{{x}}<br>"
                               f"{_agg_hover(agg_name, m_col, n_df, ds.sig_figs, ds.decimals)}"
                               f"<extra></extra>")
            ), row=row, col=col)

            if m_style == 'whisker' and attach and m_dash and m_dash != 'solid':
                fig.add_trace(go.Scatter(
                    name=f"{m_col} (stem)",
                    legendgroup=f"marker_{m_col}",
                    legendrank=2000 + m_idx,
                    **group_kw,
                    **_whisker_stem_kw(df[x], df[m_col], df[anchor],
                                       m_color, m_alpha, m_dash, m_lw),
                ), row=row, col=col)

        # Overlay sets on this panel: each y value over that variable's bar
        # (skipped where this panel's set has no such bar). One legend entry
        # per overlay set, after the variables and marker columns.
        for o_ds, o_df, o_n in overlay_frames[query]:
            anchors = (overlay_anchors or {}).get(id(o_ds))
            if anchors and all(a is not ds for a in anchors):
                continue                      # paired with other panels' sets
            for yi in y_list:
                if yi not in o_df.columns or yi not in df.columns: continue
                show = o_ds.index not in overlay_legend_shown
                if show:
                    overlay_legend_shown.add(o_ds.index)
                # Glyph from yi's var_format; a whisker stems to this
                # panel's yi bar.
                glyph_kw, stem_kw = _overlay_set_glyph_kw(
                    o_ds, variable_formats.get(yi, {}), edge_default, o_df[x], o_df[yi],
                    _bar_values_at(df, x, yi, o_df[x]))
                group_kw = ({'offsetgroup': f"var_{yi}", 'alignmentgroup': "bars"}
                            if barmode == 'group' else {})
                fig.add_trace(go.Scatter(
                    x=o_df[x], y=o_df[yi],
                    mode='markers',
                    name=f"{o_ds.index}: {o_ds.title}",
                    legendgroup=f"overlay_{o_ds.index}",
                    legendrank=3000 + o_ds.index,
                    **group_kw,
                    **glyph_kw,
                    showlegend=show,
                    customdata=None if o_n is None else o_n[yi],
                    hovertemplate=(f"<b>{o_ds.title}</b><br>{x}: %{{x}}<br>"
                                   f"{_agg_hover(agg_name, yi, o_n, o_ds.sig_figs, o_ds.decimals)}"
                                   f"<extra></extra>")
                ), row=row, col=col)
                if stem_kw:
                    fig.add_trace(go.Scatter(
                        name=f"{o_ds.index}: {o_ds.title} (stem)",
                        legendgroup=f"overlay_{o_ds.index}",
                        legendrank=3000 + o_ds.index,
                        **group_kw, **stem_kw,
                    ), row=row, col=col)

    rows.check()
    _label_outer_axes(fig, n_panels, ncols, xlabel or x, ylabel)
    if y_lim: fig.update_yaxes(range=y_lim)
    if categorical_x: fig.update_xaxes(type='category')

    return _show_or_return(fig, return_axes)

def unibox(list_of_datasets, x, y, boxmode='group', points='outliers', notched=False,
           color=None, suptitle=None, xlabel=None, ylabel=None, subplot_titles=None,
           darkmode=False, figsize=(12, 8), ncols=None, nrows=None, 
           y_lim=None, return_axes=False, hspace=None, vspace=None, spacing_ref=None,
           subplot_queries=None):
    """
    Boxplot version of uniplot.
    Subplots are organized by Y-variables.

    The x-axis title appears only on each column's bottom-most panel. By
    default each panel names its own variable on the y-axis (no subplot
    titles); passing ``ylabel`` reverts to a single shared y title on the
    first column, and ``subplot_titles`` restores per-panel titles.

    ``subplot_queries`` gives one query string (or None) per subplot, which
    narrows every set's rows there and is the subplot's title. A set
    that can't evaluate it sits the subplot out; one no set can raises.
    """
    y_list = y if isinstance(y, list) else [y]
    n_y = len(y_list)
    nrows, ncols = _calc_grid(n_y, nrows, ncols)
    queries = _panel_queries(subplot_queries, n_y)
    rows = _PanelRows()
    if subplot_titles is None and any(queries):
        # The y-axis already names the variable.
        subplot_titles = [q or str(yi) for yi, q in zip(y_list, queries)]

    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=subplot_titles,
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref))
    fig.update_layout(**_base_layout(
        darkmode, _suptitle_text(suptitle, f"Boxplot Comparison: {x}"), figsize,
        boxmode=boxmode, showlegend=True,
        margin=dict(r=80),
        legend=dict(orientation="h"),
    ))

    for ds in _in_draw_order(list_of_datasets):
        if not ds.select: continue
        frames = {q: rows.frame(ds, [x] + y_list, q) for q in dict.fromkeys(queries)}
        listed = False   # legend entry goes on the set's first box drawn

        for idx_y, yi in enumerate(y_list):
            row, col = (idx_y // ncols) + 1, (idx_y % ncols) + 1
            df = frames[queries[idx_y]]
            if df is None or x not in df.columns or yi not in df.columns: continue
            if queries[idx_y] and df.empty: continue    # an empty box hides its legend entry

            fig.add_trace(go.Box(
                x=df[x], 
                y=df[yi],
                name=f"{ds.index}: {ds.title}",
                legendgroup=f"group_{ds.index}",
                legendrank=1000 + ds.index,
                marker_color=ds.color if not color else color,
                opacity=ds.alpha,
                boxpoints=points,
                notched=notched,
                line=dict(width=ds.linewidth),
                showlegend=not listed
            ), row=row, col=col)
            listed = True

    rows.check()
    _label_outer_axes(fig, n_y, ncols, xlabel or x, ylabel)
    if not ylabel:
        # No shared ylabel: each panel names its own variable on the y-axis,
        # replacing the subplot titles that used to carry that information.
        for idx_y, yi in enumerate(y_list):
            fig.update_yaxes(title_text=yi,
                             row=(idx_y // ncols) + 1, col=(idx_y % ncols) + 1)
    if y_lim: fig.update_yaxes(range=y_lim)

    return _show_or_return(fig, return_axes)

def unibox_per_dataset(list_of_datasets, x, y, boxmode='group', points='outliers', notched=False,
                       suptitle=None, figsize=(12, 8), ncols=None, nrows=None, 
                       darkmode=False, y_lim=None, return_axes=False,
                       hspace=None, vspace=None, spacing_ref=None,
                       variable_formats=None, xlabel=None, ylabel=None,
                       subplot_queries=None):
    """
    Boxplot version of uniplot_per_dataset.
    Subplots are organized by Dataset.

    The variables are the series here: each takes its ``variable_formats``
    ``color`` (and ``alpha``), else a color of the default cycle.

    ``subplot_queries`` gives one query string (or None) per dataset's panel,
    or with a single dataset a panel per query, as in ``unibar_per_dataset``.
    """
    active_ds = [d for d in list_of_datasets if d.select]
    y_list = y if isinstance(y, list) else [y]
    panels = _set_query_panels(active_ds, subplot_queries)
    n_sets = len(panels)
    rows = _PanelRows()
    variable_formats = variable_formats or {}
    nrows, ncols = _calc_grid(n_sets, nrows, ncols)

    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[_query_title(d.title_format, q) for d, q in panels],
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref))
    color_cycle = px.colors.qualitative.Plotly
    fig.update_layout(**_base_layout(
        darkmode, _suptitle_text(suptitle, "Dataset Box Comparison"), figsize,
        boxmode=boxmode, showlegend=True,
        margin=dict(r=80),
        legend=dict(orientation="h"),
    ))

    listed = set()    # legend entry goes on each variable's first box drawn
    for idx_ds, (ds, query) in enumerate(panels):
        row, col = (idx_ds // ncols) + 1, (idx_ds % ncols) + 1
        df = rows.frame(ds, [x] + y_list, query)
        if df is None or (query and df.empty): continue

        for idx_y, yi in enumerate(y_list):
            if x not in df.columns or yi not in df.columns: continue
            var_fmt = variable_formats.get(yi, {})

            fig.add_trace(go.Box(
                x=df[x], 
                y=df[yi],
                name=yi,
                legendgroup=yi,
                marker_color=var_fmt.get('color') or color_cycle[idx_y % len(color_cycle)],
                opacity=var_fmt.get('alpha'),
                boxpoints=points,
                notched=notched,
                showlegend=yi not in listed
            ), row=row, col=col)
            listed.add(yi)

    rows.check()
    fig.update_xaxes(title_text=xlabel or x)
    _label_outer_axes(fig, n_sets, ncols, ylabel=ylabel)
    if y_lim: fig.update_yaxes(range=y_lim)

    return _show_or_return(fig, return_axes)


_HISTFUNC_LABELS = {'count': 'Count', 'sum': 'Sum', 'avg': 'Average', 'min': 'Min', 'max': 'Max'}


def _histogram_ylabel(y, histfunc, histnorm):
    """Title of a histogram's value axis: what ``histfunc`` does to ``y``, or
    without a ``y`` what is counted."""
    if y:
        return f"{_HISTFUNC_LABELS.get(histfunc, histfunc)} of {y}"
    return "Density" if "density" in histnorm else "Count"


def unihistogram(list_of_datasets, x, y=None, histfunc='sum', nbins=None,
                 bin_size=None, bin_start=None, bin_end=None,
                 histnorm='', barmode='overlay', alpha=0.7,
                 color=None, suptitle=None, subplot_titles=None, darkmode=False,
                 figsize=(12, 8), ncols=None, nrows=None, x_lim=None, return_axes=False,
                 opacity=None, hspace=None, vspace=None, spacing_ref=None, xlabel=None, ylabel=None,
                 subplot_queries=None):
    """
    Create a unified histogram for a list of datasets.
    Subplots are organized by Variable (x).

    ``subplot_queries`` gives one query string (or None) per subplot, which
    narrows every set's rows there and is added to the subplot's title. A set
    that can't evaluate it sits the subplot out; one no set can raises.
    With queries the panels of a variable share their bins (Plotly's
    ``bingroup``), so their shapes compare.
    """
    if opacity is not None:
        warnings.warn("'opacity' is deprecated, use 'alpha'", DeprecationWarning, stacklevel=2)
        alpha = opacity
    x_list = x if isinstance(x, list) else [x]
    n_x = len(x_list)
    nrows, ncols = _calc_grid(n_x, nrows, ncols)
    queries = _panel_queries(subplot_queries, n_x)
    rows = _PanelRows()

    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=subplot_titles or [
                            _query_title(xi, q) for xi, q in zip(x_list, queries)],
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref))
    fig.update_layout(**_base_layout(
        darkmode, _suptitle_text(suptitle, "Distribution Comparison"), figsize,
        barmode=barmode, showlegend=True,
        legend=dict(orientation="h")
    ))

    xbins = _build_xbins(bin_size, bin_start, bin_end)

    for ds in _in_draw_order(list_of_datasets):
        if not ds.select: continue
        frames = {q: rows.frame(ds, x_list + [y], q) for q in dict.fromkeys(queries)}

        use_color = color if color else ds.color
        listed = False   # legend entry goes on the set's first histogram drawn

        for idx_x, xi in enumerate(x_list):
            row, col = (idx_x // ncols) + 1, (idx_x % ncols) + 1
            
            df = frames[queries[idx_x]]
            if df is None or xi not in df.columns: continue

            subset_cols = [xi] if y is None else [xi, y]
            if y and y not in df.columns: continue
            
            clean_data = df.dropna(subset=subset_cols)
            if clean_data.empty: continue

            trace_args = dict(
                x=clean_data[xi],
                name=f"{ds.index}: {ds.title}",
                legendgroup=f"group_{ds.index}",
                legendrank=1000 + ds.index,
                marker_color=use_color,
                opacity=alpha,
                nbinsx=nbins,
                xbins=xbins,
                histnorm=histnorm,
                showlegend=not listed
            )

            if y:
                trace_args['y'] = clean_data[y]
                trace_args['histfunc'] = histfunc
            if subplot_queries:
                trace_args['bingroup'] = f'x_{xi}'

            fig.add_trace(go.Histogram(**trace_args), row=row, col=col)
            listed = True

    rows.check()
    if x_lim: fig.update_xaxes(range=x_lim)

    if xlabel: fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text=ylabel or _histogram_ylabel(y, histfunc, histnorm))

    return _show_or_return(fig, return_axes)

def unihistogram_by_dataset(list_of_datasets, x, y=None, histfunc='sum', nbins=None,
                            bin_size=None, bin_start=None, bin_end=None,
                            histnorm='', barmode='overlay', alpha=0.7,
                            variable_formats=None,
                            color=None, suptitle=None, figsize=(12, 8), ncols=None, nrows=None,
                            darkmode=False, x_lim=None, return_axes=False,
                            opacity=None, hspace=None, vspace=None, spacing_ref=None, xlabel=None, ylabel=None,
                            subplot_queries=None):
    """
    Create a unified histogram where Subplots are organized by Dataset.

    With one subplot per dataset, the histogrammed x-variables are what color
    distinguishes. A per-variable ``variable_formats`` override supplies that
    variable's ``color`` (and/or ``alpha``), taking precedence over the global
    ``color`` arg and the default per-variable color cycle. Other format
    attributes have no meaning for a histogram and are ignored.

    ``subplot_queries`` gives one query string (or None) per dataset's panel,
    or with a single dataset a panel per query, as in ``unibar_per_dataset``.
    With queries the panels of a variable share their bins (Plotly's
    ``bingroup``), so their shapes compare.
    """
    if opacity is not None:
        warnings.warn("'opacity' is deprecated, use 'alpha'", DeprecationWarning, stacklevel=2)
        alpha = opacity
    variable_formats = variable_formats or {}
    active_ds = [d for d in list_of_datasets if d.select]
    x_list = x if isinstance(x, list) else [x]

    if not active_ds:
        print("No datasets selected.")
        return None

    panels = _set_query_panels(active_ds, subplot_queries)
    rows = _PanelRows()
    nrows, ncols = _calc_grid(len(panels), nrows, ncols)

    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[_query_title(d.title_format, q) for d, q in panels],
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref))
    color_cycle = px.colors.qualitative.Plotly
    fig.update_layout(**_base_layout(
        darkmode, _suptitle_text(suptitle, "Dataset Distribution Analysis"), figsize,
        barmode=barmode, showlegend=True,
        legend=dict(orientation="h")
    ))

    xbins = _build_xbins(bin_size, bin_start, bin_end)

    listed = set()    # legend entry goes on each variable's first histogram drawn
    for idx_ds, (ds, query) in enumerate(panels):
        row, col = (idx_ds // ncols) + 1, (idx_ds % ncols) + 1
        df = rows.frame(ds, x_list + [y], query)
        if df is None: continue

        for idx_x, xi in enumerate(x_list):
            if xi not in df.columns: continue
            
            subset_cols = [xi] if y is None else [xi, y]
            if y and y not in df.columns: continue
            
            clean_data = df.dropna(subset=subset_cols)
            if clean_data.empty: continue
            
            var_fmt = variable_formats.get(xi, {})
            if var_fmt.get('color'):
                use_color = var_fmt['color']
            elif color:
                use_color = color
            elif len(x_list) == 1:
                use_color = ds.color
            else:
                use_color = color_cycle[idx_x % len(color_cycle)]
            use_alpha = var_fmt.get('alpha', alpha)

            trace_args = dict(
                x=clean_data[xi],
                name=xi,
                legendgroup=xi,
                marker_color=use_color,
                opacity=use_alpha,
                nbinsx=nbins,
                xbins=xbins,
                histnorm=histnorm,
                showlegend=xi not in listed
            )

            if y:
                trace_args['y'] = clean_data[y]
                trace_args['histfunc'] = histfunc
            if subplot_queries:
                trace_args['bingroup'] = f'x_{xi}'

            fig.add_trace(go.Histogram(**trace_args), row=row, col=col)
            listed.add(xi)

    rows.check()
    if x_lim: fig.update_xaxes(range=x_lim)

    if xlabel: fig.update_xaxes(title_text=xlabel)
    fig.update_yaxes(title_text=ylabel or _histogram_ylabel(y, histfunc, histnorm))

    return _show_or_return(fig, return_axes)

# -----------------------------------------------------------------------------
# Marginal distribution plots (see UnichartNotebook.plot_marginal)
# -----------------------------------------------------------------------------
# A scatter of y against x with the distribution of each variable drawn in a
# strip hugging the matching axis: x's above the plot, y's to its right. Each
# (x, y) pair — or each dataset, for the per-dataset variant — occupies one
# 2x2 *block* of subplot cells:
#
#         ┌─────────────┬────┐
#         │  x marginal │    │   <- top-right cell is empty (axes hidden)
#         ├─────────────┼────┤
#         │             │ y  │
#         │    main     │ m. │
#         │             │    │
#         └─────────────┴────┘
#
# Blocks tile a regular grid sized by _calc_grid, with the usual inter-block
# gaps from _subplot_spacing; the domains inside a block are laid out by hand
# so the marginals sit a few px off the main panel instead of a full gap away.
_MARGINAL_KINDS = ('histogram', 'box', 'violin', 'rug', 'kde')
_MARGINAL_GAP_PX = 8        # main panel -> marginal strip, per side
_MARGINAL_KDE_POINTS = 200  # evaluation grid for the 'kde' kind
_MARGINAL_RUG_SIZE = 10     # px height of a rug tick


def _resolve_marginal_kinds(marginal, marginal_x, marginal_y):
    """Resolve the ``marginal`` / ``marginal_x`` / ``marginal_y`` trio to one
    kind per side, ``None`` meaning no strip on that side. A side's own value
    wins; ``None`` inherits ``marginal``; ``False`` switches the side off."""
    def one(side_val):
        val = marginal if side_val is None else side_val
        if val is None or val is False:
            return None
        if val not in _MARGINAL_KINDS:
            raise ValueError(
                f"marginal must be one of {_MARGINAL_KINDS} or False, got {val!r}")
        return val
    return one(marginal_x), one(marginal_y)


def _marginal_block_cells(block_idx, ncols_blocks):
    """``(main, top, right, corner)`` subplot ``(row, col)`` cells of a block
    in the ``2*nrows x 2*ncols_blocks`` cell grid that the blocks tile."""
    br, bc = divmod(block_idx, ncols_blocks)
    r0, c0 = 2 * br + 1, 2 * bc + 1
    return (r0 + 1, c0), (r0, c0), (r0 + 1, c0 + 1), (r0, c0 + 1)


def _marginal_block_refs(block_idx, ncols_blocks):
    """``(main, top, right)`` ``(xref, yref)`` axis names for a block — what
    ``_apply_decorations`` needs to draw reference lines on each panel."""
    main, top, right, _ = _marginal_block_cells(block_idx, ncols_blocks)
    n_cell_cols = 2 * ncols_blocks
    return tuple(_subplot_refs(r, c, n_cell_cols) for r, c in (main, top, right))


def _marginal_gap_fraction(n_blocks, main_share, figsize, spacing_ref, axis_idx):
    """Paper fraction of ``_MARGINAL_GAP_PX`` along one axis (0 = width,
    1 = height), against the same size reference ``_subplot_spacing`` uses:
    a ``set_plot_size`` panel pin (the main panel, which is ``main_share`` of
    its block), a paper pin, or the ``figsize`` estimate."""
    ref = spacing_ref or {}
    fig_px = ((figsize[axis_idx] * 100 if figsize else (1200, 800)[axis_idx])
              - (_SUBPLOT_MARGIN_W_PX, _SUBPLOT_MARGIN_H_PX)[axis_idx])
    panel = (ref.get('panel') or (None, None))[axis_idx]
    paper = (ref.get('paper') or (None, None))[axis_idx]
    if panel is not None:
        paper = n_blocks * panel / max(main_share, 1e-6)
    return _MARGINAL_GAP_PX / max(paper or fig_px, 1.0)


def _marginal_trace(kind, values, axis, color, alpha, name, legendgroup, legendrank,
                    nbins=None, xbins=None, histnorm=''):
    """One distribution trace of ``values`` for the strip hugging the main
    plot's ``axis``: ``'x'`` is the strip above (drawn along x), ``'y'`` the
    strip to the right (drawn along y). Returns ``None`` when the kind can't
    be drawn for these values (a KDE on fewer than two distinct points)."""
    along_x = (axis == 'x')
    common = dict(name=name, legendgroup=legendgroup, legendrank=legendrank,
                  showlegend=False)
    data_kw = {'x': values} if along_x else {'y': values}

    if kind == 'histogram':
        kw = dict(common, marker_color=color, opacity=alpha, histnorm=histnorm, **data_kw)
        if along_x:
            kw.update(nbinsx=nbins, xbins=xbins)
        else:
            kw.update(nbinsy=nbins, ybins=xbins)
        return go.Histogram(**kw)

    if kind == 'box':
        return go.Box(marker_color=color, line_color=color, opacity=alpha,
                      orientation='h' if along_x else 'v', **common, **data_kw)

    if kind == 'violin':
        return go.Violin(line_color=color, fillcolor=_color_with_alpha(color, 0.5),
                         opacity=alpha, points=False, orientation='h' if along_x else 'v',
                         **common, **data_kw)

    if kind == 'rug':
        zeros = np.zeros(len(values))
        pos = {'x': values, 'y': zeros} if along_x else {'x': zeros, 'y': values}
        return _scatter_cls(len(values))(
            mode='markers', hoverinfo='skip', opacity=alpha,
            marker=dict(symbol='line-ns-open' if along_x else 'line-ew-open',
                        color=color, size=_MARGINAL_RUG_SIZE, line=dict(width=1, color=color)),
            **common, **pos)

    if kind == 'kde':
        from scipy.stats import gaussian_kde
        arr = np.asarray(values, dtype=float)
        if len(arr) < 2 or np.ptp(arr) == 0:
            return None
        grid = np.linspace(arr.min(), arr.max(), _MARGINAL_KDE_POINTS)
        dens = gaussian_kde(arr)(grid)
        pos = {'x': grid, 'y': dens, 'fill': 'tozeroy'} if along_x else \
              {'x': dens, 'y': grid, 'fill': 'tozerox'}
        return go.Scatter(mode='lines', line=dict(color=color, width=2),
                          fillcolor=_color_with_alpha(color, 0.3), opacity=alpha,
                          hovertemplate=f"{name}<br>%{{{'x' if along_x else 'y'}:.3g}}: "
                                        f"%{{{'y' if along_x else 'x'}:.3g}}<extra></extra>",
                          **common, **pos)

    raise ValueError(f"unknown marginal kind {kind!r}")


def _render_marginal(panels, marginal_x, marginal_y, marginal_size,
                     nbins, xbins, histnorm, alpha,
                     color, hue, marker, markersize, display_parms,
                     suptitle, xlabel, ylabel, darkmode, figsize, ncols, nrows,
                     axis_limits, legend, hspace, vspace, spacing_ref,
                     marker_interval=None, variable_formats=None):
    """Shared builder behind ``unimarginal`` / ``unimarginal_per_dataset``.

    ``panels`` is a list of ``(title, datasets, x_col, y_col)`` — one block
    each. Everything that differs between the two public variants is decided
    by the caller in how it builds that list.
    """
    if not panels:
        return None
    marker_interval = _check_marker_interval(marker_interval)
    if not (0 < marginal_size < 0.6):
        raise ValueError(f"marginal_size must be between 0 and 0.6, got {marginal_size!r}")
    axis_limits = axis_limits or {}
    n_blocks = len(panels)
    nrows_b, ncols_b = _calc_grid(n_blocks, nrows, ncols)
    n_rows_cells, n_cols_cells = 2 * nrows_b, 2 * ncols_b

    all_datasets = []
    for _, dss, _, _, _ in panels:
        all_datasets.extend(d for d in dss if d not in all_datasets)
    numeric_hue_info = _numeric_hue_info(all_datasets, hue, axis_limits)
    right_margin = max(80, len(numeric_hue_info) * 100)

    # make_subplots only gets the grid; every domain is overwritten below.
    fig = make_subplots(rows=n_rows_cells, cols=n_cols_cells,
                        column_widths=[1 - marginal_size, marginal_size] * ncols_b,
                        row_heights=[marginal_size, 1 - marginal_size] * nrows_b,
                        horizontal_spacing=0.001, vertical_spacing=0.001)
    fig.update_layout(**_base_layout(
        darkmode, None, figsize,
        title={'text': suptitle, 'x': 0.5, 'xanchor': 'center'},
        showlegend=(legend != 'off'), barmode='overlay',
        margin=dict(r=right_margin),
        **({'legend': dict(orientation="h")} if legend == 'above' else {}),
    ))

    # ---- block geometry (paper coords) -----------------------------------
    sp = _subplot_spacing(nrows_b, ncols_b, figsize, hspace, vspace, spacing_ref)
    hs, vs = sp.get('horizontal_spacing', 0.0), sp.get('vertical_spacing', 0.0)
    block_w = (1 - hs * (ncols_b - 1)) / ncols_b
    block_h = (1 - vs * (nrows_b - 1)) / nrows_b
    main_share = 1 - marginal_size
    gap_x = _marginal_gap_fraction(ncols_b, main_share, figsize, spacing_ref, 0) if marginal_y else 0.0
    gap_y = _marginal_gap_fraction(nrows_b, main_share, figsize, spacing_ref, 1) if marginal_x else 0.0

    legend_seen = set()
    rows = _PanelRows()
    # With queries, the histogram strips of a column share their bins across
    # the blocks, so they compare.
    share_bins = any(query for *_, query in panels)
    for b_idx, (title, datasets, x_col, y_col, query) in enumerate(panels):
        br, bc = divmod(b_idx, ncols_b)
        bx0 = bc * (block_w + hs)
        by1 = 1 - br * (block_h + vs)
        bx1, by0 = bx0 + block_w, by1 - block_h
        # Clamp: the last row/column's far edge lands a rounding error
        # outside [0, 1], which Plotly rejects as a domain value.
        bx0, bx1, by0, by1 = (min(1.0, max(0.0, v)) for v in (bx0, bx1, by0, by1))

        main_w = (block_w - gap_x) * main_share if marginal_y else block_w
        main_h = (block_h - gap_y) * main_share if marginal_x else block_h
        main_xdom = [bx0, bx0 + main_w]
        main_ydom = [by0, by0 + main_h]

        main, top, right, corner = _marginal_block_cells(b_idx, ncols_b)
        main_xref, main_yref = _subplot_refs(*main, n_cols_cells)

        fig.update_xaxes(domain=main_xdom, title_text=xlabel or x_col, title_standoff=15,
                         row=main[0], col=main[1])
        fig.update_yaxes(domain=main_ydom, title_text=ylabel or y_col, title_standoff=15,
                         row=main[0], col=main[1])
        if x_col in axis_limits:
            fig.update_xaxes(range=axis_limits[x_col], row=main[0], col=main[1])
        if y_col in axis_limits:
            fig.update_yaxes(range=axis_limits[y_col], row=main[0], col=main[1])

        # The strips share the main panel's data axis (``matches``) and hide
        # every tick label: the count/density axis carries no information a
        # reader needs, and the data axis is already labeled on the main panel.
        if marginal_x:
            fig.update_xaxes(domain=main_xdom, matches=main_xref, showticklabels=False,
                             row=top[0], col=top[1])
            fig.update_yaxes(domain=[by1 - (block_h - gap_y) * marginal_size, by1],
                             showticklabels=False, row=top[0], col=top[1])
        else:
            fig.update_xaxes(visible=False, row=top[0], col=top[1])
            fig.update_yaxes(visible=False, row=top[0], col=top[1])
        if marginal_y:
            fig.update_xaxes(domain=[bx1 - (block_w - gap_x) * marginal_size, bx1],
                             showticklabels=False, row=right[0], col=right[1])
            fig.update_yaxes(domain=main_ydom, matches=main_yref, showticklabels=False,
                             row=right[0], col=right[1])
        else:
            fig.update_xaxes(visible=False, row=right[0], col=right[1])
            fig.update_yaxes(visible=False, row=right[0], col=right[1])
        fig.update_xaxes(visible=False, row=corner[0], col=corner[1])
        fig.update_yaxes(visible=False, row=corner[0], col=corner[1])

        if title:
            # Same placement make_subplots gives its subplot_titles (centered
            # over the block, sitting on its top edge), so _apply_fonts'
            # subplot-title sweep restyles these the same way.
            fig.add_annotation(text=title, xref='paper', yref='paper',
                               x=(bx0 + bx1) / 2, y=by1, xanchor='center', yanchor='bottom',
                               showarrow=False, font=dict(size=16))

        # ---- traces ------------------------------------------------------
        for dataset in _in_draw_order(datasets):
            if not dataset.select: continue
            if x_col not in dataset.columns or y_col not in dataset.columns: continue

            fmt = dataset.get_format_dict()
            cur_title = fmt.get('title')
            cur_hue = fmt.get('hue') or hue
            cur_color = color or fmt.get('color')
            cur_marker = marker or fmt.get('marker')
            cur_linestyle = fmt.get('linestyle')
            cur_markersize = fmt.get('markersize', markersize)
            cur_linewidth = fmt.get('linewidth', 2)
            cur_reg_order = fmt.get('reg_order')
            cur_idx = fmt.get('index')
            cur_sig = fmt.get('sig_figs')
            cur_dec = fmt.get('decimals')
            num_fmt = _hover_fmt(cur_sig, '.2f', cur_dec)
            hover_parms = display_parms or fmt.get('display_parms', [])
            valid_hover = [p for p in hover_parms if p in dataset.columns]
            hue_in_cols = bool(cur_hue) and cur_hue in dataset.columns
            ds_order = dataset.order
            order_in_cols = bool(ds_order) and ds_order != 'index' and ds_order in dataset.columns

            needed = [x_col, y_col] + valid_hover
            if hue_in_cols: needed.append(cur_hue)
            if order_in_cols: needed.append(ds_order)
            df = rows.frame(dataset, needed, query)
            if df is None: continue
            df = df.sort_values(by=ds_order) if order_in_cols else df.sort_index()
            df = df.dropna(subset=[x_col, y_col])
            if df.empty: continue

            custom_data, hover_lines = build_hover_data(df, valid_hover,
                                                        cur_sig, cur_dec)
            ht = (f"<b><u>Set: {cur_idx}</u></b><br><b>{cur_title}</b><br>"
                  f"{x_col}: %{{x:{num_fmt}}}<br>{y_col}: %{{y:{num_fmt}}}")
            ht += "".join(hover_lines) + "<extra></extra>"

            show_line = bool(cur_linestyle) and not cur_reg_order
            show_marker = _markers_on(cur_marker, cur_markersize)
            mode_parts = (['lines'] if show_line else []) + (['markers'] if show_marker else [])
            mode = "+".join(mode_parts) if mode_parts else 'none'

            marker_dict, line_dict, cur_opacity = _marker_line_style(
                fmt, cur_color, cur_marker, cur_markersize, cur_linewidth,
                cur_linestyle, cur_hue, df, numeric_hue_info)

            name = f"{cur_idx}: {cur_title}"
            group, rank = f"group_{cur_idx}", 1000 + cur_idx
            fig.add_trace(_scatter_cls(len(df))(
                x=df[x_col], y=df[y_col], mode=mode, name=name,
                legendgroup=group, legendrank=rank,
                marker=marker_dict, line=line_dict, opacity=cur_opacity,
                customdata=custom_data, hovertemplate=ht,
                showlegend=(cur_idx not in legend_seen),
                **_marker_interval_kw(
                    _marker_interval_for(marker_interval, dataset, y_col, variable_formats),
                    df[x_col], df[y_col], mode),
            ), row=main[0], col=main[1])
            legend_seen.add(cur_idx)

            if cur_reg_order:
                rx, ry, fit_label = _calculate_regression(df, x_col, y_col, cur_reg_order)
                if rx is not None:
                    fig.add_trace(go.Scatter(
                        x=rx, y=ry, mode='lines',
                        name=f"{name} Fit ({fit_label})", legendgroup=group,
                        line=dict(color=line_dict['color'], width=cur_linewidth,
                                  dash=get_plotly_linestyle(cur_linestyle)),
                        opacity=cur_opacity, hoverinfo='skip', showlegend=False,
                    ), row=main[0], col=main[1])

            # The strips take the set color even when hue colors the points:
            # a distribution has no per-point identity to carry a hue.
            for kind, axis, cell, col_name in ((marginal_x, 'x', top, x_col),
                                               (marginal_y, 'y', right, y_col)):
                if not kind: continue
                trace = _marginal_trace(kind, df[col_name], axis, cur_color, alpha,
                                        name, group, rank, nbins, xbins, histnorm)
                if share_bins and kind == 'histogram':
                    trace.bingroup = f'{axis}_{col_name}'
                if trace is not None:
                    fig.add_trace(trace, row=cell[0], col=cell[1])

    rows.check()
    _apply_hue_coloraxes(fig, numeric_hue_info)
    return fig


def unimarginal(list_of_datasets, x, y, marginal='histogram', marginal_x=None, marginal_y=None,
                marginal_size=0.2, nbins=None, bin_size=None, bin_start=None, bin_end=None,
                histnorm='', alpha=0.7, color=None, hue=None, marker=None, markersize=10,
                display_parms=None, suptitle=None, xlabel=None, ylabel=None, subplot_titles=None,
                darkmode=False, figsize=(12, 8), ncols=None, nrows=None,
                x_lim=None, y_lim=None, axis_limits=None, legend='above', return_axes=False,
                hspace=None, vspace=None, spacing_ref=None, marker_interval=None,
                variable_formats=None, subplot_queries=None):
    """Scatter of ``y`` against ``x`` with marginal distribution strips.

    One block per (x, y) pair — pairs form as in ``uniplot`` (equal-length
    lists zip, a single value broadcasts) — with every selected dataset
    overlaid in each block. ``marginal`` picks the strip kind for both sides
    ('histogram', 'box', 'violin', 'rug' or 'kde'); ``marginal_x`` /
    ``marginal_y`` override one side, or switch it off with ``False``.
    ``marginal_size`` is the strip's share of the block (default 0.2). The
    histogram binning arguments (``nbins``, ``bin_*``, ``histnorm``) and
    ``alpha`` apply to the strips only; the scatter takes each dataset's
    own styling, as ``uniplot`` does — ``marker_interval`` included.

    ``subplot_queries`` gives one query string (or None) per subplot, which
    narrows every set's rows there, strips included, and is the subplot's title. A set
    that can't evaluate it sits the subplot out; one no set can raises.
    """
    pairs = _xy_pairs(x, y)
    y_list = list(dict.fromkeys(y)) if isinstance(y, list) else [y]
    m_x, m_y = _resolve_marginal_kinds(marginal, marginal_x, marginal_y)
    queries = _panel_queries(subplot_queries, len(pairs))
    if not subplot_titles and any(queries):
        # The axes already name the variables.
        subplot_titles = [q or str(yi) for (_, yi), q in zip(pairs, queries)]
    titles = subplot_titles or [None] * len(pairs)
    if len(titles) < len(pairs):
        titles = list(titles) + [None] * (len(pairs) - len(titles))
    active = [d for d in list_of_datasets if d.select]
    panels = [(titles[i], active, xi, yi, queries[i]) for i, (xi, yi) in enumerate(pairs)]

    axis_limits = dict(axis_limits or {})
    if x_lim and len(pairs) == 1: axis_limits[pairs[0][0]] = x_lim
    if y_lim and len(pairs) == 1: axis_limits[pairs[0][1]] = y_lim

    default_title = (f"{x} vs {[str(yi) for yi in y_list]}" if not isinstance(x, list)
                     else f"{x} vs {y_list}")
    fig = _render_marginal(
        panels, m_x, m_y, marginal_size, nbins, _build_xbins(bin_size, bin_start, bin_end),
        histnorm, alpha, color, hue, marker, markersize, display_parms,
        _suptitle_text(suptitle, default_title), xlabel, ylabel, darkmode, figsize, ncols, nrows,
        axis_limits, legend, hspace, vspace, spacing_ref, marker_interval, variable_formats)
    if fig is None:
        return None
    return _show_or_return(fig, return_axes)


def unimarginal_per_dataset(list_of_datasets, x, y, marginal='histogram', marginal_x=None,
                            marginal_y=None, marginal_size=0.2, nbins=None, bin_size=None,
                            bin_start=None, bin_end=None, histnorm='', alpha=0.7, color=None,
                            hue=None, marker=None, markersize=10, display_parms=None,
                            suptitle=None, xlabel=None, ylabel=None,
                            darkmode=False, figsize=(12, 8), ncols=None, nrows=None,
                            x_lim=None, y_lim=None, axis_limits=None, legend='above',
                            return_axes=False, hspace=None, vspace=None, spacing_ref=None,
                            marker_interval=None, variable_formats=None,
                            subplot_queries=None):
    """``unimarginal`` with one block per selected dataset for a single
    ``x`` / ``y`` pair (a one-element list is accepted for either).

    ``subplot_queries`` gives one query string (or None) per dataset's panel,
    or with a single dataset a panel per query, as in ``unibar_per_dataset``.
    """
    if isinstance(x, list):
        if len(x) != 1:
            raise ValueError("plot_marginal(by='sets') takes a single x variable")
        x = x[0]
    if isinstance(y, list):
        if len(y) != 1:
            raise ValueError("plot_marginal(by='sets') takes a single y variable")
        y = y[0]
    m_x, m_y = _resolve_marginal_kinds(marginal, marginal_x, marginal_y)
    active = [d for d in list_of_datasets if d.select]
    if not active:
        print("No datasets selected.")
        return None
    panels = [(_query_title(d.title_format, q), [d], x, y, q)
              for d, q in _set_query_panels(active, subplot_queries)]

    axis_limits = dict(axis_limits or {})
    if x_lim: axis_limits[x] = x_lim
    if y_lim: axis_limits[y] = y_lim

    fig = _render_marginal(
        panels, m_x, m_y, marginal_size, nbins, _build_xbins(bin_size, bin_start, bin_end),
        histnorm, alpha, color, hue, marker, markersize, display_parms,
        _suptitle_text(suptitle, "Dataset Comparison"), xlabel, ylabel, darkmode, figsize, ncols, nrows,
        axis_limits, legend, hspace, vspace, spacing_ref, marker_interval, variable_formats)
    if fig is None:
        return None
    return _show_or_return(fig, return_axes)


def _add_contour_overlays(fig, overlay_datasets, x, y, n_subplots, ncols, darkmode,
                          thetaunit=None, queries=None):
    """Draw each overlay dataset's ``(x, y)`` on top of every contour subplot.

    Used by the contour builders to lay discrete sample points — or, when a set
    has a ``linestyle``, a connected boundary line — over the interpolated
    field. The same overlay sets are repeated on all ``n_subplots`` cells
    (contour subplots share the same x/y axes), added *after* the contour traces
    so they sit above an opaque ``contours_coloring='fill'``.

    Each set keeps its own plot style: ``color``, ``marker``, ``markersize``,
    ``marker_interval``, ``linestyle``/``linewidth``, ``alpha``, and ``fill`` (hollow
    markers when off). The mode mirrors :func:`uniplot` — a set with a ``linestyle`` draws as
    a line (so it can trace a contour boundary), otherwise as markers. Points
    are connected in the set's own order (its ``order`` column when set, else
    row order), so an explicitly drawn boundary keeps its shape; regression
    fits are not applied. The legend entry shows once (first subplot), grouped
    per dataset.

    With ``thetaunit`` the subplots are polar (:func:`unipolar_contour`):
    ``x`` is then the angle, in that unit, and ``y`` the radius.

    ``queries`` gives each subplot's ``subplot_queries`` entry, which narrows
    the overlay sets' rows there too. An overlay set that can't evaluate it is
    drawn whole: a boundary line rarely has the columns the data is split by.
    """
    if not overlay_datasets:
        return

    edge_default = 'white' if darkmode else 'black'

    # Fetch and style each overlay set once (the same trace repeats on every
    # cell, so re-slicing the set per cell only multiplied the cost), then add
    # traces cell-major to keep the original draw/legend order.
    queries = queries or [None] * n_subplots
    rows = _PanelRows()
    prepared = {q: [] for q in queries}
    for query, ds in itertools.product(prepared, _in_draw_order(overlay_datasets)):
        ds_cols = ds.columns
        if x not in ds_cols or y not in ds_cols:
            continue

        order_in_cols = ds.order and ds.order != 'index' and ds.order in ds_cols
        cols = [x, y] + ([ds.order] if order_in_cols else [])
        df = rows.frame(ds, cols, query)
        if df is None:
            df = rows.frame(ds, cols)
        elif query and df.empty:
            continue

        # Connect points in the set's own order so a hand-drawn boundary
        # keeps its shape (an `order` column if set, else original rows).
        if order_in_cols:
            df = df.sort_values(by=ds.order)

        # A linestyle means "draw a line" (trace a boundary); markers show
        # unless turned off with marker=None or markersize=0.
        want_lines = bool(ds.linestyle)
        want_markers = _markers_on(ds.marker, ds.markersize)
        mode = '+'.join(['lines'] * want_lines + ['markers'] * want_markers) or 'none'

        marker_dict = dict(
            symbol=get_plotly_marker(ds.marker),
            size=ds.markersize,
            color=ds.color if ds.fill else 'rgba(0,0,0,0)',
            line=dict(width=ds.edgewidth if ds.fill else _hollow_edgewidth(ds.edgewidth),
                      color=ds.color if not ds.fill
                      else (ds.edge_color or edge_default)),
        )
        line_dict = dict(width=ds.linewidth, color=ds.color,
                         dash=get_plotly_linestyle(ds.linestyle))
        opacity = _split_alpha(ds.get_format_dict(), ds.color, marker_dict, line_dict)
        thin = _marker_interval_kw(ds.marker_interval, df[x], df[y], mode)
        prepared[query].append((ds, df, mode, marker_dict, line_dict, opacity, thin))

    # Polar subplots take (theta, r) and name them so in the hover template.
    trace_cls, (hx, hy) = ((go.Scatter, ('x', 'y')) if thetaunit is None
                           else (go.Scatterpolar, ('theta', 'r')))
    listed = set()    # legend entry goes on each set's first trace
    for cell in range(n_subplots):
        row, col = (cell // ncols) + 1, (cell % ncols) + 1
        for ds, df, mode, marker_dict, line_dict, opacity, thin in prepared[queries[cell]]:
            coords = ({'x': df[x], 'y': df[y]} if thetaunit is None
                      else {'theta': df[x], 'r': df[y], 'thetaunit': thetaunit})
            fig.add_trace(trace_cls(
                **coords,
                mode=mode,
                name=f"{ds.index}: {ds.title}",
                legendgroup=f"overlay_{ds.index}",
                legendrank=1000 + ds.index,
                marker=marker_dict,
                line=line_dict,
                opacity=opacity,
                showlegend=ds.index not in listed,
                hovertemplate=(f"<b>{ds.title}</b><br>"
                               f"{x}: %{{{hx}:{_hover_fmt(ds.sig_figs, '.3g', ds.decimals)}}}<br>"
                               f"{y}: %{{{hy}:{_hover_fmt(ds.sig_figs, '.3g', ds.decimals)}}}"
                               f"<extra></extra>"),
                **thin,
            ), row=row, col=col)
            listed.add(ds.index)


def _share_contour_ranges(fig):
    """Give every contour of a z column (named by its colorbar title) one
    color range, so its levels and the one colorbar drawn for it read the
    same in every ``subplot_queries`` panel. A ``scale()`` limit, already on
    the traces, is kept."""
    ranges = {}
    traces = [tr for tr in fig.data if tr.type == 'contour' and tr.zmin is None]
    for tr in traces:
        z = pd.to_numeric(pd.Series(np.asarray(tr.z, dtype=object).ravel()),
                          errors='coerce').to_numpy(dtype=float)
        z = z[np.isfinite(z)]
        if len(z):
            name = tr.colorbar.title.text
            lo, hi = ranges.get(name, (np.inf, -np.inf))
            ranges[name] = (min(lo, float(z.min())), max(hi, float(z.max())))
    for tr in traces:
        if tr.colorbar.title.text in ranges:
            tr.zmin, tr.zmax = ranges[tr.colorbar.title.text]


# How contour boundaries are drawn when ``contour`` / ``polar`` (with z) leave
# ``color`` / ``linestyle`` / ``linewidth`` at None. Passing ``'set'`` for one
# of them uses each set's own value instead.
_CONTOUR_LINE_DEFAULTS = {'color': 'black', 'linestyle': '-', 'linewidth': 2}


def _contour_line_style(ds, coloring, color=None, linestyle=None, linewidth=None):
    """The ``go.Contour.line`` dict giving a set's contour boundaries its style.

    Each of ``color``, ``linestyle`` (mapped to a Plotly dash) and
    ``linewidth`` is ``None`` for ``_CONTOUR_LINE_DEFAULTS`` (black, solid,
    2), ``'set'`` for the set's own — the value a line plot of it uses — or
    the value to draw with. ``color`` is left out when Plotly would discard
    it: under ``contours_coloring='lines'`` the boundaries are colored from
    the colorscale by z, and a line color has no effect there.
    """
    def pick(key, value):
        if value is None:
            return _CONTOUR_LINE_DEFAULTS[key]
        return getattr(ds, key) if isinstance(value, str) and value == 'set' else value

    line = dict(width=pick('linewidth', linewidth),
                dash=get_plotly_linestyle(pick('linestyle', linestyle)))
    if coloring != 'lines':
        line['color'] = pick('color', color)
    return line


def _check_contour_line_overrides(color, linestyle, linewidth):
    """Raise for a bad ``color`` / ``linestyle`` / ``linewidth`` override of
    the contour boundaries (``contour`` and ``polar`` with ``z``). ``'set'``
    is valid for each (see ``_contour_line_style``)."""
    if color is not None and not validate_color(color):
        raise ValueError(f"Invalid color {color!r}: expected a color string or 'set'.")
    if not (validate_linestyle(linestyle) or linestyle == 'set'
            or linestyle in LINESTYLE_MAP_MPL_TO_PLOTLY.values()):
        valid = ', '.join(sorted(map(str, LINESTYLE_MAP_MPL_TO_PLOTLY)))
        raise ValueError(f"Invalid linestyle '{linestyle}'. Valid: {valid}, or 'set'")
    if linewidth is not None and linewidth != 'set' and (
            isinstance(linewidth, bool) or not isinstance(linewidth, numbers.Real)
            or linewidth < 0):
        raise ValueError(f"linewidth must be a number of at least 0 or 'set', "
                         f"got {linewidth!r}")


def unicontour(list_of_datasets, x, y, z, contours_coloring='fill', colorscale=None,
               interpolate=True, interp_res=100, interp_method='linear',
               ncontours=None, overlay_datasets=None,
               suptitle=None, xlabel=None, ylabel=None, subplot_titles=None,
               darkmode=False, figsize=(12, 8), ncols=None, nrows=None,
               axis_limits=None, return_axes=False,
               hspace=None, vspace=None, spacing_ref=None,
               color=None, linestyle=None, linewidth=None, subplot_queries=None):
    """
    Create a unified contour plot for a list of datasets.
    Subplots are organized by Z-variables.

    Contour boundaries are drawn black, solid, 2 wide by default; ``color``,
    ``linestyle`` and ``linewidth`` set them for every set, and ``'set'`` for
    any of them uses each set's own (see ``_contour_line_style``). With more
    than one set the default ``contours_coloring='fill'`` becomes ``'none'``
    (bare boundaries), since overlapping fills would hide each other;
    ``color='set'`` (and ``linestyle='set'``) then tell the sets apart, and
    the legend carries their styles instead of a colorbar. Passing
    ``contours_coloring='lines'`` explicitly keeps Plotly's colorscale-by-z
    line coloring, which ignores a line color (``linestyle``/``linewidth``
    still apply).

    ``subplot_queries`` gives one query string (or None) per subplot, which
    narrows every set's rows there and is added to the subplot's title. A set
    that can't evaluate it sits the subplot out; one no set can raises.
    With queries every panel of a z column has the same color range.
    """
    z_list = z if isinstance(z, list) else [z]
    n_z = len(z_list)
    active_ds = _in_draw_order(d for d in list_of_datasets if d.select)
    axis_limits = axis_limits or {}

    if not active_ds:
        print("No datasets selected.")
        return None

    nrows, ncols = _calc_grid(n_z, nrows, ncols)
    queries = _panel_queries(subplot_queries, n_z)
    rows = _PanelRows()

    # Filled contours from several sets would hide each other, so a multi-set
    # plot draws bare boundaries instead. 'none' — not Plotly's 'lines'
    # coloring, which paints the boundaries from the colorscale by z and
    # ignores line.color — is what lets the boundaries keep their color
    # (each set's own, with color='set').
    use_coloring = ('none' if len(active_ds) > 1 and contours_coloring == 'fill'
                    else contours_coloring)
    show_colorbars = use_coloring != 'none'

    # A panel with a colorbar carries it (bar, tick labels, title) on its
    # right, which the column gap has to hold on top of the next panel's y
    # axis; without one the normal gap and right margin are enough.
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=subplot_titles or [
                            _query_title(zi, q) for zi, q in zip(z_list, queries)],
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref,
                                           h_px=160 if show_colorbars else None))
    fig.update_layout(**_base_layout(
        darkmode, None, figsize,
        title={'text': _suptitle_text(suptitle, f"Contour: {y} vs {x}"), 'x': 0.5, 'xanchor': 'center', 'y': 0.98, 'yanchor': 'top', 'yref': 'container'},
        showlegend=True, margin=dict(r=100) if show_colorbars else {},
        legend=dict(orientation="h"),
    ))

    # A set's legend entry and a z's colorbar go on the first field drawn for it.
    listed, scaled = set(), set()
    for ds in active_ds:
        if x not in ds.columns or y not in ds.columns:
            continue
        frames = {q: rows.frame(ds, [x, y] + z_list, q) for q in dict.fromkeys(queries)}

        for idx_z, zi in enumerate(z_list):
            df = frames[queries[idx_z]]
            if df is None or zi not in df.columns: continue
            row, col = (idx_z // ncols) + 1, (idx_z % ncols) + 1

            clean_df = df.dropna(subset=[x, y, zi])
            if clean_df.empty: continue

            if interpolate:
                plot_x, plot_y, plot_z = _generate_contour_grid(
                    clean_df[x], clean_df[y], clean_df[zi], 
                    res=interp_res, method=interp_method
                )
                if plot_x is None:
                    print(f"Skipping contour trace for set {ds.index} (Z={_query_title(zi, queries[idx_z])}): Insufficient points or collinear data.")
                    continue
            else:
                plot_x, plot_y, plot_z = clean_df[x], clean_df[y], clean_df[zi]

            z_lim = axis_limits.get(zi)
            zmin, zmax = z_lim if z_lim else (None, None)

            subplot_idx = (row - 1) * ncols + col
            x_axis_name = f"xaxis{subplot_idx}" if subplot_idx > 1 else "xaxis"
            y_axis_name = f"yaxis{subplot_idx}" if subplot_idx > 1 else "yaxis"
            
            try:
                x_domain = fig.layout[x_axis_name].domain
                y_domain = fig.layout[y_axis_name].domain
                cb_x = x_domain[1] + 0.01               
                cb_y = sum(y_domain) / 2                
                cb_len = y_domain[1] - y_domain[0]      
            except KeyError:
                cb_x, cb_y, cb_len = 1.02, 0.5, 1.0     

            fig.add_trace(go.Contour(
                x=plot_x, y=plot_y, z=plot_z,
                zmin=zmin, zmax=zmax,  
                name=f"{ds.index}: {ds.title}",
                legendgroup=f"group_{ds.index}",
                legendrank=1000 + ds.index,
                colorscale=colorscale or ds.hue_palette,
                contours_coloring=use_coloring,
                ncontours=ncontours, 
                line=_contour_line_style(ds, use_coloring, color, linestyle, linewidth),
                showscale=(show_colorbars and zi not in scaled),
                showlegend=ds.index not in listed,
                colorbar=dict(
                    title=zi,
                    x=cb_x,
                    y=cb_y,
                    len=cb_len,
                    thickness=15
                ),
                hovertemplate=(f"<b>{ds.title}</b><br>"
                               f"{x}: %{{x:{_hover_fmt(ds.sig_figs, '.3g', ds.decimals)}}}<br>"
                               f"{y}: %{{y:{_hover_fmt(ds.sig_figs, '.3g', ds.decimals)}}}<br>"
                               f"{zi}: %{{z:{_hover_fmt(ds.sig_figs, '.3g', ds.decimals)}}}"
                               f"<extra></extra>")
            ), row=row, col=col)
            listed.add(ds.index)
            scaled.add(zi)

    rows.check()
    if subplot_queries:
        _share_contour_ranges(fig)
    _add_contour_overlays(fig, overlay_datasets, x, y, n_z, ncols, darkmode, queries=queries)

    fig.update_xaxes(title_text=xlabel or x)
    fig.update_yaxes(title_text=ylabel or y)

    return _show_or_return(fig, return_axes)

def unicontour_per_dataset(list_of_datasets, x, y, z, contours_coloring='fill', colorscale=None,
                           interpolate=True, interp_res=100, interp_method='linear',
                           ncontours=None, overlay_datasets=None,
                           suptitle=None, figsize=(12, 8), ncols=None, nrows=None,
                           darkmode=False, axis_limits=None, return_axes=False,
                           hspace=None, vspace=None, spacing_ref=None,
                           color=None, linestyle=None, linewidth=None,
                           xlabel=None, ylabel=None, subplot_queries=None):
    """
    Contour plot where Subplots are organized by Dataset.

    Boundaries are black, solid, 2 wide unless ``color``, ``linestyle`` or
    ``linewidth`` says otherwise (``'set'``: each set's own). With several z
    variables in one panel the default ``'fill'`` coloring becomes ``'lines'``
    so the fills don't hide each other; each z keeps its own colorbar and
    colors its lines from the colorscale, so ``color`` doesn't apply in that
    case (``linestyle`` and ``linewidth`` still do).

    ``subplot_queries`` gives one query string (or None) per dataset's panel,
    or with a single dataset a panel per query, as in ``unibar_per_dataset``.
    With queries every panel of a z column has the same color range.
    """
    active_ds = [d for d in list_of_datasets if d.select]
    z_list = z if isinstance(z, list) else [z]
    axis_limits = axis_limits or {}

    if not active_ds:
        print("No datasets selected.")
        return None

    panels = _set_query_panels(active_ds, subplot_queries)
    n_sets = len(panels)
    rows = _PanelRows()
    nrows, ncols = _calc_grid(n_sets, nrows, ncols)

    # One colorbar per z variable per panel, stacked to the right of it.
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[_query_title(d.title_format, q) for d, q in panels],
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace, spacing_ref,
                                           h_px=160 + 52 * (len(z_list) - 1)))
    fig.update_layout(**_base_layout(
        darkmode, None, figsize,
        title={'text': _suptitle_text(suptitle, "Dataset Contour Comparison"), 'x': 0.5, 'y': 0.98, 'yref': 'container'},
        showlegend=True, margin=dict(r=100),
        legend=dict(orientation="h"),
    ))

    listed = set()    # legend entry and colorbar go on each z's first field drawn
    for idx_ds, (ds, query) in enumerate(panels):
        row, col = (idx_ds // ncols) + 1, (idx_ds % ncols) + 1
        df = rows.frame(ds, [x, y] + z_list, query)
        if df is None: continue

        if x not in df.columns or y not in df.columns: continue

        for idx_z, zi in enumerate(z_list):
            if zi not in df.columns: continue
            
            use_coloring = 'lines' if len(z_list) > 1 and contours_coloring == 'fill' else contours_coloring

            clean_df = df.dropna(subset=[x, y, zi])
            if clean_df.empty: continue

            if interpolate:
                plot_x, plot_y, plot_z = _generate_contour_grid(
                    clean_df[x], clean_df[y], clean_df[zi], 
                    res=interp_res, method=interp_method
                )
                if plot_x is None:
                    print(f"Skipping contour trace for set {ds.index} (Z={_query_title(zi, query)}): Insufficient points or collinear data.")
                    continue
            else:
                plot_x, plot_y, plot_z = clean_df[x], clean_df[y], clean_df[zi]

            z_lim = axis_limits.get(zi)
            zmin, zmax = z_lim if z_lim else (None, None)

            subplot_idx = (row - 1) * ncols + col
            x_axis_name = f"xaxis{subplot_idx}" if subplot_idx > 1 else "xaxis"
            y_axis_name = f"yaxis{subplot_idx}" if subplot_idx > 1 else "yaxis"
            
            try:
                x_domain = fig.layout[x_axis_name].domain
                y_domain = fig.layout[y_axis_name].domain
                cb_x = x_domain[1] + 0.01 + (idx_z * 0.05) 
                cb_y = sum(y_domain) / 2
                cb_len = y_domain[1] - y_domain[0]
            except KeyError:
                cb_x, cb_y, cb_len = 1.02 + (idx_z * 0.05), 0.5, 1.0

            fig.add_trace(go.Contour(
                x=plot_x, y=plot_y, z=plot_z,
                zmin=zmin, zmax=zmax,  
                name=zi,
                legendgroup=zi,
                colorscale=colorscale or ds.hue_palette,
                contours_coloring=use_coloring,
                ncontours=ncontours,
                line=_contour_line_style(ds, use_coloring, color, linestyle, linewidth),
                showscale=zi not in listed,
                showlegend=zi not in listed,
                colorbar=dict(
                    title=zi,
                    x=cb_x,
                    y=cb_y,
                    len=cb_len,
                    thickness=15
                ),
                hovertemplate=(f"<b>{zi}</b><br>"
                               f"{x}: %{{x:{_hover_fmt(ds.sig_figs, '.3g', ds.decimals)}}}<br>"
                               f"{y}: %{{y:{_hover_fmt(ds.sig_figs, '.3g', ds.decimals)}}}<br>"
                               f"Value: %{{z:{_hover_fmt(ds.sig_figs, '.3g', ds.decimals)}}}"
                               f"<extra></extra>")
            ), row=row, col=col)
            listed.add(zi)

    rows.check()
    if subplot_queries:
        _share_contour_ranges(fig)
    _add_contour_overlays(fig, overlay_datasets, x, y, n_sets, ncols, darkmode,
                          queries=[q for _, q in panels])

    fig.update_xaxes(title_text=xlabel or x)
    fig.update_yaxes(title_text=ylabel or y)

    return _show_or_return(fig, return_axes)

# -----------------------------------------------------------------------------
# Polar plots (UnichartNotebook.polar)
# -----------------------------------------------------------------------------
# A polar plot reads x as the angle and y as the radius, as Matplotlib's polar
# axes do, so everything keyed on x / y / z (last_x / last_y, sessions,
# dashboard panels, the CLI's method:x:y:z) works on it unchanged. Plotly has
# no polar contour trace, so the contour mode makes its own: it grids the
# samples in (angle, radius) (_polar_field), traces each level's region with
# marching squares (_polar_rings), and fills the rings as Scatterpolar traces.

_POLAR_THETAUNITS = ('degrees', 'radians')
_POLAR_DIRECTIONS = ('counterclockwise', 'clockwise')
_POLAR_COLORINGS = ('fill', 'lines', 'none')
_POLAR_INTERP_METHODS = ('linear', 'nearest', 'cubic')
# Plotly draws the angle labels ('90°' at the top) outside the disc. Each
# polar cell keeps this many px free above and below the disc for them, where
# a subplot title or the row below would otherwise sit on them...
_POLAR_LABEL_PAD_PX = 24
# ...and, above that, this many for its subplot title (see _polar_figure).
_POLAR_TITLE_PX = 24
# px from the disc's right edge to a contour colorbar, clear of the '0°' label.
_POLAR_COLORBAR_GAP_PX = 45
# px between the colorbars of several z columns stacked beside one panel.
_POLAR_COLORBAR_STEP_PX = 70
# Plotly's own default number of contour levels.
_POLAR_NCONTOURS = 15
# A contour field's hover readout samples its grid at about this many angles
# and radii, as invisible markers that hover snaps to (within Plotly's 20 px
# hoverdistance on a disc of a few hundred px). They are kept tiny: Plotly
# pads the radial autorange by a marker's size, which would leave a gap
# between the field and the rim.
_POLAR_HOVER_THETA = 72
_POLAR_HOVER_R = 12
_POLAR_HOVER_MARKER = 2
# A contour ring or line drops the points that move it by less than this
# share of the disc's radius (a fraction of a px): a ring traced cell by cell
# otherwise carries hundreds of points along every smooth arc.
_POLAR_SIMPLIFY = 0.001


def _polar_subplot_key(cell):
    """Layout key of the ``cell``-th polar subplot: 'polar', 'polar2', ..."""
    return 'polar' if cell == 0 else f'polar{cell + 1}'


def _subplot_kinds(fig):
    """``(has_cartesian, has_polar)``: which kinds of subplot ``fig``'s layout
    defines. A layout object reads back defaults for any subplot it lacks
    (``select_xaxes`` yields one on a polar figure), and updating one writes it
    in, so the shared styling steps check this before touching either kind."""
    keys = list(fig.layout.to_plotly_json())
    return (any(re.fullmatch(r'[xy]axis\d*', k) for k in keys),
            any(re.fullmatch(r'polar\d*', k) for k in keys))


def _polar_paper_px(figsize, spacing_ref):
    """``(w, h)`` px the polar grid's paper is expected to get: a whole-grid
    ``set_plot_size`` pin, else ``figsize`` less the usual margins (the
    estimate ``_subplot_spacing`` makes)."""
    paper = (spacing_ref or {}).get('paper') or (None, None)
    return (paper[0] or (figsize[0] * 100 if figsize else 1200) - _SUBPLOT_MARGIN_W_PX,
            paper[1] or (figsize[1] * 100 if figsize else 800) - _SUBPLOT_MARGIN_H_PX)


def _sector_aspect(sector):
    """Width / height of the box Plotly fits a polar ``sector`` into: the
    bounding box of the pie slice (center included), 1 for a whole disc."""
    if not sector:
        return 1.0
    a0, a1 = float(sector[0]), float(sector[1])
    if a1 < a0:
        a1 += 360.0
    angles = [a0, a1] + [q for q in range(int(np.floor(a0 / 90)) * 90, int(a1) + 1, 90)
                         if a0 <= q <= a1]
    xs = [0.0] + [np.cos(np.radians(a)) for a in angles]
    ys = [0.0] + [np.sin(np.radians(a)) for a in angles]
    return (max(xs) - min(xs)) / max(max(ys) - min(ys), 1e-9)


def _polar_figure(n, nrows, ncols, figsize, subplot_titles=None, hspace=None,
                  vspace=None, spacing_ref=None, h_px=None, sectors=None):
    """A ``make_subplots`` grid of ``n`` polar subplots; the cells past ``n``
    stay empty instead of drawing a bare disc.

    Each cell holds its whole subplot: its title at the top, then
    ``_POLAR_LABEL_PAD_PX`` for the angle labels Plotly draws outside the disc
    (and as much below it), then the domain. A Cartesian subplot title sits
    above its cell instead, in the row gap or the legend's band; above a disc
    it would land on the '90°' label, or on a legend wide enough to reach
    the middle. The domain is then trimmed to the box the disc will fill
    (Plotly centers the largest disc that fits; for a ``sectors`` entry, the
    largest such pie slice), so a colorbar placed at the domain's edge sits
    right beside the disc.

    The pads are px and a domain a paper fraction: the conversion uses the
    size the figure is expected to get (``_polar_paper_px``). A per-panel
    ``set_plot_size`` pin sizes each domain itself, so the pads are solved
    against the pin instead and the pin, not this, decides the shape."""
    specs = [[{'type': 'polar'} if r * ncols + c < n else None
              for c in range(ncols)] for r in range(nrows)]
    fig = make_subplots(rows=nrows, cols=ncols, specs=specs,
                        subplot_titles=subplot_titles,
                        **_subplot_spacing(nrows, ncols, figsize, hspace, vspace,
                                           spacing_ref, h_px=h_px))
    panel = (spacing_ref or {}).get('panel') or (None, None)
    paper_w, paper_h = _polar_paper_px(figsize, spacing_ref)
    # make_subplots writes no annotation for an empty title, so pair the
    # annotations with the cells whose title has text.
    titled_cells = [c for c, t in enumerate(list(subplot_titles or [])[:n]) if t]
    title_of = dict(zip(titled_cells, fig.layout.annotations))
    for cell in range(n):
        dom = fig.layout[_polar_subplot_key(cell)].domain
        (x0, x1), (y0, y1) = dom.x, dom.y
        span = y1 - y0
        titled = cell in title_of
        top_px = _POLAR_LABEL_PAD_PX + (_POLAR_TITLE_PX if titled else 0)
        if panel[1] is not None:
            # The pin makes the trimmed span panel[1] px: solve the pads for it.
            per_px = span / (panel[1] + top_px + _POLAR_LABEL_PAD_PX)
        else:
            per_px = 1.0 / max(paper_h, 1.0)
        per_px = min(per_px, 0.4 * span / (top_px + _POLAR_LABEL_PAD_PX))
        y0, y1 = y0 + _POLAR_LABEL_PAD_PX * per_px, y1 - top_px * per_px
        if panel == (None, None):
            w, h = (x1 - x0) * paper_w, (y1 - y0) * paper_h
            aspect = _sector_aspect(sectors[cell] if sectors else None)
            if w > h * aspect:
                cut = (x1 - x0) * (1 - h * aspect / w) / 2
                x0, x1 = x0 + cut, x1 - cut
            elif w < h * aspect:
                cut = (y1 - y0) * (1 - w / (h * aspect)) / 2
                y0, y1 = y0 + cut, y1 - cut
        dom.x, dom.y = [x0, x1], [y0, y1]
        if titled:                             # over the label above the disc
            title_of[cell].y = y1 + _POLAR_LABEL_PAD_PX * per_px
    return fig


def _polar_sector(lim, thetaunit, direction, rotation):
    """Plotly ``polar.sector`` that shows the data angles ``lim`` (a
    ``scale()`` range on the angle column), or None for a whole turn. A sector
    is in screen degrees, counterclockwise from 3 o'clock, whatever the
    angular axis's rotation and direction, so both are folded in here."""
    lo, hi = sorted(float(v) for v in lim)
    if thetaunit == 'radians':
        lo, hi = np.degrees(lo), np.degrees(hi)
    if hi - lo >= 360:
        return None
    if rotation is None:                       # Plotly's default start
        rotation = 90 if direction == 'clockwise' else 0
    if direction == 'clockwise':
        return [rotation - hi, rotation - lo]
    return [rotation + lo, rotation + hi]


def _polar_sectors(cells, thetaunit, direction, rotation, axis_limits):
    """Each subplot's ``polar.sector``, None for a whole disc: the
    ``scale()`` limits of its angle column. ``cells`` gives each subplot's
    ``(angle column, radius column)``."""
    return [_polar_sector(axis_limits[t_col], thetaunit, direction, rotation)
            if axis_limits.get(t_col) else None for t_col, _ in cells]


def _style_polar_axes(fig, cells, thetaunit, direction, rotation, hole, axis_limits):
    """Set up each polar subplot: the angle unit, direction and start
    (``rotation``), the center ``hole``, and the ``scale()`` limits.
    ``cells`` gives each subplot's ``(angle column, radius column)``: the
    radius column's limits become the radial range, the angle column's the
    visible sector."""
    sectors = _polar_sectors(cells, thetaunit, direction, rotation, axis_limits)
    for cell, ((t_col, r_col), sector) in enumerate(zip(cells, sectors)):
        angular = dict(thetaunit=thetaunit, direction=direction)
        if rotation is not None:
            angular['rotation'] = rotation
        upd = dict(angularaxis=angular)
        if hole:
            upd['hole'] = hole
        r_lim = axis_limits.get(r_col)
        if r_lim:
            upd['radialaxis'] = dict(range=list(r_lim))
        if sector:
            upd['sector'] = sector
            # Start the radial axis on the sector's edge, where Plotly puts it
            # unless a template (the Matplotlib one) has moved it. Its labels
            # run along it, so on the left of the circle they are turned over
            # to read left to right: Plotly's 'auto' tickangle does that, but
            # the Matplotlib template fixes the tickangle.
            radial = upd.setdefault('radialaxis', {})
            radial['angle'] = sector[0]
            if 90 < sector[0] % 360 <= 270:
                radial['tickangle'] = 180
        fig.layout[_polar_subplot_key(cell)].update(upd)


def _polar_text_position(angle):
    """Plotly ``textposition`` that sets a label off its point toward the
    screen direction ``angle`` (degrees counterclockwise from 3 o'clock)."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    vertical = 'top' if s > 0.38 else 'bottom' if s < -0.38 else 'middle'
    horizontal = 'right' if c > 0.38 else 'left' if c < -0.38 else 'center'
    return f'{vertical} {horizontal}'


def _polar_colorbar(fig, cell, title, figsize, spacing_ref, slot=0):
    """Colorbar kwargs placing it beside the ``cell``-th polar subplot's disc
    (``slot`` steps further right for a second, third, ... z column)."""
    dom = fig.layout[_polar_subplot_key(cell)].domain
    panel_w = ((spacing_ref or {}).get('panel') or (None, None))[0]
    paper_w = (panel_w / max(dom.x[1] - dom.x[0], 1e-9) if panel_w
               else _polar_paper_px(figsize, spacing_ref)[0])
    gap = _POLAR_COLORBAR_GAP_PX + slot * _POLAR_COLORBAR_STEP_PX
    return dict(title=title, x=dom.x[1] + gap / max(paper_w, 1.0),
                y=(dom.y[0] + dom.y[1]) / 2, len=dom.y[1] - dom.y[0], thickness=15)


def _polar_grid_colorbar(fig, n, title, figsize, spacing_ref, slot=0):
    """Colorbar kwargs placing it right of a grid of ``n`` polar subplots,
    as tall as their discs (``slot`` steps further right for a second,
    third, ... z column)."""
    doms = [fig.layout[_polar_subplot_key(cell)].domain for cell in range(n)]
    top, bottom = max(d.y[1] for d in doms), min(d.y[0] for d in doms)
    paper_w = _polar_paper_px(figsize, spacing_ref)[0]
    return dict(title=title, x=1.02 + slot * _POLAR_COLORBAR_STEP_PX / max(paper_w, 1.0),
                y=(top + bottom) / 2, len=top - bottom, thickness=15)


def _theta_degrees(values, thetaunit):
    """Angle samples as float degrees (NaN where not numeric)."""
    a = pd.to_numeric(pd.Series(values), errors='coerce').to_numpy(dtype=float)
    return np.degrees(a) if thetaunit == 'radians' else a


def _rgb_triplet(color):
    """``(r, g, b)`` floats of a hex, ``rgb()`` / ``rgba()`` or CSS-named
    color; None for anything else."""
    c = str(color).strip().lower()
    if c in _CSS_NAMED_COLORS:
        c = '#' + _CSS_NAMED_COLORS[c]
    try:
        if c.startswith('#'):
            h = c[1:]
            if len(h) in (3, 4):
                h = ''.join(ch * 2 for ch in h)
            if len(h) in (6, 8):
                return tuple(float(int(h[i:i + 2], 16)) for i in (0, 2, 4))
        elif c.startswith(('rgb(', 'rgba(')) and c.endswith(')'):
            parts = c[c.index('(') + 1:-1].split(',')
            if len(parts) >= 3:
                return tuple(float(p) for p in parts[:3])
    except ValueError:
        pass
    return None


def _colorscale_stops(colorscale):
    """``colorscale`` — a Plotly name (``'_r'`` reverses it), a list of
    colors, or ``[[position, color], ...]`` — as sorted
    ``(position, (r, g, b))`` stops."""
    if isinstance(colorscale, str):
        stops = pcolors.get_colorscale(colorscale)
    else:
        items = list(colorscale)
        if items and isinstance(items[0], (list, tuple)) and len(items[0]) == 2:
            stops = items
        else:
            stops = [[i / max(len(items) - 1, 1), c] for i, c in enumerate(items)]
    out = []
    for pos, col in stops:
        rgb = _rgb_triplet(col)
        if rgb is None:
            raise ValueError(f"colorscale: can't read the color {col!r}")
        out.append((float(pos), rgb))
    return sorted(out)


def _sample_colorscale(stops, positions):
    """``'rgb(...)'`` colors of ``stops`` at each 0-1 position. Plotly's own
    ``sample_colorscale`` can't read CSS color names."""
    pos = np.array([p for p, _ in stops])
    rgb = np.array([c for _, c in stops])
    out = []
    for p in positions:
        p = min(1.0, max(0.0, float(p)))
        out.append('rgb({:.0f},{:.0f},{:.0f})'.format(
            *(np.interp(p, pos, rgb[:, k]) for k in range(3))))
    return out


def _polar_field(theta_deg, r, z, res=100, method='linear', interpolate=True):
    """Grid scattered polar samples for contouring.

    Returns ``(theta_nodes, r_nodes, Z, periodic)`` — node angles in degrees
    (increasing), radii, ``Z`` shaped ``(len(r_nodes), len(theta_nodes))`` with
    NaN where there is no data, and whether the last angle wraps round to the
    first — or a string saying why the samples can't be contoured.

    The data covers the whole circle unless its widest gap between angles is
    more than twice the next widest, in which case it is a sector, from the
    angle after that gap round to the one before it. Samples at every angle
    of every radius (rakes x rings) are interpolated along the rings and the
    radii, bilinear or bicubic: triangulating a layout like that picks its
    diagonals arbitrarily and saw-tooths the contours. Other samples are
    triangulated in (arc length at mid radius, radius), with copies across
    the 0/360 seam on a whole circle. r = 0 is one point but a whole grid
    row, so a sample there is pinned to that row at every angle.
    ``interpolate=False`` contours the samples' own angle x radius table.
    """
    th = _theta_degrees(theta_deg, 'degrees')
    rr = pd.to_numeric(pd.Series(r), errors='coerce').to_numpy(dtype=float)
    zz = pd.to_numeric(pd.Series(z), errors='coerce').to_numpy(dtype=float)
    ok = np.isfinite(th) & np.isfinite(rr) & np.isfinite(zz)
    th, rr, zz = th[ok], rr[ok], zz[ok]

    def wrap(a):                       # [0, 360), rounded so 359.9999999999 is 0
        return np.mod(np.round(np.mod(a, 360.0), 9), 360.0)

    th = wrap(np.where(rr < 0, th + 180.0, th))            # (theta, -r) = (theta + 180, r)
    rr = np.abs(rr)
    if len(th) < 3:
        return "needs at least 3 points"
    angles = np.unique(th)
    if len(angles) < 2:
        return "needs data at two or more angles"
    if len(np.unique(rr)) < 2:
        return "needs data at two or more radii"
    gaps = np.diff(np.r_[angles, angles[0] + 360.0])       # gap after each angle
    widest = np.argsort(gaps)[::-1]
    periodic = gaps[widest[0]] <= 2 * gaps[widest[1]] + 1e-9
    if periodic:
        start, extent = 0.0, 360.0
    else:
        start = angles[(widest[0] + 1) % len(angles)]
        extent = 360.0 - gaps[widest[0]]
    rel = wrap(th - start)                                 # 0..extent in the data's frame

    # The samples as an angle x radius table (repeats averaged, NaN where a
    # combination is missing): the grid itself with interpolate=False, and
    # what a full rake/ring layout is interpolated along.
    rel_n = rel
    t_vals = np.unique(rel_n)
    r_key = np.round(rr, 12)
    r_vals = np.unique(r_key)
    sums = np.zeros((len(r_vals), len(t_vals)))
    count = np.zeros_like(sums)
    idx = (np.searchsorted(r_vals, r_key), np.searchsorted(t_vals, rel_n))
    np.add.at(sums, idx, zz)
    np.add.at(count, idx, 1)
    table = np.where(count > 0, sums / np.maximum(count, 1), np.nan)
    if not interpolate:
        return start + t_vals, r_vals, table, periodic

    res = max(4, int(res))
    n_t = 2 * res if periodic else max(res, int(round(2 * res * extent / 360.0)) + 1)
    t_nodes = (np.arange(n_t) * 360.0 / n_t if periodic
               else np.linspace(0.0, extent, n_t))
    r_lo, r_hi = rr.min(), rr.max()
    r_nodes = np.linspace(r_lo, r_hi, res)
    TG, RG = np.meshgrid(t_nodes, r_nodes)
    at_center = 1e-12 * max(r_hi, 1.0)

    if not np.isnan(table).any():
        tt, tz = t_vals, table
        if periodic:                                       # wrap round the circle
            k = min(3, len(t_vals))
            tt = np.r_[t_vals[-k:] - 360.0, t_vals, t_vals[:k] + 360.0]
            tz = np.c_[table[:, -k:], table, table[:, :k]]
        kind = method
        if kind == 'cubic' and min(len(tt), len(r_vals)) < 4:
            kind = 'linear'                                # a cubic needs 4 points a side
        Z = RegularGridInterpolator((r_vals, tt), tz, method=kind)(
            np.c_[RG.ravel(), TG.ravel()]).reshape(RG.shape)
        if r_vals[0] <= at_center:
            Z[0, :] = table[0].mean()
        return start + t_nodes, r_nodes, Z, periodic

    pts_t, pts_r, pts_z = rel, rr, zz
    center = rr <= at_center
    if center.any():
        z0 = zz[center].mean()
        spokes = (np.linspace(0.0, 360.0, 37)[:-1] if periodic
                  else np.linspace(0.0, extent, 9))
        pts_t = np.r_[pts_t[~center], spokes]
        pts_r = np.r_[pts_r[~center], np.zeros_like(spokes)]
        pts_z = np.r_[pts_z[~center], np.full_like(spokes, z0)]
    if periodic:
        lo, hi = pts_t > 270.0, pts_t < 90.0               # copies across the seam
        pts_t = np.r_[pts_t, pts_t[lo] - 360.0, pts_t[hi] + 360.0]
        pts_r = np.r_[pts_r, pts_r[lo], pts_r[hi]]
        pts_z = np.r_[pts_z, pts_z[lo], pts_z[hi]]
    scale = np.pi / 180.0 * ((r_lo + r_hi) / 2 or 1.0)
    try:
        Z = griddata((pts_t * scale, pts_r), pts_z, (TG * scale, RG), method=method)
    except Exception as exc:                               # qhull: collinear, too few
        return f"can't interpolate it ({type(exc).__name__})"
    if center.any() and r_nodes[0] <= at_center:
        Z[0, :] = z0
    return start + t_nodes, r_nodes, Z, periodic


# Oriented marching squares. Corner bits of a cell: a=1 (i, j), b=2 (i, j+1),
# c=4 (i+1, j+1), d=8 (i+1, j), with i the radius row and j the angle column.
# Edge codes: 0=bottom (a-b), 1=right (b-c), 2=top (c-d), 3=left (d-a). Every
# segment runs start -> end with the region >= level on its left (in (j, i)),
# so outer boundaries wind one way and holes the other: drawn as one path,
# SVG's nonzero fill rule then cuts the holes out with no bookkeeping.
_MS_SEGMENTS = {
    1: ((0, 3),), 2: ((1, 0),), 3: ((1, 3),), 4: ((2, 1),),
    6: ((2, 0),), 7: ((2, 3),), 8: ((3, 2),), 9: ((0, 2),),
    11: ((1, 2),), 12: ((3, 1),), 13: ((0, 1),), 14: ((3, 0),),
}
# Saddles, decided by the cell's mean: (center inside, center outside).
_MS_SADDLES = {
    5: (((0, 1), (2, 3)), ((0, 3), (2, 1))),
    10: (((3, 0), (1, 2)), ((1, 0), (3, 2))),
}


def _polar_rings(Z, theta, r, level, periodic):
    """Closed rings bounding the region ``Z >= level`` of a polar grid.

    ``Z`` is ``(len(r), len(theta))`` with NaN where there is no data;
    ``theta`` (degrees, increasing) and ``r`` (increasing) are the node
    coordinates, and with ``periodic`` the last angle column joins the first,
    360 degrees on. The grid is padded with empty nodes on the radial ends
    (and the angular ones too unless ``periodic``), so every ring closes, and
    a crossing next to an empty node is put on the data node, so rings hug the
    edge of the data. ``level=-inf`` gives the outline of all the data.

    Returns ``[(theta, r, interior), ...]``, one per ring; ``interior`` flags
    the points on a crossing between two data nodes, i.e. the ones on a true
    isoline rather than the edge of the data (see ``_ring_runs``).
    """
    Z = np.asarray(Z, dtype=float)
    n_r, n_t = Z.shape
    valid = np.zeros((n_r + 2, n_t + (0 if periodic else 2)), dtype=bool)
    vals = np.zeros(valid.shape)
    cols = slice(0, n_t) if periodic else slice(1, n_t + 1)
    valid[1:-1, cols] = ~np.isnan(Z)
    vals[1:-1, cols] = np.where(np.isnan(Z), 0.0, Z)
    # Pad rows and columns sit on the boundary they pad.
    r_nodes = np.r_[r[0], r, r[-1]]
    t_nodes = np.asarray(theta, dtype=float)
    if periodic:
        t_next = np.r_[t_nodes[1:], t_nodes[0] + 360.0]    # node j+1, across the seam
    else:
        t_nodes = np.r_[t_nodes[0], t_nodes, t_nodes[-1]]
        t_next = t_nodes[1:]
    rows, ncol = valid.shape
    ccols = ncol if periodic else ncol - 1                 # cell columns
    inside = valid & (vals >= level)

    jj = np.arange(ccols)
    j1 = (jj + 1) % ncol
    case = (inside[:-1, jj] * 1 + inside[:-1, j1] * 2
            + inside[1:, j1] * 4 + inside[1:, jj] * 8)
    ci, cj = np.nonzero((case > 0) & (case < 15))
    if not len(ci):
        return []

    n_h = rows * ccols                                     # horizontal edge ids first

    def edge(i, j, code):
        if code == 0:
            return i * ccols + j
        if code == 2:
            return (i + 1) * ccols + j
        return n_h + i * ncol + (j if code == 3 else (j + 1) % ncol)

    nxt = {}
    for i, j in zip(ci.tolist(), cj.tolist()):
        k = int(case[i, j])
        if k in _MS_SADDLES:
            corners = ((i, j), (i, (j + 1) % ncol), (i + 1, (j + 1) % ncol), (i + 1, j))
            center_in = (all(valid[p] for p in corners)
                         and np.mean([vals[p] for p in corners]) >= level)
            segments = _MS_SADDLES[k][0 if center_in else 1]
        else:
            segments = _MS_SEGMENTS[k]
        for s, e in segments:
            start = edge(i, j, s)
            if start in nxt:
                raise RuntimeError(f"polar contour: edge {start} starts two segments")
            nxt[start] = edge(i, j, e)
    # Each crossing edge must start one segment and end one, or a ring is
    # open: a broken case table would otherwise lose rings without a sound.
    if set(nxt.values()) != set(nxt):
        raise RuntimeError("polar contour: a ring did not close")

    def point(eid):
        if eid < n_h:                                      # (i, j) - (i, j+1)
            i, j = divmod(eid, ccols)
            p, q = (i, j), (i, (j + 1) % ncol)
            t0, t1, r0, r1 = t_nodes[j], t_next[j], r_nodes[i], r_nodes[i]
        else:                                              # (i, j) - (i+1, j)
            i, j = divmod(eid - n_h, ncol)
            p, q = (i, j), (i + 1, j)
            t0, t1, r0, r1 = t_nodes[j], t_nodes[j], r_nodes[i], r_nodes[i + 1]
        vp, vq = valid[p], valid[q]
        if vp and vq:
            zp, zq = vals[p], vals[q]
            f = (level - zp) / (zq - zp) if zq != zp else 0.5
        else:
            f = 0.0 if vp else 1.0
        return t0 + f * (t1 - t0), r0 + f * (r1 - r0), bool(vp and vq)

    rings, seen = [], set()
    for first in nxt:
        if first in seen:
            continue
        ring, eid = [], first
        while eid not in seen:
            seen.add(eid)
            ring.append(point(eid))
            eid = nxt[eid]
        t, rr, interior = zip(*ring)
        rings.append((np.array(t), np.array(rr), np.array(interior)))
    return rings


def _ring_runs(t, r, interior):
    """A ring's true isoline pieces: its runs of consecutive interior points,
    each as ``(theta, r)`` arrays. A ring interior all the way round comes
    back closed (its first point repeated)."""
    n = len(t)
    if interior.all():
        return [(np.r_[t, t[:1]], np.r_[r, r[:1]])]
    k = int(np.argmin(interior))                           # start just after a gap
    runs, cur = [], []
    for idx in np.r_[np.arange(k + 1, n), np.arange(0, k + 1)]:
        if interior[idx]:
            cur.append(idx)
        else:
            if len(cur) > 1:
                runs.append(cur)
            cur = []
    if len(cur) > 1:
        runs.append(cur)
    return [(t[ix], r[ix]) for ix in runs]


def _rdp_keep(x, y, tol):
    """Indices of the points Ramer-Douglas-Peucker keeps of the open polyline
    ``(x, y)``: its ends, and every point further than ``tol`` from the
    simplified line."""
    n = len(x)
    keep = np.zeros(n, dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        dx, dy = x[j] - x[i], y[j] - y[i]
        px, py = x[i + 1:j] - x[i], y[i + 1:j] - y[i]
        seg = np.hypot(dx, dy)
        dist = np.abs(dx * py - dy * px) / seg if seg else np.hypot(px, py)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
            keep[i + 1 + k] = True
    return np.flatnonzero(keep)


def _simplify_path(t, r, rho, closed):
    """``(t, r)`` (degrees, radii) without the points that don't change how
    it is drawn, judged where it is drawn: ``rho`` maps a radius to its share
    of the disc's radius. A ``closed`` ring is split at its point furthest
    from the first and comes back a ring, its winding unchanged."""
    if len(t) < 4:
        return t, r
    x = rho(r) * np.cos(np.radians(t))
    y = rho(r) * np.sin(np.radians(t))
    if not closed:
        idx = _rdp_keep(x, y, _POLAR_SIMPLIFY)
    else:
        s = int(np.argmax(np.hypot(x - x[0], y - y[0])))
        if s == 0:                                     # every point on one spot
            return t[:1], r[:1]
        back = np.r_[np.arange(s, len(t)), 0]          # s round to the first again
        idx = np.r_[_rdp_keep(x[:s + 1], y[:s + 1], _POLAR_SIMPLIFY),
                    back[_rdp_keep(x[back], y[back], _POLAR_SIMPLIFY)[1:-1]]]
    return t[idx], r[idx]


def _polar_rho(fields, r_col, axis_limits, hole):
    """The ``rho`` for ``_simplify_path`` on a contour plot's subplots: a
    radius as the share of the disc's radius Plotly draws it at, from the
    radial range (``scale()``'s limits, else 0 out to the furthest field) and
    the ``hole``."""
    lim = axis_limits.get(r_col)
    if lim:
        lo, hi = sorted(float(v) for v in lim)
    else:
        lo, hi = 0.0, max([float(np.max(f[1])) for _, _, _, f in fields] or [1.0])
    inner = hole or 0.0
    span = (hi - lo) or 1.0
    return lambda r: inner + (1 - inner) * (np.asarray(r, dtype=float) - lo) / span


def _nan_joined(parts):
    """``[(theta, r), ...]`` as one trace's arrays, NaN-separated (a gap)."""
    if not parts:
        return None, None
    return (np.concatenate([np.r_[t, np.nan] for t, _ in parts]),
            np.concatenate([np.r_[r, np.nan] for _, r in parts]))


def _polar_levels(lo, hi, ncontours):
    """Contour levels strictly between ``lo`` and ``hi`` at a 'nice' step, at
    most ``ncontours`` of them (Plotly's autocontour picks them this way)."""
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return []
    step = _nice_tick_step(hi - lo, target=ncontours)
    first = np.ceil(lo / step) * step
    levels = first + step * np.arange(int(np.floor((hi - first) / step)) + 1)
    return [float(f'{v:.12g}') for v in levels if lo < v < hi]


def _polar_field_traces(field, levels, crange, coloring, colorscale, line,
                        hovertemplate, thetaunit, name, group, rank,
                        show_legend, colorbar=None, rho=None):
    """Scatterpolar traces drawing one gridded field (``_polar_field``).

    * ``'fill'``: the region above each level filled, lowest first, all of a
      level's rings in one trace so its holes cut out; then the isolines in
      ``line`` (the set's contour line style, ``_contour_line_style``);
    * ``'lines'``: each level's isoline, colored from the colorscale;
    * ``'none'``: the isolines alone, in ``line``.

    Last comes an invisible marker layer on a sample of the grid nodes: it
    gives hover its readout (``hovertemplate``, with z as the marker color,
    ``%{marker.color}``) and carries the colorbar when ``colorbar`` is given.
    ``crange`` is the ``(min, max)`` the colors span; ``name``/``group``/
    ``rank`` tag every trace, and the legend entry, when ``show_legend``, goes
    on the isolines. With ``rho`` (``_polar_rho``) the rings and isolines are
    thinned to the points that show (``_simplify_path``)."""
    t_nodes, r_nodes, Z, periodic = field

    def thin(t, r, closed):
        return _simplify_path(t, r, rho, closed) if rho is not None else (t, r)
    lo, hi = crange
    if not hi > lo:                                        # a flat field: mid-colorscale
        lo, hi = lo - 0.5, lo + 0.5
    span = hi - lo
    stops = _colorscale_stops(colorscale)

    def angle(t):
        return np.radians(t) if thetaunit == 'radians' else t

    tags = dict(thetaunit=thetaunit, name=name, legendgroup=group, legendrank=rank)
    rings = {lvl: _polar_rings(Z, t_nodes, r_nodes, lvl, periodic) for lvl in levels}
    traces = []
    if coloring == 'fill':
        edges = [lo] + list(levels) + [hi]
        colors = _sample_colorscale(stops, [((a + b) / 2 - lo) / span
                                            for a, b in zip(edges[:-1], edges[1:])])
        scale = []
        for (a, b), color in zip(zip(edges[:-1], edges[1:]), colors):
            scale += [[(a - lo) / span, color], [(b - lo) / span, color]]
        for color, lvl in zip(colors, [-np.inf] + list(levels)):
            region = rings[lvl] if lvl in rings else _polar_rings(Z, t_nodes, r_nodes, lvl, periodic)
            t, r = _nan_joined([(np.r_[rt, rt[:1]], np.r_[rr, rr[:1]])
                                for rt, rr in (thin(t0, r0, True) for t0, r0, _ in region)])
            if t is not None:
                traces.append(go.Scatterpolar(
                    theta=angle(t), r=r, mode='none', fill='toself', fillcolor=color,
                    hoverinfo='skip', showlegend=False, **tags))
    else:
        scale = [[p, 'rgb({:.0f},{:.0f},{:.0f})'.format(*c)] for p, c in stops]
    if coloring == 'lines':
        line_sets = zip(_sample_colorscale(stops, [(lvl - lo) / span for lvl in levels]),
                        [[lvl] for lvl in levels])
    else:
        line_sets = [(line.get('color'), list(levels))]
    legend_pending = show_legend
    def thin_run(t, r):
        # A run interior all the way round comes back closed (first point
        # repeated): thin it as a ring, then close it again.
        if len(t) > 2 and t[0] == t[-1] and r[0] == r[-1]:
            t, r = thin(t[:-1], r[:-1], True)
            return np.r_[t, t[:1]], np.r_[r, r[:1]]
        return thin(t, r, False)

    for color, lvls in line_sets:
        t, r = _nan_joined([thin_run(*run) for lvl in lvls for ring in rings[lvl]
                            for run in _ring_runs(*ring)])
        if t is not None:
            traces.append(go.Scatterpolar(
                theta=angle(t), r=r, mode='lines', line={**line, 'color': color},
                hoverinfo='skip', showlegend=legend_pending, **tags))
            legend_pending = False

    st = max(1, int(np.ceil(len(t_nodes) / _POLAR_HOVER_THETA)))
    sr = max(1, int(np.ceil(len(r_nodes) / _POLAR_HOVER_R)))
    r_idx = np.unique(np.r_[np.arange(0, len(r_nodes), sr), len(r_nodes) - 1])
    ht, hr = np.meshgrid(t_nodes[::st], r_nodes[r_idx])
    hz = Z[r_idx][:, ::st]
    ok = np.isfinite(hz)
    marker = dict(size=_POLAR_HOVER_MARKER, opacity=0, color=hz[ok], cmin=lo,
                  cmax=hi, colorscale=scale, showscale=colorbar is not None)
    if colorbar is not None:
        marker['colorbar'] = colorbar
    traces.append(go.Scatterpolar(
        theta=angle(ht[ok]), r=hr[ok], mode='markers', marker=marker,
        hovertemplate=hovertemplate, showlegend=legend_pending, **tags))
    if legend_pending and len(traces) > 1:
        # No isolines (a flat field): the entry goes on what is drawn instead.
        traces[-1].showlegend, traces[0].showlegend = False, True
    return traces


def _polar_field_ranges(fields, axis_limits):
    """``{z column: (min, max)}`` the colors and levels span: the
    ``scale()`` limits of the column, else its range over every field, so the
    sets overlaid in a panel share levels and one colorbar reads for all."""
    out = {}
    for _, _, zi, (_, _, Z, _) in fields:
        if np.isfinite(Z).any():
            lo, hi = float(np.nanmin(Z)), float(np.nanmax(Z))
            if zi in out:
                lo, hi = min(lo, out[zi][0]), max(hi, out[zi][1])
            out[zi] = (lo, hi)
    for zi in out:
        lim = axis_limits.get(zi)
        if lim:
            out[zi] = tuple(sorted(float(v) for v in lim))
    return out


def _polar_layout(fig, darkmode, figsize, title, legend, right_margin=None):
    """``_base_layout`` for a polar figure, with ``legend`` placed as
    :func:`uniplot` places it (the method adds the final geometry)."""
    fig.update_layout(**_base_layout(
        darkmode, None, figsize,
        title={'text': title, 'x': 0.5, 'xanchor': 'center'},
        showlegend=(legend != 'off'),
        **({'margin': dict(r=right_margin)} if right_margin else {}),
        **({'legend': dict(orientation='h')} if legend == 'above' else {}),
    ))


def _polar_name(cols):
    """A column list as the auto-title writes it: one name bare, else a list."""
    names = list(dict.fromkeys(cols))
    return names[0] if len(names) == 1 else str(names)


def unipolar(list_of_datasets, x, y, color=None, display_parms=None,
             thetaunit='degrees', direction='counterclockwise', rotation=None, hole=None,
             suptitle=None, subplot_titles=None, darkmode=False, legend='above',
             figsize=(12, 8), ncols=None, nrows=None, axis_limits=None,
             return_axes=False, hspace=None, vspace=None, spacing_ref=None,
             marker_interval=None, variable_formats=None, subplot_queries=None):
    """
    Polar scatter / line plot, a subplot per ``(x, y)`` pair (paired as
    :func:`uniplot` pairs them), the datasets overlaid. ``x`` is the angle,
    in ``thetaunit``, and ``y`` the radius.

    Each set is styled as :func:`uniplot` styles it: ``color`` (or the
    call-level ``color``), ``marker``, ``markersize``, ``linestyle`` /
    ``linewidth``, ``alpha`` (``alpha_marker`` / ``alpha_line``), ``fill``,
    ``hue`` (a numeric hue gets a colorbar), ``reg_order`` (a fit of radius
    against angle), ``order``, ``zorder``, ``marker_interval`` and its hover parms.
    Subplots are titled with their radius column (``"y vs x"`` when the
    angles differ). ``marker_interval`` and ``variable_formats`` work as in
    :func:`uniplot`.

    ``subplot_queries`` gives one query string (or None) per subplot, which
    narrows every set's rows there and is added to the subplot's title. A set
    that can't evaluate it sits the subplot out; one no set can raises.
    """
    marker_interval = _check_marker_interval(marker_interval)
    axis_limits = axis_limits or {}
    pairs = _xy_pairs(x, y)
    n_plots = len(pairs)
    if n_plots == 0:
        raise ValueError("At least one x/y pair is required.")
    nrows, ncols = _calc_grid(n_plots, nrows, ncols)
    numeric_hue_info = _numeric_hue_info(list_of_datasets, None, axis_limits)

    one_x = len({xi for xi, _ in pairs}) == 1
    queries = _panel_queries(subplot_queries, n_plots)
    rows = _PanelRows()
    titles = subplot_titles or [_query_title(yi if one_x else f"{yi} vs {xi}", q)
                                for (xi, yi), q in zip(pairs, queries)]
    fig = _polar_figure(n_plots, nrows, ncols, figsize, titles, hspace, vspace, spacing_ref,
                        sectors=_polar_sectors(pairs, thetaunit, direction, rotation,
                                               axis_limits))
    _polar_layout(fig, darkmode, figsize,
                  _suptitle_text(suptitle,
                                 f"Polar: {_polar_name([yi for _, yi in pairs])} vs "
                                 f"{_polar_name([xi for xi, _ in pairs])}"),
                  legend, right_margin=max(80, len(numeric_hue_info) * 100))
    _style_polar_axes(fig, pairs, thetaunit, direction, rotation, hole, axis_limits)

    for dataset in _in_draw_order(list_of_datasets):
        if not dataset.select:
            continue
        fmt = dataset.get_format_dict()
        cur_idx, cur_title = fmt.get('index'), fmt.get('title')
        cur_hue = fmt.get('hue')
        cur_color = color or fmt.get('color')
        cur_marker = fmt.get('marker')
        cur_linestyle = fmt.get('linestyle')
        cur_linewidth = fmt.get('linewidth', 2)
        cur_reg_order = fmt.get('reg_order')
        cur_sig, cur_dec = fmt.get('sig_figs'), fmt.get('decimals')
        num_fmt = _hover_fmt(cur_sig, '.2f', cur_dec)

        base_cols = dataset.columns
        valid_hover = [p for p in (display_parms or fmt.get('display_parms', []))
                       if p in base_cols]
        hue_in_cols = bool(cur_hue) and cur_hue in base_cols
        ds_order = dataset.order
        order_in_cols = bool(ds_order) and ds_order != 'index' and ds_order in base_cols
        resolved = [(i, xi, yi) for i, (xi, yi) in enumerate(pairs)
                    if xi in base_cols and yi in base_cols]
        if not resolved:
            continue

        # Fetch (and sort) the set once as a narrow frame, as uniplot does.
        needed = [c for _, xi, yi in resolved for c in (xi, yi)]
        needed += ([cur_hue] if hue_in_cols else []) + valid_hover
        needed += [ds_order] if order_in_cols else []
        frames = {}
        for q in dict.fromkeys(queries[i] for i, _, _ in resolved):
            frame = rows.frame(dataset, needed, q)
            if frame is not None and not (q and frame.empty):
                frames[q] = (frame.sort_values(by=ds_order) if order_in_cols
                             else frame.sort_index())
        listed = False   # legend entry goes on the set's first trace

        for i, xi, yi in resolved:
            req = [xi, yi] + ([cur_hue] if hue_in_cols else []) + valid_hover
            if queries[i] not in frames:
                continue
            df = frames[queries[i]][list(dict.fromkeys(req))]
            custom_data, hover_lines = build_hover_data(df, valid_hover, cur_sig, cur_dec)
            ht = (f"<b><u>Set: {cur_idx}</u></b><br><b>{cur_title}</b><br>"
                  f"{xi}: %{{theta:{num_fmt}}}<br>{yi}: %{{r:{num_fmt}}}"
                  + "".join(hover_lines) + "<extra></extra>")
            show_line = bool(cur_linestyle) and not cur_reg_order
            cur_markersize = fmt.get('markersize', 10)
            mode = '+'.join(['lines'] * show_line
                            + ['markers'] * _markers_on(cur_marker, cur_markersize)) or 'none'
            marker_dict, line_dict, cur_opacity = _marker_line_style(
                fmt, cur_color, cur_marker, cur_markersize, cur_linewidth,
                cur_linestyle, cur_hue, df, numeric_hue_info)
            row, col = i // ncols + 1, i % ncols + 1
            # Plain (SVG) Scatterpolar at any size: the copy button's WebGL
            # path is written for Cartesian scenes.
            fig.add_trace(go.Scatterpolar(
                theta=df[xi], r=df[yi], thetaunit=thetaunit, mode=mode,
                name=f"{cur_idx}: {cur_title}",
                legendgroup=f"group_{cur_idx}",
                legendrank=1000 + cur_idx,
                marker=marker_dict, line=line_dict, opacity=cur_opacity,
                customdata=custom_data, hovertemplate=ht,
                showlegend=not listed,
                **_marker_interval_kw(
                    _marker_interval_for(marker_interval, dataset, yi, variable_formats),
                    df[xi], df[yi], mode),
            ), row=row, col=col)
            listed = True

            if cur_reg_order:
                rx, ry, fit_label = _calculate_regression(df, xi, yi, cur_reg_order)
                if rx is not None:
                    fig.add_trace(go.Scatterpolar(
                        theta=rx, r=ry, thetaunit=thetaunit, mode='lines',
                        name=f"{cur_idx}: {cur_title} Fit ({fit_label})",
                        legendgroup=f"group_{cur_idx}",
                        line=dict(color=line_dict['color'], width=cur_linewidth,
                                  dash=get_plotly_linestyle(cur_linestyle)),
                        opacity=cur_opacity, hoverinfo='skip', showlegend=False,
                    ), row=row, col=col)

    rows.check()
    _apply_hue_coloraxes(fig, numeric_hue_info)
    return _show_or_return(fig, return_axes)


def unipolar_per_dataset(list_of_datasets, x, y, variable_formats=None, color_cycle=None,
                         display_parms=None, thetaunit='degrees',
                         direction='counterclockwise', rotation=None, hole=None,
                         suptitle=None, darkmode=False, legend='above',
                         figsize=(12, 8), ncols=None, nrows=None, axis_limits=None,
                         return_axes=False, hspace=None, vspace=None, spacing_ref=None,
                         marker_interval=None, subplot_queries=None):
    """
    Polar scatter / line plot, a subplot per dataset, its ``y`` columns (the
    radii) overlaid against one ``x`` (the angle, the first if a list).

    The variables are the series here, so each takes a color of its own: its
    ``var_format`` color, else ``color_cycle`` (the notebook's ``color_map``)
    by its position in ``y``. Marker, line style, size and alpha follow the
    dataset, with any ``var_format`` override per attribute
    (``_resolve_var_format``). The legend lists the variables. A call-level
    ``marker_interval`` overrides both.

    ``subplot_queries`` gives one query string (or None) per dataset's panel,
    or with a single dataset a panel per query, as in ``unibar_per_dataset``.
    """
    marker_interval = _check_marker_interval(marker_interval)
    active = [d for d in list_of_datasets if d.select]
    if not active:
        return None
    axis_limits = axis_limits or {}
    y_list = y if isinstance(y, list) else [y]
    x0 = x[0] if isinstance(x, list) else x
    formats = _style_by_formats(y_list, 'color', variable_formats, color_cycle)
    panels = _set_query_panels(active, subplot_queries)
    rows = _PanelRows()
    n_sets = len(panels)
    nrows, ncols = _calc_grid(n_sets, nrows, ncols)

    cells = [(x0, y_list[0])] * n_sets
    fig = _polar_figure(n_sets, nrows, ncols, figsize,
                        [_query_title(d.title_format, q) for d, q in panels],
                        hspace, vspace, spacing_ref,
                        sectors=_polar_sectors(cells, thetaunit, direction, rotation,
                                               axis_limits))
    _polar_layout(fig, darkmode, figsize,
                  _suptitle_text(suptitle, f"Polar: {_polar_name(y_list)} vs {x0}"), legend)
    _style_polar_axes(fig, cells, thetaunit, direction, rotation, hole, axis_limits)

    listed = set()
    for cell, (dataset, query) in enumerate(panels):
        base_cols = dataset.columns
        ys = [yi for yi in y_list if yi in base_cols]
        if x0 not in base_cols or not ys:
            continue
        valid_hover = [p for p in (display_parms or []) if p in base_cols]
        order_in_cols = (bool(dataset.order) and dataset.order != 'index'
                         and dataset.order in base_cols)
        df = rows.frame(dataset, [x0] + ys + valid_hover
                        + ([dataset.order] if order_in_cols else []), query)
        if df is None or (query and df.empty):
            continue
        df = df.sort_values(by=dataset.order) if order_in_cols else df.sort_index()
        num_fmt = _hover_fmt(dataset.sig_figs, '.2f', dataset.decimals)
        hover_cd, hover_lines = build_hover_data(df, valid_hover, dataset.sig_figs,
                                                 dataset.decimals)
        row, col = cell // ncols + 1, cell % ncols + 1
        for yi in ys:
            vf = _resolve_var_format(dataset, yi, formats)
            mode = '+'.join(['lines'] * bool(vf['linestyle'])
                            + ['markers'] * _markers_on(vf['marker'], vf['markersize'])) or 'none'
            marker_dict, line_dict, opacity = _marker_line_style(
                vf, vf['color'], vf['marker'], vf['markersize'] or 6, vf['linewidth'],
                vf['linestyle'], None, df, {})
            fig.add_trace(go.Scatterpolar(
                theta=df[x0], r=df[yi], thetaunit=thetaunit, mode=mode,
                name=yi, legendgroup=yi, showlegend=yi not in listed,
                marker=marker_dict, line=line_dict, opacity=opacity,
                customdata=hover_cd,
                **_marker_interval_kw(marker_interval if marker_interval is not None
                                      else vf['marker_interval'], df[x0], df[yi], mode),
                hovertemplate=(f"<b>{dataset.title}</b><br>{x0}: %{{theta:{num_fmt}}}"
                               f"<br>{yi}: %{{r:{num_fmt}}}{''.join(hover_lines)}"
                               "<extra></extra>"),
            ), row=row, col=col)
            listed.add(yi)

    rows.check()
    return _show_or_return(fig, return_axes)


def _gather_polar_fields(active, x, y, z_list, thetaunit, interp_res, interp_method,
                         interpolate, cell_of, query_of=lambda k, m: None):
    """Grid every (dataset, z column) of a polar contour plot:
    ``[(cell, dataset, z column, field), ...]``. ``cell_of(dataset_position,
    z_position)`` names the subplot, and ``query_of`` its ``subplot_queries`` entry. A set whose samples can't be contoured is
    skipped with a message, as :func:`unicontour` does."""
    fields = []
    rows = _PanelRows()
    for k, ds in enumerate(active):
        cols = ds.columns
        if x not in cols or y not in cols:
            continue
        frames = {q: rows.frame(ds, [x, y] + z_list, q)
                  for q in dict.fromkeys(query_of(k, m) for m in range(len(z_list)))}
        for m, zi in enumerate(z_list):
            query = query_of(k, m)
            df = frames[query]
            if df is None or zi not in df.columns or (query and df.empty):
                continue
            field = _polar_field(_theta_degrees(df[x], thetaunit), df[y], df[zi],
                                 res=interp_res, method=interp_method,
                                 interpolate=interpolate)
            if isinstance(field, str):
                print(f"Skipping polar contour for set {ds.index} (Z={_query_title(zi, query)}): {field}.")
                continue
            fields.append((cell_of(k, m), ds, zi, field))
    rows.check()
    return fields


def unipolar_contour(list_of_datasets, x, y, z, contours_coloring='fill', colorscale=None,
                     interpolate=True, interp_res=100, interp_method='linear',
                     ncontours=None, overlay_datasets=None, thetaunit='degrees',
                     direction='counterclockwise', rotation=None, hole=None,
                     suptitle=None, subplot_titles=None, darkmode=False, legend='above',
                     figsize=(12, 8), ncols=None, nrows=None, axis_limits=None,
                     return_axes=False, hspace=None, vspace=None, spacing_ref=None,
                     color=None, linestyle=None, linewidth=None, subplot_queries=None):
    """
    Polar contour map, a subplot per ``z`` column, the datasets overlaid.
    ``x`` is the angle and ``y`` the radius, as in :func:`unipolar`.

    Each set's samples are gridded in (angle, radius) by ``_polar_field``, and
    all the sets in a panel share its levels and colorbar. Boundaries are
    styled as in :func:`unicontour`: black, solid, 2 wide unless ``color``,
    ``linestyle`` or ``linewidth`` says otherwise (``'set'``: each set's own).
    More than one set turns the default ``'fill'`` into bare boundaries
    (``'none'``), which ``color='set'`` tells apart, and ``'lines'`` colors
    each level's line from the colorscale instead.

    ``subplot_queries`` gives one query string (or None) per subplot, which
    narrows every set's rows there and is added to the subplot's title. A set
    that can't evaluate it sits the subplot out; one no set can raises.
    """
    z_list = z if isinstance(z, list) else [z]
    axis_limits = axis_limits or {}
    active = _in_draw_order(d for d in list_of_datasets if d.select)
    if not active:
        print("No datasets selected.")
        return None
    n_z = len(z_list)
    nrows, ncols = _calc_grid(n_z, nrows, ncols)
    coloring = ('none' if len(active) > 1 and contours_coloring == 'fill'
                else contours_coloring)
    show_colorbars = coloring != 'none'

    queries = _panel_queries(subplot_queries, n_z)
    fields = _gather_polar_fields(active, x, y, z_list, thetaunit, interp_res,
                                  interp_method, interpolate, lambda k, m: m,
                                  lambda k, m: queries[m])
    cells = [(x, y)] * n_z
    fig = _polar_figure(n_z, nrows, ncols, figsize,
                        subplot_titles or [_query_title(zi, q)
                                           for zi, q in zip(z_list, queries)],
                        hspace, vspace, spacing_ref,
                        h_px=(160 + _POLAR_COLORBAR_GAP_PX) if show_colorbars else None,
                        sectors=_polar_sectors(cells, thetaunit, direction, rotation,
                                               axis_limits))
    _polar_layout(fig, darkmode, figsize, _suptitle_text(suptitle, f"Polar contour: {y} vs {x}"),
                  legend, right_margin=100 if show_colorbars else None)
    _style_polar_axes(fig, cells, thetaunit, direction, rotation, hole, axis_limits)

    ranges = _polar_field_ranges(fields, axis_limits)
    rho = _polar_rho(fields, y, axis_limits, hole)
    listed, scaled = set(), set()
    for cell, ds, zi, field in fields:
        if zi not in ranges:                               # nothing came out of the grid
            continue
        lo, hi = ranges[zi]
        num = _hover_fmt(ds.sig_figs, '.3g', ds.decimals)
        colorbar = None
        if show_colorbars and cell not in scaled:
            colorbar = _polar_colorbar(fig, cell, zi, figsize, spacing_ref)
            scaled.add(cell)
        traces = _polar_field_traces(
            field, _polar_levels(lo, hi, ncontours or _POLAR_NCONTOURS), (lo, hi),
            coloring, colorscale or ds.hue_palette,
            _contour_line_style(ds, coloring, color, linestyle, linewidth),
            (f"<b>{ds.title}</b><br>{x}: %{{theta:{num}}}<br>{y}: %{{r:{num}}}<br>"
             f"{zi}: %{{marker.color:{num}}}<extra></extra>"),
            thetaunit, name=f"{ds.index}: {ds.title}", group=f"group_{ds.index}",
            rank=1000 + ds.index, show_legend=ds.index not in listed, colorbar=colorbar,
            rho=rho)
        listed.add(ds.index)
        row, col = cell // ncols + 1, cell % ncols + 1
        for tr in traces:
            fig.add_trace(tr, row=row, col=col)

    _add_contour_overlays(fig, overlay_datasets, x, y, n_z, ncols, darkmode,
                          thetaunit=thetaunit, queries=queries)
    return _show_or_return(fig, return_axes)


def unipolar_contour_per_dataset(list_of_datasets, x, y, z, contours_coloring='fill',
                                 colorscale=None, interpolate=True, interp_res=100,
                                 interp_method='linear', ncontours=None,
                                 overlay_datasets=None, thetaunit='degrees',
                                 direction='counterclockwise', rotation=None, hole=None,
                                 suptitle=None, darkmode=False, legend='above',
                                 figsize=(12, 8), ncols=None, nrows=None,
                                 axis_limits=None, return_axes=False,
                                 hspace=None, vspace=None, spacing_ref=None,
                                 color=None, linestyle=None, linewidth=None,
                                 subplot_queries=None):
    """
    Polar contour map, a subplot per dataset, its ``z`` columns overlaid.

    As in :func:`unicontour_per_dataset`, several ``z`` columns turn the
    default ``'fill'`` into ``'lines'`` so the fills don't hide each other.
    Each ``z`` gets a legend entry and keeps the same levels in every panel,
    so one colorbar per ``z`` reads for them all: it hangs right of the grid,
    or beside the first panel when ``legend='right'`` has that margin.
    Boundaries are styled as in :func:`unicontour_per_dataset`.

    ``subplot_queries`` gives one query string (or None) per dataset's panel,
    or with a single dataset a panel per query, as in ``unibar_per_dataset``.
    """
    active = [d for d in list_of_datasets if d.select]
    if not active:
        print("No datasets selected.")
        return None
    z_list = z if isinstance(z, list) else [z]
    axis_limits = axis_limits or {}
    panels = _set_query_panels(active, subplot_queries)
    n_sets = len(panels)
    nrows, ncols = _calc_grid(n_sets, nrows, ncols)
    coloring = ('lines' if len(z_list) > 1 and contours_coloring == 'fill'
                else contours_coloring)
    show_colorbars = coloring != 'none'
    # Where the colorbars go: beside the first panel takes a colorbar's width
    # out of every column gap; right of the grid, only out of the margin.
    beside = show_colorbars and legend == 'right'
    extra_bars = _POLAR_COLORBAR_STEP_PX * (len(z_list) - 1)

    fields = _gather_polar_fields([d for d, _ in panels], x, y, z_list, thetaunit, interp_res,
                                  interp_method, interpolate, lambda k, m: k,
                                  lambda k, m: panels[k][1])
    cells = [(x, y)] * n_sets
    fig = _polar_figure(n_sets, nrows, ncols, figsize,
                        [_query_title(d.title_format, q) for d, q in panels],
                        hspace, vspace, spacing_ref,
                        h_px=(160 + _POLAR_COLORBAR_GAP_PX + extra_bars) if beside else None,
                        sectors=_polar_sectors(cells, thetaunit, direction, rotation,
                                               axis_limits))
    _polar_layout(fig, darkmode, figsize, _suptitle_text(suptitle, f"Polar contour: {y} vs {x}"),
                  legend, right_margin=(100 + (0 if beside else extra_bars))
                  if show_colorbars else None)
    _style_polar_axes(fig, cells, thetaunit, direction, rotation, hole, axis_limits)

    ranges = _polar_field_ranges(fields, axis_limits)
    rho = _polar_rho(fields, y, axis_limits, hole)
    listed, scaled = set(), set()
    for cell, ds, zi, field in fields:
        if zi not in ranges:                               # nothing came out of the grid
            continue
        lo, hi = ranges[zi]
        num = _hover_fmt(ds.sig_figs, '.3g', ds.decimals)
        colorbar = None
        if show_colorbars and zi not in scaled:
            slot = z_list.index(zi)
            colorbar = (_polar_colorbar(fig, cell, zi, figsize, spacing_ref, slot=slot)
                        if beside else
                        _polar_grid_colorbar(fig, n_sets, zi, figsize, spacing_ref, slot))
            scaled.add(zi)
        traces = _polar_field_traces(
            field, _polar_levels(lo, hi, ncontours or _POLAR_NCONTOURS), (lo, hi),
            coloring, colorscale or ds.hue_palette,
            _contour_line_style(ds, coloring, color, linestyle, linewidth),
            (f"<b>{zi}</b><br>{x}: %{{theta:{num}}}<br>{y}: %{{r:{num}}}<br>"
             f"Value: %{{marker.color:{num}}}<extra></extra>"),
            thetaunit, name=zi, group=zi, rank=1000 + z_list.index(zi),
            show_legend=zi not in listed, colorbar=colorbar, rho=rho)
        listed.add(zi)
        row, col = cell // ncols + 1, cell % ncols + 1
        for tr in traces:
            fig.add_trace(tr, row=row, col=col)

    _add_contour_overlays(fig, overlay_datasets, x, y, n_sets, ncols, darkmode,
                          thetaunit=thetaunit, queries=[q for _, q in panels])
    return _show_or_return(fig, return_axes)

_BAR_AGG_NAMES = ('mean', 'sum', 'min', 'max', 'median', 'std', 'var',
                  'count', 'first', 'last')


def _resolve_agg(agg):
    """Normalize a ``bar(agg=)`` value to ``(func, name)``.

    ``func`` is what pandas' ``Series.agg`` / ``GroupBy.agg`` accept: one of
    the built-in reducer names, any other ``pd.Series`` reducer method name
    ('nunique', 'sem', 'prod', ...), or a callable taking a Series. ``name``
    labels the reducer in hover text and titles. ``agg=False`` (or 'raw')
    means "no aggregation, draw the rows as they are" and resolves to
    ``(None, None)``. Anything else raises ``ValueError`` — silently falling
    back to a mean would mislabel the chart.
    """
    if agg is False or agg == 'raw':
        return None, None
    if isinstance(agg, str):
        if agg in _BAR_AGG_NAMES or callable(getattr(pd.Series, agg, None)):
            return agg, agg
        raise ValueError(
            f"agg must be one of {_BAR_AGG_NAMES}, another pandas Series "
            f"reducer name, a callable, or False for raw rows; got {agg!r}")
    if callable(agg):
        return agg, getattr(agg, '__name__', 'agg')
    raise ValueError(
        f"agg must be a reducer name, a callable, or False; got {agg!r}")


def _agg_series(series, func):
    """Reduce one column to a scalar with a resolved ``func``; NaN when the
    series has no valid values. 'first'/'last' are handled here because
    ``Series.first``/``Series.last`` are offset-based, not reducers."""
    valid = series.dropna()
    if valid.empty:
        return np.nan
    if func == 'first': return valid.iloc[0]
    if func == 'last': return valid.iloc[-1]
    return valid.agg(func)


def _agg_column(ds, col, func):
    """Aggregate one dataset column to a scalar; None when the column is
    absent or all-NaN."""
    if col not in ds.columns:
        return None
    val = _agg_series(ds[col], func)
    return None if pd.isna(val) else val


def _agg_count(ds, col):
    """Number of valid (non-NaN) points ``_agg_column`` aggregates for one
    column — surfaced in the dataset_x bar hover as ``n=``."""
    if col not in ds.columns:
        return 0
    return int(ds[col].notna().sum())


class _PanelRows:
    """A set's rows for one bar panel, narrowed by that panel's
    ``subplot_queries`` entry before anything is reduced.

    ``frame(ds, cols, query)`` gives ``ds``'s rows of whichever ``cols`` it
    has, keeping only those ``query`` matches (on top of the set's own
    :meth:`query`), or None when the set can't evaluate it — a column it
    lacks, say — and so sits that panel out, as ``plot`` does. ``check()``
    then raises for a query no set could evaluate: a mistake, not an empty
    panel."""

    def __init__(self):
        self.ok, self.err = set(), {}

    def frame(self, ds, cols, query=None):
        have = [c for c in dict.fromkeys(cols) if c is not None and c in ds.columns]
        if not query:
            return ds.cols(have)
        df = ds.cols(list(dict.fromkeys(have + _query_columns(query, ds.columns))))
        try:
            df = df.query(query)
        except Exception as e:
            self.err[query] = e
            return None
        self.ok.add(query)
        return df[have]

    def check(self):
        for q, err in self.err.items():
            if q not in self.ok:
                raise ValueError(f"subplot query {q!r} failed on every set: {err}")


def _panel_queries(subplot_queries, n):
    """``subplot_queries`` as one entry per each of ``n`` subplots."""
    if not subplot_queries:
        return [None] * n
    if len(subplot_queries) != n:
        raise ValueError(f"subplot_queries has {len(subplot_queries)} entries for "
                         f"{n} subplots; give one per subplot.")
    return list(subplot_queries)


def _set_query_panels(active, subplot_queries, what='selected set'):
    """The ``(dataset, query)`` of each panel of a by='sets' layout: a panel
    per set, or with a lone set one per query. ``what`` names the sets in the
    error for a wrong number of queries."""
    if not subplot_queries:
        return [(d, None) for d in active]
    if len(active) == 1:
        return [(active[0], q) for q in subplot_queries]
    if len(subplot_queries) != len(active):
        raise ValueError(f"subplot_queries has {len(subplot_queries)} entries for "
                         f"{len(active)} subplots (one per {what}); give one "
                         "per subplot.")
    return list(zip(active, subplot_queries))


def _query_title(name, query):
    """A panel title naming what the panel shows and its query."""
    return f"{name} · {query}" if query else name


def _query_label(query):
    """A ``subplot_queries`` entry as a panel or category label."""
    return query or "all rows"


def _bar_frame(df, x, cols, func):
    """Reduce ``df`` to one row per ``x`` category for the bar backends.

    Returns ``(values, counts)``: ``values`` has ``x`` plus each of ``cols``
    reduced by ``func`` within its category (categories keep first-appearance
    order, matching Plotly's category axis); ``counts`` has the same shape
    and holds the number of valid rows behind each value, for the ``n=`` in
    hover text. With ``func`` None (``agg=False``) the frame is returned as is
    and ``counts`` is None — one bar per row.
    """
    if func is None:
        return df, None
    cols = [c for c in cols if c != x]
    grouped = df.groupby(x, sort=False, observed=True)
    values = grouped[cols].agg(func)      # 'first'/'last' skip NaN here
    counts = grouped[cols].count()
    return values.reset_index(), counts.reset_index()


def _agg_hover(agg_name, col, counts_col, sig_figs=None, decimals=None):
    """Hover fragment for one value: ``mean EGT: 643 (n=64)`` when aggregated,
    else the plain ``EGT: 643``. The set's ``sig_figs`` / ``decimals`` replace
    the built-in ``.4g`` precision."""
    fmt = _hover_fmt(sig_figs, '.4g', decimals)
    if agg_name is None or counts_col is None:
        return f"{col}: %{{y:{fmt}}}"
    return f"{agg_name} {col}: %{{y:{fmt}}} (n=%{{customdata}})"


# Fill patterns that tell the variables apart in bar(by='dataset_x'), where
# color is the dataset's. The first variable is left plain, so a single y
# looks like ordinary set-colored bars.
_VAR_PATTERNS = ('', '/', '\\', 'x', '.', '+', '-', '|')


def _var_pattern(idx):
    return _VAR_PATTERNS[idx % len(_VAR_PATTERNS)]


def _fmt_value(value, sig_figs=None, decimals=None):
    """``value`` as hover text with a set's ``sig_figs`` / ``decimals`` (the
    built-in ``.4g`` otherwise), for traces whose points belong to several
    sets and so can't carry one hovertemplate format."""
    if value is None or pd.isna(value):
        return ""
    try:
        return format(float(value), _hover_fmt(sig_figs, '.4g', decimals))
    except (TypeError, ValueError):
        return str(value)


def unibar_datasets_as_x(list_of_datasets, y, agg='mean', markers=None, variable_formats=None,
                         suptitle=None, darkmode=False,
                         figsize=(12, 8), axis_limits=None, return_axes=False,
                         subplot_queries=None, xlabel=None):
    """
    Creates a single grouped bar chart where the X-axis is the Dataset name,
    and the bars are the different Y-variables, each scaled to their own Y-axis.
    Includes an 'agg' parameter to handle multi-row datasets. Hovering a bar
    (or overlay glyph) reports the aggregate as ``<agg>: <value> (n=<points>)``,
    where n counts the valid (non-NaN) rows that fed the aggregation.

    Each bar carries its dataset's formatting: the set's ``color`` (hollow, outlined in it, with ``fill=False``), ``alpha``,
    ``edge_color`` / ``edgewidth``, and ``sig_figs`` / ``decimals`` in the
    hover. The variables are told apart by a fill pattern (the first plain)
    and by position within each group. A y variable with a
    ``variable_formats`` ``color`` has its bars, y-axis and legend swatch in
    that color instead of the sets'. The legend has one entry per set, drawn
    like a bar in the set's own color where it has one — clicking it hides
    that set's bars — and, with more than one y, one
    patterned entry per variable.

    ``markers`` columns are aggregated with the same ``agg`` rule and overlaid
    as marker/tick/whisker glyphs (per the ``style`` key of their
    ``variable_formats`` entry). Overlays pair positionally with the y
    variables: the i-th marker column rides on the i-th y variable's axis
    and, for tick/whisker, attaches to its bars (so ``y=['T41','RU'],
    markers=['T41_LIMIT','RU_LIMIT']`` puts each limit on its own variable's
    scale). Markers beyond the number of y variables fall back to the first
    axis.

    A y variable's ``variable_formats`` ``alpha`` multiplies the set's. Marker columns honor
    ``color``/``marker``/``markersize``/``alpha``/``style`` and
    ``linestyle``/``linewidth`` (the whisker stem).

    ``subplot_queries`` (a list of query strings or None) splits the x-axis
    into one group of datasets per entry, labeled by its query ('all rows'
    for None): each set's rows are narrowed by that query before they are
    reduced. A set that can't evaluate a query sits that group out; a query
    no set can evaluate raises.
    """
    active_ds = [d for d in list_of_datasets if d.select]
    if not active_ds:
        print("No datasets selected.")
        return None

    y_list = y if isinstance(y, list) else [y]
    markers_list = markers if isinstance(markers, list) else ([markers] if markers else [])
    axis_limits = axis_limits or {}
    variable_formats = variable_formats or {}
    color_cycle = px.colors.qualitative.Plotly
    agg_func, agg_name = _resolve_agg(agg)
    if agg_func is None:
        raise ValueError("by='dataset_x' reduces each dataset to one bar per "
                         "variable, so it needs an aggregation (agg=False is not allowed).")

    # Category groups: one per subplot_queries entry, each holding every set.
    queries = list(subplot_queries) if subplot_queries else [None]
    grouped = bool(subplot_queries)
    rows = _PanelRows()
    # stats[(group, id(ds))][col] = (value, n) — None value where the set
    # lacks the column or sits the group out.
    stats = {}
    for gi, q in enumerate(queries):
        for ds in active_ds:
            df = rows.frame(ds, y_list + markers_list, q)
            stats[(gi, id(ds))] = {
                col: ((None, 0) if df is None or col not in df.columns
                      else (_agg_column(df, col, agg_func), _agg_count(df, col)))
                for col in dict.fromkeys(y_list + markers_list)}
    rows.check()

    def x_of(points):
        """Category coordinates for ``(group, ds)`` points: the set's label,
        under its query's when grouped (a two-level category axis)."""
        if not grouped:
            return [ds.title_format for _, ds in points]
        return [[_query_label(queries[gi]) for gi, _ in points],
                [ds.title_format for _, ds in points]]

    all_points = [(gi, ds) for gi in range(len(queries)) for ds in active_ds]
    x_all = x_of(all_points)
    group_lines = ([f"<br>{_query_label(queries[gi])}" for gi, _ in all_points]
                   if grouped else [""] * len(all_points))

    fig = go.Figure()

    extras_count = max(0, len(y_list) - 2)
    width_per_axis = _yaxis_slot_fraction(
        0.08, (figsize[0] * 100 if figsize else 1200) - 80
              - (50 + extras_count * 80))
    required_space = extras_count * width_per_axis
    x_domain_end = max(0.5, 1.0 - required_space)

    edge_default = 'white' if darkmode else 'black'
    show_vars = len(y_list) > 1

    # The variable whose bar carries each set's legend entry: the first drawn
    # in the set's own color, if any (a trace without values gets no entry).
    entry_var = {}
    for ds in active_ds:
        drawn = [i for i, yi in enumerate(y_list)
                 if any(pd.notna(stats[(gi, id(ds))][yi][0]) for gi in range(len(queries)))]
        own = [i for i in drawn if not variable_formats.get(y_list[i], {}).get('color')]
        entry_var[id(ds)] = (own or drawn or [0])[0]

    for idx_y, yi in enumerate(y_list):
        var_fmt = variable_formats.get(yi, {})
        var_color = var_fmt.get('color')
        var_alpha = var_fmt.get('alpha', 1.0)
        pattern_shape = _var_pattern(idx_y)
        y_axis_name = "y" if idx_y == 0 else f"y{idx_y + 1}"
        group_kw = dict(offsetgroup=str(idx_y), alignmentgroup='bars')

        # One trace per (set, variable): the set's own color, alpha, edge and
        # hover precision; legendgroup ties a set's bars to its legend entry.
        # A var_format color replaces the set's, as in plot_ymult.
        for ds in active_ds:
            points = [(gi, ds) for gi in range(len(queries))]
            vals = [stats[(gi, id(ds))][yi] for gi, _ in points]
            bar_color = var_color or ds.color
            # On a filled bar Plotly picks a hatch color that contrasts with
            # the fill; a hollow bar is hatched in its own color.
            pattern = (dict(shape=pattern_shape, fillmode='overlay',
                            **({} if ds.fill else {'fgcolor': bar_color}))
                       if pattern_shape else None)
            fmt = _hover_fmt(ds.sig_figs, '.4g', ds.decimals)
            fig.add_trace(go.Bar(
                name=ds.title_format,
                x=x_of(points),
                y=[v for v, _ in vals],
                yaxis=y_axis_name,
                **group_kw,
                legendgroup=f"group_{ds.index}",
                legendrank=1000 + ds.index,
                showlegend=idx_y == entry_var[id(ds)] and ds.show_legend,
                marker=dict(
                    **_bar_marker(ds, bar_color, edge_default),
                    **({'pattern': pattern} if pattern else {}),
                ),
                opacity=(ds.alpha if ds.alpha is not None else 1.0) * var_alpha,
                customdata=[[n, _query_label(queries[gi])] for (_, n), (gi, _) in
                            zip(vals, points)],
                hovertemplate=(f"<b>{yi}</b><br>{ds.title_format}"
                               + ("<br>%{customdata[1]}" if grouped else "")
                               + f"<br>{agg_name}: %{{y:{fmt}}} (n=%{{customdata[0]}})"
                               "<extra></extra>"),
            ))

        if show_vars:
            # Legend-only swatch: the variable's pattern on its color or a
            # neutral fill,
            # as a zero-height bar (Plotly lists no entry for a trace without
            # data). Same offsetgroup as its bars, so it takes no slot.
            first = x_of(all_points[:1])
            fig.add_trace(go.Bar(
                name=yi, x=first, y=[0], yaxis=y_axis_name, **group_kw,
                legendgroup=f"var_{yi}", legendrank=1500 + idx_y,
                marker=dict(color=var_color or 'rgba(150,150,150,0.6)',
                            line=dict(color=edge_default, width=0),
                            **({'pattern': dict(shape=pattern_shape, fillmode='overlay')}
                               if pattern_shape else {})),
                hoverinfo='skip',
            ))

        axis_layout = dict(title=yi, showgrid=(idx_y == 0))
        if var_color:
            axis_layout.update(title_font=dict(color=var_color),
                               tickfont=dict(color=var_color))

        # A marker column pairs positionally to the idx-th y variable's axis
        # (see the marker loop below), so its scale() unions into that axis.
        marker_lims = [axis_limits[markers_list[mi]]
                       for mi in range(len(markers_list))
                       if (mi if mi < len(y_list) else 0) == idx_y
                       and markers_list[mi] in axis_limits]
        yr = _union_ranges([axis_limits.get(yi)] + marker_lims)
        if yr is not None:
            axis_layout['range'] = yr

        if idx_y == 0:
            fig.update_layout(yaxis=axis_layout)
        elif idx_y == 1:
            axis_layout.update(dict(overlaying='y', side='right', anchor='x'))
            fig.update_layout(yaxis2=axis_layout)
        else:
            pos = x_domain_end + ((idx_y - 1) * width_per_axis)
            axis_layout.update(dict(overlaying='y', side='right', anchor='free', position=pos))
            fig.update_layout({f"yaxis{idx_y + 1}": axis_layout})

    # Plotly draws each overlaying y axis's traces over the axes before it, so
    # a glyph on any but the last would be hidden by the later variables' bars.
    # Those go on an invisible axis on top that follows their own (matches).
    top_axes = {}

    def glyph_axis(anchor_idx):
        base = 'y' if anchor_idx == 0 else f"y{anchor_idx + 1}"
        if anchor_idx == len(y_list) - 1:
            return base
        if anchor_idx not in top_axes:
            n = len(y_list) + len(top_axes) + 1
            top_axes[anchor_idx] = f"y{n}"
            fig.update_layout({f"yaxis{n}": dict(
                overlaying='y', anchor='x', side='right', matches=base,
                range=fig.layout[_ref_axis_key(base)].range,
                visible=False, showgrid=False)})
        return top_axes[anchor_idx]

    for m_idx, m_col in enumerate(markers_list):
        m_stats = [stats[(gi, id(ds))][m_col] for gi, ds in all_points]
        m_vals = pd.Series([v for v, _ in m_stats], dtype=float)
        if m_vals.isna().all():
            continue

        # Positional pairing: the i-th marker column anchors to the i-th y
        # variable (its axis, its bars); extras fall back to the first.
        anchor_idx = m_idx if m_idx < len(y_list) else 0
        anchor_axis = glyph_axis(anchor_idx)
        anchor_vals = pd.Series([stats[(gi, id(ds))][y_list[anchor_idx]][0]
                                 for gi, ds in all_points], dtype=float)

        var_fmt = variable_formats.get(m_col, {})
        m_symbol = get_plotly_marker(var_fmt.get('marker') or marker_map(m_idx))
        m_color  = var_fmt.get('color') or color_cycle[(len(y_list) + m_idx) % len(color_cycle)]
        m_size   = var_fmt.get('markersize', 12)
        m_alpha  = var_fmt.get('alpha', 1.0)
        m_style  = var_fmt.get('style', 'marker')
        m_dash   = (get_plotly_linestyle(var_fmt['linestyle'])
                    if var_fmt.get('linestyle') is not None else 'solid')
        m_lw     = var_fmt.get('linewidth', 2)

        # Tick/whisker glyphs attach to the anchor variable's bars via its
        # offsetgroup (classic markers stay at the category center).
        attach = m_style in ('tick', 'whisker') and anchor_vals.notna().any()
        group_kw = ({'offsetgroup': str(anchor_idx), 'alignmentgroup': 'bars'}
                    if attach else {})

        fig.add_trace(go.Scatter(
            x=x_all, y=m_vals,
            mode='markers',
            name=m_col,
            legendgroup=f"marker_{m_col}",
            legendrank=2000 + m_idx,
            yaxis=anchor_axis,
            **group_kw,
            **_overlay_marker_kw(m_style, m_symbol, m_color, m_size,
                                 m_alpha, edge_default,
                                 values=m_vals,
                                 bar_values=anchor_vals if attach else None,
                                 stem_dash=m_dash, stem_width=m_lw),
            # The points belong to different sets, so each value is
            # pre-formatted with its own set's precision.
            customdata=[[n, _fmt_value(v, ds.sig_figs, ds.decimals), ds.title_format + g]
                        for (v, n), (_, ds), g in zip(m_stats, all_points, group_lines)],
            hovertemplate=(f"<b>{m_col}</b><br>%{{customdata[2]}}<br>"
                           f"{agg_name}: %{{customdata[1]}} (n=%{{customdata[0]}})"
                           "<extra></extra>")
        ))

        if m_style == 'whisker' and attach and m_dash and m_dash != 'solid':
            stem_kw = _whisker_stem_kw(list(range(len(all_points))), m_vals,
                                       anchor_vals, m_color, m_alpha, m_dash, m_lw)
            # _whisker_stem_kw pairs up x positions; map them back to this
            # axis's categories (one or two levels), None between segments.
            pos = stem_kw['x']
            if grouped:
                stem_kw['x'] = [[None if p is None else x_all[0][p] for p in pos],
                                [None if p is None else x_all[1][p] for p in pos]]
            else:
                stem_kw['x'] = [None if p is None else x_all[p] for p in pos]
            fig.add_trace(go.Scatter(
                name=f"{m_col} (stem)",
                legendgroup=f"marker_{m_col}",
                yaxis=anchor_axis,
                **group_kw,
                **stem_kw,
            ))

    title = _suptitle_text(suptitle, f"Variables by Dataset ({agg_name})")
    legend_names = ([d.title_format for d in active_ds]
                    + (y_list if show_vars else []) + markers_list)
    fig.update_layout(**_base_layout(
        darkmode, title, figsize,
        barmode='group',
        xaxis=dict(domain=[0, x_domain_end], title=xlabel or "Dataset"),
        margin=dict(r=50 + (extras_count * 80)),
        legend=dict(orientation="h"),
        legend_rows=_legend_rows(legend_names, figsize[0] * 100 if figsize else None),
        scattermode='group'
    ))

    return _show_or_return(fig, return_axes)

def unibox_datasets_as_x(list_of_datasets, y, boxmode='group', points='outliers', notched=False,
                         variable_formats=None,
                         suptitle=None, darkmode=False, figsize=(12, 8), axis_limits=None, return_axes=False,
                         subplot_queries=None, xlabel=None):
    """
    Creates a single grouped box plot where the X-axis is the Dataset name,
    and the boxes are the different Y-variables, each scaled to their own Y-axis.

    Each Y-variable is colored from the default palette unless a per-variable
    ``variable_formats`` override supplies a ``color`` (and/or ``alpha``); the
    override color also drives that variable's Y-axis title/tick color.

    ``subplot_queries`` (a list of query strings or None) splits the x-axis
    into one group of datasets per entry, each narrowed by its query, as in
    ``unibar_datasets_as_x``.
    """
    active_ds = [d for d in list_of_datasets if d.select]
    if not active_ds:
        print("No datasets selected.")
        return None

    y_list = y if isinstance(y, list) else [y]
    axis_limits = axis_limits or {}
    variable_formats = variable_formats or {}
    color_cycle = px.colors.qualitative.Plotly

    queries = list(subplot_queries) if subplot_queries else [None]
    rows = _PanelRows()

    fig = go.Figure()

    extras_count = max(0, len(y_list) - 2)
    width_per_axis = _yaxis_slot_fraction(
        0.08, (figsize[0] * 100 if figsize else 1200) - 80
              - (50 + extras_count * 80))
    required_space = extras_count * width_per_axis
    x_domain_end = max(0.5, 1.0 - required_space)

    for idx_y, yi in enumerate(y_list):
        var_fmt = variable_formats.get(yi, {})
        var_color = var_fmt.get('color') or color_cycle[idx_y % len(color_cycle)]
        var_alpha = var_fmt.get('alpha')

        all_y_data = []
        all_x_labels, all_groups = [], []

        for query in queries:
            for ds in active_ds:
                df = rows.frame(ds, [yi], query)
                if df is None or yi not in df.columns:
                    continue
                valid_data = df[yi].dropna()
                if not valid_data.empty:
                    all_y_data.extend(valid_data.values)
                    label = f"{ds.index}: {ds.title}"
                    all_x_labels.extend([label] * len(valid_data))
                    all_groups.extend([_query_label(query)] * len(valid_data))

        if not all_y_data:
            continue

        y_axis_name = "y" if idx_y == 0 else f"y{idx_y + 1}"

        box_kwargs = dict(
            name=yi,
            # Two category levels when grouped by query.
            x=[all_groups, all_x_labels] if subplot_queries else all_x_labels,
            y=all_y_data,
            yaxis=y_axis_name,
            offsetgroup=str(idx_y),
            marker_color=var_color,
            boxpoints=points,
            notched=notched,
        )
        if var_alpha is not None:
            box_kwargs['opacity'] = var_alpha
        fig.add_trace(go.Box(**box_kwargs))

        axis_layout = dict(
            title=yi,
            title_font=dict(color=var_color),
            tickfont=dict(color=var_color),
            showgrid=(idx_y == 0) 
        )

        if yi in axis_limits:
            axis_layout['range'] = axis_limits[yi]

        if idx_y == 0:
            fig.update_layout(yaxis=axis_layout)
        elif idx_y == 1:
            axis_layout.update(dict(overlaying='y', side='right', anchor='x'))
            fig.update_layout(yaxis2=axis_layout)
        else:
            pos = x_domain_end + ((idx_y - 1) * width_per_axis)
            axis_layout.update(dict(overlaying='y', side='right', anchor='free', position=pos))
            fig.update_layout({f"yaxis{idx_y + 1}": axis_layout})

    rows.check()
    fig.update_layout(**_base_layout(
        darkmode, _suptitle_text(suptitle, "Variables by Dataset"), figsize,
        boxmode=boxmode,
        xaxis=dict(domain=[0, x_domain_end], title=xlabel or "Dataset"),
        margin=dict(r=50 + (extras_count * 80)),
        legend=dict(orientation="h"),
    ))

    return _show_or_return(fig, return_axes)


# -----------------------------------------------------------------------------
# Multi-Y-Axis Scatter/Line Plot
# -----------------------------------------------------------------------------
def uniplot_ymultaxis(list_of_datasets, x, y,
                        variable_formats=None, display_parms=None,
                        suptitle=None, xlabel=None,
                        darkmode=False, figsize=(12, 8),
                        x_lim=None, axis_limits=None,
                        legend='right', legend_group_by='sets', style_by=None,
                        color_cycle=None, marker_cycle=None,
                        return_axes=False, marker_interval=None):
    """
    Single-plot, multi-Y-axis scatter/line chart.

    All selected datasets are overlaid on the same x-axis. Each y variable
    in `y` gets its own y-axis (left for the first, right for the second,
    further right for the third+). One trace per (dataset × variable).

    Formatting precedence (per attribute):
        variable_formats[var][attr]   →   if set, use this
        dataset.<attr>                →   otherwise, fall back to dataset

    This is intentionally per-attribute, so you can do things like
    "set linestyle on the variable, but let color come from the dataset",
    or vice versa.

    Parameters
    ----------
    list_of_datasets : list[Dataset]
    x : str
        X-column name (shared across all traces).
    y : str | list[str]
        One or more y-column names. Each gets its own y-axis.
    variable_formats : dict[str, dict] | None
        Per-variable overrides, e.g.
            {'Temp': {'linestyle': '--'}, 'Pressure': {'color': 'blue'}}
        Recognized keys: color, marker, linestyle, markersize, linewidth, alpha,
        marker_interval.
    display_parms : list[str] | None
        Extra columns to surface in the hover tooltip.
    axis_limits : dict[str, tuple] | None
        Per-column (min, max) limits. Applies to x and to any y axis.
    legend : 'right' | 'above' | 'off'
    style_by : str | list[str] | None
        Auto-differentiate the y variables by cycling one or more attributes:
        'color', 'marker', 'linestyle', or a combination ('color+marker',
        ['marker', 'linestyle'], ...). Attributes set in ``variable_formats``
        still win per-variable; auto colors also tint that variable's axis.
    marker_interval
        Show only some markers on every trace (see ``_check_marker_interval``);
        overrides the variable's and the dataset's ``marker_interval``.
    """
    marker_interval = _check_marker_interval(marker_interval)
    variable_formats = variable_formats or {}
    axis_limits = axis_limits or {}

    active = _in_draw_order(d for d in list_of_datasets if d.select)
    if not active:
        print("No datasets selected.")
        return None

    y_list = y if isinstance(y, list) else [y]
    if not y_list:
        raise ValueError("At least one y variable is required.")

    variable_formats = _style_by_formats(y_list, style_by, variable_formats,
                                         color_cycle=color_cycle,
                                         marker_cycle=marker_cycle)

    # Domain math: extra y-axes (3+) live to the right of the plot. The slot
    # each one gets is a fraction of the plot area, floored at _YAXIS_SLOT_PX so
    # a narrow figure can't crush the axes into each other.
    extras = max(0, len(y_list) - 2)
    ymult_right_margin = max(80, 60 + extras * 70)
    width_per_axis = _yaxis_slot_fraction(
        0.06, (figsize[0] * 100 if figsize else 1200) - 80 - ymult_right_margin)
    x_domain_end = max(0.5, 1.0 - extras * width_per_axis)

    # Axis label colors: only apply when explicitly set in variable_formats.
    axis_label_colors = {yi: variable_formats.get(yi, {}).get('color') for yi in y_list}

    fig = go.Figure()

    for ds in active:
        base_cols = ds.columns
        if x not in base_cols:
            continue

        ds_hover = display_parms if display_parms is not None else getattr(ds, 'display_parms', [])
        valid_hover = [p for p in (ds_hover or []) if p in base_cols]
        ds_sig = getattr(ds, 'sig_figs', None)
        ds_dec = getattr(ds, 'decimals', None)
        num_fmt = _hover_fmt(ds_sig, '.4g', ds_dec)

        # Fetch only the columns this plot touches, then sort the narrow
        # frame — sorting the full set width dominated on wide frames.
        order_col = getattr(ds, 'order', None)
        order_in_cols = bool(order_col) and order_col != 'index' and order_col in base_cols
        needed = [x] + [yi for yi in y_list if yi in base_cols] + valid_hover
        if order_in_cols:
            needed.append(order_col)
        sorted_base_df = ds.cols(list(dict.fromkeys(needed)))
        if order_in_cols:
            sorted_base_df = sorted_base_df.sort_values(by=order_col)
        else:
            sorted_base_df = sorted_base_df.sort_index()

        for idx_y, yi in enumerate(y_list):
            if yi not in base_cols:
                continue

            fmt = _resolve_var_format(ds, yi, variable_formats)

            req_cols = list(dict.fromkeys([x, yi] + valid_hover))
            df = sorted_base_df[req_cols]

            parts = []
            if fmt['linestyle']:
                parts.append('lines')
            if _markers_on(fmt['marker'], fmt['markersize']):   # marker=None / markersize=0 turn them off
                parts.append('markers')
            mode = '+'.join(parts) if parts else 'none'

            ht = (f"<b>Set {ds.index}: {ds.title}</b><br>"
                  f"<b>{yi}</b><br>"
                  f"{x}: %{{x:{num_fmt}}}<br>"
                  f"{yi}: %{{y:{num_fmt}}}")
            customdata, hover_lines = build_hover_data(df, valid_hover,
                                                       ds_sig, ds_dec)
            ht += "".join(hover_lines)
            ht += "<extra></extra>"

            y_axis_name = "y" if idx_y == 0 else f"y{idx_y + 1}"

            # Markers carry ``alpha`` (or ``alpha_marker``) directly; the
            # line only goes translucent when ``alpha_line`` asks for it.
            m_alpha = fmt['alpha'] if fmt.get('alpha_marker') is None else fmt['alpha_marker']
            l_color = (fmt['color'] if fmt.get('alpha_line') is None
                       else _color_with_alpha(fmt['color'], fmt['alpha_line']))

            if fmt.get('fill', True):
                marker_kw = dict(
                    color=fmt['color'],
                    line=dict(width=fmt['edgewidth'], color=fmt['edge_color']),
                )
            else:
                # No fill: hollow marker whose outline takes the set color.
                marker_kw = dict(
                    color='rgba(0,0,0,0)',
                    line=dict(width=_hollow_edgewidth(fmt['edgewidth']), color=fmt['color']),
                )

            fig.add_trace(_scatter_cls(len(df))(
                x=df[x], y=df[yi],
                mode=mode,
                name=f"{ds.index}: {ds.title}" if legend_group_by == 'vars' else yi,
                yaxis=y_axis_name,
                legendgroup=f"var_{yi}" if legend_group_by == 'vars' else f"set_{ds.index}",
                legendrank=1000 if legend_group_by == 'vars' else 1000 + ds.index,
                legendgrouptitle_text=yi if legend_group_by == 'vars' else f"{ds.index}: {ds.title}",
                marker=dict(
                    size=fmt['markersize'],
                    symbol=get_plotly_marker(fmt['marker']),
                    opacity=m_alpha,
                    **marker_kw,
                ),
                line=dict(
                    width=fmt['linewidth'],
                    dash=get_plotly_linestyle(fmt['linestyle']) or 'solid',
                    color=l_color,
                ),
                customdata=customdata,
                hovertemplate=ht,
                **_marker_interval_kw(marker_interval if marker_interval is not None
                                      else fmt['marker_interval'], df[x], df[yi], mode),
            ))

    # Color axes only when explicitly set via variable_formats; otherwise use Plotly's default
    for idx_y, yi in enumerate(y_list):
        ax_color = axis_label_colors[yi]
        title_kw = dict(text=yi)
        if ax_color:
            title_kw['font'] = dict(color=ax_color)
        ax = dict(title=title_kw, showgrid=(idx_y == 0))
        if ax_color:
            ax['tickfont'] = dict(color=ax_color)
        if yi in axis_limits:
            ax['range'] = axis_limits[yi]

        if idx_y == 0:
            fig.update_layout(yaxis=ax)
        elif idx_y == 1:
            ax.update(dict(overlaying='y', side='right', anchor='x'))
            fig.update_layout(yaxis2=ax)
        else:
            pos = x_domain_end + (idx_y - 1) * width_per_axis
            ax.update(dict(overlaying='y', side='right', anchor='free', position=pos))
            fig.update_layout({f"yaxis{idx_y + 1}": ax})

    layout_extras = dict(
        showlegend=(legend != 'off'),
        xaxis=dict(domain=[0, x_domain_end], title=xlabel or x),
        # 60 is enough for a bare right edge, but the second y variable already
        # hangs an axis there (its labels need ~78px); under-reserving lets
        # Plotly's autoexpand take the difference out of the plot area.
        margin=dict(r=ymult_right_margin),
    )
    if x_lim:
        layout_extras['xaxis']['range'] = x_lim
    elif x in axis_limits:
        layout_extras['xaxis']['range'] = axis_limits[x]

    if legend == 'above':
        # vertical geometry filled in by _base_layout; keep the centered x.
        layout_extras['legend'] = dict(orientation='h', xanchor='center', x=0.5)

    fig.update_layout(**_base_layout(
        darkmode,
        _suptitle_text(suptitle, f"{', '.join(y_list)} vs {x}"),
        figsize,
        **layout_extras,
    ))

    return _show_or_return(fig, return_axes)

# ----------------------------------------------------------------------
# PNG text-chunk helpers (save_png embeds the plotting session in the image)
# ----------------------------------------------------------------------
_PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
_PNG_SESSION_KEYWORD = 'unichart-session'


def _png_chunks(data):
    """Yield ``(type, payload)`` for every chunk of PNG bytes ``data``."""
    if not data.startswith(_PNG_SIGNATURE):
        raise ValueError("not a PNG byte string")
    pos = len(_PNG_SIGNATURE)
    while pos + 8 <= len(data):
        length, = struct.unpack('>I', data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        yield ctype, data[pos + 8:pos + 8 + length]
        pos += 12 + length


def _png_chunk(ctype, payload):
    crc = zlib.crc32(ctype + payload) & 0xffffffff
    return struct.pack('>I', len(payload)) + ctype + payload + struct.pack('>I', crc)


def png_embed_text(data, keyword, text):
    """Return PNG bytes ``data`` with ``text`` stored under ``keyword`` as a
    compressed ``iTXt`` chunk (UTF-8) just before ``IEND``. An existing text
    chunk with the same keyword is replaced. Pixels are untouched, and every
    PNG reader ignores the chunk, so the image displays as before."""
    key = keyword.encode('latin-1')
    out = [_PNG_SIGNATURE]
    for ctype, payload in _png_chunks(data):
        if ctype in (b'iTXt', b'zTXt', b'tEXt') and payload.split(b'\x00', 1)[0] == key:
            continue
        if ctype == b'IEND':
            body = (key + b'\x00'            # keyword
                    + b'\x01\x00'            # compressed, method 0 (zlib)
                    + b'\x00' + b'\x00'      # language tag, translated keyword
                    + zlib.compress(text.encode('utf-8'), 9))
            out.append(_png_chunk(b'iTXt', body))
        out.append(_png_chunk(ctype, payload))
    return b''.join(out)


def png_read_text(data, keyword):
    """The text stored under ``keyword`` in PNG bytes ``data`` (``iTXt``,
    ``zTXt`` or ``tEXt`` chunk), or None if there is none."""
    key = keyword.encode('latin-1')
    for ctype, payload in _png_chunks(data):
        if ctype not in (b'iTXt', b'zTXt', b'tEXt'):
            continue
        k, _, rest = payload.partition(b'\x00')
        if k != key:
            continue
        if ctype == b'tEXt':
            return rest.decode('latin-1')
        if ctype == b'zTXt':
            return zlib.decompress(rest[1:]).decode('latin-1')
        compressed, rest = rest[0], rest[2:]
        _lang, _, rest = rest.partition(b'\x00')
        _translated, _, rest = rest.partition(b'\x00')
        if compressed:
            rest = zlib.decompress(rest)
        return rest.decode('utf-8')
    return None


def read_png_session(path):
    """The unichart session embedded in a PNG by :meth:`UnichartNotebook.save_png`,
    as a dict — the same structure as a ``save_session`` file plus a
    ``plot_call`` entry (method name and arguments). None if the PNG carries no
    session. Use :meth:`UnichartNotebook.load_session` on the PNG to actually
    restore and replot it; this is for inspecting what an image contains."""
    with open(path, 'rb') as fh:
        data = fh.read()
    text = png_read_text(data, _PNG_SESSION_KEYWORD)
    return json.loads(text) if text else None


# How much of a non-PNG file to look at when sniffing. json.dump writes keys in
# insertion order and _build_session sets 'unichart_session' first, so the marker
# is always in the opening bytes of a file this library wrote.
_SESSION_SNIFF_BYTES = 8192


def sniff_session(source):
    """``'png'``, ``'json'`` or None for a session file — by path or by bytes.

    The cheap "is this a session?" question, for callers dispatching a file the
    user handed over: the ``unichart`` command deciding between :meth:`load` and
    :meth:`load_session`, or the explorer's drop zone deciding between a data
    frame and a restore. Answers without parsing a possibly huge file: a PNG is
    identified by its signature and its text chunk, a JSON by the
    ``"unichart_session"`` marker in the opening bytes.

    That marker check is positional, so a session file whose keys have been
    re-ordered by hand sniffs as ``None`` — it then takes the ordinary data
    path, which is what happens today, rather than failing. Never raises:
    anything unreadable, half-typed or not a session is None.
    """
    try:
        if isinstance(source, (bytes, bytearray)):
            head = bytes(source[:_SESSION_SNIFF_BYTES])
            data = bytes(source)
        else:
            with open(source, 'rb') as fh:
                head = fh.read(_SESSION_SNIFF_BYTES)
            data = None
        if head.startswith(_PNG_SIGNATURE):
            if data is None:
                with open(source, 'rb') as fh:
                    data = fh.read()
            return 'png' if png_read_text(data, _PNG_SESSION_KEYWORD) else None
        return 'json' if b'"unichart_session"' in head else None
    except Exception:                                         # noqa: BLE001
        return None


# The body a suggested reader starts from, for a file type unichart has no
# reader for (see UnichartNotebook._no_reader_message and the explorer's drop
# zone). Whitespace-separated columns are the usual shape of the formats that
# end up here (.dat, .out, rig logs), and an explicit sep shows what to change
# when they're not. pandas' sep=None sniffing was tried and is worse: it splits
# runs of spaces into empty "Unnamed" columns.
_READER_STUB_BODY = "pd.read_csv(path, sep=r'\\s+')"


def _reader_name(suffix):
    """``read_dat`` for ``'.dat'`` — the name a suggested reader gets."""
    stem = re.sub(r'\W', '_', suffix.lstrip('.').lower())
    return f"read_{stem}" if stem else "read_file"


# ---------------------------------------------------------------------------
# Notebook settings as attributes (uc.figsize, uc.hspace, uc.legend_size, ...)
# ---------------------------------------------------------------------------
# Each is the same setting as its set_default_format / set_font_sizes /
# set_plot_style spelling and shares that method's check, so a bad value fails
# on the assignment instead of at the next plot. None puts one back to its
# built-in.

_DEFAULT_FIGSIZE = (12, 8)


def _check_figsize(val):
    """``val`` as a ``(width, height)`` tuple of positive numbers, or raise."""
    if (not isinstance(val, (tuple, list)) or len(val) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or v <= 0 for v in val)):
        raise ValueError(
            f"figsize must be a (width, height) tuple of positive "
            f"numbers, got {val!r}")
    return tuple(val)


def _check_plot_size(val):
    """``val`` as a ``(width, height)`` tuple in inches, either of which may
    be ``None`` (that dimension unpinned), or ``None`` when neither is."""
    if val is None:
        return None
    if not isinstance(val, (tuple, list)) or len(val) != 2:
        raise ValueError("plot_size must be a (width, height) tuple in "
                         f"inches, got {val!r}")
    for name, v in zip(('width', 'height'), val):
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"{name} must be numeric (inches), got {type(v).__name__}")
        if v <= 0:
            raise ValueError(f"{name} must be positive, got {v}")
    return None if val[0] is None and val[1] is None else tuple(val)


def _check_positive_int(name, val):
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def _check_bool(name, val):
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be bool, got {type(val).__name__}")
    return val


def _check_gap(name, val):
    """A ``title_gap`` / ``legend_gap``: a number of px, 0 or more."""
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise TypeError(f"{name} must be a number of px, got {type(val).__name__}")
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return val


def _font_size_value(name, value):
    """A font size the way ``set_font_sizes`` takes one: ``None`` (leave it),
    ``'reset'`` (clear it), a positive number, or a :data:`FONT_SIZE_MAP` name
    such as ``'large'``. Returns ``None``, ``'reset'`` or a float."""
    if value is None:
        return None
    if isinstance(value, str):
        if value.lower() == 'reset':
            return 'reset'
        resolved = FONT_SIZE_MAP.get(value.lower())
        if resolved is None:
            valid = ', '.join(sorted(FONT_SIZE_MAP))
            raise ValueError(f"{name}: unknown size name '{value}'. Valid names: {valid}")
        value = resolved
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric or a size name, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    if value > 72:
        warnings.warn(f"{name}={value} is unusually large for a font size.")
    return float(value)


def _plot_default_attr(key, check, doc):
    """A notebook attribute over ``_plot_defaults[key]``, the store that
    ``set_default_format`` writes, so sessions save it and
    ``reset_format('defaults')`` clears it. ``check(key, value)`` raises on a
    bad value before anything changes; ``None`` clears the setting."""
    def fget(self):
        return self._plot_defaults.get(key)

    def fset(self, value):
        if value is not None:
            check(key, value)
        self._plot_defaults[key] = value

    return property(fget, fset, doc=doc)


def _font_size_attr(key, arg):
    """A notebook attribute for one font size: the same setting as
    ``set_font_sizes(arg=)``, and what ``get_font_sizes`` reports."""
    def fget(self):
        return self._font_sizes.get(key)

    def fset(self, value):
        value = _font_size_value(key, value)
        self._font_sizes[key] = None if value == 'reset' else value

    return property(fget, fset, doc=(
        f"Font size of the {arg.replace('_', ' ')} text, the same setting as "
        f"``set_font_sizes({arg}=)``: a size in px, or a name such as "
        "``'large'``. ``None`` (or ``'reset'``) goes back to the plot style's "
        "own size."))


# ---------------------------------------------------------------------------
# Method defaults: plot_defaults(), bar_defaults(), ...
# ---------------------------------------------------------------------------
# A method decorated with _uses_method_defaults gets a <name>_defaults sister,
# built by _method_defaults_setter, that stores arguments for it in
# self._method_defaults[name]. A later call fills whatever it leaves out from
# there.

# Set while such a method runs, so the ones it calls in turn (plot(by='ymult')
# hands off to plot_ymult) take only what they are passed instead of adding
# their own stored defaults. load_session sets it too, to replay a recorded
# call as it ran: the record already holds the defaults that call used.
_IN_DEFAULTED_CALL = contextvars.ContextVar('unichart_in_defaulted_call',
                                            default=False)

# Arguments a call resolves together. A call that passes one of a group takes
# none of the group's stored defaults: a one-off nrows= mustn't pull in a stored
# ncols= (the way _resolve_grid pairs the set_default_format ones), and
# decimals= mustn't meet a stored sig_figs=, which the method would refuse.
_LINKED_ARGS = (('ncols', 'nrows'), ('sig_figs', 'decimals'), ('alpha', 'opacity'))

# The linked groups that are two spellings of one setting: storing one drops
# the other, and storing both in one call is refused.
_ALTERNATIVE_ARGS = (('sig_figs', 'decimals'), ('alpha', 'opacity'))

_METHOD_DEFAULTS_DOC = """\
Set defaults for ``{name}``'s arguments, used when a call leaves them out.

Takes every argument :meth:`{name}` takes, positionally too, and stores it
for later calls; calls add up, each changing only what it passes. A
``{name}`` call fills each argument it leaves out from here, while one it
passes wins for that call. A passed ``None`` skips only what is stored here:
the notebook-wide default, if set, still applies, else the built-in. To get
the built-in for one call, pass its value. A stored value reaches
``{name}`` as if typed into the call, so it outranks the notebook-wide
defaults (``set_default_format``, ``uc.figsize``, ``uc.ncols``, ...) and the
remembered ``last_x`` / ``last_y``, which still fill whatever is left.

{details}

Parameters
----------
reset : bool
    Drop every stored ``{name}`` default first. To drop just one, pass it as
    ``'reset'`` or as ``{name}``'s own default (``None`` for most);
    ``reset_format('defaults')`` drops every method's.

Called with no arguments, returns the stored defaults as a dict. Sessions
keep them, leaving out (with a warning) any value with no JSON form, such as
a function.

Example::

    uc.{name}_defaults({example})
    uc.{name}_defaults()               # what is stored, as a dict
    uc.{name}_defaults(reset=True)     # back to the built-ins
"""


@contextlib.contextmanager
def _no_method_defaults():
    """Run the block with stored method defaults switched off."""
    token = _IN_DEFAULTED_CALL.set(True)
    try:
        yield
    finally:
        _IN_DEFAULTED_CALL.reset(token)


def _is_signature_default(value, prm):
    """Whether ``value`` is the default of signature parameter ``prm``. An
    array or Series never is, nor is a value whose ``==`` gives no plain
    answer."""
    if prm.default is prm.empty:
        return False
    try:
        return value is prm.default or (
            not isinstance(value, (np.ndarray, pd.Series))
            and bool(value == prm.default))
    except (TypeError, ValueError):
        return False


def _call_args(sig, args, kwargs):
    """The arguments a call to ``sig`` passes, by name, with ``self`` left out
    and the entries of a ``**kwargs`` parameter flattened in. Raises TypeError
    for a call ``sig`` refuses."""
    passed = {}
    for name, value in sig.bind_partial(*args, **kwargs).arguments.items():
        if sig.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
            passed.update(value)
        elif name != 'self':
            passed[name] = value
    return passed


def _uses_method_defaults(func):
    """Decorator for a public method with a ``<name>_defaults`` sister: every
    argument a call leaves out is filled from the ones stored there. One the
    call passes, positionally or as ``None``, is the user's and wins."""
    name = func.__name__
    sig = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        if _IN_DEFAULTED_CALL.get():
            return func(self, *args, **kwargs)
        stored = self._method_defaults.get(name)
        if stored:
            try:
                passed = _call_args(sig, (self, *args), kwargs)
            except TypeError:
                passed = None         # a call the method refuses: let it say so
            if passed is not None:
                skip = set(passed).union(
                    *(g for g in _LINKED_ARGS if not passed.keys().isdisjoint(g)))
                # Copies, so a method that edits a list argument in place
                # can't change the stored default.
                kwargs = {**{k: copy.deepcopy(v) for k, v in stored.items()
                             if k not in skip}, **kwargs}
        with _no_method_defaults():
            return func(self, *args, **kwargs)

    wrapper._takes_method_defaults = True
    return wrapper


# Arguments a ``<method>_defaults`` stores in a form of their own: a
# (start, N) marker_interval would come back from a session's JSON as two point
# numbers, so it is kept as the slice string _check_marker_interval gives; a
# Dataset or slice in subplot_sets has no JSON form, so it is kept as an index
# or range shorthand; subplot_scales keeps its (lo, hi) pairs as lists.
_STORED_ARG_FORMS = {'marker_interval': _check_marker_interval,
                     'subplot_sets': _check_subplot_sets,
                     'subplot_queries': _check_subplot_queries,
                     'subplot_scales': _check_subplot_scales}


def _stored_arg(key, value):
    """``value`` as ``<method>_defaults`` stores it for argument ``key``."""
    form = _STORED_ARG_FORMS.get(key)
    if form is None:
        return value
    try:
        return form(value)
    except (TypeError, ValueError):
        return value                  # the method says what is wrong when it runs


def _method_defaults_setter(method, example, note=''):
    """Build ``<name>_defaults`` for a method decorated with
    :func:`_uses_method_defaults`. It takes the method's own arguments and
    stores them in ``self._method_defaults[name]``. Its signature is the
    method's plus ``reset``, so help() and tab completion offer the same
    arguments. ``example`` (sample arguments) and ``note`` (a sentence about
    this method, reflowed with the rest) go into its docstring."""
    name = method.__name__
    sig = inspect.signature(method)
    params = sig.parameters
    if not getattr(method, '_takes_method_defaults', False):
        raise TypeError(f"{name}_defaults needs {name} decorated with "
                        "@_uses_method_defaults, or nothing reads what it stores")
    if 'reset' in params or any(p.kind is p.VAR_POSITIONAL for p in params.values()):
        raise TypeError(f"{name}_defaults can't mirror {name}{sig}: its own reset= "
                        "would clash, and *args can't be stored")

    def clears(key, value):
        # 'reset', or the method's own default, drops a stored value.
        return ((isinstance(value, str) and value == 'reset')
                or (key in params and _is_signature_default(value, params[key])))

    def setter(self, *args, reset=False, **kwargs):
        try:
            given = _call_args(sig, (self, *args), kwargs)
        except TypeError as exc:
            raise TypeError(f"{name}_defaults(): {exc}") from None
        if not given and not reset:
            return copy.deepcopy(self._method_defaults.get(name, {}))
        for group in _ALTERNATIVE_ARGS:
            both = [k for k in group if k in given and not clears(k, given[k])]
            if len(both) > 1:
                raise ValueError(f"Pass either {' or '.join(both)}, not both.")
        store = {} if reset else dict(self._method_defaults.get(name, {}))
        for key, value in given.items():
            store.pop(key, None)
            if clears(key, value):
                continue
            for group in _ALTERNATIVE_ARGS:
                if key in group:
                    for other in group:
                        store.pop(other, None)
            store[key] = copy.deepcopy(_stored_arg(key, value))
        if store:
            self._method_defaults[name] = store
        else:
            self._method_defaults.pop(name, None)

    details = []
    for group in _LINKED_ARGS:
        if all(a in params for a in group):
            a, b = (f"``{g}``" for g in group)
            skips = "a call that passes one skips the other's stored value."
            if group in _ALTERNATIVE_ARGS:
                details.append(f"{a} and {b} are alternatives: storing one "
                               f"drops the other, and {skips}")
            else:
                details.append(f"{a} and {b} go together: {skips}")
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        details.append(f"Names beyond ``{name}``'s own are passed on through "
                       "its ``**kwargs``.")
    if note:
        details.append(note)
    details.append(f"Values are checked when ``{name}`` runs, not here.")

    shown = list(params.values())
    at = next((i for i, p in enumerate(shown) if p.kind is p.VAR_KEYWORD), len(shown))
    shown.insert(at, inspect.Parameter('reset', inspect.Parameter.KEYWORD_ONLY,
                                       default=False))
    setter.__signature__ = sig.replace(parameters=shown)
    setter.__name__ = f'{name}_defaults'
    setter.__qualname__ = f'{method.__qualname__}_defaults'
    setter.__doc__ = _METHOD_DEFAULTS_DOC.format(
        name=name, example=example, details=textwrap.fill(' '.join(details), 76))
    setter._defaults_for = name
    return setter


# ---------------------------------------------------------------------------
# What every plot method checks before drawing
# ---------------------------------------------------------------------------
# The ``by`` layouts each plot method draws. 'datasets' is an alias of 'sets'.
_BY_LAYOUTS = {
    'plot': ('vars', 'sets', 'datasets', 'ymult', 'marginal'),
    'plot_marginal': ('vars', 'sets', 'datasets'),
    'bar': ('vars', 'sets', 'datasets', 'dataset_x'),
    'box': ('vars', 'sets', 'datasets', 'dataset_x'),
    'histogram': ('vars', 'sets', 'datasets'),
    'contour': ('vars', 'sets', 'datasets'),
    'polar': ('vars', 'sets', 'datasets'),
}


def _check_by(method, by):
    """Raise ValueError unless ``by`` is a layout plot method ``method`` draws."""
    if by not in _BY_LAYOUTS[method]:
        raise ValueError(f"by must be one of {_BY_LAYOUTS[method]}, got {by!r}")


def _plot_kwargs(by):
    """Names ``plot``'s ``**kwargs`` reaches under layout ``by``."""
    if by == 'ymult':
        return {'style_by', 'legend_group_by', 'marker_interval'}
    if by == 'marginal':
        return (set(inspect.signature(UnichartNotebook.plot_marginal).parameters)
                | set(inspect.signature(unimarginal).parameters)) - {'self', 'kwargs'}
    if by in ('sets', 'datasets'):
        return {'marker_interval'}
    return set(inspect.signature(uniplot).parameters)


def _single_column(method, name, value):
    """``value`` as the one column ``method`` takes for ``name``: a one-item
    list is unwrapped, a longer one raises ValueError."""
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError(f"{method} takes a single {name} column, got {value!r}")
        return value[0]
    return value


def _warn_caller(message):
    """Warn (UserWarning) at the line outside this module that led here,
    however many wrappers and hand-offs (``plot(by='ymult')``) are between:
    only warnings aimed at ``__main__`` are sure to show."""
    # Not __file__, which differs from it in a PyInstaller build.
    here = _warn_caller.__code__.co_filename
    level, frame = 2, sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename == here:
        level, frame = level + 1, frame.f_back
    warnings.warn(message, UserWarning, stacklevel=level)


class _CopyButtonFigure(go.Figure):
    """A ``go.Figure`` that shows unichart's '⧉ copy' button above itself
    whenever it is displayed: as a cell's result, through ``display(fig)``, or
    through ``fig.show()``.

    ``_finalize`` gives a figure this class while copy buttons are on, rather
    than displaying the button itself. A button displayed while plotting
    appeared whether or not its figure did, so a cell that plotted several
    times, or assigned a plot without showing it, stacked stray buttons above
    whichever plot did show — and a figure shown again later
    (``uc.last_fig``) got none. In every other way this is a ``go.Figure``.
    """

    def _ipython_display_(self):
        UnichartNotebook._display_copy_button()
        super()._ipython_display_()

    def show(self, *args, **kwargs):
        UnichartNotebook._display_copy_button()
        return super().show(*args, **kwargs)


class UnichartNotebook:
    """Interactive multi-dataset plotting environment for notebooks.

    A notebook holds any number of datasets (``uc.sets``, each a :class:`Dataset`)
    backed by a single shared DataFrame, and turns them into Plotly figures with a
    concise, stateful API. The typical workflow is:

        1. Load data          -> ``load_df`` / ``load`` / ``load_clipboard``
        2. Select what to show -> ``select`` / ``omit`` / ``query``
        3. Plot                -> ``plot`` / ``plot_ymult``
        4. Style               -> ``color`` / ``marker`` / ``var_format`` /
                                  ``set_default_format``
        5. Analyze             -> ``delta`` / ``table`` / ``combine_sets``

    Plot calls remember their last arguments (``last_x``, ``last_y``, ...), so
    follow-up styling and analysis calls can be made without re-specifying them.
    Call ``uc.help()`` for a categorized method listing, or ``uc.help('name')``
    for the full documentation of a single method.
    """

    def __init__(self):
        self.sets = []
        self._combined_df = pd.DataFrame({_SET_ID_COL: pd.Series(dtype='int64')})
        self._next_set_id = 0
        # Per-set row-position cache for the combined frame; see _set_positions.
        self._set_row_pos = {}
        # Column-ownership reconciliation state; see _reconcile_columns.
        self._cols_snapshot = self._combined_df.columns
        self._known_cols = set(self._combined_df.columns)
        # Readers added with register_reader, by lowercase extension. Per
        # notebook on purpose: _FILE_READERS is class-level, so writing there
        # would leak one notebook's reader into every other in the kernel.
        self._custom_readers = {}
        # Equations applied to every set loaded from now on, {column: function};
        # see add_equations(default=True).
        self._default_equations = {}

        # State Memory
        self.last_x = None
        self.last_y = None
        # The last plotting call (method + resolved arguments), so save_png
        # can embed everything needed to remake the figure. See _record_plot_call.
        self._last_plot_call = None
        self.last_format = 'stack'
        self.last_ymult_format = 'color'
        self.darkmode = False
        self.last_fig = None

        # When True, plotting methods return a flat inline PNG instead of an
        # interactive Plotly figure. Interactive figures embed plotly.js in the
        # notebook (large files, esp. with many plots); static PNGs keep size
        # down. last_fig still caches the real figure, so save_png/re-styling
        # keep working. Toggle via set_static_images. static_scale = PNG
        # resolution multiplier. Requires 'kaleido' (falls back to interactive).
        self.static_images = False
        self.static_scale = 2

        # When True (default), every interactive plot gets a small '⧉ copy'
        # button displayed above it that copies the rendered plot to the
        # clipboard as a PNG (in-browser, no kaleido). Static-image mode
        # skips the button: flat PNGs already support the browser's native
        # right-click → Copy Image. Toggle via set_copy_buttons.
        self.copy_buttons = True

        # When True, loaded float64 columns are stored as float32, halving the
        # memory a large load takes. Toggle via set_float32; see float32.
        self._float32 = False

        self.suptitle = None
        # Optional text box pinned to the bottom of the figure (caption/footnote).
        # Like suptitle: set per-call via footer= or persist as this attribute.
        # None = current behavior (no footer, no extra bottom margin reserved).
        self.footer = None

        # Default figure size (width, height) in inches, used by the plot methods
        # whenever a call doesn't pass figsize=. Change via uc.figsize or
        # set_default_format; it is a checked property over _figsize.
        # Distinct from set_plot_size, which pins the inner plot area; figsize
        # sets the overall figure dimensions.
        self.figsize = _DEFAULT_FIGSIZE

        # Persistent per-call plotting defaults, set via set_default_format.
        # None = unset, so the relevant plot method falls back to its own built-in
        # (resolved through _apply_default). An explicit per-call argument always
        # wins over the stored default. Cleared by set_default_format(reset=True).
        # hspace, vspace, title_gap, legend_gap, ncols, nrows, legend_scroll and
        # suppress_legends are also attributes (uc.ncols = 2), properties over this dict.
        self._plot_defaults = {
            'legend': None, 'suppress_legends': None, 'legend_scroll': None,
            'ncols': None, 'nrows': None, 'hspace': None, 'vspace': None,
            'title_gap': None, 'legend_gap': None, 'barmode': None, 'agg': None, 'histfunc': None,
            'histnorm': None, 'alpha': None, 'boxmode': None, 'points': None,
        }

        # Per-method argument defaults, {method: {arg: value}}, set via the
        # <method>_defaults sisters (plot_defaults, bar_defaults, ...). They
        # fill the arguments a call leaves out, so they outrank _plot_defaults
        # and the other notebook-wide settings. See _uses_method_defaults;
        # cleared by reset_format('defaults').
        self._method_defaults = {}

        # Plot Decorations
        self.plot_title = None
        self.x_label = None
        self.y_label = None
        
        self.display_parms = []
        self.axis_limits = {} 
        self.axis_units = {}   # unit(): {parameter: unit}
        self.lines = {}
        self.highlights = {}
        self._custom_legend = {}   # legend_entry(): {name: style}

        self.parm_description_dict = {}

        # Per-variable formatting overrides (used by plot_ymult / uniplot_ymultaxis).
        # Shape: {variable_name: {attr: value}} where attr ∈ _VAR_FORMAT_KEYS.
        self.variable_formats = {}

        # User-customizable color map: the ordered list of colors assigned to
        # datasets by index, mirroring marker_map for markers. Replace it with
        # your own list (e.g. uc.color_map = ['#FF0000', '#00FF00', ...]) to
        # choose the colors new/reset datasets and integer color() lookups use.
        # Integer indexing cycles, so uc.color_map[3] works on a 2-color map.
        self.color_map = px.colors.qualitative.Plotly

        # User-customizable marker map: the ordered list of marker symbols
        # assigned to datasets by index (the marker analogue of color_map).
        # Replace it with your own list (e.g. uc.marker_map = ['o', 's', '^'])
        # to choose the markers new/reset datasets and integer marker() lookups
        # use. Integer indexing cycles, so uc.marker_map[3] works on a 2-marker map.
        self.marker_map = list(MARKER_MAP_MPL_TO_PLOTLY.keys())

        # Per-dataset style defaults (marker/markersize/linestyle/linewidth/
        # edgewidth/edge_color/alpha/fill) applied to datasets as they're loaded.
        # Change via set_default_format to restyle *future* loaded datasets; color
        # stays controlled by color_map. Marker defaults to per-index (marker_map)
        # but set_default_format can pin it to a symbol or disable it (None).
        self.default_format = dict(_DATASET_FORMAT_DEFAULTS)

        # Overall look of the figures: 'matplotlib' (default) or 'plotly'.
        # Orthogonal to darkmode — each style has a light and a dark variant.
        # Installs plot_style, the style's color_map / default_format entries and
        # its font-size fallbacks (_style_font_defaults), so it must run *after*
        # color_map and default_format exist. Change via set_plot_style.
        self._apply_style_defaults(DEFAULT_PLOT_STYLE)

        # Optional fixed plot-area size (inches, w/h, either may be None) so plots
        # stay the same size — and shape — regardless of suptitle/legend/margins
        # or how many subplots the call produces. Set via uc.plot_size or
        # set_plot_size; applied in _finalize, which works in px through
        # _plot_size_px. None = size driven by figsize. plot_size_per_subplot
        # decides whether the pinned size is one panel (default) or the whole
        # subplot grid.
        self.plot_size = None
        self.plot_size_per_subplot = True

        # Sticky gridline formatting set via uc.grid(). Shape:
        # {'x'|'y': {'major'|'minor': {'visible'|'color'|'width'|'dash': value}}}.
        # Empty inner dicts = leave the plot style's grid alone. Applied to every
        # figure in _finalize (see _apply_grid); cleared by uc.grid(reset=True)
        # or reset_format('grid').
        self.grid_format = self._empty_grid_format()

        # Sticky watermark image set via uc.watermark(). Shape:
        # {'source': <data URI or URL>, 'source_repr': <as typed>, 'opacity':,
        # 'position':, 'size': (w, h), 'layer':, 'sizing':}. Empty = no
        # watermark; any key absent falls back to _WATERMARK_DEFAULTS. Applied
        # to every figure in _finalize (see _apply_watermark); cleared by
        # uc.watermark(reset=True) or reset_format('watermark').
        self.watermark_format = {}

        # Font sizes set by the user, behind the suptitle_size, legend_size, ...
        # properties (and set_font_sizes). A missing key is None: the plot
        # style's own size.
        self._font_sizes = {}

        print("UniChart Notebook Environment Initialized.")

    # ------------------------------------------------------------------
    # Backwards compatibility
    # ------------------------------------------------------------------
    @property
    def uset(self):
        return self.sets

    @uset.setter
    def uset(self, value):
        self.sets = value

    # ------------------------------------------------------------------
    # Data Management
    # ------------------------------------------------------------------
    def _set_positions(self, set_id):
        """Cached integer row positions of a set within the combined frame.

        Valid because row identity only changes through _register_sets /
        _replace_set_rows / clear_data, which all reset the cache; column
        writes leave row positions untouched.
        """
        pos = self._set_row_pos.get(set_id)
        if pos is None:
            ids = self._combined_df[_SET_ID_COL].to_numpy()
            pos = np.flatnonzero(ids == set_id)
            self._set_row_pos[set_id] = pos
        return pos

    def _reconcile_columns(self):
        """Sync per-set column ownership with the combined frame's columns.

        Cheap fast path: pandas replaces the columns Index object whenever a
        column is added, removed, or renamed, so an identity check catches any
        untracked column-set change (e.g. a direct ``uc.df['NEW'] = ...``).
        Brand-new columns are claimed by the sets that actually hold data in
        them; removed columns are forgotten everywhere. The one thing this
        cannot see is an in-place *value* write into an existing column
        (``uc.df.loc[...] = ...``) — the API write paths track those
        themselves, and ``refresh_own_columns(rescan=True)`` heals after
        direct surgery.
        """
        cdf = self._combined_df
        if cdf.columns is self._cols_snapshot:
            return
        current = set(cdf.columns)
        added = current - self._known_cols
        removed = self._known_cols - current
        added.discard(_SET_ID_COL)
        if removed:
            for ds in self.sets:
                ds._own_cols -= removed
        for col in added:
            col_vals = cdf[col]
            if isinstance(col_vals, pd.DataFrame):   # duplicated label
                notna = col_vals.notna().any(axis=1).to_numpy()
            else:
                notna = col_vals.notna().to_numpy()
            for ds in self.sets:
                if notna[self._set_positions(ds._set_id)].any():
                    ds._own_cols.add(col)
        self._cols_snapshot = cdf.columns
        self._known_cols = current

    def _snapshot_columns(self):
        """Mark the combined frame's current columns as reconciled."""
        self._cols_snapshot = self._combined_df.columns
        self._known_cols = set(self._combined_df.columns)

    def refresh_own_columns(self, rescan=False):
        """Re-sync per-set column ownership with the combined frame.

        Ownership normally maintains itself: loading, ``ds['col'] = ...``,
        ``add_column``, ``set_column`` and df replacement all track it, and
        columns added/removed/renamed directly on ``uc.df`` are reconciled
        automatically from the data. The one blind spot is filling values
        *in place* into existing columns of the live frame (e.g.
        ``uc.df.loc[rows, 'COL'] = ...``) for a set that didn't own that
        column. Call with ``rescan=True`` after that kind of surgery: every
        column holding any data in a set's rows is claimed by that set.
        Rescan only ever adds ownership, it never revokes it.
        """
        self._reconcile_columns()
        if not rescan:
            return
        cdf = self._combined_df
        all_cols = list(cdf.columns)
        for ds in self.sets:
            pos = self._set_positions(ds._set_id)
            missing_pos = [i for i, c in enumerate(all_cols)
                           if c != _SET_ID_COL and c not in ds._own_cols]
            if not len(pos) or not missing_pos:
                continue
            sub = cdf.iloc[pos, missing_pos]
            has_data = sub.notna().any().to_numpy()
            ds._own_cols.update(np.asarray(sub.columns)[has_data].tolist())

    def _register_set(self, df, title):
        """Append a new set to the combined frame and create the façade Dataset.

        Outer-concats so missing columns are NaN-filled in either direction.
        Returns the new Dataset.
        """
        return self._register_sets([(df, title)])[0]

    def _register_sets(self, frames_and_titles):
        """Append several new sets with a single combined-frame rebuild.

        Each (df, title) pair becomes one Dataset. Concatenating once keeps a
        multi-set load O(total rows); registering one set at a time re-copies
        the whole accumulated frame per set.
        """
        if not frames_and_titles:
            return []

        # Settle any untracked column changes against the *current* frame
        # before the rebuild makes them indistinguishable from the new sets'.
        self._reconcile_columns()

        # A pure append preserves existing rows' labels and positions whenever
        # the current index is already a clean 0..n-1 range (every internal
        # rebuild path guarantees this; only direct index surgery on uc.df can
        # break it). In that case existing query masks stay exact — new rows
        # belong to the new, query-less sets and _masked_positions reindexes
        # masks over the longer index with fill_value=False — so the O(sets ×
        # frame width) query re-evaluation below can be skipped.
        idx = self._combined_df.index
        labels_preserved = (isinstance(idx, pd.RangeIndex)
                            and idx.start == 0 and idx.step == 1)

        tagged_frames, metas = [], []
        for df, title in frames_and_titles:
            if _SET_ID_COL in df.columns:
                df = df.drop(columns=_SET_ID_COL)
            if self._float32:
                df, _ = _to_float32(df)
            set_id = self._next_set_id
            self._next_set_id += 1
            # Shallow unless fragmented: adding the id column leaves ``df`` as
            # it was, and the concat below copies the rows anyway, so a deep
            # copy is one more copy of every set held at the peak of a load.
            # But a frame read_csv returns is one block per column, and
            # stacking those is slower and hungrier than copying it into
            # consolidated blocks first.
            tagged = _consolidated(df.copy(deep=False))
            tagged[_SET_ID_COL] = set_id
            tagged_frames.append(tagged)
            metas.append((set_id, title, set(df.columns)))

        frames = (tagged_frames if self._combined_df.empty
                  else [self._combined_df, *tagged_frames])
        if len(frames) == 1:
            self._combined_df = frames[0].reset_index(drop=True)
        else:
            # Row-stacking sets that introduce disjoint columns leaves the result
            # with one block per column (a 122-col frame ends up 122 blocks). The
            # concat itself is silent, but the fragmented frame is slow for column
            # access and trips a "DataFrame is highly fragmented" PerformanceWarning
            # on the next per-column write (e.g. ds['x']=..., set_column).
            # _consolidated() is that deliberate defragmentation — done only
            # when the stack actually fragmented, since it is a second copy of
            # the whole frame held alongside the first.
            self._combined_df = _consolidated(pd.concat(
                frames, ignore_index=True, sort=False))
        self._set_row_pos = {}
        self._snapshot_columns()

        created = []
        for set_id, title, own_cols in metas:
            ds = Dataset(self, set_id, index=len(self.sets), title=title,
                         own_cols=own_cols)
            self.sets.append(ds)
            created.append(ds)
        if not labels_preserved:
            self._reapply_all_queries()
        return created

    def _reapply_all_queries(self):
        """Recompute every dataset's query mask. Call after combined-frame mutations."""
        for ds in self.sets:
            ds._apply_query()

    def _replace_set_rows(self, set_id, new_df):
        """Replace all rows belonging to set_id with new_df (re-tagged with the same id)."""
        self._reconcile_columns()
        cdf = self._combined_df
        kept = cdf.loc[cdf[_SET_ID_COL] != set_id]
        if _SET_ID_COL in new_df.columns:
            new_df = new_df.drop(columns=_SET_ID_COL)
        if self._float32:
            new_df, _ = _to_float32(new_df)
        tagged = _consolidated(new_df.copy(deep=False))   # see _register_sets
        tagged[_SET_ID_COL] = set_id
        if kept.empty:
            self._combined_df = tagged.reset_index(drop=True)
        else:
            # Consolidates the row-stacked blocks when they fragmented; see the
            # note in _register_sets. Without it the frame stays
            # one-block-per-column and the next per-column write warns about
            # fragmentation.
            self._combined_df = _consolidated(pd.concat(
                [kept, tagged], ignore_index=True, sort=False))
        self._set_row_pos = {}
        # The replacement frame defines this set's columns from scratch. It
        # also severs the link to any source file: the rows no longer come
        # from it, so save_session must embed this set's data instead.
        for ds in self.sets:
            if ds._set_id == set_id:
                ds._own_cols = set(new_df.columns) - {_SET_ID_COL}
                ds.file_path = None
                ds._source = None
                break
        self._snapshot_columns()
        # ignore_index rebuilds every row label, which staled all query masks
        # (they are keyed to the global index). Recompute them all.
        self._reapply_all_queries()

    @staticmethod
    def _dedupe_columns(df):
        """Return df with duplicate column labels renamed reader-style (X, X.1, X.2).

        Duplicate labels poison every later column alignment against the combined
        frame — pd.concat with another set raises InvalidIndexError ("Reindexing
        only valid with uniquely valued Index objects"), possibly loads later than
        the frame that introduced them.
        """
        if not df.columns.duplicated().any():
            return df
        counts, used, new_cols = {}, set(), []
        for col in df.columns:
            new = col
            while new in used:
                counts[col] = counts.get(col, 0) + 1
                new = f"{col}.{counts[col]}"
            used.add(new)
            new_cols.append(new)
        renamed = sorted(str(c) for c in counts)
        print(f"Renamed duplicate column(s) to be unique: {renamed}")
        return df.set_axis(new_cols, axis=1)

    def load_df(self, df, title=None, set_name_column=None, set_idx_column=None, load_cols_as_vars=False, combined=False):
        """Split a DataFrame into one Dataset per unique set_idx_column value, or load it as one.

        ``df`` may be a single DataFrame or a list of DataFrames. For a list, ``combined=True``
        concatenates them into one set, while ``combined=False`` loads each DataFrame separately.

        Equations stored with ``add_equations(default=...)`` are then applied to
        the new sets.

        Returns the list of Datasets created.
        """
        if isinstance(df, (list, tuple)):
            if combined:
                df = pd.concat([self._dedupe_columns(d) for d in df],
                               ignore_index=True)
            else:
                created = []
                for single_df in df:
                    created.extend(self.load_df(
                        single_df, title=title, set_name_column=set_name_column,
                        set_idx_column=set_idx_column, load_cols_as_vars=load_cols_as_vars))
                return created

        # Shallow: the columns added below stay off the caller's frame, and the
        # rows are copied once, into the combined frame. A deep copy here held
        # one more copy of the whole file at the peak of the load.
        df = self._dedupe_columns(df).copy(deep=False)

        # Columns this call adds to the frame, recorded in each set's
        # provenance so a file-referenced session set gets them back on
        # reload (see _apply_synth_cols).
        synth_cols = {}
        if not title:
            if set_name_column and set_name_column in df.columns:
                pass
            elif "TITLE" in df.columns:
                set_name_column = "TITLE"
            else:
                df["TITLE"] = "Dataset"
                set_name_column = "TITLE"
                synth_cols["TITLE"] = {'kind': 'const', 'value': "Dataset"}

            if set_idx_column and set_idx_column in df.columns:
                pass
            elif "SETNUMBER" in df.columns:
                set_idx_column = "SETNUMBER"
            elif "INDEX" in df.columns:
                set_idx_column = "INDEX"
            else:
                df["SETNUMBER"] = df.index
                synth_cols["SETNUMBER"] = {'kind': 'index'}

        if set_idx_column and set_idx_column in df.columns:
            # Collect every group first and register them in one batch — one
            # combined-frame rebuild for the whole file instead of one per set.
            groups, group_keys = [], []
            for set_index, df_subset in df.groupby(set_idx_column):
                if title:
                    final_title = title
                elif set_name_column and set_name_column in df_subset.columns:
                    final_title = str(df_subset.iloc[0][set_name_column])
                elif "TITLE" in df_subset.columns:
                    final_title = str(df_subset.iloc[0]["TITLE"])
                else:
                    final_title = f"Group {set_index}"
                groups.append((df_subset, final_title))
                group_keys.append(set_index)

            created = self._register_sets(groups)
            for ds, key in zip(created, group_keys):
                ds._source = {'path': None, 'read_kwargs': None,
                              'set_idx_column': set_idx_column,
                              'group_key': key.item() if hasattr(key, 'item') else key,
                              'synth_cols': dict(synth_cols),
                              'load_cols': set(ds._own_cols)}
                print(f"Loaded Set {ds.index}: {ds.title}")
        else:
            ds = self._register_set(df, title if title else "Untitled")
            ds._source = {'path': None, 'read_kwargs': None,
                          'set_idx_column': None, 'group_key': None,
                          'synth_cols': dict(synth_cols),
                          'load_cols': set(ds._own_cols)}
            created = [ds]
            print(f"Loaded Set {ds.index}: {ds.title}")

        # After load_cols is recorded, so save_session sees these columns as
        # added since the load and embeds the set.
        self._apply_default_equations(created)

        if load_cols_as_vars:
            names = {str(c): str(c) for c in df.columns if str(c).isidentifier()}
            globals().update(names)
            skipped = [c for c in df.columns if str(c) not in names]
            if skipped:
                print(f"Could not create variables for {len(skipped)} column(s) "
                      f"whose names are not valid identifiers: {skipped[:10]}"
                      f"{'...' if len(skipped) > 10 else ''}")
        return created

    _FILE_READERS = {
        ".csv": lambda path, kw: pd.read_csv(path, **kw),
        ".tsv": lambda path, kw: pd.read_csv(path, sep="\t", **kw),
        ".txt": lambda path, kw: pd.read_csv(path, sep="\t", **kw),
        ".xlsx": lambda path, kw: pd.read_excel(path, **kw),
        ".xls": lambda path, kw: pd.read_excel(path, **kw),
        ".json": lambda path, kw: pd.read_json(path, **kw),
        ".parquet": lambda path, kw: pd.read_parquet(path, **kw),
    }

    # Dialog programs that can stand in for tkinter. This is what a sandboxed
    # kernel has: the VS Code Flatpak's runtime python ships no Tk, but the
    # runtime does carry zenity, so a subprocess still reaches a real dialog.
    # Only the zenity CLI is listed (qarma is a clone of it) because the rc==1
    # reading below is zenity's: a program whose usage errors also exit 1 would
    # have them read back as "the user canceled", which is the one failure
    # worth never guessing at. Adding kdialog or yad means verifying that first.
    _DIALOG_PROGRAMS = ('zenity', 'qarma')

    @classmethod
    def _dialog_argv(cls, program, exts=()):
        """Build the argv that asks ``program`` for a multi-select open dialog.

        ``exts`` are extensions beyond the built-in ones to offer as data files
        (the notebook's :meth:`register_reader` types)."""
        patterns = [f"*{ext}" for ext in dict.fromkeys((*cls._FILE_READERS, *exts))]
        # The default separator is '|', which is a legal filename character, so
        # ask for newlines instead.
        return [program, '--file-selection', '--multiple', '--separator=\n',
                '--title=Select data file(s) to load',
                f"--file-filter=Data files | {' '.join(patterns)}",
                '--file-filter=All files | *']

    @classmethod
    def _pick_files_native(cls, exts=()):
        """Pick files with an OS dialog program instead of tkinter.

        Returns the chosen paths, an empty tuple when the dialog was canceled,
        or ``None`` when no dialog program could be run at all — the caller
        needs to tell "user picked nothing" apart from "there was nothing to
        ask", and only the first of those means load nothing.
        """
        import shutil
        import subprocess

        for program in cls._DIALOG_PROGRAMS:
            exe = shutil.which(program)
            if exe is None:
                continue
            argv = cls._dialog_argv(program, exts)
            argv[0] = exe
            try:
                proc = subprocess.run(argv, capture_output=True, text=True)
            except OSError:
                continue
            if proc.returncode == 1:
                return ()          # zenity's cancel; its usage errors are 255
            if proc.returncode != 0:
                # Couldn't display (no Wayland/X11 socket, say). Another
                # program might still manage it, so keep looking. GTK chatters
                # on stderr even on success, so stderr alone proves nothing.
                continue
            # A picked path can be a document-portal mount
            # (/run/user/<uid>/doc/...) when the dialog ran behind a portal.
            # Those read fine now but are not stable, so a session saved from
            # one may not reload — see annotate() in load().
            return tuple(line for line in proc.stdout.split('\n') if line)
        return None

    @staticmethod
    def _no_picker_message(reason):
        """Build the "no file browser" error, with advice that fits the runtime.

        The advice has to branch on where the interpreter lives: inside a
        sandbox (the VS Code Flatpak runs its kernels on a runtime python that
        ships no Tk at all) a host ``apt install python3-tk`` installs into a
        filesystem this process cannot see, so the stock advice would send the
        caller down a dead end. The underlying exception is quoted rather than
        swallowed — "tkinter is unavailable" and "libtk8.6.so is unloadable"
        need different fixes.
        """
        hints = []
        if os.environ.get('container') or os.path.exists('/.flatpak-info'):
            hints.append(
                "this interpreter runs inside a sandbox (e.g. a kernel started "
                "by the VS Code Flatpak), whose runtime ships no Tk — installing "
                "python3-tk on the host is invisible to it, so run the kernel "
                "from a host interpreter instead")
        else:
            hints.append("install Tk (e.g. 'sudo apt install python3-tk')")
        if not os.environ.get('DISPLAY') and os.environ.get('WAYLAND_DISPLAY'):
            hints.append(
                "tkinter also talks X11 only, and DISPLAY is unset in this "
                "Wayland session, so it needs XWayland even once Tk is present")
        return (f"load() could not open a file browser: {reason}. "
                + "; ".join(hints)
                + ". Or pass a filepath: load('data.csv').")

    @classmethod
    def _pick_files(cls, exts=()):
        """Open the OS file-chooser and return the selected paths as a tuple.

        ``exts`` are extra extensions for its "Data files" filter, as in
        :meth:`_dialog_argv`.

        Returns an empty tuple when the dialog is canceled. Raises
        ``RuntimeError`` when no dialog can be opened at all — tkinter missing
        (Pyodide, a sandboxed runtime built without Tk, or Debian/Ubuntu
        without ``python3-tk``) or no display reachable (a headless server, or
        a sandboxed kernel with no Wayland/X11 socket) — since the caller asked
        for a picker and silently loading nothing would be the more confusing
        outcome.

        tkinter is imported lazily: unichart imports fine without it, and only
        this method needs it.
        """
        try:
            import tkinter
            from tkinter import filedialog
        except ImportError as e:
            picked = cls._pick_files_native(exts)
            if picked is not None:
                return picked
            raise RuntimeError(
                cls._no_picker_message(f"tkinter is unavailable ({e})")) from None

        patterns = " ".join(f"*{ext}" for ext in dict.fromkeys((*cls._FILE_READERS, *exts)))
        root = None
        tcl_error = None
        try:
            root = tkinter.Tk()
            root.withdraw()
            # Without this the dialog can open behind the browser window when
            # called from a Jupyter kernel.
            root.attributes('-topmost', True)
            paths = filedialog.askopenfilenames(
                parent=root, title="Select data file(s) to load",
                filetypes=[("Data files", patterns), ("All files", "*.*")])
        except tkinter.TclError as e:
            # Tk is installed but cannot reach a display — a Wayland-only
            # session without XWayland lands here, where zenity still works.
            # Dealt with below rather than here so the dead root is torn down
            # before the fallback dialog opens.
            tcl_error = e
        finally:
            if root is not None:
                # Leaving the root alive hangs the *next* dialog in the same
                # kernel, so tear it down even when the dialog raised.
                try:
                    root.update()
                    root.destroy()
                except Exception:
                    pass

        if tcl_error is not None:
            picked = cls._pick_files_native(exts)
            if picked is not None:
                return picked
            raise RuntimeError(cls._no_picker_message(
                f"tkinter could not open a display ({tcl_error})")) from None

        # Cancel gives '' on some platforms and () on others.
        return tuple(paths) if paths else ()

    def load(self, source=None, title=None, set_name_column=None, set_idx_column=None,
             load_cols_as_vars=False, combined=False, read_kwargs=None, reader=None):
        """Load datasets from DataFrames, filepaths, dicts, numpy arrays, or Datasets.

        Called with no ``source`` (or ``source=None``), opens the OS file
        browser and loads whatever is picked there — several files at once is
        fine, and canceling loads nothing.

        ``source`` may be a single item or a list of items; each is coerced to a DataFrame
        and loaded via load_df. Supported files: .csv, .tsv, .txt, .xlsx, .xls, .json, .parquet
        (``read_kwargs`` is passed through to the pandas reader). For a list, ``combined=True``
        merges everything into one set while ``combined=False`` loads each separately. A file's
        title defaults to its filename when no title or SETNUMBER/INDEX split column is present.

        Any other file type needs a reader: a function that takes the file's
        path and returns a DataFrame. Pass it as ``reader=`` for this call (it
        then reads every file in ``source``, whatever the extension, and gets
        ``read_kwargs`` as keyword arguments), or give it to
        :meth:`register_reader` once to read that extension from then on. A
        file with no reader raises a ``ValueError`` whose message is a reader
        to start from.

        A :class:`Dataset` — usually another notebook's — loads as a copy of
        itself: all its rows, its formatting, query, select flag and source
        file, so ``uc2.load(uc1.sets[0])`` (or ``uc2.load(uc1.sets)`` for every
        set) brings sets across as they were. ``title`` renames the copy; the
        split, reader and ``load_cols_as_vars`` arguments apply only to the
        other sources, and ``combined=True`` refuses Datasets. The original is
        left untouched in its notebook.
        """
        if source is None:
            source = self._pick_files(tuple(self._custom_readers))
            if not source:
                print("No files selected.")
                return
        if reader is not None and not callable(reader):
            raise TypeError(f"reader must be a function that takes a file path "
                            f"and returns a DataFrame, got {type(reader).__name__}")

        sources = list(source) if isinstance(source, (list, tuple)) else [source]
        if combined and any(isinstance(s, Dataset) for s in sources):
            raise ValueError(
                "combined=True cannot merge Datasets, which load as copies of "
                "themselves; load them without combined=True, or pass their "
                "frames instead: load([ds.df for ds in sets], combined=True)")
        coerced = [s if isinstance(s, Dataset)
                   else self._coerce_to_df(s, read_kwargs, reader) for s in sources]

        def resolve_title(frame, default_title):
            if title is not None or set_idx_column is not None:
                return title
            if "SETNUMBER" in frame.columns or "INDEX" in frame.columns:
                return None
            return default_title

        def annotate(created, src_path, custom):
            # File-backed sets remember where they came from so save_session
            # can store a reference instead of embedding the rows.
            if src_path is None:
                return
            for ds in created:
                ds.file_path = str(src_path)
                if ds._source is not None:
                    ds._source['path'] = str(src_path)
                    ds._source['read_kwargs'] = dict(read_kwargs) if read_kwargs else None
                    # Read by the user's function, which a session can't
                    # store — save_session embeds these rows instead.
                    ds._source['reader'] = custom

        if combined:
            frame = pd.concat([df for df, _, _, _ in coerced], ignore_index=True)
            default_title = next((dt for _, dt, _, _ in coerced if dt), None)
            created = self.load_df(frame, title=resolve_title(frame, default_title),
                                   set_name_column=set_name_column, set_idx_column=set_idx_column,
                                   load_cols_as_vars=load_cols_as_vars)
            # A combined load is only reproducible from a single source file.
            if len(coerced) == 1:
                annotate(created, coerced[0][2], coerced[0][3])
            return

        # Runs of Datasets are registered together: one combined-frame rebuild
        # for uc.load(other.sets) instead of one per set.
        #
        # Every source is read before any loads, so a bad file loads nothing;
        # each frame is let go once it is in, so the files already copied
        # into the combined frame aren't also held as read.
        pending = []
        for i, item in enumerate(coerced):
            if isinstance(item, Dataset):
                pending.append(item)
                continue
            self._load_datasets(pending, title)
            pending = []
            coerced[i] = None
            frame, default_title, src_path, custom = item
            del item
            created = self.load_df(frame, title=resolve_title(frame, default_title),
                                   set_name_column=set_name_column, set_idx_column=set_idx_column,
                                   load_cols_as_vars=load_cols_as_vars)
            del frame
            annotate(created, src_path, custom)
        self._load_datasets(pending, title)

    def _load_datasets(self, sources, title=None):
        """Copy Datasets (from any notebook, this one included) in as new sets.

        Each copy is what a session round trip would give back: every row
        (unmasked) of the source's own columns, its formatting, order, query
        (re-evaluated here), select flag and file provenance, so save_session
        can still reference the file. ``title`` overrides every copy's title.

        Registered directly rather than through :meth:`load_df`, which would
        split a frame carrying the ``SETNUMBER`` column load_df itself adds to
        plain DataFrames — one set per row.
        """
        if not sources:
            return []
        frames = [(src._notebook._set_source_frame(src), title or src.title)
                  for src in sources]
        created = self._register_sets(frames)
        for ds, src in zip(created, sources):
            for attr in self._SESSION_SET_FORMAT_ATTRS:
                # Copied so list/dict values (hue_order, display_parms, ...)
                # aren't shared between the two sets.
                value = copy.deepcopy(getattr(src, attr, None))
                if attr == 'delta_sets' and src._notebook is not self:
                    value = None          # base/study indices of another notebook
                try:
                    setattr(ds, attr, value)
                except (ValueError, TypeError) as e:
                    print(f"Warning: set {ds.index}: could not copy "
                          f"{attr}={value!r} ({e})")
            # 'index' is a valid order sentinel the setter rejects; assign
            # directly, as _inherit_set_format does.
            ds._order = src._order
            if src._query:
                try:
                    ds.query = src._query
                except ValueError as e:
                    print(f"Warning: set {ds.index}: could not copy query "
                          f"{src._query!r} ({e})")
            # After the query, which turns an emptied set off.
            ds._select = src._select
            ds.file_path = src.file_path
            # Deep-copied: a shared dict would let a write to one copy mark
            # the other's source modified too.
            ds._source = copy.deepcopy(src._source)
            print(f"Loaded Set {ds.index}: {ds.title}")
        return created

    def register_reader(self, ext, func=None):
        """Teach :meth:`load` to read a file type: ``func(path)`` returns its DataFrame.

        From then on every ``load`` of a file ending in ``ext`` goes through
        ``func`` — in this notebook, and on an explorer board driving it, where
        dropped files of that type load too. ``func`` gets the path as a
        ``str`` (plus any ``read_kwargs`` given to ``load``, as keyword
        arguments) and returns a DataFrame; a dict, Series or numpy array is
        turned into one. Registering a built-in extension such as ``'.csv'``
        replaces the built-in reader for this notebook.

        Parameters
        ----------
        ext : str | list of str
            Extension(s) to read with ``func`` — ``'.dat'``, ``'dat'`` and
            ``'*.dat'`` all mean the same; case is ignored.
        func : callable, optional
            The reader. Omit it to use ``register_reader`` as a decorator.

        Returns
        -------
        callable
            ``func``, so the decorator form leaves the function usable.

        Examples
        --------
        >>> def read_dat(path):
        ...     return pd.read_csv(path, sep=r'\\s+', comment='#')
        >>> uc.register_reader('.dat', read_dat)
        >>> uc.load('run1.dat')

        >>> @uc.register_reader(['.log', '.out'])
        ... def read_log(path):
        ...     return pd.read_fwf(path, skiprows=3)
        """
        exts = [ext] if isinstance(ext, str) else list(ext)
        keys = []
        for e in exts:
            key = str(e).strip().lstrip('*').lower()
            if key and not key.startswith('.'):
                key = '.' + key
            if key in ('', '.'):
                raise ValueError(
                    "register_reader needs an extension such as '.dat'; for a "
                    "file with none, pass the function to load(path, reader=...)")
            keys.append(key)
        if func is None:
            def decorate(fn):
                return self.register_reader(keys, fn)
            return decorate
        if not callable(func):
            raise TypeError(f"register_reader needs a function that takes a file "
                            f"path and returns a DataFrame, got {type(func).__name__}")
        for key in keys:
            self._custom_readers[key] = func
        return func

    def _reader_for(self, path, reader=None):
        """The ``(read(path, kw), custom)`` pair :meth:`load` would use for ``path``.

        ``reader`` (the user's function for one load) wins, then the
        notebook's :meth:`register_reader` readers, then the built-ins.
        ``custom`` says the user's function does the reading. Returns
        ``(None, False)`` when nothing reads this file type — the explorer
        asks for exactly that before loading a file.
        """
        func = reader or self._custom_readers.get(Path(path).suffix.lower())
        if func is None:
            return self._FILE_READERS.get(Path(path).suffix.lower()), False

        def read(p, kw):
            result = func(str(p), **kw)
            if isinstance(result, pd.DataFrame):
                return result
            if isinstance(result, pd.Series):
                return result.to_frame()
            if isinstance(result, (dict, np.ndarray)):
                return pd.DataFrame(result)
            name = getattr(func, '__name__', 'the reader')
            raise TypeError(f"{name}() returned {type(result).__name__} for "
                            f"{Path(p).name}; a reader must return a DataFrame")
        return read, True

    def _no_reader_message(self, path):
        """The unknown-file-type error, written as a reader to start from.

        This is the "ask": rather than only naming what is supported, it hands
        over a function the user can paste, edit and pass back (the stub's
        body is ``_READER_STUB_BODY``).
        """
        path = Path(path)
        suffix = path.suffix.lower()
        name = _reader_name(suffix)
        lines = [
            (f"unichart has no reader for '{suffix}' files ({path.name})."
             if suffix else
             f"unichart can't tell what kind of file {path.name} is (it has "
             f"no extension)."),
            "Give it one: a function that takes the file's path and returns a "
            "DataFrame. For example:",
            "",
            f"    def {name}(path):",
            f"        return {_READER_STUB_BODY}   # edit to parse the file",
            "",
            f"    uc.load({str(path)!r}, reader={name})   # this load only",
        ]
        if suffix:
            lines.append(f"    uc.register_reader({suffix!r}, {name})"
                         f"   # every {suffix} file from now on")
        lines += ["", f"Built-in types: {', '.join(self._FILE_READERS)}."]
        return "\n".join(lines)

    def _coerce_to_df(self, source, read_kwargs=None, reader=None):
        """Coerce a single source into a (DataFrame, default_title, path, custom)
        tuple. default_title is the filename stem for file inputs; path is the
        resolved source file, or None for in-memory sources; custom is True when
        a user-supplied reader read the file (see :meth:`_reader_for`)."""
        if isinstance(source, pd.DataFrame):
            # Not copied: load_df keeps the caller's frame as it was, and a
            # copy here was held for every source until the last one loaded.
            return self._dedupe_columns(source), None, None, False
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"No such file: {path}")
            read, custom = self._reader_for(path, reader)
            if read is None:
                raise ValueError(self._no_reader_message(source))
            return read(path, read_kwargs or {}), path.stem, path.resolve(), custom
        if isinstance(source, dict):
            return pd.DataFrame(source), None, None, False
        if isinstance(source, np.ndarray):
            return pd.DataFrame(source), None, None, False
        raise TypeError(
            f"load() cannot handle source of type {type(source).__name__}; "
            f"pass a DataFrame, filepath, dict, numpy array, or Dataset.")

    def load_clipboard(self, **kwargs):
        """Quickly load data from system clipboard."""
        try:
            df = pd.read_clipboard(**kwargs)
            self.load_df(df, title="Clipboard Data")
        except Exception as e:
            print(f"Error reading clipboard: {e}")

    # ------------------------------------------------------------------
    # Sessions (save/restore formatting, optionally with the data)
    # ------------------------------------------------------------------

    # Per-set attributes captured by save_session and restored verbatim by
    # load_session (title/query/select/order are handled separately because
    # they need special treatment on restore).
    _SESSION_SET_FORMAT_ATTRS = (
        'color', 'marker', 'linestyle', 'markersize', 'marker_interval', 'linewidth',
        'edgewidth', 'alpha', 'alpha_marker', 'alpha_line', 'edge_color', 'fill', 'hue',
        'hue_palette', 'hue_order', 'reg_order', 'style', 'zorder',
        'show_legend', 'plot_type', 'set_type', 'data_type', 'display_parms', 'delta_sets',
        'sig_figs', 'decimals',
    )

    # Notebook-level formatting captured by save_session. plot_style,
    # default_format, plot_size and the two defaults stores are handled
    # separately (style install order matters, default_format carries the
    # _MARKER_BY_INDEX sentinel, plot_size is saved in two units, and
    # plot_defaults is the session key for _plot_defaults now that the name is
    # a method: see _build_session).
    _SESSION_NB_ATTRS = (
        'darkmode', 'suptitle', 'footer', 'plot_title', 'x_label', 'y_label',
        'display_parms', 'axis_limits', 'axis_units', 'lines', 'highlights', 'legend_entries',
        'parm_description_dict', 'variable_formats', 'color_map', 'marker_map',
        'figsize', 'plot_size_per_subplot',
        'grid_format', 'watermark_format',
        'suptitle_size', 'footer_size', 'legend_size', 'axes_title_size',
        'axes_tick_size', 'subplot_title_size', 'colorbar_size', 'hover_size',
        'table_header_size', 'table_cell_size',
        'static_images', 'static_scale', 'copy_buttons', 'float32',
    )

    # The entries of _SESSION_SET_FORMAT_ATTRS that say how a set was *built*
    # rather than how it is drawn. A formatting-only session entry is applied
    # to a set that is already loaded, which knows these for itself.
    _SESSION_SET_STRUCTURAL_ATTRS = ('set_type', 'data_type', 'delta_sets')

    _SESSION_MARKER_SENTINEL = '__MARKER_BY_INDEX__'

    @staticmethod
    def _session_data_mode(data):
        """Normalize a ``save_session(data=...)`` / ``save_png(embed_session=...)``
        value: None (formatting only), ``'link'``, ``'auto'`` or ``'embed'``."""
        if data is None or data is False:
            return None
        if data is True:
            return 'auto'
        mode = {'none': None, 'link': 'link', 'auto': 'auto',
                'embed': 'embed', 'all': 'embed'}.get(data, data)
        if mode not in (None, 'link', 'auto', 'embed'):
            raise ValueError(f"Invalid data option {data!r}: expected False, "
                             "'link', True or 'embed'")
        return mode

    @staticmethod
    def _session_json_default(o):
        """json.dump fallback for numpy/pandas values inside session state."""
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        if isinstance(o, (set, frozenset)):
            return sorted(map(str, o))
        if isinstance(o, Path):
            return str(o)
        return str(o)

    def _record_plot_call(self, method, frame_locals):
        """Remember the plotting call now in progress as ``{'method', 'kwargs'}``.

        Called by each public plotting method right after it has resolved
        ``x``/``y`` from ``last_x``/``last_y``, with its ``locals()``; the
        method's signature picks the parameters out (``**kwargs`` flattened),
        and arguments still at their signature default are dropped so the
        record reads like the call the user typed. ``save_png`` embeds this
        alongside the session so ``load_session`` can replay the exact plot.
        """
        sig = inspect.signature(getattr(type(self), method))
        call = {}
        for name, prm in sig.parameters.items():
            if name == 'self' or prm.kind == prm.VAR_POSITIONAL:
                continue
            if prm.kind == prm.VAR_KEYWORD:
                call.update(frame_locals.get(name) or {})
                continue
            value = frame_locals.get(name)
            if _is_signature_default(value, prm):
                continue
            call[name] = value
        self._last_plot_call = {'method': method, 'kwargs': call}

    def _session_method_defaults(self):
        """``_method_defaults`` as saved in a session: only values that come
        back from JSON as data (a tuple returns as a list). Saving the rest
        through ``_session_json_default``'s ``str`` fallback would plant a
        string the method can't use in every later call, so each is left out
        with a warning instead."""
        def strict(o):
            if isinstance(o, np.generic):
                return o.item()
            if isinstance(o, np.ndarray):
                return o.tolist()
            if isinstance(o, Path):
                return str(o)
            raise TypeError(type(o).__name__)

        saved = {}
        for method, stored in self._method_defaults.items():
            keep = {}
            for arg, value in stored.items():
                try:
                    json.dumps(value, default=strict)
                except (TypeError, ValueError):
                    print(f"Warning: {method}_defaults({arg}=...) not saved: "
                          f"a {type(value).__name__} has no JSON form")
                    continue
                keep[arg] = value
            if keep:
                saved[method] = keep
        return saved

    def _set_source_frame(self, ds):
        """This set's rows, unmasked, restricted to its own columns — what an
        embedded session entry stores."""
        cdf = self._combined_df
        pos = self._set_positions(ds._set_id)
        return cdf.iloc[pos, ds._own_col_positions()].reset_index(drop=True)

    @staticmethod
    def _apply_synth_cols(df, synth_cols):
        """Re-add the columns :meth:`load_df` synthesized at load time
        (recorded in ``_source['synth_cols']``) to a freshly re-read file
        frame, so a file-referenced session set restores with the same
        columns it had originally."""
        for col, spec in (synth_cols or {}).items():
            if col in df.columns:
                continue
            kind = spec.get('kind') if isinstance(spec, dict) else None
            if kind == 'index':
                df[col] = df.index
            elif kind == 'const':
                df[col] = spec.get('value')
        return df

    @staticmethod
    def _session_relpath(file_path, session_path):
        """``file_path`` relative to the session file's directory, or None
        when no relative path exists (e.g. different drives)."""
        try:
            return os.path.relpath(str(file_path), str(Path(session_path).resolve().parent))
        except ValueError:
            return None

    @staticmethod
    def _resolve_session_file(src, session_path):
        """Locate a file-referenced session set's source file: the absolute
        path as saved, falling back to the saved session-relative path so a
        session file moved together with its data still loads."""
        fpath = Path(src['path'])
        if fpath.is_file():
            return fpath
        rel = src.get('rel_path')
        if rel:
            candidate = Path(session_path).resolve().parent / rel
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"source file missing: {fpath}")

    @staticmethod
    def _embed_frame(df):
        """Encode a DataFrame as a JSON-safe dict, column-wise with recorded
        dtypes. Serialized by Python's json (not pandas.to_json) because the
        stdlib writes floats via repr — an exact float64 round-trip, where
        to_json truncates to at most 15 significant digits."""
        columns, dtypes, data = [], {}, {}
        for i in range(df.shape[1]):
            s = df.iloc[:, i]
            name = str(df.columns[i])
            columns.append(name)
            dtypes[name] = str(s.dtype)
            if pd.api.types.is_datetime64_any_dtype(s):
                vals = [None if pd.isna(v) else v.isoformat() for v in s]
            else:
                # tolist() converts numpy scalars to Python ones; float NaN
                # survives json (NaN literal) but NaT/pd.NA would not.
                vals = [None if v is pd.NaT or v is pd.NA else v
                        for v in s.tolist()]
            data[name] = vals
        return {'columns': columns, 'dtypes': dtypes, 'data': data}

    @staticmethod
    def _unembed_frame(payload):
        """Rebuild a DataFrame from :meth:`_embed_frame` output."""
        series = {}
        for name in payload['columns']:
            dtype = payload.get('dtypes', {}).get(name)
            s = pd.Series(payload['data'][name],
                          dtype='object' if dtype == 'object' else None)
            if dtype and dtype != 'object':
                try:
                    s = s.astype(dtype)
                except (TypeError, ValueError):
                    pass
            series[name] = s
        return pd.DataFrame(series)[payload['columns']]

    def save_session(self, path, data=False, parms=None, embed_data=None):
        """Save a session: the formatting of every set and of the notebook,
        and optionally the data it was drawn from.

        By default a session is **formatting only**. Each set contributes its
        formatting dictionary — color, marker, line style, hue, display
        parameters and so on — with its title, query, select flag and order;
        the notebook contributes its own formatting (style, labels, limits,
        lines, font sizes, stored defaults). No rows and no file paths are
        written, so the file is small and carries nothing about the data but
        column names. :meth:`load_session` applies it to the sets already
        loaded, matching them by index: load the data, then the session.

        ``data`` ties the data in as well, so the session reloads on its own.
        Each set is then saved either as a **file reference** (path + read
        options + group key) or as **embedded data** (the rows themselves).
        File references store both the absolute path and the path relative to
        the session file, so a session moved together with its data files
        still loads.

        The most recent plotting call is recorded either way, so
        ``load_session`` replays it and the figure comes back.

        Parameters
        ----------
        path : str | Path
            Destination ``.json`` file.
        data : False | 'link' | True | 'embed'
            ``False`` (default): formatting only. ``'link'``: file references
            only; a set that cannot be reproduced from a file is skipped with
            a warning. ``True``: file references where they work, embedded
            rows for the rest — in-memory loads, derived sets (delta/combine),
            df-replaced sets, sets with added or overwritten columns, sets
            read by your own reader (``load(reader=...)``,
            :meth:`register_reader`), or sets whose source file has gone
            missing. ``'embed'``: embed every set's rows, making the session
            file fully self-contained (survives source-file edits/deletion).
        parms : str | list of str, optional
            Whitelist of columns to embed. By default an embedded set stores
            every column it owns; with a whitelist only these columns (plus
            any a set's query, hue, style or recorded plot call needs, added
            automatically) are written, which keeps sessions small when the
            data is wide. Has no effect on file-referenced sets, which re-read
            the whole file, or on a formatting-only session. A set with none
            of the columns is skipped with a warning.
        embed_data : optional
            The earlier spelling of ``data``: ``False`` is ``'link'`` and
            ``'all'`` is ``'embed'``.

        Notes
        -----
        Column writes through ``ds[col] = ...``, :meth:`set_column` and
        :meth:`add_column` are tracked, but in-place edits made directly on
        ``uc.df`` (``uc.df.loc[...] = ...``) are not detectable and would be
        lost on reload — pass ``data='embed'`` to be safe. Queries are
        saved as expressions and re-run on load.
        """
        if embed_data is not None:
            data = 'link' if embed_data is False else embed_data
        path = Path(path)
        session, stats = self._build_session(data, path,
                                             plot_call=self._last_plot_call,
                                             parms=parms)
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(session, fh, indent=1, default=self._session_json_default)
        print(f"Saved session to {path}: " + self._session_summary(stats)
              + self._plot_call_note())

    def _plot_call_note(self):
        """The hint both session writers append when there is no plot to replay."""
        return "" if self._last_plot_call else "; no plot call recorded"

    @staticmethod
    def _session_summary(stats):
        n_sets, n_file, n_embedded, skipped = stats
        if not (n_file or n_embedded or skipped):
            return f"formatting for {n_sets} set(s), no data"
        msg = f"{n_sets} set(s) ({n_file} file-referenced, {n_embedded} embedded)"
        if skipped:
            msg += (f"; skipped {len(skipped)} set(s) {skipped} with nothing "
                    f"to save (data=True embeds a set that has no file)")
        return msg

    @staticmethod
    def _session_needed_cols(ds, plot_call=None):
        """Columns a whitelisted embed must keep for ``ds`` to restore and
        replot: any its query expression names, its hue/style columns, and the
        columns the recorded plot call passes (x, y, z, style_by, ...)."""
        own = set(ds._own_cols)
        needed = set()
        if ds._query:
            needed.update(_query_columns(ds._query, own))
        for q in (plot_call or {}).get('kwargs', {}).get('subplot_queries') or []:
            if q:
                needed.update(_query_columns(q, own))
        for attr in ('hue', 'style'):
            val = getattr(ds, attr, None)
            if isinstance(val, str) and val in own:
                needed.add(val)
        for val in (plot_call or {}).get('kwargs', {}).values():
            vals = val if isinstance(val, (list, tuple)) else [val]
            needed |= own & {v for v in vals if isinstance(v, str)}
        return needed

    def _build_session(self, data, path, plot_call=None, parms=None):
        """Assemble the session dict :meth:`save_session` writes (and
        :meth:`save_png` embeds). ``data`` is the ``save_session`` option:
        falsy writes formatting-only entries, which carry the set's index in
        place of a ``source``. ``path`` is the file the session will live
        in — file references are also stored relative to it. ``plot_call``
        (see :meth:`_record_plot_call`) is included when given so the plot can
        be replayed; ``parms`` whitelists the columns embedded sets store
        (see :meth:`save_session`). Returns
        ``(session, (n_sets, n_file, n_embedded, skipped))``.
        """
        mode = self._session_data_mode(data)
        embed_all = (mode == 'embed')
        embed_data = mode in ('auto', 'embed')
        keep = None if parms is None else set(coerce_display_parms(parms))
        set_entries, n_file, n_embedded, skipped = [], 0, 0, []

        for ds in self.sets:
            src = ds._source or {}
            file_ok = False
            if mode is not None and not embed_all and src.get('path'):
                file_ok = Path(src['path']).is_file()
                if file_ok and src.get('load_cols') is not None:
                    # Columns added since load (ds['NEW']=..., set_column, ...)
                    # would not come back from the file — embed instead.
                    file_ok = set(src['load_cols']) == set(ds._own_cols)
                if file_ok and src.get('modified'):
                    # A loaded column was overwritten through the write APIs
                    # (ds[col]=..., set_column, add_column) — embed instead.
                    file_ok = False
                if file_ok and src.get('reader'):
                    # Read by a user's function (load(reader=...) or
                    # register_reader), which can't be stored, so a reload
                    # couldn't read the file — embed instead.
                    file_ok = False
                if file_ok and src.get('read_kwargs'):
                    try:
                        json.dumps(src['read_kwargs'])
                    except TypeError:
                        file_ok = False

            if mode is None:
                source = None
            elif file_ok:
                source = {'kind': 'file', 'path': str(src['path']),
                          'rel_path': self._session_relpath(src['path'], path),
                          'read_kwargs': src.get('read_kwargs'),
                          'set_idx_column': src.get('set_idx_column'),
                          'group_key': src.get('group_key'),
                          'synth_cols': src.get('synth_cols') or None}
                n_file += 1
            elif embed_data:
                frame = self._set_source_frame(ds)
                if keep is not None:
                    wanted = keep | self._session_needed_cols(ds, plot_call)
                    cols = [c for c in frame.columns if c in wanted]
                    if not cols:
                        print(f"Warning: skipping set {ds.index} ({ds.title}): "
                              f"none of the whitelisted columns {sorted(keep)} in it")
                        skipped.append(ds.index)
                        continue
                    frame = frame[cols]
                source = {'kind': 'embedded', 'frame': self._embed_frame(frame)}
                n_embedded += 1
            else:
                skipped.append(ds.index)
                continue

            entry = {
                'index': ds.index,
                'title': ds.title,
                'query': ds._query,
                'select': ds._select,
                'order': ds._order,
                'format': {a: getattr(ds, a, None)
                           for a in self._SESSION_SET_FORMAT_ATTRS},
            }
            if source is not None:
                entry['source'] = source
            set_entries.append(entry)

        nb_state = {a: getattr(self, a, None) for a in self._SESSION_NB_ATTRS}
        nb_state['plot_defaults'] = dict(self._plot_defaults)
        nb_state['method_defaults'] = self._session_method_defaults()
        nb_state['plot_style'] = getattr(self, 'plot_style', None)
        # plot_size is saved twice: in inches under 'plot_size_in', which is what
        # load_session reads, and in px under 'plot_size', the key and unit
        # sessions have always carried, so an older unichart still opens this
        # one at the right size.
        nb_state['plot_size_in'] = self.plot_size
        nb_state['plot_size'] = self._plot_size_px
        nb_state['default_format'] = {
            k: (self._SESSION_MARKER_SENTINEL if v is _MARKER_BY_INDEX else v)
            for k, v in self.default_format.items()}

        session = {'unichart_session': 2,
                   'saved': datetime.now().isoformat(timespec='seconds'),
                   'notebook': nb_state,
                   'sets': set_entries}
        if plot_call is not None:
            session['plot_call'] = plot_call
        return session, (len(set_entries), n_file, n_embedded, skipped)

    def load_session(self, path, restore_notebook_format=True, replay=True):
        """Restore a session saved by :meth:`save_session` — or embedded in a
        PNG by :meth:`save_png`: reapply titles, queries, select flags and all
        formatting. The plot call stored with the session is then replayed
        (``replay=True``) so the figure comes back as ``last_fig`` and is
        displayed.

        A **formatting-only** session (the ``save_session`` default) is
        applied to the sets already loaded, entry by entry, to the set at the
        index each was saved from — so load the data first, the same way it
        was loaded when the session was saved. It overwrites those sets'
        titles, queries, select flags and formatting. Entries with no set to
        go on are reported and dropped, and sets the session has no entry for
        are left as they are. With nothing loaded at all, only the
        notebook-level formatting is restored and nothing is replayed.

        A session **saved with its data** (``save_session(data=...)``, or a
        ``save_png`` image) reloads every set from its file reference or
        embedded rows instead. Those sets are appended after any already-loaded sets (load into a fresh
        notebook to reproduce the saved indices exactly; ``delta_sets``
        base/study references are shifted to match the new positions either
        way). File-referenced sets re-read their source file (by absolute
        path, else by the saved session-relative path), so edits to the file
        since saving show up — and a vanished file or group key means that
        set is skipped with a warning.

        Parameters
        ----------
        path : str | Path
            Session ``.json`` file written by :meth:`save_session`.
        restore_notebook_format : bool
            Also restore notebook-level formatting (plot style, color/marker
            maps, default format, labels, lines/highlights, axis limits, font
            sizes, ...). Default True; pass False to keep the current
            notebook-level settings and only load the sets.
        replay : bool
            When the session records a plot call (both :meth:`save_session`
            and :meth:`save_png` record the last one), call that plotting
            method again with the same arguments after restoring. The figure is
            displayed and cached as ``last_fig``. A call that will not replay —
            a kwarg JSON could not round-trip, say — warns and leaves the
            restored data and formatting in place. Pass False to only restore
            the data and formatting.

        Returns the list of Datasets the session formatted or created.
        """
        with open(path, 'rb') as fh:
            head = fh.read(len(_PNG_SIGNATURE))
        if head == _PNG_SIGNATURE:
            session = read_png_session(path)
            if session is None:
                raise ValueError(f"{path} carries no embedded unichart session "
                                 "(saved without embed_session, or not by unichart).")
        else:
            with open(path, encoding='utf-8') as fh:
                session = json.load(fh)
        if 'unichart_session' not in session:
            raise ValueError(f"{path} is not a unichart session file.")

        formatted, created, unmatched = self._restore_session(
            session, path, restore_notebook_format)
        base_offset = len(self.sets) - len(created)
        parts = []
        if formatted or unmatched:
            parts.append(f"formatting applied to {len(formatted)} loaded set(s)")
        if created or not parts:
            parts.append(
                f"{len(created)} set(s) restored"
                + (f" (appended after {base_offset} existing)"
                   if created and base_offset else ""))
        print(f"Loaded session from {path}: " + ", ".join(parts))
        if unmatched:
            print(f"Warning: the session formats {len(unmatched)} set(s) that "
                  f"are not loaded (index {unmatched}). It was saved without "
                  "its data: load the data first, then the session.")

        call = session.get('plot_call')
        if not self.sets:
            # Nothing to draw: say why once, above, rather than let the replay
            # fail on a column that isn't there.
            call = None
        if replay and isinstance(call, dict) and call.get('method'):
            method = getattr(self, call['method'], None)
            if method is None:
                print(f"Warning: cannot replay unknown plot method {call['method']!r}")
            else:
                kwargs = dict(call.get('kwargs') or {})
                try:
                    # As recorded: the record already holds the stored
                    # defaults the call used, and today's mustn't add more.
                    with _no_method_defaults():
                        result = method(**kwargs)
                except Exception as exc:                      # noqa: BLE001
                    # JSON has no type for a tuple limit or a numpy scalar, and
                    # _session_json_default falls back to str(o) — so a kwarg can
                    # come back as something the method won't take. The data and
                    # formatting are already restored and are what matter; warn
                    # the way a missing source file does rather than losing them
                    # to a traceback.
                    print(f"Warning: could not replay {call['method']}(): {exc}")
                else:
                    if result is not None and _display_renders():
                        display(result)
        return formatted + created

    @classmethod
    def from_session(cls, path, **kwargs):
        """A fresh notebook with ``path`` (a session ``.json`` or a PNG from
        :meth:`save_png`) loaded — ``UnichartNotebook.from_session('plot.png')``
        remakes the plot from the image alone. ``kwargs`` go to
        :meth:`load_session`. Only a session saved with its data fills the
        notebook; a formatting-only one needs sets to go on, so use
        :meth:`load_session` after loading them."""
        uc = cls()
        uc.load_session(path, **kwargs)
        return uc

    def _restore_session(self, session, path, restore_notebook_format=True):
        """Apply a session dict (see :meth:`_build_session`) to this notebook;
        ``path`` locates session-relative file references. Returns
        ``(formatted, created, unmatched)``: the loaded Datasets that
        formatting-only entries were applied to, the Datasets created from
        entries that carry their data, and the indices of formatting-only
        entries with no loaded set to go on."""
        base_offset = len(self.sets)
        frames, kept_entries, file_cache, resolved_paths = [], [], {}, {}
        format_entries = []

        for i, entry in enumerate(session.get('sets', [])):
            src = entry.get('source') or {}
            if not src:
                # Formatting only: goes onto the set already at this index.
                idx = entry.get('index')
                if isinstance(idx, bool) or not isinstance(idx, int):
                    idx = len(format_entries)
                format_entries.append((idx, entry))
                continue
            kind = src.get('kind')
            try:
                if kind == 'embedded':
                    df = self._unembed_frame(src['frame'])
                elif kind == 'file':
                    fpath = self._resolve_session_file(src, path)
                    resolved_paths[i] = str(fpath)
                    cache_key = (str(fpath),
                                 json.dumps(src.get('read_kwargs') or {},
                                            sort_keys=True, default=str),
                                 json.dumps(src.get('synth_cols') or {},
                                            sort_keys=True, default=str))
                    if cache_key not in file_cache:
                        reader = self._FILE_READERS.get(fpath.suffix.lower())
                        if reader is None:
                            raise ValueError(f"unsupported file type: {fpath.suffix}")
                        file_cache[cache_key] = self._apply_synth_cols(
                            self._dedupe_columns(
                                reader(fpath, src.get('read_kwargs') or {})),
                            src.get('synth_cols'))
                    df = file_cache[cache_key]
                    idx_col = src.get('set_idx_column')
                    if idx_col is not None:
                        key = src.get('group_key')
                        if idx_col not in df.columns:
                            raise ValueError(f"split column '{idx_col}' missing from {fpath}")
                        groups = dict(iter(df.groupby(idx_col)))
                        match = key if key in groups else next(
                            (k for k in groups if str(k) == str(key)), None)
                        if match is None:
                            raise ValueError(f"group {key!r} not found in {fpath}")
                        df = groups[match]
                    df = df.copy()
                else:
                    raise ValueError(f"unknown source kind: {kind!r}")
            except Exception as e:
                print(f"Warning: skipping session set {i} "
                      f"({entry.get('title', '?')}): {e}")
                continue
            frames.append((df, entry.get('title') or 'Untitled'))
            kept_entries.append((i, entry))

        created = self._register_sets(frames)

        for ds, (entry_pos, entry) in zip(created, kept_entries):
            self._apply_session_entry(ds, entry, base_offset)

            # Re-attach provenance so the restored session can be re-saved.
            src = entry.get('source') or {}
            if src.get('kind') == 'file':
                fpath = resolved_paths.get(entry_pos, src['path'])
                ds.file_path = fpath
                ds._source = {'path': fpath,
                              'read_kwargs': src.get('read_kwargs'),
                              'set_idx_column': src.get('set_idx_column'),
                              'group_key': src.get('group_key'),
                              'synth_cols': dict(src.get('synth_cols') or {}),
                              'load_cols': set(ds._own_cols)}

        # Formatting-only entries, onto the sets that were here before this
        # load (never onto the ones it just created).
        formatted, unmatched = [], []
        for idx, entry in format_entries:
            if 0 <= idx < base_offset:
                ds = self.sets[idx]
                self._apply_session_entry(ds, entry, 0, loaded=True)
                formatted.append(ds)
            else:
                unmatched.append(idx)

        if restore_notebook_format and isinstance(session.get('notebook'), dict):
            nb_state = session['notebook']
            style = nb_state.get('plot_style')
            if style:
                # Install the style first; explicit saved values below win.
                self._apply_style_defaults(style)
            if isinstance(nb_state.get('default_format'), dict):
                self.default_format = {
                    k: (_MARKER_BY_INDEX if v == self._SESSION_MARKER_SENTINEL else v)
                    for k, v in nb_state['default_format'].items()}
            # float32 converts the rows already loaded. That is the saved
            # state coming back when the session brought its own data, and a
            # formatting file rewriting the user's data when it did not.
            carries_data = any(e.get('source') for e in session.get('sets', []))
            for attr in self._SESSION_NB_ATTRS:
                if attr == 'float32' and not carries_data:
                    continue
                if attr in nb_state:
                    # Checked attributes (figsize, the font sizes) reject a bad
                    # saved value; skip that one rather than stop halfway.
                    try:
                        setattr(self, attr, nb_state[attr])
                    except (TypeError, ValueError) as exc:
                        print(f"Warning: session value for {attr} ignored ({exc})")
            if isinstance(nb_state.get('plot_defaults'), dict):
                self._plot_defaults = {**dict.fromkeys(self._plot_defaults),
                                       **nb_state['plot_defaults']}
            # Through each <method>_defaults, one value at a time, so a name
            # this unichart doesn't take (a session from a newer one) costs
            # only itself.
            if isinstance(nb_state.get('method_defaults'), dict):
                self._method_defaults = {}
                for method, stored in nb_state['method_defaults'].items():
                    setter = getattr(self, f'{method}_defaults', None)
                    if (getattr(setter, '_defaults_for', None) != method
                            or not isinstance(stored, dict)):
                        print(f"Warning: session defaults for {method!r} ignored "
                              f"(no {method}_defaults here)")
                        continue
                    for arg, value in stored.items():
                        try:
                            setter(**{arg: value})
                        except (TypeError, ValueError) as exc:
                            print(f"Warning: session value for "
                                  f"{method}_defaults({arg}=) ignored ({exc})")
            # plot_size: inches under 'plot_size_in'. A session saved before that
            # key existed has only the px value, under 'plot_size'.
            if 'plot_size_in' in nb_state or 'plot_size' in nb_state:
                try:
                    if 'plot_size_in' in nb_state:
                        self.plot_size = nb_state['plot_size_in']
                    else:
                        px = nb_state['plot_size']
                        self.plot_size = None if px is None else [
                            None if v is None else v / 100 for v in px]
                except (TypeError, ValueError) as exc:
                    print(f"Warning: session value for plot_size ignored ({exc})")

        return formatted, created, unmatched

    def _apply_session_entry(self, ds, entry, base_offset, loaded=False):
        """Put one session set entry's formatting, order, query and select
        flag on ``ds``.

        ``loaded`` marks a formatting-only entry going onto a set that was
        already there, rather than one just created from the entry's own data:
        its title is taken from the entry too, the attributes describing how
        the set was built are left alone, and a query or order column the set
        doesn't have costs a warning and leaves what it had.
        """
        fmt = entry.get('format') or {}
        for attr in self._SESSION_SET_FORMAT_ATTRS:
            if attr not in fmt:
                continue
            if loaded and attr in self._SESSION_SET_STRUCTURAL_ATTRS:
                continue
            value = fmt[attr]
            if attr == 'delta_sets' and isinstance(value, dict):
                value = dict(value)
                for ref in ('base', 'study'):
                    if isinstance(value.get(ref), int):
                        value[ref] += base_offset
            try:
                setattr(ds, attr, value)
            except (ValueError, TypeError) as e:
                print(f"Warning: set {ds.index}: could not restore "
                      f"{attr}={value!r} ({e})")
        order = entry.get('order')
        if loaded:
            if entry.get('title'):
                ds.title = entry['title']
            if order is None or order == 'index' or order in ds.columns:
                ds._order = order
            else:
                print(f"Warning: set {ds.index}: order column {order!r} "
                      "not in this set, order left as it was")
        else:
            # 'index' is a valid order sentinel the setter rejects; assign
            # directly, as _inherit_set_format does.
            ds._order = order
        query = entry.get('query')
        if query or loaded:
            previous = ds._query
            try:
                ds.query = query
            except ValueError as e:
                print(f"Warning: set {ds.index}: could not restore query "
                      f"{query!r} ({e})")
                if loaded:
                    # The setter stores the expression before evaluating it;
                    # the mask is still the previous query's.
                    ds._query = previous
        # After the query: an emptied query flips select off, and the
        # saved flag is the state the user actually had. Unless the query
        # matched nothing in a loaded set, which is this data's answer and not
        # the saved one: selected, it would draw every row unfiltered.
        if loaded and ds._query and ds._query_mask is None:
            ds._select = False
        else:
            ds._select = bool(entry.get('select', True))

    def clear_data(self):
        self.sets = []
        self._combined_df = pd.DataFrame({_SET_ID_COL: pd.Series(dtype='int64')})
        self._next_set_id = 0
        self._set_row_pos = {}
        self._snapshot_columns()
        print("All datasets cleared.")

    # ------------------------------------------------------------------
    # Combined-frame bulk operations
    # ------------------------------------------------------------------
    @property
    def df(self):
        """The combined DataFrame across all sets (with the _SET_ID column visible).

        Returned live — mutations affect plotting. Prefer `add_column` /
        `set_column` for safe writes; they reapply per-set query masks and
        track per-set column ownership. Adding or dropping columns directly
        here is detected and reconciled automatically (ownership is assigned
        from the data); filling values *in place* into existing columns is
        not — call `refresh_own_columns(rescan=True)` afterward.
        """
        return self._combined_df

    def add_column(self, name, value):
        """Add or replace a column on the combined frame across all sets.

        `value` may be a scalar, a Series aligned to the combined frame's index,
        or a callable receiving the combined frame and returning either.
        """
        if callable(value):
            value = value(self._combined_df)
        self._reconcile_columns()
        self._combined_df[name] = value
        # An all-sets write: every set owns the column, even where the
        # assigned values happen to be NaN. Sets that already owned it have
        # had source-loaded values overwritten.
        for ds in self.sets:
            if name in ds._own_cols:
                ds._mark_source_modified()
            ds._own_cols.add(name)
        self._snapshot_columns()
        self._reapply_all_queries()

    def set_column(self, uset_slice, col, value):
        """Write `value` into `col` for the selected sets only.

        Adds the column (NaN-filled elsewhere) if it doesn't exist. `value` may be:

        - a **scalar**, broadcast to every row of every selected set;
        - an **array-like** sized to the *total* rows of the selected sets, laid
          out in set order (a Series is consumed positionally, by length — it is
          not aligned by label);
        - a **callable** taking each target `Dataset` in turn and returning a
          scalar or a per-set array-like — the per-set-formula form::

              uc.set_column([0, 2], 'THRUST', lambda d: k[d.index] * d['N1'] ** 2)

          Each set is written exactly as ``d[col] = fn(d)`` would write it, so a
          returned Series aligns by label and a set carrying an active query
          leaves its filtered-out rows NaN.
        """
        targets = self._get_uset_slice(uset_slice)
        if not targets:
            return
        if callable(value):
            # Delegate per set to the dataset write path, which already owns
            # label alignment, length checks, dtype selection and ownership.
            # Queries are refreshed once at the end, not once per set, so this
            # stays a single logical write like the value path below.
            for ds in targets:
                ds._df_full._assign(col, value(ds), reapply=False)
            self._reapply_all_queries()
            return
        target_ids = {ds._set_id for ds in targets}
        cdf = self._combined_df
        mask = cdf[_SET_ID_COL].isin(target_ids)
        if hasattr(value, '__len__') and not isinstance(value, str):
            n = int(mask.sum())
            if len(value) != n:
                raise ValueError(
                    f"Length mismatch assigning '{col}': {len(value)} values for {n} rows.")
            assign_val = np.asarray(value)
        else:
            assign_val = value
        # Same dtype rule as ``ds[col] = ...``: numeric writes land in a float
        # column, and only genuinely non-numeric data creates (or widens an
        # existing numeric column to) object dtype.
        incoming_object = _DatasetFrameView._is_object_like(assign_val)
        if col not in cdf.columns:
            cdf[col] = pd.Series(
                None if incoming_object else np.nan,
                index=cdf.index,
                dtype=object if incoming_object else float,
            )
        elif incoming_object and cdf[col].dtype != object:
            cdf[col] = cdf[col].astype(object)
        cdf.loc[mask, col] = assign_val
        # The targeted sets claim the column — including the case of filling
        # NaNs into a column some other set introduced. Sets that already
        # owned it have had source-loaded values overwritten.
        for ds in targets:
            if col in ds._own_cols:
                ds._mark_source_modified()
            ds._own_cols.add(col)
        self._reapply_all_queries()

    def add_equations(self, equations, uset_slice='all', default=False):
        """Create columns from a dictionary of functions, ``{column: function}``.

        Each function is called once per set with a DataFrame of that set's own
        rows and columns, and returns the new column (a Series, an array of the
        same length, or a scalar). Aggregates such as ``d['P'].max()`` or
        ``d['P'].cumsum()`` therefore stay within a set. Every row is computed,
        including those an active query hides.

        Equations may use each other's columns, in any order. A column that
        already exists is overwritten, and equations using it see the new
        values. (So an equation that rescales its own column,
        ``{'T': lambda d: d['T'] * 1.8}``, rescales again if run again.)

        Parameters
        ----------
        equations : dict
            ``{column name: function}``.
        uset_slice : int | str | list | Dataset | 'all'
            The loaded sets to apply the equations to, by the usual selector.
        default : bool | 'only'
            ``True`` also stores the equations and applies them to every set
            loaded from now on, whatever ``uset_slice`` is. ``'only'`` stores
            them and leaves the loaded sets alone. Later calls add to the
            stored equations, replacing those of the same name. See
            :attr:`default_equations` and :meth:`clear_default_equations`.

        Raises
        ------
        ValueError
            An equation failed on a selected set: a column it needs is missing,
            say, or equations depend on each other in a circle. No column is
            written and nothing is stored.

        Notes
        -----
        A stored equation that fails on a newly loaded set is skipped with a
        warning, and the load goes on. Stored equations run on data read by
        :meth:`load`, :meth:`load_df` and :meth:`load_clipboard`; Datasets
        copied from a notebook, sets from :meth:`load_session`, and
        :meth:`delta` / :meth:`combine_sets` results are left as they are.

        Columns are calculated once, and don't follow later changes to their
        inputs. Sessions can't store functions: ``save_session(data=True)``
        keeps the calculated columns, but not the equations.

        Examples
        --------
        >>> eqs = {'PR':  lambda d: d['P3'] / d['P2'],
        ...        'PCT': lambda d: 100 * d['PR'] / d['PR'].max()}
        >>> uc.add_equations(eqs)                  # every loaded set
        >>> uc.add_equations(eqs, [0, 2])          # sets 0 and 2
        >>> uc.add_equations(eqs, default=True)    # loaded and future sets
        >>> uc.add_equations(eqs, default='only')  # future sets
        """
        if not isinstance(equations, Mapping):
            raise TypeError(f"equations must be a dict of {{column: function}}, "
                            f"got {type(equations).__name__}")
        for name, func in equations.items():
            if name == _SET_ID_COL:
                raise ValueError(f"{name!r} is reserved and can't be an equation")
            if not callable(func):
                raise TypeError(f"equation {name!r} must be a function taking a "
                                f"DataFrame, got {type(func).__name__}")
        if not (isinstance(default, bool) or default == 'only'):
            raise ValueError(f"Invalid default {default!r}: expected False, "
                             "True or 'only'")

        if default != 'only':
            targets = self._get_uset_slice(uset_slice)
            if not targets and (self.sets or not default):
                print(f"Warning: add_equations: no loaded set matches "
                      f"{uset_slice!r}, so no columns were added.")
            results = []
            for ds in targets:
                columns, errors = self._solve_equations(ds, equations)
                if errors:
                    detail = '; '.join(f"{name!r}: {err}"
                                       for name, err in errors.items())
                    raise ValueError(
                        f"add_equations failed on set {ds.index} ({ds.title}), "
                        f"no columns were added. {detail}")
                results.append((ds, columns))
            self._write_equation_columns(results)
        if default:
            self._default_equations.update(equations)

    @property
    def default_equations(self):
        """The equations applied to newly loaded sets, as a new dict (read-only;
        change them with :meth:`add_equations` / :meth:`clear_default_equations`)."""
        return dict(self._default_equations)

    def clear_default_equations(self, names=None):
        """Stop applying stored equations to newly loaded sets.

        ``names`` is a column name or a list of them; by default all are
        cleared. Columns already calculated stay.
        """
        if names is None:
            self._default_equations = {}
            return
        for name in ([names] if isinstance(names, str) else names):
            if self._default_equations.pop(name, None) is None:
                print(f"Warning: no default equation named {name!r}")

    def _apply_default_equations(self, datasets):
        """Run the stored equations on just-loaded sets, warning about (rather
        than raising for) those that fail."""
        if not self._default_equations:
            return
        results, failed = [], {}
        for ds in datasets:
            columns, errors = self._solve_equations(ds, self._default_equations)
            results.append((ds, columns))
            for name, err in errors.items():
                failed.setdefault((name, err), []).append(ds.index)
        self._write_equation_columns(results)
        for (name, err), idx in failed.items():
            where = (f"set {idx[0]}" if len(idx) == 1
                     else f"{len(idx)} sets ({idx[0]}-{idx[-1]})")
            print(f"Warning: default equation {name!r} skipped for {where}: {err}")

    def _solve_equations(self, ds, equations):
        """Evaluate ``equations`` on one set without writing anything.

        Returns ``(columns, errors)``: ``{name: Series}`` and
        ``{name: message}``. Order is found by trying: columns still to be
        calculated are hidden from the frame, so an equation that needs one
        fails and is tried again once others have succeeded.
        """
        original = self._combined_df.iloc[self._set_positions(ds._set_id),
                                          ds._own_col_positions()]
        ready = original.drop(columns=[n for n in equations if n in original.columns])
        pending, columns, errors = dict(equations), {}, {}
        while pending:
            progress = False
            for name, func in list(pending.items()):
                # A fresh frame each time, so a function that adds helper
                # columns to its argument doesn't leak them into the next one.
                frame = ready.copy()
                if name in original.columns:
                    frame[name] = original[name]     # it may rescale itself
                try:
                    col = self._equation_column(func(frame), original.index)
                except Exception as exc:                      # noqa: BLE001
                    errors[name] = f"{type(exc).__name__}: {exc}"
                    continue
                ready[name] = col
                columns[name] = col
                errors.pop(name, None)
                del pending[name]
                progress = True
            if not progress:
                break
        return columns, errors

    @staticmethod
    def _equation_column(value, index):
        """An equation's result as a Series on ``index`` (a Series aligns by
        label, an array must match in length, a scalar is repeated)."""
        if isinstance(value, pd.Series):
            return value.reindex(index)
        if isinstance(value, pd.DataFrame):
            raise ValueError("returned a DataFrame, expected one column")
        if pd.api.types.is_list_like(value) and len(value) != len(index):
            raise ValueError(f"returned {len(value)} values for {len(index)} rows")
        return pd.Series(value, index=index)

    def _write_equation_columns(self, results):
        """Write ``[(ds, {name: Series}), ...]`` into the combined frame, one
        whole column at a time however many sets there are."""
        by_name = {}
        for ds, columns in results:
            for name, col in columns.items():
                by_name.setdefault(name, []).append((ds, col))
        if not by_name:
            return
        self._reconcile_columns()
        cdf = self._combined_df
        for name, written in by_name.items():
            parts = [col for _, col in written]
            if name in cdf.columns:
                targets = np.concatenate(
                    [self._set_positions(ds._set_id) for ds, _ in written])
                others = np.ones(len(cdf), dtype=bool)
                others[targets] = False
                parts.append(cdf[name][others].dropna())
            parts = [part for part in parts if len(part)]
            # Built whole rather than assigned through a mask, so the column
            # takes the dtype of its values (a masked write can't widen it).
            cdf[name] = (pd.concat(parts).reindex(cdf.index) if parts
                         else np.nan)
            for ds, _ in written:
                if name in ds._own_cols:
                    ds._mark_source_modified()
                ds._own_cols.add(name)
        self._combined_df = _consolidated(cdf)
        self._snapshot_columns()
        self._reapply_all_queries()

    def set_color_palette(self, palette, uset_slice='all'):
        """Recolor the selected sets using a Plotly qualitative palette name or color list."""
        targets = self._get_uset_slice(uset_slice)
        if not targets:
            return
        if isinstance(palette, str):
            try:
                colors = getattr(px.colors.qualitative, palette)
            except AttributeError:
                try:
                    colors = pcolors.sample_colorscale(palette, len(targets))
                except Exception as e:
                    raise ValueError(f"Unknown palette: {palette!r} ({e})")
        else:
            colors = list(palette)
        for i, ds in enumerate(targets):
            ds.color = colors[i % len(colors)]

    def set_title(self, uset_slice, title):
        """
        Update the title of the specified dataset(s).
        """
        for ds in self._get_uset_slice(uset_slice):
            ds.title = str(title)
            ds.title_format = f"{ds.index}: {ds.title}"

    # ------------------------------------------------------------------
    # Selection & Filtering
    # ------------------------------------------------------------------
    # One range-shorthand token: "1:10", ":5", "5:", "::2", "-3:", or a bare int.
    # Only ``:`` separates a range, which leaves ``-`` free for negative indices.
    _RANGE_TOKEN_RE = re.compile(r'^\s*-?\d*\s*(?::\s*-?\d*\s*){0,2}$')

    @classmethod
    def _is_range_str(cls, text):
        """True if ``text`` is range shorthand (``"1:10"``, ``"0,2,5:8"``, ...).

        Used both to parse selectors and to stop :meth:`_var_targets` from
        mistaking a range string for a variable name.
        """
        if not isinstance(text, str) or not text.strip():
            return False
        tokens = text.split(',')
        return all(t.strip() and cls._RANGE_TOKEN_RE.match(t) for t in tokens)

    @staticmethod
    def _parse_range_token(token):
        """Turn one shorthand token into an ``int`` or a ``slice``."""
        token = token.strip()
        if ':' not in token:
            return int(token)
        parts = [p.strip() for p in token.split(':')]
        return slice(*(int(p) if p else None for p in parts))

    def _get_uset_slice(self, uset_slice):
        """Normalize a selector into a list of Dataset objects.

        Accepts:
            None | 'all'    -> all datasets
            int             -> dataset at that index (negative indices count
                               from the end, so -1 is the last dataset)
            slice | range   -> the datasets at those positions
            str             -> range shorthand: comma-separated ints and/or
                               ``start:stop[:step]`` slices, e.g. ``"1:10"``
                               (sets 1-9), ``"0,3,7:"``, ``"::2"``, ``"-3:"``
            Dataset         -> wrapped in a list
            list            -> mixed list of any of the above
        Unknown inputs print a warning and return [].

        Slice/range selectors follow Python semantics: the stop bound is
        exclusive and out-of-range bounds clamp rather than raise, so
        ``"1:999"`` runs to the last set. A bare int that is out of range still
        returns ``[]``.

        Note: dataset *titles* are deliberately not accepted as selectors. A
        non-numeric string is reserved for variable/parameter targeting in the
        formatting setters (see :meth:`_var_targets`), so titles would be
        ambiguous here.
        """
        if uset_slice is None or uset_slice == 'all':
            return list(self.sets)

        if isinstance(uset_slice, Dataset):
            return [uset_slice]

        if isinstance(uset_slice, int) and not isinstance(uset_slice, bool):
            if -len(self.sets) <= uset_slice < len(self.sets):
                return [self.sets[uset_slice]]
            return []

        if isinstance(uset_slice, slice):
            return list(self.sets[uset_slice])

        if isinstance(uset_slice, str):
            if not self._is_range_str(uset_slice):
                print(f"Warning: don't know how to interpret {uset_slice!r} as a "
                      f"dataset selector. Expected 'all' or range shorthand such "
                      f"as '1:10' or '0,3,7:'.")
                return []
            return self._get_uset_slice(
                [self._parse_range_token(t) for t in uset_slice.split(',')])

        if isinstance(uset_slice, (list, tuple, set, range)):
            result = []
            seen_ids = set()
            for item in uset_slice:
                for d in self._get_uset_slice(item):
                    if id(d) not in seen_ids:
                        result.append(d)
                        seen_ids.add(id(d))
            return result

        print(f"Warning: don't know how to interpret {uset_slice!r} as a dataset selector.")
        return []

    @classmethod
    def _var_targets(cls, target):
        """Autodetect whether a formatting-setter target names variable(s).

        Dataset selectors are ints, ``'all'``/None, slices/ranges, range
        shorthand strings (``"1:10"``), ``Dataset`` objects, or lists thereof.
        Since titles are not valid selectors, any *other* bare string — or a
        list/tuple of such strings — unambiguously denotes variable/parameter
        name(s).

        Returns the list of variable names when ``target`` names variables,
        otherwise ``None`` (meaning: treat as a dataset selector).
        """
        def _is_var_name(t):
            if not isinstance(t, str) or t == 'all':
                return False
            # Only the *new* shorthand spellings (they contain ':' or ',') are
            # claimed as dataset selectors. A bare numeric string stays a
            # variable name, so a column literally called '2020' still formats.
            if (':' in t or ',' in t) and cls._is_range_str(t):
                return False
            return True

        if _is_var_name(target):
            return [target]
        if isinstance(target, (list, tuple)) and target and all(
                _is_var_name(t) for t in target):
            return list(target)
        return None

    @staticmethod
    def _var_names(variable):
        """Normalize a variable argument to a list of variable names.

        A single name (a string, or any other non-iterable column key)
        becomes a one-element list; a non-string iterable — list, tuple,
        set, pandas Index — is taken as a collection of names. Unlike
        :meth:`_var_targets` this is used where the argument is *known* to
        name variables, so no dataset-selector autodetection happens.
        """
        if isinstance(variable, str) or not hasattr(variable, '__iter__'):
            names = [variable]
        else:
            names = list(variable)
        for name in names:
            try:
                hash(name)
            except TypeError:
                raise TypeError("variable names must be hashable, got "
                                f"{name!r}") from None
        return names

    @property
    def color_map(self):
        """The dataset color sequence — a :class:`CyclicList`, so integer
        indexing wraps (``color_map[3]`` works on a 2-color map). Assigning any
        list (or palette sequence) coerces it to a CyclicList automatically.
        """
        return self._color_map

    @color_map.setter
    def color_map(self, value):
        self._color_map = value if isinstance(value, CyclicList) else CyclicList(value)

    def _color_at(self, index):
        """Color assigned to a 0-based ``index``, cycling ``self.color_map``.

        Parallels :meth:`_marker_at` for colors. Falls back to the default
        Plotly palette if ``color_map`` has been set to an empty list.
        """
        cmap = self.color_map or CyclicList(px.colors.qualitative.Plotly)
        return cmap[index]

    @property
    def marker_map(self):
        """The dataset marker sequence — a :class:`CyclicList`, so integer
        indexing wraps (``marker_map[3]`` works on a 2-marker map). Assigning any
        list coerces it to a CyclicList automatically.
        """
        return self._marker_map

    @marker_map.setter
    def marker_map(self, value):
        self._marker_map = value if isinstance(value, CyclicList) else CyclicList(value)

    def _marker_at(self, index):
        """Marker assigned to a 0-based ``index``, cycling ``self.marker_map``.

        Falls back to the default marker set if ``marker_map`` has been set to
        an empty list.
        """
        mmap = self.marker_map or CyclicList(MARKER_MAP_MPL_TO_PLOTLY.keys())
        return mmap[index]

    def select(self, uset_slice=None):
        """Select the specified dataset(s), deselecting everything else.

        ``uset_slice`` accepts an index, a list of indices, a ``slice``/
        ``range``, or range shorthand as a string — see
        :meth:`_get_uset_slice`. Shorthand follows Python slice semantics
        (exclusive stop)::

            uc.select("1:10")     # sets 1-9
            uc.select("0,3,7:")   # set 0, set 3, and set 7 to the end
            uc.select("::2")      # every other set
            uc.select("-3:")      # the last three sets
        """
        for ds in self.sets: ds.select = False
        for ds in self._get_uset_slice(uset_slice):
            ds.select = True

    def selected(self):
        """Get the currently selected datasets."""
        return [ds for ds in self.sets if ds.select]

    def omit(self, uset_slice=None):
        """Deselect the given dataset(s), leaving the rest of the selection
        untouched. Takes the same selectors as :meth:`select`, e.g.
        ``uc.omit("5:8")``."""
        for ds in self._get_uset_slice(uset_slice):
            ds.select = False

    def restore(self, uset_slice=None):
        """Re-select the given dataset(s), e.g. ``uc.restore("5:8")``. Takes the
        same selectors as :meth:`select`."""
        targets = self.sets if uset_slice == "all" else self._get_uset_slice(uset_slice)
        for ds in targets:
            ds.select = True

    def query(self, uset_slice=None, query_str=None):
        targets = list(self._get_uset_slice(uset_slice))
        if not targets:
            return

        if not query_str:
            for ds in targets:
                ds._query = None
                ds._query_mask = None
            return

        cdf = self._combined_df
        target_ids = {ds._set_id for ds in targets}
        set_mask = cdf[_SET_ID_COL].isin(target_ids)
        subset = cdf.loc[set_mask]
        try:
            filtered = subset.query(query_str)
        except Exception as e:
            raise ValueError(f"Query error: {e}")

        kept_by_set = filtered.groupby(_SET_ID_COL, sort=False).groups
        for ds in targets:
            ds._query = query_str
            keep_idx = kept_by_set.get(ds._set_id)
            if keep_idx is None or len(keep_idx) == 0:
                print(f"No data in set {ds.index} after query: {query_str}. Turning Set Off...")
                ds._select = False
                ds._query_mask = None
                continue
            mask = pd.Series(False, index=cdf.index)
            mask.loc[keep_idx] = True
            ds._query_mask = mask

    # ------------------------------------------------------------------
    # Styling
    # ------------------------------------------------------------------
    def color(self, uset_slice=None, color_val=None):
        """
        Set the primary color for the target dataset(s) or variable(s).

        The target is autodetected: an int / list of ints / ``Dataset`` / 'all'
        / None selects dataset(s); a variable/parameter name (or list of names)
        applies a per-variable override via :meth:`var_format`, which takes
        precedence over dataset formatting at plot time.

        Args:
            uset_slice (int, list, 'all', or str): Dataset selector, or
                variable name(s) to target.
            color_val (str or int): A color spec, or an integer set index.
                - str: a standard color name ('red'), hex code ('#FF5733'),
                or RGB/RGBA string ('rgb(255, 0, 0)'). Pass ``'reset'`` to
                restore the default: on a variable it clears the color
                override, on dataset(s) it restores the ``color_map`` color.
                - int: resolves to the color that set index would be assigned
                from ``color_map`` at load time, independent of any recoloring
                that set has since received. E.g. color(5, 2) gives set 5 the
                ``color_map`` color of set 2.

        Examples
        --------
        uc.color('all', 'red')              # every dataset red
        uc.color(0, 'blue')                 # dataset 0 blue
        uc.color('Temperature', 'blue')     # the Temperature variable blue
        uc.color('Temperature', 'reset')    # clear that variable override
        uc.color('all', 'reset')            # back to the color_map colors
        """
        if isinstance(color_val, int) and not isinstance(color_val, bool):
            color_val = self._color_at(color_val)
        variables = self._var_targets(uset_slice)
        if variables is not None:
            for v in variables:
                self.var_format(v, color=color_val)
            return
        self._set_or_reset(uset_slice, 'color', color_val)

    def marker(self, uset_slice=None, marker_val=None):
        """
        Set the marker style for the target dataset(s) or variable(s).

        The target is autodetected: an int / list of ints / ``Dataset`` / 'all'
        / None selects dataset(s); a variable/parameter name (or list of names)
        applies a per-variable override via :meth:`var_format`, which takes
        precedence over dataset formatting at plot time.

        Args:
            uset_slice (int, list, 'all', or str): Dataset selector, or
                variable name(s) to target.
            marker_val (str or int): A marker spec, or an integer set index.
                - str: Matplotlib-style marker ('o', 's', '^', 'D', '.')
                or Plotly-style marker ('circle', 'square'). Pass ``'reset'``
                to restore the default: on a variable it clears the marker
                override, on dataset(s) it restores the ``marker_map`` /
                ``set_default_format`` marker.
                - int: resolves to the marker that set index would be assigned
                from ``marker_map`` at load time, independent of any later
                restyling. E.g. marker(5, 2) gives set 5 the ``marker_map``
                marker of set 2.

        Examples
        --------
        uc.marker('all', 's')             # every dataset uses squares
        uc.marker('Pressure', '^')        # the Pressure variable uses triangles
        uc.marker('all', 'reset')         # back to the marker_map markers
        """
        if isinstance(marker_val, int) and not isinstance(marker_val, bool):
            marker_val = self._marker_at(marker_val)
        variables = self._var_targets(uset_slice)
        if variables is not None:
            for v in variables:
                self.var_format(v, marker=marker_val)
            return
        self._set_or_reset(uset_slice, 'marker', marker_val)

    def linestyle(self, uset_slice=None, style_val=None):
        """
        Set the line style for the target dataset(s) or variable(s).

        The target is autodetected: an int / list of ints / ``Dataset`` / 'all'
        / None selects dataset(s); a variable/parameter name (or list of names)
        applies a per-variable override via :meth:`var_format`, which takes
        precedence over dataset formatting at plot time.

        Args:
            uset_slice (int, list, 'all', or str): Dataset selector, or
                variable name(s) to target.
            style_val (str): Matplotlib-style string ('-', '--', '-.', ':')
                             or Plotly string ('solid', 'dash', 'dashdot', 'dot').
                             Pass ``'reset'`` to restore the default (clears a
                             variable override; restores the default linestyle
                             on dataset(s)).

        Examples
        --------
        uc.linestyle('all', '--')             # dash every dataset
        uc.linestyle('Temperature', ':')      # dot the Temperature variable
        """
        variables = self._var_targets(uset_slice)
        if variables is not None:
            for v in variables:
                self.var_format(v, linestyle=style_val)
            return
        self._set_or_reset(uset_slice, 'linestyle', style_val)

    def markersize(self, uset_slice=None, size_val=None):
        """
        Set the marker size for the target dataset(s) or variable(s).

        The target is autodetected: a dataset selector (int / list / 'all' /
        None / ``Dataset``) sets it per dataset; a variable/parameter name (or
        list of names) applies a per-variable override via :meth:`var_format`.
        Pass ``'reset'`` to restore the default (clears a variable override;
        restores the default markersize on dataset(s)).
        """
        variables = self._var_targets(uset_slice)
        if variables is not None:
            for v in variables:
                self.var_format(v, markersize=size_val)
            return
        self._set_or_reset(uset_slice, 'markersize', size_val)

    def marker_interval(self, uset_slice, interval):
        """
        Show only some of the markers of the target dataset(s) or variable(s):
        every other one, every 5th, ... The line still runs through every point
        and hover still reads every point; only the markers thin out.

        The target is autodetected as for :meth:`markersize`: a dataset selector
        (int / list / 'all' / ``Dataset``) sets it per dataset; a
        variable/parameter name (or list of names) sets a per-variable override
        via :meth:`var_format`, which wins over the dataset's in every plot. A
        plot call's own ``marker_interval=`` wins over both.

        Args:
            uset_slice: Dataset selector, or variable name(s).
            interval: Which markers show, counting the points along the drawn line
                (rows with a missing x or y don't count):

                * ``N`` — every Nth marker from the first (``2``: every other).
                * ``(start, N)`` — every Nth from point ``start``: ``(1, 2)``
                  offsets a set whose x values match another's, so their
                  markers don't sit on top of each other.
                * a slice, or the same as a string: ``'10:-10:5'``.
                * a list of point numbers (``[0, -1]``: the first and last) or
                  of booleans (a marker where True).
                * ``None`` or ``1`` — every marker. For a variable ``None``
                  clears its override instead, so the dataset's applies.
                * ``'reset'`` — back to the default
                  (``set_default_format(marker_interval=)``, else every marker).

                ``(start, N)`` and a slice are kept as the slice string, so
                ``ds.marker_interval`` then reads ``'1::2'``.

        Interactive figures that thin markers lose the box / lasso select
        buttons: a selection would bring every hidden marker back. A hidden
        marker still answers hover, which shows on a set drawn without a line.

        Examples
        --------
        uc.marker_interval('all', 2)            # every other marker on every set
        uc.marker_interval(1, (1, 2))           # set 1: every other, from the second
        uc.marker_interval('Thrust', 5)         # every 5th marker on Thrust only
        uc.marker_interval('all', 'reset')
        """
        if not (isinstance(interval, str) and interval == 'reset'):
            interval = _check_marker_interval(interval)
        variables = self._var_targets(uset_slice)
        if variables is not None:
            for v in variables:
                self.var_format(v, marker_interval='reset' if interval is None else interval)
            return
        self._set_or_reset(uset_slice, 'marker_interval', interval)

    def linewidth(self, uset_slice=None, width_val=None):
        """
        Set the line thickness for the target dataset(s) or variable(s).

        The target is autodetected: a dataset selector (int / list / 'all' /
        None / ``Dataset``) sets it per dataset; a variable/parameter name (or
        list of names) applies a per-variable override via :meth:`var_format`.
        Pass ``'reset'`` to restore the default (clears a variable override;
        restores the default linewidth on dataset(s)).
        """
        variables = self._var_targets(uset_slice)
        if variables is not None:
            for v in variables:
                self.var_format(v, linewidth=width_val)
            return
        self._set_or_reset(uset_slice, 'linewidth', width_val)

    # Smallest sensible value for each spelling of the precision knob:
    # 1 significant figure, or 0 decimal places (whole numbers).
    _PRECISION_MIN = {'sig_figs': 1, 'decimals': 0}

    def _set_precision(self, attr, uset_slice, value):
        """Shared body of :meth:`sig_figs` and :meth:`decimals`.

        The two are spellings of one knob — round a displayed value to n
        significant figures, or to n places after the point — so setting either
        clears the other, and ``'reset'`` clears both. ``attr`` says which one
        this call sets; everything else (the one-argument notebook-wide form,
        the selector + value form, the report, the sentinels) is identical.
        """
        other = 'decimals' if attr == 'sig_figs' else 'sig_figs'
        low = self._PRECISION_MIN[attr]

        def _valid(v):
            if isinstance(v, bool) or not isinstance(v, int) or v < low:
                print(f"{attr} must be a "
                      f"{'positive' if low else 'non-negative'} integer.")
                return False
            return True

        def _reset(targets):
            # Both attributes, so a reset always lands back on the notebook
            # default whichever spelling the set was carrying.
            for ds in self._get_uset_slice(targets):
                self._reset_set_attrs(ds, ('sig_figs', 'decimals'))

        def _describe(sig, dec):
            if sig:
                return f"{sig} sig figs"
            if dec is not None:
                return f"{dec} decimals"
            return "off"

        # Report: no arguments at all.
        if uset_slice is None and value is None:
            sig = self.default_format.get('sig_figs')
            dec = self.default_format.get('decimals')
            print(f"Display precision: {_describe(sig, dec)} (notebook default)")
            overrides = {ds.index: (ds.sig_figs, ds.decimals) for ds in self.sets
                         if (ds.sig_figs, ds.decimals) != (sig, dec)}
            if overrides:
                print("  per-set: " + ", ".join(
                    f"{i}: {_describe(s, d)}" for i, (s, d) in overrides.items()))
            return self.default_format.get(attr)

        # One positional argument is the notebook-wide form: uc.sig_figs(3).
        # A lone int would otherwise read as a set index with no value.
        if value is None:
            if isinstance(uset_slice, str):
                if uset_slice == 'reset':
                    self.default_format['sig_figs'] = None
                    self.default_format['decimals'] = None
                    _reset('all')
                    return
                # A selector with no value ('all', '1:3', ...) — the integer
                # message below would only confuse.
                print(f"{attr}({uset_slice!r}) needs a value too: "
                      f"uc.{attr}({uset_slice!r}, {low + 3}).")
                return
            if not _valid(uset_slice):
                print(f"To target sets, pass a selector and a value: "
                      f"uc.{attr}(0, {low + 3}).")
                return
            self.default_format[attr] = uset_slice
            self.default_format[other] = None
            self._set_or_reset('all', attr, uset_slice)
            return

        if self._var_targets(uset_slice) is not None:
            print(f"{attr} is a per-dataset setting, not a per-variable one. "
                  f"Use uc.{attr}(<sets>, n) or uc.{attr}(n) for all sets.")
            return
        if isinstance(value, str) and value == 'reset':
            _reset(uset_slice)
            return
        if not _valid(value):
            return
        self._set_or_reset(uset_slice, attr, value)

    def sig_figs(self, uset_slice=None, figs_val=None):
        """
        Set how many significant figures displayed values are rounded to.

        Applies wherever unichart *shows* a number rather than stores it: the
        cells of :meth:`table`, the statistics in :meth:`summary`, and the
        hover readouts of the plots (x/y/z values and the ``display_parms``
        lines). The data itself is never touched — ``table(output='df')`` and
        ``summary(output='df')`` still return full precision, as does
        ``ds.df``.

        Two forms, told apart by how many arguments you pass:

        * ``uc.sig_figs(3)`` — one value: the notebook-wide setting. It becomes
          the default for datasets loaded later *and* is applied to every set
          already loaded.
        * ``uc.sig_figs(2, 3)`` — a dataset selector then a value: only those
          sets, exactly like :meth:`markersize` and friends. Use this form
          (``uc.sig_figs(3, 4)``) when the number you mean is a set index.

        ``uc.sig_figs()`` reports the current precision and returns the
        notebook-wide value. ``'reset'`` in place of a value restores the
        built-in precision — for the named sets, or (one-argument form) for
        the notebook and every set.

        :meth:`decimals` is the same knob counting places after the point
        instead; a value either rounds to significant figures or to decimals,
        so setting one clears the other.

        Unlike the styling setters this is per *dataset* only; a variable name
        as the target is rejected rather than routed to :meth:`var_format`.

        Args:
            uset_slice (int, list, 'all', Dataset, or int): Dataset selector,
                or — alone — the notebook-wide number of significant figures.
            figs_val (int or 'reset'): Significant figures (>= 1), or 'reset'.

        Examples:
            uc.sig_figs(4)          # 4 sig figs everywhere
            uc.sig_figs(0, 6)       # set 0 shows 6, the rest keep the default
            uc.sig_figs(0, 'reset') # set 0 back to the notebook default
            uc.sig_figs('reset')    # built-in precision everywhere
        """
        return self._set_precision('sig_figs', uset_slice, figs_val)

    def decimals(self, uset_slice=None, dec_val=None):
        """
        Set how many decimal places displayed values are rounded to.

        The fixed-places sister of :meth:`sig_figs`, with the same reach (the
        cells of :meth:`table`, the statistics in :meth:`summary`, and the
        plots' hover readouts), the same two forms, and the same promise that
        only the *display* changes — ``output='df'`` and ``ds.df`` keep full
        precision. Trailing zeros are kept, so ``decimals=2`` shows ``1.5`` as
        ``1.50``, and ``decimals=0`` gives whole numbers.

        * ``uc.decimals(2)`` — one value: the notebook-wide setting, applied to
          the sets already loaded and inherited by those loaded later.
        * ``uc.decimals(1, 2)`` — a dataset selector then a value. Use this
          form when the number you mean is a set index.

        ``uc.decimals()`` reports the current precision. ``'reset'`` restores
        the built-in precision, for the named sets or (one argument) for the
        notebook and every set. Since a value is rounded either to significant
        figures or to decimal places, setting this clears :attr:`sig_figs`.

        Note that the Markdown output of ``table``/``summary`` re-renders plain
        numeric columns without the trailing zeros; the HTML table, the
        ``'fig'`` table and the hover readouts keep them.

        Args:
            uset_slice (int, list, 'all', Dataset, or int): Dataset selector,
                or — alone — the notebook-wide number of decimal places.
            dec_val (int or 'reset'): Decimal places (>= 0), or 'reset'.

        Examples:
            uc.decimals(2)          # two places everywhere
            uc.decimals(0, 3)       # set 0 shows three, the rest the default
            uc.decimals(0)          # whole numbers everywhere (one value form)
            uc.decimals('reset')    # built-in precision everywhere
        """
        return self._set_precision('decimals', uset_slice, dec_val)

    def zorder(self, uset_slice=None, z_val=None):
        """
        Set the draw order (z-order) for the specified dataset(s).

        Datasets are drawn in ascending ``zorder`` (default 0) with later
        traces on top; ties keep load order. So ``uc.zorder(2, 1)`` lifts set
        2 above everything else without touching the others, and a negative
        value pushes a set behind. Applies wherever sets share axes — plot,
        bar, box, hist, contour (incl. overlay sets) and plot_ymult; the
        per-dataset subplot variants keep their panel order. Legend order
        stays by set index regardless of zorder. Pass ``'reset'`` to restore
        the default (0).

        Args:
            uset_slice (int, list, 'all', or Dataset): Dataset selector.
            z_val (int or float): Draw priority, or ``'reset'``.
        """
        self._set_or_reset(uset_slice, 'zorder', z_val)

    def legend(self, uset_slice, show_val):
        """
        Show or hide the specified dataset(s) in plot legends. A hidden set's
        data is still plotted; only its legend entries are dropped (in
        ``plot_ymult`` with ``legend_group_by='sets'``, its whole group).

        Args:
            uset_slice (int, list, 'all', or Dataset): Dataset selector.
            show_val (bool or str): True/False (or 'on'/'off', '1'/'0',
                't'/'f'), or 'reset' for the default (shown).

        Examples:
            uc.legend(2, False)          # plot set 2 without a legend entry
            uc.legend([3, 4], 'off')
            uc.legend('all', 'reset')    # every set back in the legend
        """
        self._set_or_reset(uset_slice, 'show_legend', show_val)

    def edgewidth(self, uset_slice, width_val):
        """
        Set the marker edge width (outline thickness) for the specified dataset(s).

        Args:
            uset_slice (int, list, or 'all'): The dataset index or indices to modify.
            width_val (int, float, or 'reset'): The thickness of the marker edge
                                                (>= 0), or 'reset' for the default.
        """
        self._set_or_reset(uset_slice, 'edgewidth', width_val)

    def fill(self, uset_slice, fill_val):
        """
        Set the fill state (whether markers are solid or hollow) for the specified dataset(s).

        Args:
            uset_slice (int, list, or 'all'): The dataset index or indices to modify.
            fill_val (bool, int, or str): True/False (or 'on'/'off', '1'/'0', 't'/'f')
                                          to enable or disable marker fill, or
                                          'reset' for the default.

        Hollow markers are drawn with their edgewidth + 1, since the outline is
        then the whole marker.
        """
        self._set_or_reset(uset_slice, 'fill', fill_val)

    def hue(self, uset_slice, col_name):
        """
        Map a dataframe column to the color scale for the specified dataset(s).
        Pass 'reset' to remove the hue mapping.
        """
        self._set_or_reset(uset_slice, 'hue', col_name)

    def hue_palette(self, uset_slice, hue_palette):
        """
        Set the color scale/palette used when `hue` is mapped to a variable.
        Pass 'reset' to restore the default palette.
        """
        self._set_or_reset(uset_slice, 'hue_palette', hue_palette)

    def alpha(self, uset_slice=None, alpha_val=None):
        """
        Set the opacity (alpha) for the target dataset(s) or variable(s).

        The target is autodetected: a dataset selector (int / list / 'all' /
        None / ``Dataset``) sets it per dataset; a variable/parameter name (or
        list of names) applies a per-variable override via :meth:`var_format`.
        Pass ``'reset'`` to restore the default (clears a variable override;
        restores the default alpha on dataset(s)).
        """
        variables = self._var_targets(uset_slice)
        if variables is not None:
            for v in variables:
                self.var_format(v, alpha=alpha_val)
            return
        self._set_or_reset(uset_slice, 'alpha', alpha_val)

    @staticmethod
    def _check_alpha(name, value):
        """Validate a partial-opacity value: None/'reset' pass through,
        anything else must be a number in [0, 1]."""
        if value is None or (isinstance(value, str) and value == 'reset'):
            return value
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"{name} must be a number in [0, 1] (or 'reset'), "
                            f"got {value!r}")
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1], got {value}")
        return value

    def alpha_marker(self, uset_slice=None, alpha_val=None):
        """
        Set the opacity of just the *markers* for the target dataset(s) or
        variable(s), leaving the line at its ``alpha``.

        Same target autodetection as :meth:`alpha`. Pass ``'reset'`` (or
        ``None``) to go back to sharing the dataset's ``alpha``.

        Examples
        --------
        uc.alpha_marker(0, 0.3)          # faint points, full-strength line
        uc.alpha_marker('CHT1', 0.5)     # per-variable override
        uc.alpha_marker(0, 'reset')
        """
        alpha_val = self._check_alpha('alpha_marker', alpha_val)
        variables = self._var_targets(uset_slice)
        if variables is not None:
            for v in variables:
                self.var_format(v, alpha_marker=alpha_val if alpha_val is not None else 'reset')
            return
        self._set_or_reset(uset_slice, 'alpha_marker', alpha_val)

    def alpha_line(self, uset_slice=None, alpha_val=None):
        """
        Set the opacity of just the *line* for the target dataset(s) or
        variable(s), leaving the markers at their ``alpha``.

        Same target autodetection as :meth:`alpha`. Pass ``'reset'`` (or
        ``None``) to go back to sharing the dataset's ``alpha``.

        Examples
        --------
        uc.alpha_line(0, 0.3)             # faint connecting line, solid points
        uc.alpha_line('CHT1', 0.5)        # per-variable override
        uc.alpha_line(0, 'reset')
        """
        alpha_val = self._check_alpha('alpha_line', alpha_val)
        variables = self._var_targets(uset_slice)
        if variables is not None:
            for v in variables:
                self.var_format(v, alpha_line=alpha_val if alpha_val is not None else 'reset')
            return
        self._set_or_reset(uset_slice, 'alpha_line', alpha_val)

    def plot_type(self, uset_slice, type_val):
        """Set the plot type ('scatter', 'contour', 'histogram') for the
        specified dataset(s). Pass 'reset' to restore 'scatter'."""
        self._set_or_reset(uset_slice, 'plot_type', type_val)

    def reg_order(self, uset_slice, order):
        """
        Set a regression/trendline for the specified dataset(s).

        The fit is drawn as its own line trace in the dataset's color and
        linestyle; the raw series stays point-only while a trendline is
        active (a set ``linestyle`` no longer connects the raw points).

        Args:
            uset_slice (int, list, 'all', or ``Dataset``): The dataset(s) to modify.
            order: The fit spec — an int, a name, a ``(kind, param)`` pair, or
                'reset'/None to remove the trendline.

        Available specs
        ---------------
        ``n`` (int)            Least-squares polynomial of degree n (n <= 0 → no fit).
        'linear', 'lin'        Straight-line least-squares fit (degree 1).
        'quadratic'            Degree-2 polynomial.
        'cubic'                Degree-3 polynomial.
        'poly'                 Polynomial, degree 1 unless a param is given.
        'polyN'                Degree N, e.g. 'poly4'.
        'log', 'logarithmic'   y = a·ln(x) + b; needs points with x > 0.
        'exp', 'exponential'   y = a·e^(bx); needs points with y > 0.
        'power', 'pow'         y = a·x^b; needs points with x > 0 and y > 0.
        'lowess', 'loess'      Locally weighted smoothing, param = frac
                               (default 0.3). Requires ``statsmodels``.
        'spline', 'cubic_spline'
                               Univariate spline, param = degree k (default 3,
                               clamped to 1-5). Requires ``scipy``.
        'ma', 'moving_average', 'rolling'
                               Centered rolling mean, param = window (default
                               max(3, npoints // 20), clamped to 2-npoints).

        Pass a ``(kind, param)`` tuple/list to override the parameter, e.g.
        ``('lowess', 0.5)``, ``('ma', 10)``, ``('spline', 5)``, ``('poly', 4)``.
        Note that a bare ``True`` is ignored — pass a spec, not a flag.

        An unrecognized name or spec raises ``ValueError``. A fit that cannot be
        computed (too few points, or none surviving the x/y > 0 masks) is
        skipped silently; LOWESS without ``statsmodels``, and any unexpected
        failure inside the fit, warn instead.

        Each fit carries a short kind label — 'Linear', 'LS2'/'LS3'… for higher
        polynomials, 'Log', 'Exp', 'Power', 'LOWESS(0.30)', 'Spline3', 'MA(7)'.
        On a plot it names the fit trace ("<n>: <title> Fit (Linear)"), which is
        hidden from the legend; in :meth:`table` and :meth:`delta` it appears as
        the method label for values read off the curve. Those two methods take
        the same specs via their ``kind`` argument and fall back to each
        dataset's own ``reg_order`` when none is given.

        Examples
        --------
        uc.reg_order('all', 'linear')         # straight-line fit everywhere
        uc.reg_order(0, 3)                    # cubic polynomial on set 0
        uc.reg_order(1, 'exp')                # exponential fit on set 1
        uc.reg_order([0, 2], ('lowess', 0.5)) # smoother LOWESS on sets 0 and 2
        uc.reg_order('all', 'reset')          # remove the trendlines
        """
        self._set_or_reset(uset_slice, 'reg_order', order)

    def copy_format(self, source, targets=None):
        """
        Copy one dataset's formatting onto other dataset(s).

        Copies the full styling bundle — color, marker, linestyle, markersize,
        linewidth, edgewidth, alpha, edge_color, fill, hue, hue_palette,
        hue_order, style, display_parms, sig_figs and decimals — so the
        targets read as visual twins of the source. Nothing analytical or identifying carries over:
        titles, queries, the select flag, ``plot_type`` and ``reg_order`` all
        stay the target's own. Column-dependent attributes (``hue``,
        ``display_parms``) only copy where the target actually has those
        columns; otherwise the target keeps its current value.

        Args:
            source (int or Dataset): The single dataset to copy from
                (negative indices count from the end).
            targets (int, list, 'all', Dataset, or None): The dataset(s) to
                copy onto. None or 'all' targets every other dataset. The
                source itself is always skipped, so ``copy_format(0)`` restyles
                everything else to match set 0.

        Examples
        --------
        uc.copy_format(0, 2)          # set 2 now styled like set 0
        uc.copy_format(0, [1, 2])     # sets 1 and 2 styled like set 0
        uc.copy_format(-1)            # every other set styled like the last one
        """
        src = self._get_uset_slice(source)
        if len(src) != 1:
            raise ValueError(
                f"copy_format source must resolve to exactly one dataset, "
                f"got {len(src)} from {source!r}")
        src = src[0]
        for ds in self._get_uset_slice(targets):
            if ds is src:
                continue
            self._inherit_set_format(ds, src)

    # ------------------------------------------------------------------
    # Variable-level formatting overrides
    # ------------------------------------------------------------------
    def var_format(self, variable, color=None, marker=None, linestyle=None,
                   markersize=None, linewidth=None, alpha=None, style=None,
                   alpha_marker=None, alpha_line=None, fill=None, edgewidth=None,
                   marker_interval=None, reset=False):
        """
        Set persistent per-variable formatting overrides.

        ``variable`` may be a single variable/parameter name or a list of
        names, in which case every name gets the same overrides.

        Variable formatting takes precedence over Dataset formatting on a
        per-attribute basis — anything you don't set still falls back to
        the Dataset's value at plot time.

        There are two ways to undo an override:

        - ``var_format('CHT', color='reset')`` clears just that one attribute.
        - ``var_format('CHT', reset=True)`` clears *every* override on the
          variable(s), and ignores any other arguments passed in the same
          call (same convention as ``set_default_format(reset=True)``).

        `alpha_marker` / `alpha_line` set the opacity of just the markers or
        just the line (see :meth:`alpha_marker`, :meth:`alpha_line`); the
        other part keeps `alpha`.

        `fill` (bool, or 'on'/'off', '1'/'0', 't'/'f') makes the variable's
        markers solid or hollow, and `edgewidth` (>= 0) sets their outline
        width, as :meth:`fill` / :meth:`edgewidth` do for a whole set. Hollow
        markers are drawn with edgewidth + 1.

        `marker_interval` shows only some of the variable's markers (``2``: every
        other one; see :meth:`marker_interval` for the forms). Unlike the other keys
        it applies in every scatter/line plot, not just ``plot_ymult``.

        `style` only affects bar-plot overlays: the overlay columns (the
        `markers=` argument of `uc.bar`), and the markers `overlay_sets=`
        draws for a `y` variable: 'marker' (default symbol overlay), 'tick'
        (horizontal dash at the value), or 'whisker' (dash plus a stem
        down/up to the top of the bar). For `style='whisker'`, `linestyle`
        sets the stem's dash pattern ('-', '--', '-.', ':'; 'None' hides the
        stem) and `linewidth` its thickness. Overlay sets take only `style`,
        `linestyle` and `linewidth` from here; their color, symbol and size
        stay the set's own, so the sets stay apart.

        Examples
        --------
        uc.var_format('Temperature', linestyle='--')         # all Temp lines dashed
        uc.var_format('Pressure', color='blue', marker='s')  # Pressure forced blue squares
        uc.var_format('Pressure', color='reset')             # remove just the color override
        uc.var_format('EGT_LIMIT', style='whisker', color='red')
        uc.var_format(['CHT1', 'CHT2'], marker='x')          # same style for both
        uc.var_format('EGT', fill=False, edgewidth=2)        # hollow, heavier outline
        uc.var_format(['CHT1', 'CHT2'], marker='reset')      # clear it on both
        uc.var_format('Pressure', reset=True)                # drop all Pressure overrides
        uc.var_format(['CHT1', 'CHT2'], reset=True)          # ...on both

        Returns
        -------
        dict
            The variable's overrides for a single name, or a
            ``{name: overrides}`` dict when a list of names was passed.
        """
        if reset:
            self.clear_var_format(variable)
            if isinstance(variable, str) or not hasattr(variable, '__iter__'):
                return {}
            return {n: {} for n in self._var_names(variable)}
        if style is not None and style != 'reset' and style not in _OVERLAY_STYLES:
            raise ValueError(f"style must be one of {_OVERLAY_STYLES}, got {style!r}")
        if fill is not None and fill != 'reset':
            s = str(fill).lower()
            if s in ('true', '1', 't', 'on'):
                fill = True
            elif s in ('false', '0', 'f', 'off'):
                fill = False
            else:
                raise ValueError(f"Invalid value for fill: {fill}")
        if edgewidth is not None and edgewidth != 'reset' and (
                isinstance(edgewidth, bool) or not isinstance(edgewidth, (int, float))
                or edgewidth < 0):
            raise ValueError(f"Invalid edgewidth: {edgewidth}")
        if marker_interval is not None and not (isinstance(marker_interval, str)
                                          and marker_interval == 'reset'):
            marker_interval = _check_marker_interval(marker_interval)
        names = self._var_names(variable)
        pairs = {'color': color, 'marker': marker, 'linestyle': linestyle,
                 'markersize': markersize, 'linewidth': linewidth, 'alpha': alpha,
                 'alpha_marker': alpha_marker, 'alpha_line': alpha_line,
                 'fill': fill, 'edgewidth': edgewidth, 'style': style,
                 'marker_interval': marker_interval}
        for name in names:
            fmt = self.variable_formats.setdefault(name, {})
            for k, v in pairs.items():
                if v is None:
                    continue
                if isinstance(v, str) and v == 'reset':
                    fmt.pop(k, None)
                else:
                    fmt[k] = copy.deepcopy(v)
            if not fmt:
                del self.variable_formats[name]
        if isinstance(variable, str) or not hasattr(variable, '__iter__'):
            return self.variable_formats.get(variable, {})
        return {n: self.variable_formats.get(n, {}) for n in names}

    def clear_var_format(self, variable=None):
        """Clear variable formatting for one variable or a list of variables.
        Pass None (or no arg) to clear everything.
        Equivalent to ``reset_format(vars=variable)`` / ``reset_format('vars')``."""
        if variable is None:
            self.variable_formats.clear()
        else:
            for name in self._var_names(variable):
                self.variable_formats.pop(name, None)

    def list_var_formats(self):
        """Pretty-print current variable-level formatting."""
        if not self.variable_formats:
            print("No variable-level formatting set.")
            return
        print("Variable-level formatting (overrides dataset attributes):")
        for var, fmt in self.variable_formats.items():
            items = ", ".join(f"{k}={v!r}" for k, v in fmt.items())
            print(f"  {var}: {items}")

    # ------------------------------------------------------------------
    # Resetting formatting — reset_format() is the single hub; every
    # formatting setter also accepts the universal 'reset' sentinel.
    # ------------------------------------------------------------------

    # Scope names reset_format understands, plus forgiving aliases.
    _RESET_SCOPES = ('sets', 'vars', 'lines', 'highlights', 'legend_entries',
                     'scales', 'units', 'fonts', 'plot_size', 'grid',
                     'watermark', 'defaults')
    _RESET_ALIASES = {'set': 'sets', 'var': 'vars', 'variable': 'vars',
                      'variables': 'vars', 'line': 'lines',
                      'highlight': 'highlights', 'scale': 'scales',
                      'legend_entry': 'legend_entries',
                      'limits': 'scales', 'axis_limits': 'scales',
                      'unit': 'units', 'axis_units': 'units',
                      'font': 'fonts', 'font_sizes': 'fonts',
                      'plotsize': 'plot_size', 'default': 'defaults',
                      'grids': 'grid', 'gridlines': 'grid',
                      'grid_format': 'grid', 'watermarks': 'watermark',
                      'watermark_format': 'watermark'}
    # What a plain reset_format() sweeps. 'defaults' (the values behind
    # set_default_format) is deliberately excluded — resetting applied
    # formatting shouldn't silently discard the user's chosen defaults;
    # ask for it by name or with 'all'.
    _RESET_DEFAULT_SWEEP = ('sets', 'vars', 'lines', 'highlights',
                            'legend_entries', 'scales', 'units', 'fonts',
                            'plot_size', 'grid', 'watermark')

    def _reset_set_attrs(self, ds, attrs=None):
        """Restore per-dataset formatting attribute(s) to the current defaults:
        color from ``color_map``, marker from ``marker_map`` (or the
        ``set_default_format`` marker), the rest from ``default_format``.
        ``attrs`` is an iterable of attribute names; None means the full
        formatting sweep (everything except ``plot_type``, which only resets
        when asked for by name so contour/histogram sets survive a bulk reset).
        """
        fmt = getattr(self, 'default_format', _DATASET_FORMAT_DEFAULTS)
        default_marker = fmt.get('marker', _MARKER_BY_INDEX)
        defaults = {
            'color':       lambda: self._color_at(ds.index),
            'marker':      lambda: (self._marker_at(ds.index)
                                    if default_marker is _MARKER_BY_INDEX
                                    else default_marker),
            'linestyle':   lambda: fmt.get('linestyle', None),
            'markersize':  lambda: fmt.get('markersize', 10),
            'marker_interval':   lambda: fmt.get('marker_interval', None),
            'linewidth':   lambda: fmt.get('linewidth', 2),
            'edgewidth':   lambda: fmt.get('edgewidth', 1),
            'alpha':       lambda: fmt.get('alpha', 1),
            'alpha_marker': lambda: fmt.get('alpha_marker', None),
            'alpha_line':    lambda: fmt.get('alpha_line', None),
            'edge_color':  lambda: fmt.get('edge_color', 'black'),
            'fill':        lambda: fmt.get('fill', True),
            'hue':         lambda: "",
            'hue_palette': lambda: fmt.get('hue_palette', 'Jet'),
            'hue_order':   lambda: None,
            'reg_order':   lambda: None,
            'zorder':      lambda: 0,
            'show_legend': lambda: True,
            'sig_figs':    lambda: fmt.get('sig_figs', None),
            'decimals':    lambda: fmt.get('decimals', None),
            'plot_type':   lambda: 'scatter',
        }
        if attrs is None:
            attrs = [a for a in defaults if a != 'plot_type']
        for attr in attrs:
            setattr(ds, attr, defaults[attr]())

    def _inherit_set_format(self, ds, source):
        """Copy every per-dataset formatting attribute from ``source`` onto ``ds``.

        Styling only — see :attr:`_INHERITED_FORMAT_ATTRS` — so a derived set
        (see :meth:`delta`) reads as a visual continuation of the set it was
        built from without inheriting anything analytical.

        Never copied: ``reg_order`` (a trendline is analysis, not appearance),
        ``plot_type``, and the identity/state attributes ``title``, ``index``,
        ``set_type``, ``delta_sets``, the select flag and any query — those stay
        the new set's own. Attributes that name a column (``hue``,
        ``hue_order``, ``display_parms``, ``order``) only carry over for columns
        that survived into ``ds``; the new set keeps its own default for the rest.
        """
        cols = set(ds.columns)
        src_hue = getattr(source, 'hue', '')
        hue_ok = bool(src_hue) and src_hue in cols
        for attr in _INHERITED_FORMAT_ATTRS:
            value = getattr(source, attr, None)
            if attr in ('hue', 'hue_order'):
                if not hue_ok:
                    continue          # stale hue column: keep the new set's default
            elif attr == 'display_parms':
                value = [p for p in (value or []) if p in cols]
                if not value:
                    continue
            setattr(ds, attr, value)

        # ``order`` validates against the target's columns, so an unmatched one
        # would raise on a set that is already registered. 'index' is a valid
        # sentinel the plotters honor but the setter rejects, hence the direct
        # assignment.
        src_order = getattr(source, 'order', None)
        if src_order == 'index' or (src_order and src_order in cols):
            ds._order = src_order

    def _set_or_reset(self, uset_slice, attr, value):
        """Assign a per-dataset formatting attribute across a selector,
        honoring the universal ``'reset'`` sentinel (restore that attribute
        to its current default via :meth:`_reset_set_attrs`)."""
        for ds in self._get_uset_slice(uset_slice):
            if isinstance(value, str) and value == 'reset':
                self._reset_set_attrs(ds, (attr,))
            else:
                setattr(ds, attr, value)

    def _reset_defaults(self):
        """Restore default_format, figsize, the per-call plot defaults and
        every ``<method>_defaults`` store to built-ins. Shared by
        set_default_format(reset=True) and reset_format('defaults')."""
        self.default_format = dict(_DATASET_FORMAT_DEFAULTS)
        self.figsize = _DEFAULT_FIGSIZE
        self._plot_defaults = {k: None for k in self._plot_defaults}
        self._method_defaults = {}
        # The plot style is a default too (it drives color_map, default_format
        # and the font-size fallbacks), so a defaults reset returns to the
        # shipped style. Loaded datasets are left alone; reset_format('sets')
        # restyles those.
        self._apply_style_defaults(DEFAULT_PLOT_STYLE)

    def reset_format(self, *what, uset_slice=None, sets=None, vars=None,
                     lines=None, highlights=None, scale=None, fonts=None):
        """
        Reset formatting back to defaults — the one entry point for all of it.

        Call with no arguments to reset every piece of *applied* formatting
        (dataset styles, variable overrides, lines, highlights, axis limits,
        axis units, font sizes, pinned plot size, gridline formatting, watermark). Pass
        scope names
        to reset only those.
        The *defaults themselves* (``set_default_format`` state, figsize,
        per-call plot defaults, what ``plot_defaults`` and the other
        ``<method>_defaults`` stored, the ``set_plot_style`` look) are only
        reset when you ask for ``'defaults'`` explicitly, or reset everything
        with ``'all'``.

        Parameters
        ----------
        *what : scope name(s) and/or dataset selector(s)
            Scope names: 'sets', 'vars', 'lines', 'highlights',
            'legend_entries' (the :meth:`legend_entry` entries), 'scales',
            'units', 'fonts', 'plot_size', 'grid', 'watermark', 'defaults', or 'all'
            (everything, defaults included). Common aliases work too ('scale', 'variables',
            'gridlines', ...).
            A non-string positional (int, list, Dataset) is a dataset
            selector, same as ``uset_slice``.
        uset_slice : int | list | Dataset | 'all' | None
            Which datasets the 'sets' scope applies to (None/'all' = every
            dataset). Passing a selector with no scope names resets *only*
            those datasets' formatting.
        sets, vars, lines, highlights, scale, fonts : bool or name(s)
            Fine-grained include/exclude, kept from the old API: ``True``
            adds the scope, ``False`` removes it from the sweep. For
            ``vars`` / ``lines`` / ``highlights`` / ``scale`` you may instead
            pass a variable/column name (or list of names) to reset just
            those entries, e.g. ``reset_format(vars='CHT', lines='ALT')``.

        Every formatting setter also accepts ``'reset'`` as its value for
        per-attribute resets: ``uc.color(0, 'reset')``,
        ``uc.color('CHT', 'reset')``, ``uc.line('all', 'reset')``,
        ``uc.scale('all', 'reset')``, ``uc.var_format('CHT', color='reset')``.

        Examples
        --------
        uc.reset_format()                       # all applied formatting
        uc.reset_format('all')                  # ...plus the stored defaults
        uc.reset_format('lines', 'scales')      # just those scopes
        uc.reset_format([0, 1])                 # only datasets 0 and 1
        uc.reset_format('sets', uset_slice=0)   # same, explicit form
        uc.reset_format(vars='CHT')             # one variable's overrides
        uc.reset_format(sets=False)             # everything except datasets
        """
        # --- Parse positionals: scope names vs dataset selectors -----------
        scopes, selectors, full = [], [], False
        for item in what:
            if isinstance(item, str):
                key = self._RESET_ALIASES.get(item.lower(), item.lower())
                if key in ('all', 'everything'):
                    full = True
                elif key in self._RESET_SCOPES:
                    scopes.append(key)
                else:
                    valid = ', '.join(self._RESET_SCOPES + ('all',))
                    raise ValueError(
                        f"Unknown reset scope {item!r}. Valid scopes: {valid}. "
                        f"To clear one variable's overrides use "
                        f"reset_format(vars={item!r}).")
            else:
                selectors.append(item)
        if selectors:
            merged = selectors[0] if len(selectors) == 1 else selectors
            uset_slice = merged if uset_slice is None else [uset_slice, merged]

        # --- Determine the active scopes ------------------------------------
        flag_map = {'sets': sets, 'vars': vars, 'lines': lines,
                    'highlights': highlights, 'scales': scale, 'fonts': fonts}
        any_flags = any(v is not None for v in flag_map.values())
        if full:
            active = set(self._RESET_SCOPES)
        elif scopes:
            active = set(scopes)
        elif uset_slice is not None and not any_flags:
            active = {'sets'}          # bare selector: just re-style those sets
        else:
            active = set(self._RESET_DEFAULT_SWEEP)

        # --- Boolean / targeted kwargs adjust the active set ----------------
        targeted = {}                  # scope -> specific names to clear
        for scope, val in flag_map.items():
            if val is None:
                continue
            if val is True:
                active.add(scope)
            elif val is False:
                active.discard(scope)
            elif scope in ('vars', 'lines', 'highlights', 'scales'):
                targeted[scope] = [val] if isinstance(val, str) else list(val)
                active.add(scope)
            else:
                raise TypeError(f"{scope} must be True or False, got {val!r}")

        # --- Perform the resets (defaults first, so 'sets' picks them up) ---
        done = []
        if 'defaults' in active:
            self._reset_defaults()
            done.append("style/plot/method defaults")
        if 'sets' in active:
            targets = self._get_uset_slice(uset_slice)
            for ds in targets:
                self._reset_set_attrs(ds)
            label = "dataset formatting"
            if uset_slice is not None and uset_slice != 'all':
                label += f" ({len(targets)} set{'s' if len(targets) != 1 else ''})"
            done.append(label)
        for scope, store, label in (('vars', self.variable_formats, "variable formats"),
                                    ('lines', self.lines, "lines"),
                                    ('highlights', self.highlights, "highlights"),
                                    ('legend_entries', self._custom_legend,
                                     "legend entries"),
                                    ('scales', self.axis_limits, "axis limits"),
                                    ('units', self.axis_units, "axis units")):
            if scope not in active:
                continue
            if scope in targeted:
                for name in targeted[scope]:
                    store.pop(name, None)
                done.append(f"{label} ({', '.join(targeted[scope])})")
            else:
                store.clear()
                done.append(label)
        if 'fonts' in active:
            self.set_font_sizes(reset=True)
            done.append("font sizes")
        if 'plot_size' in active:
            self.plot_size = None
            self.plot_size_per_subplot = True
            done.append("plot size")
        if 'grid' in active:
            self.grid_format = self._empty_grid_format()
            done.append("grid format")
        if 'watermark' in active:
            self.watermark_format = {}
            done.append("watermark")
        print(f"Reset: {', '.join(done) if done else 'nothing'}.")

    def _place_legend(self, fig, legend, suptitle, figsize):
        """Place ``fig``'s legend for a plot call's ``legend``: 'above' (a
        horizontal legend in the top band), 'right' (a vertical one in the
        right margin) or 'off' (none). The top band is re-reserved later, in
        ``_finalize``, from what the figure then shows, so a hidden legend
        or no suptitle gives its room back to the plot."""
        _check_legend(legend)
        if legend == 'off':
            fig.update_layout(showlegend=False)
        elif legend == 'right':
            _top, _, _ = _top_space(self._suptitle(suptitle), figsize, False)
            x, r = 1.02, self._keep_right_margin(fig, 160)
            cb_x = _rightmost_colorbar_x(fig)
            if cb_x is not None:
                # Beyond the colorbars (contour z, a numeric hue), which sit
                # at paper fractions of the plot width: solve that width with
                # the margin it leaves, r = (cb_x - 1)·inner + colorbar + legend.
                m = fig.layout.margin
                width = fig.layout.width or (figsize[0] * 100 if figsize else 1200)
                inner = (width - (80 if m.l is None else m.l) - _COLORBAR_PX - 160) / cb_x
                beyond = (cb_x - 1) * inner + _COLORBAR_PX
                x, r = 1 + (beyond + 10) / inner, max(r, beyond + 160)
            fig.update_layout(
                showlegend=True,
                # yref='paper' explicitly: update_layout merges, and an inherited
                # container yref (from the above-legend default) parks this legend
                # in the title band, where autoexpand takes it out of the plot area.
                legend=dict(orientation='v', xanchor='left', x=x,
                            yanchor='top', y=1, yref='paper'),
                margin=dict(r=r, t=_top),
            )
        else:  # 'above' (default)
            _legend, _top = _above_legend_layout(self._suptitle(suptitle), figsize)
            fig.update_layout(legend=_legend,
                              margin=dict(r=self._keep_right_margin(fig, 80),
                                          t=_top))
        return fig

    def _suptitle(self, suptitle):
        """The suptitle a plot call draws: its own ``suptitle`` when given
        (``False`` for none), else the notebook's ``suptitle`` (which may also
        be ``False``); None or '' leaves the builder's automatic title."""
        return self.suptitle if suptitle is None or suptitle == '' else suptitle

    def _apply_default(self, key, value, builtin):
        """Resolve a per-call plotting arg: an explicit ``value`` (not None) wins;
        else the stored ``self._plot_defaults[key]`` if set; else the method's own
        ``builtin``. Lets each method keep its native default while sharing one
        notebook-level override (e.g. barmode's built-in differs per method)."""
        if value is not None:
            return value
        stored = self._plot_defaults.get(key)
        return stored if stored is not None else builtin

    def _resolve_overlay_sets(self, spec):
        """``bar(overlay_sets=)`` as ``(overlay datasets, anchors)``.

        A selector (int / list / str / 'all' / Dataset) gives unpaired overlay
        sets and no anchors. A dict maps bar set(s) to the overlay set(s)
        drawn on them, ``{bar: overlay}``, each side a selector (a key can be
        an int or range string, so a dict saved to JSON, whose keys come back
        as strings, replays the same). ``anchors`` maps ``id(overlay)`` to the
        list of bar Datasets it sits on; an overlay paired with several bar
        sets is listed once. A key or value matching no dataset raises."""
        if not isinstance(spec, dict):
            return self._get_uset_slice(spec), {}
        overlays, anchors = [], {}
        for key, val in spec.items():
            bar_sets = self._get_uset_slice(key)
            over_sets = self._get_uset_slice(val)
            for side, sel, found in (('key', key, bar_sets), ('value', val, over_sets)):
                if not found:
                    raise ValueError(f"overlay_sets {side} {sel!r} matches no dataset.")
            for o_ds in over_sets:
                if id(o_ds) not in anchors:
                    overlays.append(o_ds)
                    anchors[id(o_ds)] = []
                anchors[id(o_ds)] += [a for a in bar_sets
                                      if all(a is not b for b in anchors[id(o_ds)])]
        return overlays, anchors

    @staticmethod
    def _missing_inputs(method, **columns):
        """Whether a plot call has no value for one of its required
        ``columns`` (none passed, none remembered); says which."""
        missing = [name for name, val in columns.items() if val is None or val == []]
        if missing:
            print(f"Error: {method}() needs {' and '.join(missing)} (none given and none "
                  "remembered from a previous plotting call).")
        return bool(missing)

    def _active_sets(self):
        """The selected datasets; says so when there are none."""
        active = [d for d in self.sets if d.select]
        if not active:
            print("No datasets selected.")
        return active

    @staticmethod
    def _check_columns(active_sets, columns, what='selected dataset', any_case=()):
        """Fail loudly on a column no selected dataset has, warn on one only some
        have. Plots tolerate heterogeneous datasets (a column is drawn where
        present), but a column absent everywhere would otherwise yield a blank
        panel or a bare pandas KeyError with no hint of which name was wrong.
        ``what`` names the sets in the error ('overlay set' for overlay_sets);
        columns in ``any_case`` match whatever their case, as ``plot`` matches
        its x."""
        # Read once per set: ``columns`` is rebuilt on each access, which adds up
        # over many wide sets.
        names = [(d, frozenset(d.columns)) for d in active_sets]
        for col in dict.fromkeys(c for c in columns if c is not None):
            lacking = [d for d, have in names if col not in have]
            if lacking and col in any_case:
                upper = str(col).upper()
                lacking = [d for d, have in names if col not in have
                           and all(str(c).upper() != upper for c in have)]
            lacking = [f"{d.index}: {d.title}" for d in lacking]
            if len(lacking) == len(active_sets):
                raise ValueError(f"Column {col!r} not found in any {what} "
                                 f"({', '.join(lacking)}).")
            if lacking:
                _warn_caller(f"Column {col!r} is missing from dataset(s) "
                             f"{', '.join(lacking)}; drawn only where present.")

    def _resolve_grid(self, ncols, nrows):
        """Apply the standing ncols/nrows default only when neither was passed,
        resolving them as a pair so a one-off ``ncols=`` doesn't pull the default
        ``nrows``. Returns ``(ncols, nrows)``."""
        if ncols is None and nrows is None:
            dn, dr = self._plot_defaults.get('ncols'), self._plot_defaults.get('nrows')
            if dn is not None or dr is not None:
                return dn, dr
        return ncols, nrows

    def _spacing_kwargs(self, hspace, vspace):
        """Subplot-gap kwargs for a gridded builder: the per-call ``hspace`` /
        ``vspace`` (validated here so a typo fails before anything is drawn),
        falling back to the ``set_default_format`` defaults, plus the
        ``spacing_ref`` that lets a pixel gap be converted against the size
        ``set_plot_size`` will make the figure rather than ``figsize``."""
        hspace = self._apply_default('hspace', hspace, None)
        vspace = self._apply_default('vspace', vspace, None)
        _parse_spacing('hspace', hspace)
        _parse_spacing('vspace', vspace)
        ref = None
        px = self._plot_size_px          # None for an unpinned dim
        if px is not None:
            ref = {'panel' if self.plot_size_per_subplot else 'paper': px}
        return {'hspace': hspace, 'vspace': vspace, 'spacing_ref': ref}

    # ------------------------------------------------------------------
    # Notebook-wide settings as attributes
    # ------------------------------------------------------------------
    # uc.figsize = (10, 6), uc.ncols = 2, uc.legend_size = 'large', ... Each is
    # the same setting as a set_default_format / set_font_sizes /
    # set_plot_style argument, checked on assignment (see the module-level
    # _plot_default_attr / _font_size_attr). A per-call argument still wins.

    hspace = _plot_default_attr('hspace', _parse_spacing, """\
        Default gap between subplot columns for every gridded plot method:
        ``uc.hspace = 110``. Pixels if 1 or more (``110`` or ``'110px'``), a
        fraction of the plot area if below 1. ``None`` (the default) gives each
        plot its built-in gap: 80 px, or more where contour colorbars or
        secondary y axes need it. The same setting as
        ``set_default_format(hspace=)``.""")

    vspace = _plot_default_attr('vspace', _parse_spacing, """\
        Default gap between subplot rows for every gridded plot method:
        ``uc.vspace = 90``. Same units as :attr:`hspace`; ``None`` (the default)
        gives the built-in 70 px. The same setting as
        ``set_default_format(vspace=)``.""")

    ncols = _plot_default_attr('ncols', _check_positive_int, """\
        Default number of subplot columns: ``uc.ncols = 2``. Resolved as a pair
        with :attr:`nrows`, so setting one leaves the other to fit the grid. A
        per-call ``ncols=`` / ``nrows=`` applies to that call only. ``None``
        (the default) lets the grid shape itself. The same setting as
        ``set_default_format(ncols=)``.""")

    nrows = _plot_default_attr('nrows', _check_positive_int, """\
        Default number of subplot rows: ``uc.nrows = 3``. The row counterpart
        of :attr:`ncols`, and the same setting as
        ``set_default_format(nrows=)``.""")

    legend_scroll = _plot_default_attr('legend_scroll', _check_bool, """\
        Whether an interactive plot's legend scrolls when it is too tall for
        the figure (``None``, the default, means yes). ``False`` shows every
        entry, making the figure taller so the plot area keeps its size.
        ``save_png`` and static images always show the whole legend. The same
        setting as ``set_default_format(legend_scroll=)``.""")

    title_gap = _plot_default_attr('title_gap', _check_gap, """\
        Clear space in px under the suptitle, down to the above-legend (or,
        without one, to the subplot titles or the plot): ``uc.title_gap = 20``.
        ``None`` (the default) gives the built-in 12 px. The same setting as
        ``set_default_format(title_gap=)``.""")

    legend_gap = _plot_default_attr('legend_gap', _check_gap, """\
        Clear space in px under the above-legend, down to the top row's
        subplot titles (or the plot, where it has none):
        ``uc.legend_gap = 20``. Room for the subplot titles themselves is
        always reserved on top of it. ``None`` (the default) gives the built-in
        12 px. The same setting as ``set_default_format(legend_gap=)``.""")

    suppress_legends = _plot_default_attr('suppress_legends', _check_bool, """\
        ``True`` starts every plot with its traces hidden, to be clicked on in
        the legend (``None``, the default, means no). The same setting as
        ``set_default_format(suppress_legends=)``.""")

    @property
    def figsize(self):
        """Default figure size ``(width, height)`` in inches for every plot
        method: ``uc.figsize = (10, 6)``. ``None`` goes back to the built-in
        ``(12, 8)``. The same setting as ``set_default_format(figsize=)``;
        distinct from :meth:`set_plot_size`, which pins the plot area instead.
        """
        return self._figsize

    @figsize.setter
    def figsize(self, value):
        self._figsize = _DEFAULT_FIGSIZE if value is None else _check_figsize(value)

    @property
    def plot_size(self):
        """Pinned plot-area size ``(width, height)`` in inches, the units
        :meth:`set_plot_size` and ``figsize`` use: ``uc.plot_size = (4.6, 3)``.
        Either may be ``None`` to leave that dimension to ``figsize``; ``None``
        (the default) pins nothing. Whether it sizes each panel or the whole
        grid is :attr:`plot_size_per_subplot`, which assigning this leaves as
        it is (``set_plot_size`` sets both).
        """
        return self._plot_size

    @plot_size.setter
    def plot_size(self, value):
        self._plot_size = _check_plot_size(value)

    @property
    def _plot_size_px(self):
        """:attr:`plot_size` in px, the unit the layout code works in."""
        if self._plot_size is None:
            return None
        return tuple(None if v is None else v * 100 for v in self._plot_size)

    @property
    def plot_style(self):
        """The overall look, ``'matplotlib'`` (the default) or ``'plotly'``:
        ``uc.plot_style = 'plotly'``. Assigning it does everything
        :meth:`set_plot_style` does, restyling the datasets already loaded,
        just without the printed confirmation. ``None`` goes back to the
        default style.
        """
        return self._plot_style

    @plot_style.setter
    def plot_style(self, value):
        self._set_plot_style(DEFAULT_PLOT_STYLE if value is None else value)

    @property
    def legend_entries(self):
        """The custom legend entries :meth:`legend_entry` made, as
        ``{name: style}`` in legend order. Assigning a dict replaces them all,
        checked the way ``legend_entry`` checks its arguments; ``{}`` or
        ``None`` removes them.
        """
        return self._custom_legend

    @legend_entries.setter
    def legend_entries(self, value):
        self._custom_legend = {} if value is None else _check_legend_entries(value)

    suptitle_size = _font_size_attr('suptitle_size', 'suptitle')
    footer_size = _font_size_attr('footer_size', 'footer')
    legend_size = _font_size_attr('legend_size', 'legend')
    axes_title_size = _font_size_attr('axes_title_size', 'axes_title')
    axes_tick_size = _font_size_attr('axes_tick_size', 'axes_tick')
    subplot_title_size = _font_size_attr('subplot_title_size', 'subplot_title')
    colorbar_size = _font_size_attr('colorbar_size', 'colorbar')
    hover_size = _font_size_attr('hover_size', 'hover')
    table_header_size = _font_size_attr('table_header_size', 'table_header')
    table_cell_size = _font_size_attr('table_cell_size', 'table_cell')

    def set_default_format(self, markersize=None, linestyle=None, linewidth=None,
                           edgewidth=None, edge_color=None, alpha=None, fill=None,
                           marker=_UNSET, hue_palette=None, sig_figs=None,
                           decimals=None, alpha_marker=_UNSET,
                           alpha_line=_UNSET, marker_interval=_UNSET, figsize=None, legend=None,
                           suppress_legends=None, ncols=None, nrows=None,
                           hspace=None, vspace=None, title_gap=None, legend_gap=None,
                           barmode=None, agg=None, histfunc=None, histnorm=None,
                           boxmode=None, points=None, legend_scroll=None,
                           reset=False):
        """Set notebook-wide defaults for styling and for the plot methods.

        Two kinds of default live here. **Per-dataset styles** (markersize,
        marker_interval, linestyle, linewidth, edgewidth, edge_color, alpha, fill, marker,
        hue_palette — the colorscale for contours and hue-colored scatters) are the
        markersize/linewidth analogue of ``color_map``/``marker_map``, applied to
        *future* loaded datasets; already-loaded sets keep their styling until
        ``reset_format()`` re-applies the new defaults. **Figure / per-call
        defaults** (figsize, legend, suppress_legends, legend_scroll, ncols, nrows,
        hspace, vspace, title_gap, legend_gap, barmode, agg, histfunc, histnorm, points, boxmode) seed the matching argument of the
        plot methods whenever a call doesn't pass its own value; an explicit
        per-call argument always wins, and so does one stored for that method
        alone by ``plot_defaults`` / ``bar_defaults`` / ... Only the values you pass change; others
        persist — except ``sig_figs`` and ``decimals``, two spellings of one
        knob, which clear each other. Color remains controlled by ``color_map``.

        figsize, ncols, nrows, hspace, vspace, title_gap, legend_gap,
        legend_scroll and suppress_legends are also attributes holding the same setting
        (``uc.ncols = 2``), which is how to clear just one (``uc.ncols = None``).

        ``reset=True`` restores *all* of the above — per-dataset styles, figsize,
        and the per-call defaults — to their built-ins, clears what every
        ``<method>_defaults`` stored, and ignores other args (equivalent to
        ``reset_format('defaults')``).

        Parameters
        ----------
        markersize, linewidth, edgewidth : float (>= 0)
        alpha : float in [0, 1]
            Default opacity for per-dataset styles *and* the histogram bar
            opacity default (the latter overridable per-call via ``histogram(alpha=)``).
        alpha_marker, alpha_line : float in [0, 1], or None
            Default marker-only / line-only opacity for future datasets
            (see :meth:`alpha_marker`, :meth:`alpha_line`). ``None`` means
            "same as alpha".
        marker_interval : int, (start, N), slice, list, or None
            Which markers future datasets show (see :meth:`marker_interval`):
            ``2`` = every other one. ``None`` (the built-in) shows them all.
        sig_figs : int (>= 1)
            Default significant figures for *displayed* values (table cells,
            summary statistics, hover readouts) of future datasets — see
            :meth:`sig_figs`, which also restyles the sets already loaded.
        decimals : int (>= 0)
            The fixed-decimal-places spelling of ``sig_figs`` (see
            :meth:`decimals`). The two are alternatives: passing one clears the
            other, and passing both raises.
        linestyle : matplotlib/Plotly dash name (e.g. '--', 'dash') or None
        edge_color : color string (named, hex, or rgb)
        fill : bool (or truthy/falsy string) — filled vs. hollow markers
        marker : marker symbol, None, or 'map'
            A marker symbol pins every future dataset to that symbol; ``None``
            turns markers off (a line-only plot shows just lines; with neither
            line nor marker the trace draws nothing); ``'map'`` restores the
            default per-index assignment from ``marker_map``.
        figsize : (width, height) tuple of positive numbers (inches)
            Default figure size for all plot methods. Distinct from
            ``set_plot_size``, which pins the inner plot area.
        legend : 'above' | 'right' | 'off'
            Default legend placement for ``plot`` / ``plot_ymult`` (built-in 'above').
        suppress_legends : bool
            Default for all plot methods (built-in False).
        legend_scroll : bool
            Whether an interactive plot's legend scrolls when it is too tall for
            the figure (built-in True, Plotly's behavior). ``False`` shows every
            entry instead, making the figure taller so the plot area keeps its
            size. ``save_png`` and static images always show the whole legend.
        ncols, nrows : positive int
            Default subplot grid. An explicit per-call ncols/nrows wins for
            that call only and does not change this default. Resolved as a
            pair: setting one leaves the other auto.
        hspace, vspace : number or str
            Default gap between subplot columns / rows for every gridded plot
            method. A value of 1 or more is pixels (``60`` or ``'60px'``); a
            value below 1 is a fraction of the plot area, as Plotly's
            ``horizontal_spacing`` / ``vertical_spacing`` take it. Unset, each
            gap is a fixed pixel budget (80 px between columns, 70 px between
            rows; contour and secondary-axis plots reserve more for their
            colorbars and extra axes) whatever the grid size, instead of
            Plotly's grid-relative fractions.
        title_gap, legend_gap : number (px, >= 0)
            Spacing in the band above the plot, for every plot method.
            ``title_gap`` is the clear space under the suptitle; ``legend_gap``
            the clear space under the above-legend, down to the top row's
            subplot titles (or the plot). Room for the subplot titles
            themselves is always reserved, so a ``legend_gap`` of 0 still keeps
            them off the legend. Built-in 12 px each.
        barmode : 'group' | 'stack' | 'overlay' | 'relative'
            Default bar mode for ``bar`` (built-in 'group') and ``histogram``
            (built-in 'overlay'). Validated against the union of both; a value
            valid for only one method errors when the other method runs.
        agg : reducer for ``bar`` (built-in 'mean'): a name such as 'sum',
            'max', 'count', any pandas Series reducer, or a callable. Checked
            when ``bar`` runs.
        histfunc, histnorm : for ``histogram`` (built-ins 'sum', '').
        boxmode, points : for ``box`` (built-ins 'group', 'outliers').

        Examples
        --------
        uc.set_default_format(markersize=6, linestyle='--', linewidth=1)
        uc.set_default_format(marker=None)   # turn markers off for future sets
        uc.set_default_format(figsize=(10, 6), legend='right', ncols=2)
        uc.set_default_format(legend_scroll=False)  # never scroll the legend
        uc.set_default_format(vspace=100, hspace=0.05)  # 100 px rows, 5% columns
        uc.set_default_format(legend_gap=24)  # more room under the legend
        uc.set_default_format(reset=True)    # clear styles, figsize, and defaults
        """
        if reset:
            self._reset_defaults()
            print("Default format, figsize, plot and method defaults reset to built-ins.")
            return

        # Validate everything into locals first; commit only at the end so a bad
        # arg can't leave the notebook in a half-updated state.
        new_figsize = None if figsize is None else _check_figsize(figsize)

        def _num(name, val, lo=0.0, hi=None):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"{name} must be numeric, got {type(val).__name__}")
            if val < lo or (hi is not None and val > hi):
                rng = f">= {lo}" if hi is None else f"in [{lo}, {hi}]"
                raise ValueError(f"{name} must be {rng}, got {val}")
            return val

        updates = {}
        if marker is not _UNSET:
            if isinstance(marker, str) and marker.lower() == 'map':
                updates['marker'] = _MARKER_BY_INDEX
            elif validate_marker(marker):
                updates['marker'] = marker
            else:
                valid = ', '.join(sorted(map(str, MARKER_MAP_MPL_TO_PLOTLY)))
                raise ValueError(
                    f"Invalid marker {marker!r}. Use None (off), 'map' "
                    f"(per-index), or one of: {valid}")
        if markersize is not None: updates['markersize'] = _num('markersize', markersize)
        if linewidth  is not None: updates['linewidth']  = _num('linewidth', linewidth)
        if edgewidth  is not None: updates['edgewidth']  = _num('edgewidth', edgewidth)
        if alpha      is not None: updates['alpha']      = _num('alpha', alpha, 0.0, 1.0)
        for _name, _val in (('alpha_marker', alpha_marker), ('alpha_line', alpha_line)):
            if _val is not _UNSET:
                updates[_name] = None if _val is None else _num(_name, _val, 0.0, 1.0)
        if marker_interval is not _UNSET:
            updates['marker_interval'] = _check_marker_interval(marker_interval)
        if linestyle  is not None:
            if not (validate_linestyle(linestyle)
                    or linestyle in LINESTYLE_MAP_MPL_TO_PLOTLY.values()):
                valid = ', '.join(sorted(map(str, LINESTYLE_MAP_MPL_TO_PLOTLY)))
                raise ValueError(f"Invalid linestyle '{linestyle}'. Valid: {valid}")
            updates['linestyle'] = linestyle
        if edge_color is not None:
            if not validate_color(edge_color):
                raise ValueError(f"edge_color must be a color string, got {edge_color!r}")
            updates['edge_color'] = edge_color
        if hue_palette is not None:
            if not isinstance(hue_palette, str):
                raise TypeError("hue_palette must be a Plotly colorscale name "
                                f"(e.g. 'Viridis'), got {type(hue_palette).__name__}")
            updates['hue_palette'] = hue_palette
        if sig_figs is not None and decimals is not None:
            raise ValueError("Pass either sig_figs or decimals, not both.")
        if sig_figs is not None:
            if isinstance(sig_figs, bool) or not isinstance(sig_figs, int) or sig_figs < 1:
                raise ValueError(f"sig_figs must be a positive integer, got {sig_figs!r}")
            updates['sig_figs'] = sig_figs
            updates['decimals'] = None        # the two are alternatives
        if decimals is not None:
            if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0:
                raise ValueError(f"decimals must be a non-negative integer, got {decimals!r}")
            updates['decimals'] = decimals
            updates['sig_figs'] = None
        if fill is not None:
            s = str(fill).lower()
            if s in ('true', '1', 't', 'on'):
                updates['fill'] = True
            elif s in ('false', '0', 'f', 'off'):
                updates['fill'] = False
            else:
                raise ValueError(f"Invalid value for fill: {fill}")

        # ---- Figure / per-call plotting defaults ---------------------------
        pd_updates = {}
        if 'alpha' in updates:
            pd_updates['alpha'] = updates['alpha']  # also seeds histogram opacity
        if legend is not None:
            pd_updates['legend'] = _check_legend(legend)
        for _name, _val in (('suppress_legends', suppress_legends),
                            ('legend_scroll', legend_scroll)):
            if _val is not None:
                pd_updates[_name] = _check_bool(_name, _val)
        for _name, _val in (('ncols', ncols), ('nrows', nrows)):
            if _val is not None:
                pd_updates[_name] = _check_positive_int(_name, _val)
        for _name, _val in (('hspace', hspace), ('vspace', vspace)):
            if _val is not None:
                _parse_spacing(_name, _val)   # validates; the raw value is stored
                pd_updates[_name] = _val
        for _name, _val in (('title_gap', title_gap), ('legend_gap', legend_gap)):
            if _val is not None:
                pd_updates[_name] = _check_gap(_name, _val)
        if barmode is not None:
            valid = ('group', 'stack', 'overlay', 'relative')
            if barmode not in valid:
                raise ValueError(f"barmode must be one of {valid}, got {barmode!r}")
            pd_updates['barmode'] = barmode
        # Chart-mode defaults validated leniently — Plotly/pandas reject bad values
        # at draw time, so we don't track their allowed-value lists here.
        if agg      is not None: pd_updates['agg']      = agg
        if histfunc is not None: pd_updates['histfunc'] = histfunc
        if histnorm is not None: pd_updates['histnorm'] = histnorm
        if boxmode  is not None: pd_updates['boxmode']  = boxmode
        if points   is not None: pd_updates['points']   = points

        # All validation passed — commit.
        if new_figsize is not None:
            self.figsize = new_figsize
        self.default_format.update(updates)
        self._plot_defaults.update(pd_updates)

    def reg_info(self, uset_slice=None):
        """Print the regression type, equation, and fit stats (R², RMSE, MAE) for each dataset."""
        KIND_LABELS = {
            'poly':   lambda p: "Linear (degree 1)" if p == 1 else f"Polynomial (degree {p})",
            'log':    lambda p: "Logarithmic",
            'exp':    lambda p: "Exponential",
            'power':  lambda p: "Power law",
            'lowess': lambda p: f"LOWESS (frac={p})",
            'spline': lambda p: "Cubic spline",
            'ma':     lambda p: f"Moving average (window={p})" if p else "Moving average",
        }

        def _fit_regression(kind, param, ds, x_col, y_col, label):
            formula = label if kind not in ('poly', 'log', 'exp', 'power') else None
            if kind is None or x_col is None or y_col is None:
                return formula, None
            if x_col not in ds.columns or y_col not in ds.columns:
                return formula, None
            df = ds.cols([x_col, y_col])
            try:
                df_c = df.dropna(subset=[x_col, y_col]).sort_values(by=x_col)
                x = df_c[x_col].to_numpy(dtype=float)
                y = df_c[y_col].to_numpy(dtype=float)
                if len(x) < 2:
                    return formula, None

                y_pred = None

                def _term(c, power, first):
                    exp_str = {0: '', 1: 'x', 2: 'x²', 3: 'x³', 4: 'x⁴', 5: 'x⁵'}.get(power, f'x^{power}')
                    if first:
                        return f"{c:.4g}{exp_str}"
                    return (f"+ {c:.4g}" if c >= 0 else f"- {abs(c):.4g}") + exp_str

                if kind == 'poly':
                    order = int(param) if param else 1
                    if len(x) < order + 1:
                        return formula, None
                    p = np.poly1d(np.polyfit(x, y, order))
                    y_pred = p(x)
                    parts = [_term(c, order - i, i == 0) for i, c in enumerate(p.coeffs)]
                    formula = "y = " + " ".join(parts)

                elif kind == 'log':
                    mask = x > 0
                    if mask.sum() < 2:
                        return formula, None
                    a, b = np.polyfit(np.log(x[mask]), y[mask], 1)
                    y_pred = np.where(x > 0, a * np.log(np.where(x > 0, x, 1)) + b, np.nan)
                    b_part = f"+ {b:.4g}" if b >= 0 else f"- {abs(b):.4g}"
                    formula = f"y = {a:.4g}·ln(x) {b_part}"

                elif kind == 'exp':
                    mask = y > 0
                    if mask.sum() < 2:
                        return formula, None
                    b, log_a = np.polyfit(x[mask], np.log(y[mask]), 1)
                    A = np.exp(log_a)
                    y_pred = A * np.exp(b * x)
                    formula = f"y = {A:.4g}·e^({b:.4g}x)"

                elif kind == 'power':
                    mask = (x > 0) & (y > 0)
                    if mask.sum() < 2:
                        return formula, None
                    b, log_a = np.polyfit(np.log(x[mask]), np.log(y[mask]), 1)
                    A = np.exp(log_a)
                    y_pred = np.where(x > 0, A * np.power(np.where(x > 0, x, 1), b), np.nan)
                    formula = f"y = {A:.4g}·x^{b:.4g}"

                elif kind == 'lowess':
                    try:
                        from statsmodels.nonparametric.smoothers_lowess import lowess
                        frac = float(param) if param is not None else 0.3
                        y_pred = lowess(y, x, frac=frac, return_sorted=True)[:, 1]
                    except ImportError:
                        return formula, None

                elif kind == 'spline':
                    from scipy.interpolate import UnivariateSpline
                    k = max(1, min(5, int(param) if param else 3))
                    ux, uidx = np.unique(x, return_index=True)
                    if len(ux) < k + 1:
                        return formula, None
                    y_pred = UnivariateSpline(ux, y[uidx], k=k)(x)

                elif kind == 'ma':
                    window = int(param) if param else max(3, len(x) // 20)
                    window = max(2, min(window, len(x)))
                    y_pred = pd.Series(y).rolling(window=window, center=True, min_periods=1).mean().to_numpy()

                if y_pred is not None:
                    valid = ~(np.isnan(y) | np.isnan(y_pred))
                    y_v, yp_v = y[valid], y_pred[valid]
                    if len(y_v) >= 2:
                        ss_res = np.sum((y_v - yp_v) ** 2)
                        ss_tot = np.sum((y_v - np.mean(y_v)) ** 2)
                        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None
                        return formula, {
                            'n':    int(valid.sum()),
                            'r2':   r2,
                            'rmse': float(np.sqrt(np.mean((y_v - yp_v) ** 2))),
                            'mae':  float(np.mean(np.abs(y_v - yp_v))),
                        }

            except Exception:
                pass

            return formula, None

        lx, ly = self.last_x, self.last_y
        x_col = lx[0] if isinstance(lx, list) else lx
        y_col = ly[0] if isinstance(ly, list) else ly

        result = {}
        for ds in (self.sets if uset_slice is None or uset_slice == 'all'
                   else self._get_uset_slice(uset_slice)):
            raw = ds.reg_order
            kind, param = _parse_reg_spec(raw)
            label = KIND_LABELS.get(kind, lambda p: str(kind))(param) if kind is not None else None
            formula, stats = _fit_regression(kind, param, ds, x_col, y_col, label)
            result[ds.index] = {'raw': raw, 'kind': kind, 'param': param, 'label': label, 'formula': formula, 'stats': stats}

        any_reg = any(v['kind'] is not None for v in result.values())
        xy_header = f"Regression info for y='{y_col}' vs x='{x_col}':" if (x_col and y_col) \
            else "Regression info (no prior x/y columns set):"
        print(xy_header)
        for idx, info in result.items():
            ds = self.sets[idx]
            reg_str = info['label'] or "None"
            formula_str = f"  →  {info['formula']}" if info['formula'] else ""
            print(f"Set {idx} ({ds.title}) [y='{y_col}' vs x='{x_col}']: {reg_str}{formula_str}")
            if info['stats']:
                s = info['stats']
                r2_str = f"R²={s['r2']:.4f}" if s['r2'] is not None else "R²=N/A"
                print(f"   {r2_str}   RMSE={s['rmse']:.4g}   MAE={s['mae']:.4g}   n={s['n']}")

        if not any_reg:
            print("No regression functions are currently set.")

        return result

    def set_display_parms(self, uset_slice, parms):
        """
        Update the display parameters (columns shown on hover) for the specified dataset(s).
        """
        if not isinstance(parms, list):
            parms = [parms]
            
        for ds in self._get_uset_slice(uset_slice):
            ds.display_parms = parms

    def toggle_darkmode(self, state=None):
        """
        Toggle between dark and light mode for plots.
        state: bool (optional) - Force specific state (True=Dark, False=Light)
        """
        if state is not None:
            self.darkmode = bool(state)
        else:
            self.darkmode = not self.darkmode
            
        mode = "Dark" if self.darkmode else "Light"
        print(f"Plot theme set to: {mode} Mode")

    def _template_name(self):
        """Plotly template for the active (plot_style, darkmode) pair."""
        if self.plot_style == 'matplotlib':
            return _MPL_TEMPLATE_DARK if self.darkmode else _MPL_TEMPLATE
        return "plotly_dark" if self.darkmode else "plotly_white"

    def _apply_style_defaults(self, style):
        """Install a plot style's *defaults*: color_map, the per-dataset format
        entries the style owns, and its preferred font sizes.

        Deliberately does not touch already-loaded datasets (that is
        ``set_plot_style``'s ``sets`` argument) or the figure layout (that is
        ``_template_name``, applied in ``_finalize``). Reverting to 'plotly'
        restores only the keys a style owns, so unrelated
        ``set_default_format`` choices survive a style switch.
        """
        self._plot_style = style   # not the plot_style property: that restyles sets
        if style == 'matplotlib':
            self.color_map = list(MPL_COLOR_CYCLE)
            self.default_format.update(MPL_DATASET_FORMAT)
            self._style_font_defaults = dict(MPL_FONT_SIZES)
        else:
            self.color_map = px.colors.qualitative.Plotly
            for key in MPL_DATASET_FORMAT:
                self.default_format[key] = _DATASET_FORMAT_DEFAULTS[key]
            self._style_font_defaults = {}

    def set_plot_style(self, style=DEFAULT_PLOT_STYLE, sets=True):
        """Switch the overall look of the figures between Matplotlib's and
        Plotly's.

        ``'matplotlib'`` is what a notebook starts with: plots approximate
        Matplotlib's defaults — white (or black, in dark mode) plot area framed
        by spines on all four sides, outward ticks, no zero lines, a gray grid,
        DejaVu Sans at Matplotlib's point sizes, the tab10 color cycle, and
        viridis for contours. ``'plotly'`` opts into Plotly's own house style
        instead, which is how unichart drew before plot styles existed.

        The style is orthogonal to :meth:`toggle_darkmode` — both styles have a
        light and a dark variant — and to the rest of the formatting API: any
        explicit ``color``/``markersize``/``set_font_sizes``/``var_format``
        value you set afterward still wins.

        Parameters
        ----------
        style : str
            ``'matplotlib'`` (the default; also ``'mpl'``, ``'plt'``,
            ``'pyplot'``) or ``'plotly'``. ``'default'`` and ``'reset'`` name
            whichever style unichart ships with, currently ``'matplotlib'``.
        sets : bool
            Re-derive the **already loaded** datasets' color, markersize and
            hue palette from the new style, so a switch takes effect on data you
            loaded earlier. This clears manual ``uc.color(...)`` /
            ``uc.markersize(...)`` / ``uc.hue_palette(...)`` overrides on those
            sets — pass ``sets=False`` to keep them (only future loads and the
            layout then follow the new style).

        Notes
        -----
        Two things stay outside the style. Matplotlib draws line plots without
        markers while unichart assigns one per dataset — turn them off with
        ``uc.set_default_format(marker=None)`` if you want that too. And
        ``dashboard`` panels override the figure font with the board's UI font
        so charts and chrome read as one surface, so the DejaVu font (only) is
        not carried into dashboards.

        Examples
        --------
        uc.set_plot_style('plotly')                  # Plotly's native look
        uc.set_plot_style('plotly', sets=False)      # ...keeping hand-set colors
        uc.set_plot_style('matplotlib')              # back to the default look
        uc.plot_style = 'plotly'                     # the same, as an attribute
        """
        resolved = self._set_plot_style(style, sets)
        print(f"Plot style set to: {resolved}"
              f"{' (existing datasets restyled)' if sets and self.sets else ''}")

    def _set_plot_style(self, style, sets=True):
        """:meth:`set_plot_style` without the message, shared with the
        ``plot_style`` attribute. Returns the resolved style name."""
        key = style.strip().lower() if isinstance(style, str) else None
        resolved = _PLOT_STYLE_ALIASES.get(key)
        if resolved is None:
            valid = ', '.join(sorted(set(_PLOT_STYLE_ALIASES)))
            raise ValueError(f"Unknown plot style {style!r}. Valid names: {valid}")

        self._apply_style_defaults(resolved)
        if sets:
            for ds in self.sets:
                self._reset_set_attrs(ds, ('color', 'markersize', 'hue_palette'))
        return resolved


    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    def delta(self, base_idx, study_indices, align_on=None, delta_parms=None,
              passed_parms=None, keep_parms=None,
              direction='nearest', tolerance=None,
              x_ins=None, interp='both', kind=None, name_as_study=False,
              name_by='index', match='nearest'):
        """Compute deltas (absolute and %) between each study dataset and the base.

        The resulting delta dataset is anchored on the STUDY dataset's rows: every
        column of the study set is carried through under its original name. On top
        of that, for each delta parameter ``P`` the result gains:

            DL_<P>      study value minus base value
            DLPCT_<P>   100 * (study - base) / base   (NaN where base == 0)

        Each ``DLPCT_<P>`` is given the unit ``'%'`` (as ``unit('DLPCT_<P>',
        '%')`` would), so its tick labels read ``5%``; this replaces any unit
        set for that name. When ``P`` has a unit, ``DL_<P>`` gets the same one,
        unless ``DL_<P>`` already has a unit of its own.

        Base-side values are surfaced only under a standardized ``<name>_BASE``
        name, via two complementary controls — nothing from the base set is
        added under any other name:

            keep_parms    keep the raw base value of selected *delta* parameters
                          (a subset of delta_parms, or True / 'all' for all of them)
            passed_parms  pass through additional base columns for context

        The delta set inherits the study set's styling — color, marker,
        linestyle, markersize, linewidth, edgewidth, alpha, edge color, fill,
        hue/hue palette/hue order, style, display_parms and sort order — so it
        reads as a visual continuation of the study series it was derived from.
        Only appearance is carried over: ``reg_order`` is not inherited (the
        delta gets no trendline unless you set one), nor is ``plot_type`` (a
        delta always starts as a scatter), and its title and index are its own.
        A column-referencing option is only carried over when that column
        survives into the result.
        Restyle it like any other set (``uc.linestyle(idx, ...)``), or undo an
        inherited attribute with that setter's ``'reset'`` (``uc.linestyle(idx,
        'reset')``). Pass ``name_as_study=True`` to also title it after the
        study set.

        Matching rows
        -------------
        ``align_on`` names the key column(s) that pair each study row with base
        data, and ``match`` says how:

            'nearest'  (default) the base row whose key is closest. With one
                       ordered key this is a ``merge_asof`` honoring
                       ``direction`` and ``tolerance``. With several ordered
                       keys — e.g. ``align_on=['altitude', 'mach_number']`` to
                       compare across a flight envelope — it is the nearest
                       base point in key space, each key scaled by the base
                       set's span so feet and Mach weigh equally.
            'interp'   base values interpolated at each study row's key(s):
                       piecewise-linear for one key, linear over a Delaunay
                       triangulation of the (scaled) keys for several. Use it
                       when the two sets were not sampled at the same points.
                       Study rows outside the base's range (one key) or convex
                       hull (several keys) get NaN rather than an
                       extrapolation.
            'exact'    keys must be equal (a left join). For integer or
                       categorical test-point IDs; floats rarely compare equal.
            'row'      no key: study row *i* pairs with base row *i*, in each
                       set's current order. For sets with no usable index
                       column that list the same conditions in the same order.
                       ``align_on`` is ignored.

        Non-numeric keys (strings, categoricals) are always matched exactly,
        and the ordered keys are matched within each such group — e.g.
        ``align_on=['config', 'alpha']`` pairs each study row with the nearest
        ``alpha`` of the base rows sharing its ``config``.

        Parameters
        ----------
        base_idx : int
            Index of the baseline (reference) dataset.
        study_indices : int | list | 'all'
            Dataset(s) to compare against the base. The base itself is always skipped.
        align_on : str | list | None
            Key column(s) to align on. Defaults to last_x. Ignored when
            ``match='row'``.
        delta_parms : str | list | None
            Columns to compute deltas for. Defaults to last_y.
        passed_parms : str | list | None
            Extra BASE column(s) to carry into the result as ``<name>_BASE``.
            Intended for context columns that are not themselves being deltaed.
        keep_parms : str | list | bool | None
            Which delta parameters' raw BASE values to keep, as ``<name>_BASE``.
            Pass a subset of delta_parms, or True / 'all' to keep every one.
            None / False keeps no base values (only the deltas and study columns).
        match : 'nearest' | 'interp' | 'exact' | 'row'
            How study rows are paired with base data (see *Matching rows*).
        direction : 'nearest' | 'forward' | 'backward'
            Passed to merge_asof — controls which base row matches each study row.
            Only applies to ``match='nearest'`` with a single ordered key.
        tolerance : numeric | dict | None
            Maximum allowed distance between matched key values; rows with no
            base row that close get NaN. A dict gives a tolerance per key, in
            that key's units (``{'altitude': 500, 'mach_number': 0.02}``); a
            scalar applies to every key. Only used by ``match='nearest'``.

        Interpolation mode (``x_ins``)
        ------------------------------
        By default the result is anchored on the study dataset's rows. Pass
        ``x_ins`` to instead place the result rows at exactly the requested
        ``align_on`` values, reading the base and/or study values off an
        interpolated curve at each point — mirroring :meth:`table`'s
        interpolation.

        x_ins : scalar | list | dict | DataFrame | None
            ``align_on`` values that define the rows of the new dataset; every
            key must be numeric. With one key, a scalar or list. With several,
            a DataFrame or dict holding each key (``{'altitude': [...],
            'mach_number': [...]}``) or a list of ``(altitude, mach)`` tuples in
            ``align_on`` order. ``None`` (default) anchors on the study rows.
        interp : 'base' | 'study' | 'both'
            Which side(s) to interpolate onto ``x_ins`` (default ``'both'``).
            The non-selected side — and any non-numeric column on either side —
            is read from the row whose key is nearest each requested point.
            Note every column of an interpolated side is fitted, including
            study context columns that are not delta parameters, since the whole
            row is synthetic. With several keys, points outside a side's convex
            hull read NaN.
        kind : str | tuple | None
            Regression/interpolation spec applied to the interpolated side(s),
            accepting the same specs as ``reg_order`` (e.g. ``'poly2'``, ``'log'``,
            ``'exp'``, ``'power'``, ``(kind, param)`` tuples). When ``None`` each
            side falls back to its own dataset's ``reg_order``; when no spec is
            set at all, values are interpolated piecewise-linearly through the raw
            points. Regression specs are one-dimensional, so with several keys
            the interpolation is always linear over the triangulated keys. The
            result gains ``BASE_METHOD`` / ``STUDY_METHOD`` columns naming how
            each side's numeric values were produced (the regression label,
            ``'Table'`` for 1-D linear interpolation, ``'Linear ND'`` for
            several keys, or ``'Nearest'``). Only used when ``x_ins`` is given.
        name_as_study : bool
            When ``True``, title each delta set after its study set instead of the
            default ``'Set {study} rel. to Set {base}'``. The study set's
            formatting is inherited regardless of this flag.
        name_by : 'index' | 'name'
            What identifies each set in the default title: ``'index'`` (default)
            uses the set indices, ``'name'`` uses the set titles. Ignored when
            ``name_as_study=True``.
        """
        from scipy.spatial import cKDTree, Delaunay
        from scipy.interpolate import LinearNDInterpolator

        if match not in ('nearest', 'interp', 'exact', 'row'):
            raise ValueError("match must be 'nearest', 'interp', 'exact' or 'row'.")
        if direction not in ('nearest', 'forward', 'backward'):
            raise ValueError("direction must be 'nearest', 'forward' or 'backward'.")
        if x_ins is not None and interp not in ('base', 'study', 'both'):
            raise ValueError("interp must be 'base', 'study', or 'both'.")
        if x_ins is not None and match in ('exact', 'row'):
            raise ValueError(f"x_ins places rows at requested align_on values, so it "
                             f"cannot be combined with match='{match}'.")
        if name_by not in ('index', 'name', 'title', 'settitle'):
            raise ValueError("name_by must be 'index' or 'name'.")

        # Resolve the alignment key(s). 'row' pairs rows by position and has none.
        if match == 'row':
            if align_on is not None:
                print("Note: match='row' pairs rows by position — ignoring align_on.")
            keys = []
        else:
            if align_on is None:
                lx = self.last_x
                align_on = lx[0] if isinstance(lx, list) else lx
            if align_on is None:
                raise ValueError("align_on is required when no prior plot exists "
                                 "(or pass match='row' to pair rows by position).")
            keys = (list(dict.fromkeys(align_on)) if isinstance(align_on, (list, tuple))
                    else [align_on])
            if not keys:
                raise ValueError("align_on must name at least one column.")

        # Resolve delta_parms from last plot state
        if delta_parms is None:
            ly = self.last_y
            delta_parms = ly if isinstance(ly, list) else ([ly] if ly is not None else [])
        if not isinstance(delta_parms, list):
            delta_parms = [delta_parms]
        delta_parms = [p for p in delta_parms if p is not None]
        if not delta_parms:
            raise ValueError("delta_parms is required when no prior plot exists.")

        # The keys are merge keys, not delta targets. If one slipped into
        # delta_parms (e.g. a SETNUMBER/INDEX column that is also last_x, or an
        # explicit list that includes the align column), drop it — the base side
        # keeps the keys un-renamed, so a '<key>_BASE' column never exists and
        # deltaing a key against itself is meaningless.
        key_parms = [p for p in delta_parms if p in keys]
        if key_parms:
            print(f"Note: {key_parms} {'is an alignment key' if len(key_parms) == 1 else 'are alignment keys'}, "
                  f"not a delta parameter — ignoring in delta_parms.")
            delta_parms = [p for p in delta_parms if p not in keys]
            if not delta_parms:
                raise ValueError(
                    "delta_parms contained only alignment columns; nothing to delta.")

        # Normalize study-side passthrough specs
        def _as_list(v):
            if v is None:
                return []
            return list(v) if isinstance(v, (list, tuple, set)) else [v]
        passed_parms = _as_list(passed_parms)

        # keep_parms: True/'all' -> every delta parm; None/False -> none; else a subset.
        if keep_parms is True or (isinstance(keep_parms, str) and keep_parms.lower() == 'all'):
            keep_parms = list(delta_parms)
        elif keep_parms is None or keep_parms is False:
            keep_parms = []
        else:
            keep_parms = _as_list(keep_parms)

        if not (0 <= base_idx < len(self.sets)):
            raise IndexError(f"base_idx {base_idx} is out of range (have {len(self.sets)} datasets).")

        base_ds = self.sets[base_idx]
        missing_keys = [k for k in keys if k not in base_ds.columns]
        if missing_keys:
            raise ValueError(f"align_on column(s) {missing_keys} not found in base "
                             f"dataset '{base_ds.title}'.")

        # Ordered keys (numbers, datetimes, timedeltas) are matched by distance;
        # the rest (strings, categoricals) are matched exactly, as groups.
        def _is_ordered(s):
            return ((pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))
                    or pd.api.types.is_datetime64_any_dtype(s)
                    or pd.api.types.is_timedelta64_dtype(s))
        ord_keys = [k for k in keys if _is_ordered(base_ds[k])]
        cat_keys = [k for k in keys if k not in ord_keys]

        if x_ins is not None:
            bad = [k for k in keys if k not in ord_keys
                   or not pd.api.types.is_numeric_dtype(base_ds[k])]
            if bad:
                raise ValueError(
                    f"x_ins interpolation requires numeric align_on; {bad} "
                    f"{'is' if len(bad) == 1 else 'are'} not numeric in base dataset "
                    f"'{base_ds.title}'.")
        if match == 'interp' and not ord_keys:
            raise ValueError("match='interp' needs at least one numeric align_on column; "
                             "use match='exact' for purely categorical keys.")
        mode = match
        if mode == 'nearest' and keys and not ord_keys:
            print(f"Note: align_on {keys} has no numeric key to measure distance on — "
                  f"matching exactly.")
            mode = 'exact'
        if mode == 'nearest' and len(ord_keys) > 1 and direction != 'nearest':
            raise ValueError(f"direction='{direction}' only applies to a single ordered "
                             f"align_on key; with {ord_keys} use direction='nearest'.")
        if tolerance is not None and mode != 'nearest':
            print(f"Note: tolerance only applies to match='nearest' — ignored for "
                  f"match='{mode}'.")
        if isinstance(tolerance, dict):
            unknown = sorted(set(tolerance) - set(ord_keys))
            if unknown:
                print(f"Warning: tolerance given for non-ordered or unknown key(s) "
                      f"(ignored): {unknown}")

        def _key_float(s):
            """An ordered key column as float (datetimes as ns), NaN for missing."""
            if isinstance(s.dtype, pd.DatetimeTZDtype):
                s = s.dt.tz_convert('UTC').dt.tz_localize(None)
            if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
                out = s.to_numpy().view('int64').astype(float)
                out[s.isna().to_numpy()] = np.nan
                return out
            return s.to_numpy(dtype=float, na_value=np.nan)

        def _key_matrix(df, cols, scale):
            """(n, k) float matrix of the key columns, each divided by its scale."""
            if not len(cols):
                return np.empty((len(df), 0))
            return np.column_stack([_key_float(df[c]) for c in cols]) / scale

        def _tol_float(t):
            if isinstance(t, (pd.Timedelta, np.timedelta64)) or hasattr(t, 'total_seconds'):
                return float(pd.Timedelta(t).value)
            return float(t)

        # Each ordered key's span in the base set: N-D distances, tolerances and
        # triangulations all work in these units, so altitude (ft) and Mach
        # carry equal weight.
        def _spans(df, cols):
            out = []
            for c in cols:
                v = _key_float(df[c])
                v = v[np.isfinite(v)]
                span = float(v.max() - v.min()) if v.size else 0.0
                out.append(span if span > 0 else 1.0)
            return np.asarray(out, dtype=float)
        scale = _spans(base_ds.cols(ord_keys), ord_keys) if ord_keys else np.empty(0)

        tol_vec = None
        if tolerance is not None and mode == 'nearest' and ord_keys:
            t = [tolerance.get(k) if isinstance(tolerance, dict) else tolerance
                 for k in ord_keys]
            tol_vec = np.array([np.inf if v is None else _tol_float(v) for v in t]) / scale

        def _read_at(src, cols, P, Q, do_interp, tol=None):
            """Read ``cols`` of ``src`` at query points ``Q``.

            ``P`` holds ``src``'s scaled key coordinates (all finite), ``Q`` the
            scaled query points (rows with NaN read NaN). Numeric columns with
            ``do_interp`` are interpolated (1-D linear, or linear over a
            Delaunay triangulation for several keys) and read NaN outside the
            data; everything else takes the nearest row, gated by ``tol``.
            Returns ``({col: Series indexed 0..m-1}, set of method labels)``.
            """
            m, k = Q.shape
            q_ok = np.isfinite(Q).all(axis=1) if k else np.ones(m, bool)
            out, methods = {}, set()
            if not len(src) or not q_ok.any():
                for c in cols:
                    out[c] = pd.Series(np.nan, index=range(m))
                return out, methods
            src = src.reset_index(drop=True)
            near = np.full(m, -1, dtype=np.intp)
            _, idx = cKDTree(P).query(Q[q_ok])
            ok = np.ones(len(idx), bool)
            if tol is not None:
                ok = (np.abs(Q[q_ok] - P[idx]) <= tol * (1 + 1e-12)).all(axis=1)
            near[np.flatnonzero(q_ok)[ok]] = idx[ok]

            tri = None
            for c in cols:
                col = src[c]
                numeric = (pd.api.types.is_numeric_dtype(col)
                           and not pd.api.types.is_bool_dtype(col))
                if not (do_interp and numeric):
                    out[c] = col.reindex(near).reset_index(drop=True)
                    if numeric:
                        methods.add('Nearest')
                    continue
                y = col.to_numpy(dtype=float, na_value=np.nan)
                y_ok = np.isfinite(y)
                vals = np.full(m, np.nan)
                if k == 1:
                    if y_ok.any():
                        # Average repeated keys so np.interp sees a strictly
                        # increasing abscissa.
                        g = pd.Series(y[y_ok]).groupby(P[y_ok, 0]).mean()
                        vals[q_ok] = np.interp(Q[q_ok, 0], g.index.to_numpy(), g.to_numpy(),
                                               left=np.nan, right=np.nan)
                    methods.add('Linear')
                else:
                    try:
                        if y_ok.all():
                            if tri is None:
                                tri = Delaunay(P)
                            t = tri
                        else:
                            t = Delaunay(P[y_ok])
                        vals[q_ok] = LinearNDInterpolator(t, y[y_ok])(Q[q_ok])
                        methods.add('Linear ND')
                    except Exception as e:   # too few / degenerate points (Qhull)
                        print(f"Warning: cannot triangulate '{c}' over {ord_keys} "
                              f"({type(e).__name__}); reading the nearest point instead.")
                        out[c] = col.reindex(near).reset_index(drop=True)
                        methods.add('Nearest')
                        continue
                out[c] = pd.Series(vals, index=range(m))
            return out, methods

        def _match_by_points(df_study, df_base, val_cols, do_interp, tol):
            """Base ``val_cols`` read at each study row, ordered keys matched
            within each group of exactly-equal categorical keys."""
            n = len(df_study)
            if cat_keys:
                gkey = cat_keys if len(cat_keys) > 1 else cat_keys[0]
                s_groups = df_study.groupby(gkey, sort=False, dropna=False).indices
                b_groups = df_base.groupby(gkey, sort=False, dropna=False).indices
            else:
                s_groups = {None: np.arange(n)}
                b_groups = {None: np.arange(len(df_base))}
            Q_all = _key_matrix(df_study, ord_keys, scale)
            P_all = _key_matrix(df_base, ord_keys, scale)
            pieces = {c: [] for c in val_cols}
            for g, s_pos in s_groups.items():
                b_pos = b_groups.get(g, np.empty(0, dtype=np.intp))
                P = P_all[b_pos]
                fin = np.isfinite(P).all(axis=1)
                vals, _ = _read_at(df_base.iloc[b_pos[fin]], val_cols, P[fin],
                                   Q_all[s_pos], do_interp, tol)
                for c in val_cols:
                    pieces[c].append(vals[c].set_axis(s_pos))
            return pd.DataFrame(
                {c: pd.concat(pieces[c]).sort_index().reindex(range(n)) for c in val_cols},
                index=range(n))

        # Parse multi-key x_ins into an (m, k) array of raw key values.
        x_arr = None
        if x_ins is not None:
            if len(keys) == 1:
                x_arr = np.atleast_1d(x_ins).astype(float)
            else:
                if isinstance(x_ins, (dict, pd.DataFrame)):
                    xi = pd.DataFrame(x_ins)
                    gone = [k for k in keys if k not in xi.columns]
                    if gone:
                        raise ValueError(f"x_ins is missing align_on key(s) {gone}.")
                    x_arr = xi[keys].to_numpy(dtype=float)
                else:
                    x_arr = np.asarray(x_ins, dtype=float)
                    if x_arr.ndim == 1:
                        x_arr = x_arr.reshape(1, -1)
                    if x_arr.ndim != 2 or x_arr.shape[1] != len(keys):
                        raise ValueError(
                            f"x_ins must give a value for each of the {len(keys)} align_on "
                            f"keys {keys} — a DataFrame/dict of columns, or a list of "
                            f"{len(keys)}-tuples.")
                if kind is not None:
                    print("Note: regression specs (kind) are one-dimensional — with several "
                          "align_on keys, x_ins reads values linearly over the triangulated keys.")

        def _nearest_key(src_df, xcol):
            """Sort permutation and sorted x for ``xcol`` — computed once per side
            and shared by every `_read_col_at` nearest lookup on that side."""
            x = src_df[xcol].to_numpy(dtype=float)
            order = np.argsort(x)
            return order, x[order]

        def _read_col_at(src_df, xcol, ycol, x_arr, do_interp, spec, order, x_sorted):
            """Read ``ycol`` from ``src_df`` at the ``x_arr`` positions of ``xcol``.

            Numeric columns on an interpolated side are read off the regression
            curve (``spec``) when one fits, else by 1-D linear interpolation
            through the raw points. Non-numeric columns, and any column on a
            non-interpolated side, carry the value from the row whose ``xcol`` is
            nearest each requested point (``order``/``x_sorted`` from
            ``_nearest_key``). Returns ``(values, method_label)``.
            """
            col = src_df[ycol]
            if do_interp and pd.api.types.is_numeric_dtype(col):
                rx, ry, fit_label = (_calculate_regression(src_df, xcol, ycol, spec)
                                     if spec else (None, None, None))
                if rx is not None:
                    return np.interp(x_arr, rx, ry), fit_label
                return table_read(src_df, xcol, ycol, x_arr, kind='linear'), 'Table'
            y_sorted = col.to_numpy()[order]
            if len(x_sorted) == 1:
                nearest = np.zeros(len(x_arr), dtype=np.intp)
            else:
                idx = np.clip(np.searchsorted(x_sorted, x_arr), 1, len(x_sorted) - 1)
                left, right = x_sorted[idx - 1], x_sorted[idx]
                nearest = np.where(x_arr - left <= right - x_arr, idx - 1, idx)
                # Among duplicate x values take the first occurrence, matching the
                # full argmin scan this replaces.
                nearest = np.searchsorted(x_sorted, x_sorted[nearest], side='left')
            return y_sorted[nearest], 'Nearest'

        # Exclude the base from study targets to avoid a trivial zero-delta set
        targets = [ds for ds in self._get_uset_slice(study_indices) if ds.index != base_idx]
        if not targets:
            print("No study datasets to process (base dataset excluded if present in selection).")
            return []

        # --- Base side: the reference. Only its column labels are needed up front,
        # to resolve which delta parms exist on both sides; the base's values are
        # pulled per study as a narrow '<name>_BASE' slice inside the loop. The
        # result now carries the STUDY set, so the full-width prep is per-study.
        base_cols = list(base_ds.columns)

        # One ordered key + nearest is a merge_asof (honors direction); sort on
        # that key. Otherwise sort on the keys for a tidy result; 'row' keeps
        # each set's own order, since position IS the alignment.
        asof = mode == 'nearest' and len(ord_keys) == 1 and x_ins is None
        sort_cols = ord_keys if asof else keys

        created = []

        for study_ds in targets:
            study_cols = study_ds.columns
            missing = [k for k in keys if k not in study_cols]
            if missing:
                print(f"Warning: skipping '{study_ds.title}' — align_on column(s) "
                      f"{missing} not found.")
                continue
            if x_ins is not None:
                bad = [k for k in keys if not pd.api.types.is_numeric_dtype(study_ds[k])]
                if bad:
                    print(f"Warning: skipping '{study_ds.title}' — x_ins interpolation needs "
                          f"numeric align_on, but {bad} not numeric there.")
                    continue
            bad = [k for k in ord_keys if not _is_ordered(study_ds[k])]
            if bad:
                print(f"Warning: skipping '{study_ds.title}' — align_on {bad} numeric in "
                      f"the base but not here.")
                continue

            valid_parms = [p for p in delta_parms
                           if p in base_cols and p in study_cols]
            skipped = sorted(set(delta_parms) - set(valid_parms))
            if skipped:
                print(f"Warning: skipping columns not present in both datasets: {skipped}")
            if not valid_parms:
                print(f"Warning: skipping '{study_ds.title}' — no valid delta columns found.")
                continue

            # Resolve base-side keep (a subset of delta parms) and passthrough columns.
            # Keys are always the merge keys and are never duplicated as *_BASE cols.
            keep_valid = [p for p in keep_parms if p not in keys and p in valid_parms]
            keep_dropped = [p for p in keep_parms if p not in keys and p not in valid_parms]
            if keep_dropped:
                print(f"Warning: keep_parms not among valid delta columns (ignored): "
                      f"{sorted(set(keep_dropped))}")

            passed_valid = [c for c in passed_parms
                            if c not in keys and c in base_cols]
            passed_missing = [c for c in passed_parms
                              if c not in keys and c not in base_cols]
            if passed_missing:
                print(f"Warning: passed_parms not in base '{base_ds.title}' (ignored): {passed_missing}")

            # --- Study side: every study column, sorted on the keys. ---
            # study_ds.df materializes a fresh slice of the combined frame; ownership
            # already excludes other sets' phantom columns (e.g. the DL_/DLPCT_/
            # METHOD outputs of a previous delta) from the view, so the NaN scan
            # below only spans the study set's own width. It drops the study set's
            # own genuinely all-NaN columns so they are not carried into the result
            # as empty context — but never a key or an actual delta parameter.
            study_raw = study_ds.df
            if study_raw.columns.duplicated().any():
                study_raw = study_raw.loc[:, ~study_raw.columns.duplicated()]
            df_study = (study_raw.sort_values(sort_cols, kind='stable', na_position='last')
                        if sort_cols else study_raw).reset_index(drop=True)
            study_all_nan = df_study.isna().all()
            phantom = [c for c in df_study.columns
                       if c not in keys and c not in valid_parms and study_all_nan[c]]
            if phantom:
                df_study = df_study.drop(columns=phantom)

            # --- Base side: keys + (delta parms ∪ passthroughs), renamed *_BASE. ---
            # ds.cols keeps the first occurrence of any duplicated label and only
            # copies the named columns, never the base set's full width.
            base_need = list(dict.fromkeys(keys + valid_parms + passed_valid))
            df_base = base_ds.cols(base_need)
            if sort_cols:
                df_base = df_base.sort_values(sort_cols, kind='stable', na_position='last')
            df_base = df_base.reset_index(drop=True)
            df_base = df_base.rename(
                columns={c: f"{c}_BASE" for c in df_base.columns if c not in keys})
            base_vals = [c for c in df_base.columns if c not in keys]

            # Guard against a pathological study column already named like a *_BASE col;
            # base values win for that name so the merge stays clean.
            overlap = (set(df_study.columns) & set(df_base.columns)) - set(keys)
            if overlap:
                print(f"Warning: study column(s) collide with base '*_BASE' names and were "
                      f"dropped in favor of base values: {sorted(overlap)}")
                df_study = df_study.drop(columns=list(overlap))

            # Build `merged`: keys + study columns (original names) + base
            # columns (renamed *_BASE). Every mode yields the same column shape
            # so the delta math below is shared:
            #   - asof:    nearest/forward/backward merge_asof on the study rows.
            #   - nearest (several keys) / interp: base read at each study row's
            #              key point, within each categorical-key group.
            #   - exact:   left join on the keys.
            #   - row:     positional pairing.
            #   - x_ins:   rows at the requested key values, each side read
            #              off an interpolated curve (or nearest raw row).
            base_methods = study_methods = None
            if x_ins is None:
                if asof:
                    key = ord_keys[0]
                    merge_kwargs = dict(on=key, direction=direction)
                    if cat_keys:
                        merge_kwargs['by'] = cat_keys
                    tol = tolerance.get(key) if isinstance(tolerance, dict) else tolerance
                    if tol is not None:
                        merge_kwargs['tolerance'] = tol
                    # merge_asof rejects null keys: match the keyed rows, then
                    # append the rest (already sorted last) with no base data.
                    s_ok = df_study[key].notna()
                    merged = pd.merge_asof(df_study[s_ok], df_base[df_base[key].notna()],
                                           **merge_kwargs)
                    if not s_ok.all():
                        merged = pd.concat([merged, df_study[~s_ok]], ignore_index=True)
                elif mode == 'exact':
                    dup = df_base.duplicated(keys)
                    if dup.any():
                        print(f"Warning: base '{base_ds.title}' repeats {int(dup.sum())} "
                              f"key value(s) of {keys}; using the first row of each.")
                    merged = df_study.merge(df_base[~dup], on=keys, how='left', sort=False)
                elif mode == 'row':
                    n_s, n_b = len(df_study), len(df_base)
                    if n_s != n_b:
                        print(f"Warning: '{study_ds.title}' has {n_s} rows but base "
                              f"'{base_ds.title}' has {n_b}; pairing by position "
                              f"{'leaves the extra study rows without base data' if n_s > n_b else 'drops the extra base rows'}.")
                    base_part = df_base.iloc[:n_s].reset_index(drop=True).reindex(range(n_s))
                    merged = pd.concat([df_study, base_part], axis=1)
                else:
                    base_part = _match_by_points(df_study, df_base, base_vals,
                                                 do_interp=(mode == 'interp'), tol=tol_vec)
                    merged = pd.concat([df_study, base_part], axis=1)
            elif len(keys) > 1:
                base_interp = interp in ('base', 'both')
                study_interp = interp in ('study', 'both')
                Q = x_arr / scale
                data = {k: x_arr[:, j] for j, k in enumerate(keys)}
                base_methods, study_methods = set(), set()
                for src, cols, do_i, methods in (
                        (df_study, [c for c in df_study.columns if c not in keys],
                         study_interp, study_methods),
                        (df_base, base_vals, base_interp, base_methods)):
                    P = _key_matrix(src, keys, scale)
                    fin = np.isfinite(P).all(axis=1)
                    vals, m = _read_at(src[fin], cols, P[fin], Q, do_i)
                    for c in cols:
                        data[c] = vals[c].to_numpy()
                    methods.update(m)
                merged = pd.DataFrame(data)
            else:
                align_on = keys[0]
                base_spec = kind if kind is not None else base_ds.reg_order
                study_spec = kind if kind is not None else study_ds.reg_order
                base_interp = interp in ('base', 'both')
                study_interp = interp in ('study', 'both')

                # Collect columns in a dict and build the frame once — per-column
                # df[c] = ... inserts fragment the frame (PerformanceWarning) on
                # wide study sets.
                data = {align_on: x_arr}
                base_methods, study_methods = set(), set()
                study_key = _nearest_key(df_study, align_on)
                base_key = _nearest_key(df_base, align_on)
                for c in df_study.columns:
                    if c == align_on:
                        continue
                    data[c], m = _read_col_at(
                        df_study, align_on, c, x_arr, study_interp, study_spec, *study_key)
                    if pd.api.types.is_numeric_dtype(df_study[c]):
                        study_methods.add(m)
                for c in df_base.columns:
                    if c == align_on:
                        continue
                    data[c], m = _read_col_at(
                        df_base, align_on, c, x_arr, base_interp, base_spec, *base_key)
                    if pd.api.types.is_numeric_dtype(df_base[c]):
                        base_methods.add(m)
                merged = pd.DataFrame(data)

            # Only parms that are numeric on BOTH sides can be subtracted. Anything
            # else (strings, categoricals, datetimes, object dtype) is carried
            # through as a study/base side-by-side pair instead of crashing the
            # subtraction. dtype is checked post-merge so unmatched rows (NaN) and
            # any merge upcasting are reflected.
            numeric_parms, nonnumeric_parms = [], []
            for parm in valid_parms:
                s_num = pd.api.types.is_numeric_dtype(merged[parm])
                b_num = pd.api.types.is_numeric_dtype(merged[f"{parm}_BASE"])
                (numeric_parms if (b_num and s_num) else nonnumeric_parms).append(parm)

            if nonnumeric_parms:
                print(f"Warning: '{study_ds.title}' — cannot compute a numeric delta for "
                      f"non-numeric column(s) {nonnumeric_parms}; carrying study and base "
                      f"values side-by-side (as '<name>' and '<name>_BASE') instead.")

            # Deltas (numeric parms only): study value keeps its original name,
            # base value is *_BASE. Deltas stay base-referenced (study − base, and
            # % of base). Appended in one concat rather than per-column inserts,
            # which fragment the frame.
            delta_cols = {}
            for parm in numeric_parms:
                s_col, b_col = parm, f"{parm}_BASE"
                delta_cols[f"DL_{parm}"] = merged[s_col] - merged[b_col]
                delta_cols[f"DLPCT_{parm}"] = np.where(
                    merged[b_col] == 0, np.nan,
                    100 * ((merged[s_col] - merged[b_col]) / merged[b_col])
                )
                # Units (see unit()): a DLPCT_ column is always a percentage; a
                # DL_ column is in its parameter's unit, unless it has its own.
                self.axis_units[f"DLPCT_{parm}"] = '%'
                if parm in self.axis_units:
                    self.axis_units.setdefault(f"DL_{parm}", self.axis_units[parm])
            if delta_cols:
                merged = pd.concat(
                    [merged, pd.DataFrame(delta_cols, index=merged.index)], axis=1)

            # Which base *_BASE columns survive into the result: explicit keeps,
            # every non-numeric parm (so a carried string is actually comparable),
            # and the passthroughs.
            base_keep_cols = ({f"{p}_BASE" for p in keep_valid}
                              | {f"{p}_BASE" for p in nonnumeric_parms}
                              | {f"{c}_BASE" for c in passed_valid})

            # Assemble result with a predictable, plot-friendly column order:
            #   1. the keys
            #   2. per-parm block:
            #        numeric     -> <P>, <P>_BASE (if kept), DL_<P>, DLPCT_<P>
            #        non-numeric -> <P>, <P>_BASE            (no delta)
            #   3. remaining study context columns (full study set, original names)
            #   4. base passthrough columns (<name>_BASE)
            # Built as an ordered name list + one selection (not per-column
            # inserts, which fragment the frame on wide study sets).
            ordered = list(keys)
            for parm in valid_parms:
                ordered.append(parm)                              # study value (original name)
                b_col = f"{parm}_BASE"
                if parm in nonnumeric_parms:
                    ordered.append(b_col)                         # base value, no delta
                else:
                    if b_col in base_keep_cols:
                        ordered.append(b_col)                     # base value (kept)
                    ordered.append(f"DL_{parm}")
                    ordered.append(f"DLPCT_{parm}")

            ordered.extend(c for c in df_study.columns            # remaining study context
                           if c not in ordered)
            ordered.extend(b_col for c in passed_valid            # base passthroughs
                           if (b_col := f"{c}_BASE") not in ordered)
            result = merged.loc[:, list(dict.fromkeys(ordered))].copy()

            # On the x_ins path, every row is synthetic: record how each side's
            # numeric values were produced (regression label / 'Table' / 'Nearest').
            if x_ins is not None:
                result['BASE_METHOD'] = '/'.join(sorted(base_methods)) if base_methods else 'Nearest'
                result['STUDY_METHOD'] = '/'.join(sorted(study_methods)) if study_methods else 'Nearest'

            if numeric_parms:
                nan_frac = result[f"DL_{numeric_parms[0]}"].isna().mean()
                if nan_frac > 0.5:
                    hint = {'nearest': ("consider tolerance= or a different direction="
                                        if len(ord_keys) <= 1 else
                                        "consider a looser tolerance= or match='interp'"),
                            'interp': "study points fall outside the base's range",
                            'exact': "keys rarely match exactly — try match='nearest'",
                            'row': "check the two sets list the same points in order",
                            }[mode]
                    print(f"Warning: '{study_ds.title}' — {nan_frac:.0%} of delta rows are NaN "
                          f"(large alignment gaps; {hint}).")

            if name_as_study:
                new_title = study_ds.title
            elif name_by.lower() in ['name', 'title', 'settitle']:
                new_title = f"{study_ds.title} rel. to {base_ds.title}"
            else:
                new_title = f"Set {study_ds.index} rel. to Set {base_ds.index}"
            ds = self._register_set(result, new_title)
            ds.set_type = 'delta'
            ds.delta_sets = {'base': base_ds.index, 'study': study_ds.index,
                             'align_on': list(keys), 'match': mode}
            # Inherit the study set's formatting so the delta reads as a visual
            # continuation of the study series it was derived from.
            self.copy_format(study_ds, ds)
            if x_ins is not None:
                ds.delta_sets['x_ins'] = x_arr.tolist()
                ds.delta_sets['interp'] = interp
            print(f"Loaded Set {ds.index}: {new_title}")
            created.append(ds)

        return created
        
    def combine_sets(self, uset_slice, title=None, ignore_index=True):
        """Concatenate multiple datasets row-wise into a new dataset.

        Parameters
        ----------
        uset_slice : int | list | 'all'
            Datasets to combine. Must resolve to at least 2 datasets.
        title : str | None
            Title for the new dataset. Defaults to 'Combined 0-1-2-...' using source indices.
        ignore_index : bool
            Reset the row index in the combined DataFrame (default True). Set to False to
            preserve the original indices, which may be useful if they carry meaning.
        """
        sources = self._get_uset_slice(uset_slice)
        if len(sources) < 2:
            print(f"Warning: combine_sets requires at least 2 datasets (got {len(sources)}).")
            return None

        col_sets = [set(ds.columns) for ds in sources]
        shared = col_sets[0].intersection(*col_sets[1:])
        all_cols = set().union(*col_sets)
        only_in_some = all_cols - shared
        if only_in_some:
            print(f"Warning: {len(only_in_some)} column(s) not present in all datasets — "
                  f"those cells will be NaN: {sorted(only_in_some)}")

        combined = pd.concat([ds.df for ds in sources], ignore_index=ignore_index)

        idx_str = '-'.join(str(ds.index) for ds in sources)
        new_title = title or f"Combined {idx_str}"
        new_ds = self._register_set(combined, new_title)
        print(f"Loaded Set {new_ds.index}: {new_title} ({len(combined)} rows from {len(sources)} datasets)")
        return new_ds

    def combine(self, uset_slice, title=None, ignore_index=True):
        """Alias for :meth:`combine_sets`: concatenate datasets into a new set."""
        return self.combine_sets(uset_slice, title=title, ignore_index=ignore_index)

    # ------------------------------------------------------------------
    # Axes Based Decorations (Lines/Highlights/Scale)
    # ------------------------------------------------------------------
    def line(self, column, level, color='red', linestyle=None, dash=None,
             label=None, label_size=None, label_position=None, label_color=None,
             legend=False):
        """Add a vertical or horizontal line to the next plot.

        Args:
            column (str or list/tuple of str): The variable the line is keyed
                to (x-var -> vertical line; y-var -> horizontal line). A
                list/tuple applies the same line to each name. Use 'all' with
                level='reset'.
            level (float or 'reset'): The line position, or 'reset' (alias
                'clear') to remove the line(s) for ``column`` ('all' removes
                every line; also available as ``reset_format('lines')``).
            color (str): Line color.
            linestyle (str, optional): Line style — Matplotlib-style
                ('-', '--', '-.', ':') or Plotly-style ('solid', 'dash',
                'dashdot', 'dot'). Defaults to 'dash'.
            dash (str, optional): Deprecated alias for ``linestyle``, kept for
                backwards compatibility. Ignored if ``linestyle`` is given.
            label (str, optional): Text drawn on the line, inside the plot area.
            label_size (float or str, optional): Label font size — a number or a
                size name ('small', 'lg', ...). Defaults to the ``axes_tick``
                size from :meth:`set_font_sizes` when one is set, else Plotly's
                default.
            label_position (float or str, optional): Where the label sits **on**
                the line. Either a 0-1 fraction along it (0 = bottom/left,
                1 = top/right) or a string of position tokens; the two can be
                combined, e.g. ``'bottom left'`` or ``'0.25 left'``.
                For a vertical line: 'top'/'middle'/'bottom' slide the label,
                'left'/'right' pick the side of the line the text sits on.
                For a horizontal line: 'left'/'center'/'right' slide it,
                'top'/'above' or 'bottom'/'below' pick the side.
                Defaults to the far end of the line ('top right' for a vertical
                line, 'right' and above the line for a horizontal one).
            label_color (str, optional): Label text color. Defaults to ``color``.
            legend (bool or str, optional): Add the line to the plot's legend.
                ``True`` names the entry after ``label`` (or ``'<column> = <level>'``
                when there is no label); a string names it explicitly. Clicking
                the entry toggles the line. Defaults to False.

        On a subplot grid the label is repeated on every subplot the line is
        drawn on, matching how the line itself repeats.

        Examples:
            uc.line('rpm', 5000, label='redline')
            uc.line('cht', 400, color='orange', label='limit',
                    label_size='lg', label_position='left')
            uc.line('time', 12.5, label='event', label_position=0.25)
            uc.line('egt', 900, color='orange', legend='EGT limit')
            uc.line(['cht1', 'cht2', 'cht3'], 400, label='limit')
        """
        columns = list(column) if isinstance(column, (list, tuple)) else [column]

        if level in ('clear', 'reset'):
            if column == 'all':
                self.lines.clear()
            else:
                for col in columns:
                    self.lines.pop(col, None)
            return

        # linestyle is the preferred name; dash is the legacy alias. When
        # neither is supplied, preserve the original default of 'dash'.
        style = linestyle if linestyle is not None else (dash if dash is not None else 'dash')

        if label_size is not None:
            if isinstance(label_size, str):
                resolved = FONT_SIZE_MAP.get(label_size.lower())
                if resolved is None:
                    raise ValueError(f"label_size: unknown size name '{label_size}'. "
                                     f"Valid names: {', '.join(sorted(FONT_SIZE_MAP))}")
                label_size = resolved
            if isinstance(label_size, bool) or not isinstance(label_size, (int, float)):
                raise TypeError("label_size must be numeric or a size name, "
                                f"got {type(label_size).__name__}")
            if label_size <= 0:
                raise ValueError(f"label_size must be positive, got {label_size}")
            label_size = float(label_size)

        # Position tokens can only be checked against an orientation, which is
        # known at draw time; the type and a bare fraction are checked here.
        if label_position is not None:
            if isinstance(label_position, bool) or not isinstance(
                    label_position, (int, float, str, list, tuple)):
                raise TypeError("label_position must be a number (0-1) or a position string, "
                                f"got {type(label_position).__name__}")
            if isinstance(label_position, (int, float)) and not 0.0 <= float(label_position) <= 1.0:
                raise ValueError("label_position fraction must be between 0 and 1, "
                                 f"got {label_position}")

        if legend is False or legend is None:
            legend = None
        elif isinstance(legend, str):
            if not legend:
                raise ValueError("legend name must be a non-empty string")
        elif legend is not True:
            raise TypeError(f"legend must be a bool or a string, got {type(legend).__name__}")

        plotly_dash = LINESTYLE_MAP_MPL_TO_PLOTLY.get(style, style)
        for col in columns:
            if legend is True:
                entry = str(label) if label is not None else f"{col} = {level}"
            else:
                entry = legend
            self.lines.setdefault(col, []).append({
                'level': level, 'color': color, 'dash': plotly_dash,
                'label': label, 'label_size': label_size,
                'label_position': label_position,
                'label_color': label_color, 'legend': entry})

    def highlight(self, column, range_tuple, color='yellow', alpha=0.2, opacity=None):
        """Add a highlighted region to the next plot.

        ``column`` may be a single parameter name or a list/tuple of names,
        in which case the same region is added for each.

        Pass ``'reset'`` (alias ``'clear'``) as ``range_tuple`` to remove the
        highlight(s) for ``column`` ('all' removes every highlight; also
        available as ``reset_format('highlights')``).
        """
        if opacity is not None:
            warnings.warn("'opacity' is deprecated, use 'alpha'", DeprecationWarning, stacklevel=2)
            alpha = opacity
        columns = list(column) if isinstance(column, (list, tuple)) else [column]
        if range_tuple in ('clear', 'reset'):
            if column == 'all':
                self.highlights.clear()
            else:
                for col in columns:
                    self.highlights.pop(col, None)
            return

        for col in columns:
            self.highlights.setdefault(col, []).append(
                {'range': range_tuple, 'color': color, 'alpha': alpha})

    def legend_entry(self, name=None, remove=False, *, color=None, marker=None,
                     linestyle=None, markersize=None, linewidth=None,
                     position=None, rename=None):
        """Add a custom entry to the legend of every plot, one that no dataset
        draws: a key for a convention ("dashed = model"), a symbol explained
        in a caption, a note. Calling it again with the same name edits that
        entry, changing only the arguments you pass.

        Args:
            name (str, list of str, or 'all'): The text the entry shows, which
                also identifies it for later edits. A list applies the same
                call to each name; ``'all'`` edits or removes every entry
                there is (so no entry can be called ``'all'``).
            remove: ``'reset'`` (aliases ``'clear'``, ``'remove'``) or True
                deletes the entry, as ``line(column, 'reset')`` deletes a
                line. ``uc.legend_entry('all', 'reset')`` deletes them all,
                the same as ``reset_format('legend_entries')``.
            color (str): Line and marker color. Defaults to the legend's text
                color, so the entry follows dark mode and the plot style.
            marker (str): Matplotlib marker ('o', 's', '^', 'x', ...) or
                Plotly symbol name, including hollow ones ('circle-open',
                'square-open', ...). ``'none'`` for no marker (the default).
            linestyle (str): '-', '--', '-.', ':' or a Plotly dash ('solid',
                'dash', 'longdash', 'dot', ...). ``'none'`` for no line. A
                new entry draws a solid line, unless you gave it a marker and
                no linestyle, which makes a marker-only entry. With both
                ``'none'`` the entry is text only.
            markersize (float): Marker size; defaults to the datasets' default.
            linewidth (float): Line width; defaults to the datasets' default.
            position (str): ``'end'`` (default) lists the entry after the
                datasets, ``'start'`` before them. Several entries keep the
                order they were made in; passing ``position`` again moves an
                entry to the back of its group.
            rename (str): New text for the entry (one entry at a time).

        Each style argument also takes ``'reset'`` to go back to its default.
        Called with no arguments, it returns the entries as
        ``{name: style}``, the same dict as :attr:`legend_entries`, but a
        copy.

        The entries are drawn on every plot that has a legend (not with
        ``legend='off'``) and are saved with the session. In an interactive
        plot, clicking one only greys it out, as it has no data to hide;
        double-clicking hides everything else, as with any legend entry.

        Examples:
            uc.legend_entry('Spec limit', color='red', linestyle='--')
            uc.legend_entry('Test point', color='black', marker='x')
            uc.legend_entry('Model', marker='o', linestyle='-', color='gray')
            uc.legend_entry('Spec limit', color='orange')        # edit one field
            uc.legend_entry('Spec limit', rename='Redline')
            uc.legend_entry('Model', 'reset')                    # remove it
            uc.legend_entry()                                    # what is stored
            uc.legend_entry('all', 'reset')                      # remove them all
        """
        given = {k: v for k, v in (('color', color), ('marker', marker),
                                   ('linestyle', linestyle),
                                   ('markersize', markersize),
                                   ('linewidth', linewidth),
                                   ('position', position)) if v is not None}
        if name is None:
            if given or remove or rename is not None:
                raise TypeError("legend_entry: name the entry, e.g. "
                                "legend_entry('Spec limit', color='red')")
            return copy.deepcopy(self._custom_legend)

        every = isinstance(name, str) and name == 'all'
        names = list(name) if isinstance(name, (list, tuple)) else [name]
        for n in names:
            if not isinstance(n, str):
                raise TypeError(f"legend_entry: names must be strings, got {n!r}")
            if not n:
                raise ValueError("legend_entry: a name must be a non-empty string")
            if n == 'all' and not every:
                raise ValueError("legend_entry: 'all' means every entry, so it "
                                 "can't name one")
        targets = list(self._custom_legend) if every else names

        if remove is not False and remove is not None:
            if not (remove is True or (isinstance(remove, str) and
                                       remove.lower() in ('reset', 'clear', 'remove'))):
                raise ValueError(
                    "legend_entry: the second argument removes the entry; pass "
                    f"'reset' (or remove=True) for that, got {remove!r}. Style "
                    f"arguments are keywords: legend_entry({names[0]!r}, color=...)")
            if given or rename is not None:
                raise TypeError("legend_entry: removing an entry takes no style arguments")
            missing = [n for n in targets if n not in self._custom_legend]
            for n in targets:
                self._custom_legend.pop(n, None)
            if missing:
                have = ', '.join(map(repr, self._custom_legend)) or 'none'
                print(f"Warning: no legend entry named {', '.join(map(repr, missing))} "
                      f"(entries: {have})")
            return

        # Every value is checked before anything is stored, so a bad one
        # leaves the entries as they were.
        checked = {k: _legend_entry_value(k, v) for k, v in given.items()}

        if rename is not None:
            if every or len(targets) != 1:
                raise ValueError("legend_entry: rename one entry at a time")
            if not isinstance(rename, str) or not rename or rename == 'all':
                raise ValueError(f"legend_entry: rename needs a non-empty name "
                                 f"other than 'all', got {rename!r}")
            old = targets[0]
            if old not in self._custom_legend:
                have = ', '.join(map(repr, self._custom_legend)) or 'none'
                raise ValueError(f"legend_entry: no entry named {old!r} to rename "
                                 f"(entries: {have})")
            if rename != old and rename in self._custom_legend:
                raise ValueError(f"legend_entry: an entry named {rename!r} already "
                                 "exists; remove it first")

        if every and not targets:
            print("Warning: there are no legend entries to edit.")
            return

        for n in targets:
            entry = self._custom_legend.get(n)
            if entry is None:
                entry = dict(_LEGEND_ENTRY_DEFAULTS)
                if checked.get('marker') is not None and 'linestyle' not in checked:
                    entry['linestyle'] = None          # a marker alone: no line
            entry.update(checked)
            if 'position' in checked:
                self._custom_legend.pop(n, None)      # to the back of its group
            self._custom_legend[n] = entry

        if rename is not None and rename != targets[0]:
            self._custom_legend = {(rename if k == targets[0] else k): v
                                    for k, v in self._custom_legend.items()}

    def scale(self, column, range_tuple=_UNSET):
        """
        Set specific axis limits for one or more parameters.

        ``column`` may be a single parameter name or a list/tuple of names,
        in which case the same ``range_tuple`` is applied to each.

        ``column`` may also be a dict of parameter -> range, given without
        ``range_tuple``, to set several different limits at once; this is the
        form :meth:`get_scales` returns, so ``scale(saved)`` restores a
        snapshot. A value of ``'reset'`` (or ``'clear'``, or None) clears that
        parameter's limit. Every entry is checked before any is applied, so a
        bad one leaves the limits unchanged.

        Pass ``'reset'`` (alias ``'clear'``, or None) as ``range_tuple`` to
        remove the stored limits; ``column='all'`` then clears every axis
        limit (also available as ``reset_format('scales')``).

        For bar charts, a marker/tick/whisker overlay column (passed via
        ``bar(markers=...)``) is a valid ``column`` here: it shares the bar's
        y-axis, so its range is unioned with the bar variable's own scale.
        """
        if isinstance(column, dict):
            if range_tuple is not _UNSET:
                raise TypeError("scale() takes no range_tuple with a dict: the "
                                "dict's values are the ranges, e.g. "
                                "scale({'rpm': (0, 6000), 'egt_c': 'reset'})")
            for col, rng in column.items():
                clears = rng is None or (isinstance(rng, str) and rng in ('clear', 'reset'))
                if not clears and not (isinstance(rng, (list, tuple)) and len(rng) == 2):
                    raise ValueError(f"Invalid range for {col}. Must be a tuple "
                                     f"(min, max), or 'reset' to clear it; got {rng!r}.")
            for col, rng in column.items():
                self.scale(col, rng)
            return
        if range_tuple is _UNSET:
            raise TypeError("scale() needs a range_tuple, e.g. scale('rpm', (0, 6000)), "
                            "or a dict of parameter -> range, e.g. "
                            "scale({'rpm': (0, 6000)})")

        clearing = range_tuple in ('clear', 'reset') or range_tuple is None
        if clearing and column == 'all':
            self.axis_limits.clear()
            print("All axis limits cleared.")
            return

        if isinstance(column, (list, tuple)):
            columns = column
        else:
            columns = [column]

        for col in columns:
            if clearing:
                if col in self.axis_limits:
                    del self.axis_limits[col]
                    print(f"Limits cleared for '{col}'.")
            else:
                if isinstance(range_tuple, (list, tuple)) and len(range_tuple) == 2:
                    self.axis_limits[col] = range_tuple
                    print(f"Limits set for '{col}': {range_tuple}")
                else:
                    raise ValueError(f"Invalid range for {col}. Must be a tuple (min, max).")

    def unit(self, column, unit=_UNSET):
        """
        Show a unit, such as ``'%'``, on the tick labels of a parameter's axes.

        It applies to every later plot with ``column`` on an axis (or on a
        colorbar), until reset. The unit is only a label: the numbers aren't
        converted, so a 0-1 fraction still reads ``0.5%``.

        Parameters
        ----------
        column : str | list | dict
            A parameter name, a list of names that all get ``unit``, or a dict
            of parameter -> unit (given without ``unit``).
        unit : str
            The unit. ``'%'`` follows the number directly (``50%``), others
            after a space (``50 rpm``). ``'reset'`` (alias ``'clear'``, or
            None) removes it; with ``column='all'``, every unit (also
            ``reset_format('units')``).

        Notes
        -----
        An axis that several parameters share shows a unit only when they all
        have the same one. On polar plots the unit goes on the radius, not the
        angle. The units set are in ``uc.axis_units``.

        Examples
        --------
        uc.unit('efficiency', '%')
        uc.unit(['efficiency', 'load'], '%')
        uc.unit({'efficiency': '%', 'speed': 'rpm'})
        uc.unit('efficiency', 'reset')
        """
        if isinstance(column, dict):
            if unit is not _UNSET:
                raise TypeError("unit() takes no unit with a dict: the dict's values "
                                "are the units, e.g. unit({'efficiency': '%'})")
            wanted = dict(column)
        elif unit is _UNSET:
            raise TypeError("unit() needs a unit, e.g. unit('efficiency', '%')")
        else:
            wanted = dict.fromkeys(self._var_names(column), unit)

        # Checked before any is applied, so a bad one changes nothing.
        for col, val in wanted.items():
            if val is not None and not (isinstance(val, str) and val.strip()):
                raise ValueError(f"Invalid unit for {col}. Must be text such as '%', "
                                 f"or 'reset' to clear it; got {val!r}.")
        for col, val in wanted.items():
            if val is not None and val not in ('clear', 'reset'):
                self.axis_units[col] = val
                print(f"Unit set for '{col}': {val}")
            elif col == 'all':
                self.axis_units.clear()
                print("All axis units cleared.")
            elif self.axis_units.pop(col, None) is not None:
                print(f"Unit cleared for '{col}'.")

    def _apply_units(self, fig, axis_params, shared):
        """Put the :meth:`unit` units on a finished figure's tick labels, from
        its axis -> parameter maps (``_AXIS_PARAMS_ATTR``,
        ``_AXIS_SHARED_ATTR``). Colorbars are titled by their parameter."""
        if fig is None or not self.axis_units:
            return fig
        on_axis = {**{k: [p] for k, p in (axis_params or {}).items()}, **(shared or {})}
        for key, params in on_axis.items():
            units = {self.axis_units.get(p) for p in params}
            unit = units.pop() if len(units) == 1 else None
            if unit:
                ax = fig.layout[key]
                (ax.radialaxis if key.startswith('polar') else ax).ticksuffix = _unit_suffix(unit)
        for cb in self._colorbars(fig):
            unit = self.axis_units.get(cb.title.text)
            if unit:
                cb.ticksuffix = _unit_suffix(unit)
        return fig

    def get_scales(self, column=None):
        """Return the axis limits set with :meth:`scale`, as a dict of
        parameter -> ``(lo, hi)``.

        ``column`` (a parameter name or list of names) narrows the dict to
        those parameters; names with no limit set are left out. The dict is
        a copy: changing it leaves the notebook's limits alone, and each
        entry can go straight back into ``scale(param, (lo, hi))``.
        """
        if column is None:
            wanted = list(self.axis_limits)
        else:
            wanted = list(column) if isinstance(column, (list, tuple)) else [column]
        return {col: tuple(self.axis_limits[col])
                for col in wanted if col in self.axis_limits}

    def freeze_scales(self, column=None, overwrite=True, exact=None):
        """Keep the axis ranges of the last plot for later plots: each
        parameter on one of its axes gets the range drawn there as a
        :meth:`scale` limit, so any later plot showing that parameter uses it.

        ``column`` (a parameter name or list of names) freezes only those.
        With ``overwrite=False`` a parameter that already has a limit keeps it.

        Ranges Plotly worked out itself (autorange) are read back exactly by
        rendering the figure through kaleido, the engine ``save_png`` uses; it
        takes a second or two. ``exact`` picks how: None (default) uses kaleido
        when it works and otherwise falls back to an estimate from the plotted
        values (padded as Plotly pads, but not to the pixel), saying so; True
        insists on kaleido and raises when it can't run; False always
        estimates, without kaleido.

        A parameter drawn on several axes with different ranges (subplots with
        their own ``subplot_scales`` or queries) gets one range covering them
        all. Not frozen, and named in the printout: category, date and log
        axes. Polar plots and tables have no Cartesian axes to freeze, and
        color ranges (contour ``z``, a numeric ``hue``) are not frozen.

        A parameter drawn at the limit it already has is left as it is (a
        reversed limit stays reversed). Legend-only traces
        (``suppress_legends=True``) count toward the ranges.

        Returns the frozen parameters' limits, as a dict like
        :meth:`get_scales` gives; ``scale(column, 'reset')`` undoes one.
        """
        fig = self.last_fig
        if fig is None:
            print("No plot to freeze: draw one first.")
            return {}
        axis_params = getattr(fig, _AXIS_PARAMS_ATTR, None) or {}
        if column is not None:
            wanted = set(column) if isinstance(column, (list, tuple)) else {column}
            missing = [c for c in (column if isinstance(column, (list, tuple)) else [column])
                       if c not in axis_params.values()]
            if missing:
                print(f"Not on an axis of the last plot: {missing}")
            axis_params = {k: p for k, p in axis_params.items() if p in wanted}
        if not axis_params:
            if column is None:
                print("Nothing to freeze: the last plot has no parameter on a "
                      "Cartesian axis.")
            return {}

        full = None
        if exact is not False:
            try:
                # Plotly leaves legend-only traces (suppress_legends=True) out
                # of the autorange; measure a copy that shows them.
                measured = go.Figure(fig)
                measured.update_traces(visible=True, selector=dict(visible='legendonly'))
                full = measured.full_figure_for_development(warn=False)
            except Exception as err:
                if exact:
                    raise RuntimeError(
                        "freeze_scales(exact=True) needs kaleido to render the "
                        f"figure (pip install 'unichart[png]'): {err}") from err

        ranges, skipped = {}, {}
        for key, param in axis_params.items():
            # An axis following another (a marginal strip) has that axis's
            # range; its own traces must not widen it.
            follows = fig.layout[key].matches
            if follows and _ref_axis_key(follows) in axis_params:
                continue
            if full is not None:
                ax = full.layout[key]
                kind = ax.type or 'linear'
                rng = tuple(ax.range) if (kind == 'linear' and ax.range) else None
            else:
                ax = fig.layout[key]
                kind = ax.type or 'linear'
                rng = None
                if kind == 'linear':
                    rng = (tuple(ax.range) if ax.range is not None
                           else _axis_extent_from_traces(fig, key))
                    if rng is None:
                        kind = 'non-numeric'
            if rng is None:
                skipped.setdefault(param, kind)
                continue
            ranges.setdefault(param, []).append(rng)

        frozen, kept, unchanged = {}, [], {}
        for param, rngs in ranges.items():
            if not overwrite and param in self.axis_limits:
                kept.append(param)
                continue
            # Identical ranges collapse first, so one drawn on several axes
            # keeps its direction (a reversed limit stays reversed).
            rngs = list(dict.fromkeys(tuple(float(v) for v in r) for r in rngs))
            stored = self.axis_limits.get(param)
            if stored is not None and rngs == [tuple(float(v) for v in stored)]:
                unchanged[param] = tuple(stored)   # drawn at its limit: leave it
                continue
            frozen[param] = _tidy_range(*_union_ranges(rngs))
        if frozen:
            self.scale(frozen)
        if unchanged:
            print(f"Already at their limits: {list(unchanged)}")
        if full is None and frozen:
            print("(Ranges estimated from the plotted values; install kaleido "
                  "for the exact ones.)")
        if kept:
            print(f"Kept existing limits for {kept} (overwrite=False).")
        not_frozen = {p: k for p, k in skipped.items() if p not in ranges}
        if not_frozen:
            print("Not frozen: " + ", ".join(f"'{p}' ({k} axis)"
                                             for p, k in not_frozen.items()))
        return {**unchanged, **frozen}

    # ------------------------------------------------------------------
    # Font Management
    # ------------------------------------------------------------------
    def set_font_sizes(self, suptitle=None, footer=None, legend=None, axes_title=None,
                    axes_tick=None, subplot_title=None, colorbar=None,
                    hover=None, table_header=None, table_cell=None, all=None, reset=False):
        """
        Configure font sizes for plot and table elements. Settings persist across plots.

        Parameters
        ----------
        suptitle, footer, legend, axes_title, axes_tick, subplot_title, colorbar, hover : float or str
            Font sizes for plot elements. ``'reset'`` clears that one size back
            to its default.
        table_header : float or str
            Font size for table header row.
        table_cell : float or str
            Font size for table cell content.
        all : float or str
            Set all font sizes at once (overridden by individual parameters).
            ``all='reset'`` clears every size back to the defaults, with
            individual parameters still applied on top.
        reset : bool
            Reset all font sizes to defaults (equivalent to
            ``reset_format('fonts')`` or ``all='reset'``).

        Each size is also an attribute holding the same setting, named after
        the argument plus ``_size``: ``uc.legend_size = 'large'``.
        """
        if reset:
            self._font_sizes.clear()
            return

        _validate = _font_size_value
        base = _validate('all', all)
        resolved = {
            'suptitle_size':      _validate('suptitle', suptitle)           if suptitle      is not None else base,
            'footer_size':        _validate('footer', footer)               if footer        is not None else base,
            'legend_size':        _validate('legend', legend)               if legend        is not None else base,
            'axes_title_size':    _validate('axes_title', axes_title)       if axes_title    is not None else base,
            'axes_tick_size':     _validate('axes_tick', axes_tick)         if axes_tick     is not None else base,
            'subplot_title_size': _validate('subplot_title', subplot_title) if subplot_title is not None else base,
            'colorbar_size':      _validate('colorbar', colorbar)           if colorbar      is not None else base,
            'hover_size':         _validate('hover', hover)                 if hover         is not None else base,
            'table_header_size':  _validate('table_header', table_header)   if table_header  is not None else base,
            'table_cell_size':    _validate('table_cell', table_cell)       if table_cell    is not None else base,
        }
        # Already checked, so straight into the store behind the *_size
        # properties (their setters would check, and warn, a second time).
        for k, v in resolved.items():
            if v == 'reset':
                self._font_sizes[k] = None
            elif v is not None:
                self._font_sizes[k] = v


    def get_font_sizes(self):
        """Return a dict of currently configured font sizes (None = unset/default)."""
        return {
            'suptitle':       self.suptitle_size,
            'footer':         self.footer_size,
            'legend':         self.legend_size,
            'axes_title':     self.axes_title_size,
            'axes_tick':      self.axes_tick_size,
            'subplot_title':  getattr(self, 'subplot_title_size', None),
            'colorbar':       getattr(self, 'colorbar_size', None),
            'hover':          getattr(self, 'hover_size', None),
            'table_header':   getattr(self, 'table_header_size', None),
            'table_cell':     getattr(self, 'table_cell_size', None),
        }

    # ------------------------------------------------------------------
    # Plot-area sizing
    # ------------------------------------------------------------------
    def set_plot_size(self, width=None, height=None, per_subplot=True, reset=False):
        """Pin the plot area so plots come out the same size — and therefore the
        same aspect ratio — regardless of suptitle lines, legend rows, colorbars
        or any other margin change.

        ``width``/``height`` are in inches (same units as ``figsize``). By
        default they size **one subplot panel**, and the figure grows to fit the
        whole grid plus its margins — so ``uc.plot(x, y='A')`` and
        ``uc.plot(x, y=['A', 'B', 'C'])`` draw panels of identical size and
        shape, instead of splitting one fixed area between however many
        variables you asked for. Pass ``per_subplot=False`` to pin the *whole*
        grid instead, letting the panels shrink as it grows.

        Pass only the dimension(s) you want to pin — ``None`` leaves that
        dimension driven by ``figsize``. Each call replaces the previous setting
        (calling with only ``height`` drops a prior ``width`` pin).
        ``reset=True`` (or both ``None``) clears it — equivalent to
        ``reset_format('plot_size')``. The size is also the ``uc.plot_size``
        attribute, in the same inches: ``uc.plot_size = (4, 3)``.

        Parameters
        ----------
        width, height : float, optional
            Plot-area size in inches. Either may be ``None`` to leave that
            dimension to ``figsize``.
        per_subplot : bool
            ``True`` (default) sizes each subplot panel; the figure grows with
            the grid, so a 3-panel plot is roughly three times as wide as a
            1-panel one. ``False`` pins the combined grid area — the behavior
            this method had before per-panel sizing — which keeps the figure
            size stable but makes each panel shrink as panels are added.
            Like the sizes, this is per call and not remembered: a later
            ``set_plot_size(height=3)`` goes back to per-panel mode unless you
            pass ``per_subplot=False`` again.
        reset : bool
            Clear the pin (equivalent to ``reset_format('plot_size')``).

        Examples
        --------
        uc.set_plot_size(4, 3)                    # every panel 4x3in, always
        uc.set_plot_size(height=3)                # pin height only
        uc.set_plot_size(6, 4, per_subplot=False) # pin the whole grid instead
        uc.set_plot_size(reset=True)

        Notes
        -----
        The figure is sized as ``plot_area + margins``, so the pin only holds
        while Plotly's margin ``autoexpand`` stays inert — any margin it grows
        comes straight out of the plot area. unichart therefore re-reserves the
        top band (suptitle + above-legend) against the figure's final width and
        height whenever a size is pinned, and keeps the right margin a plotting
        method reserved for a colorbar or extra y axes. The stacked y axes of
        ``plot_ymult`` (and ``bar``/``box`` with ``by='dataset_x'``) are re-laid
        the same way, each keeping a fixed pixel slot for its labels rather than
        a share of a plot area the pin may have narrowed. Unusually long tick
        labels can still expand a margin and leave that dimension slightly
        short; widen ``figsize`` or shorten the labels if you hit it.

        In per-subplot mode the figure grows with the grid, so a wide grid can
        get large — five panels at 6in each is a ~22in-wide figure. Use a
        smaller per-panel size, or ``ncols=1``, when that is inconvenient.

        Dashboards are unaffected: each board panel is rendered at the size the
        board gives it (``width``/``height`` on :meth:`dashboard`), so the pin
        governs notebook figures, not board tiles.
        """
        if reset or (width is None and height is None):
            self.plot_size = None
            self.plot_size_per_subplot = True
            return

        if not isinstance(per_subplot, bool):
            raise TypeError("per_subplot must be True or False, got "
                            f"{type(per_subplot).__name__}")
        self.plot_size = (width, height)   # the property checks both, in inches
        self.plot_size_per_subplot = per_subplot

    @staticmethod
    def _panel_fractions(fig):
        """Fraction of the figure's inner width/height that a single subplot
        panel spans, read off the axis domains.

        Overlaying axes are skipped: ``plot_ymult`` and secondary-y plots stack
        extra axes on the same panel with their own domains, and counting those
        as panels would corrupt the arithmetic. The largest remaining domain
        wins, so an uneven grid errs toward the smaller figure rather than an
        enormous one.

        Also picks up the horizontal room ``plot_ymult`` reserves for its extra
        y axes — that space is inside the paper area but outside the panel, so
        the fraction is what turns a paper-width pin into a true panel-width one.

        A polar subplot's panel is its domain (``polar``), the square the
        disc fills.
        """
        def _spans(domains):
            out = []
            for dom in domains:
                if dom is None or len(dom) != 2:
                    continue
                span = float(dom[1]) - float(dom[0])
                if span > 0:
                    out.append(span)
            return max(out) if out else 1.0

        if _subplot_kinds(fig) == (False, True):
            polars = [fig.layout[k] for k in fig.layout.to_plotly_json()
                      if re.fullmatch(r'polar\d*', k)]
            return (_spans(p.domain.x for p in polars),
                    _spans(p.domain.y for p in polars))
        return (_spans(ax.domain for ax in fig.select_xaxes() if not ax.overlaying),
                _spans(ax.domain for ax in fig.select_yaxes() if not ax.overlaying))

    def _pinned_inner_size(self, fig):
        """The pinned inner (paper) size of ``fig`` in px, as ``(w, h)`` with
        ``None`` for an unpinned dimension.

        In per-subplot mode the stored size is one panel, so it is divided by
        that panel's share of the paper area to get the paper size the figure
        must provide. Shared by ``_apply_footer`` (which needs the final plot
        height before the figure is resized) and ``_enforce_plot_size``."""
        if fig is None or self._plot_size_px is None:
            return None, None
        pw, ph = self._plot_size_px
        if not self.plot_size_per_subplot:
            return pw, ph
        fx, fy = self._panel_fractions(fig)
        return (None if pw is None else pw / fx,
                None if ph is None else ph / fy)

    @staticmethod
    def _keep_right_margin(fig, default):
        """Right margin for a legend placement, without dropping a larger
        reservation a plotting method already made (a hue/contour colorbar, the
        extra y axes of ``plot_ymult``). Overwriting it would hand the space
        back to Plotly's margin autoexpand, which then takes it out of the plot
        area and shrinks a ``set_plot_size`` width pin."""
        cur = fig.layout.margin.r
        return default if cur is None else max(default, cur)

    @staticmethod
    def _legend_row_estimate(fig):
        """How many rows Plotly will lay the above-legend out in.

        Two layouts, because Plotly treats them differently:

        * A plain horizontal legend flows its entries across the width and
          wraps.
        * A *grouped* one (any trace carrying a ``legendgrouptitle``, as
          ``plot_ymult`` does) becomes a row of **columns**: each group is a
          column headed by its title with its entries stacked beneath, and the
          columns themselves flow across the width and wrap into bands. So the
          row count is ``bands x (1 title + deepest group)``, not the entry
          count — a 3-set x 2-variable ymult legend is 3 rows, not 9.

        Both widths are estimated with the pinned-path constants, calibrated
        against rendered legends: over-estimating only costs whitespace, while
        under-estimating lets Plotly's autoexpand grow the top margin and shrink
        the pinned plot area.
        """
        groups, plain = {}, []
        for tr in _legend_entries(fig):
            name = getattr(tr, 'name', None)
            if not name:
                continue
            gt = getattr(tr, 'legendgrouptitle', None)
            gt = getattr(gt, 'text', None) if gt is not None else None
            if gt:
                if name not in groups.setdefault(gt, []):
                    groups[gt].append(name)
            elif name not in plain:
                plain.append(name)

        usable = max(200, (fig.layout.width or 1200) - 40)
        rows = 0
        if plain:
            rows += _flow_rows(
                [_PINNED_ENTRY_BASE_PX + _PINNED_ENTRY_CHAR_PX * len(n)
                 for n in plain], usable)
        if groups:
            depth = 1 + max(len(names) for names in groups.values())
            widths = [_PINNED_GROUP_BASE_PX + _PINNED_GROUP_CHAR_PX
                      * max([len(title)] + [len(n) for n in names])
                      for title, names in groups.items()]
            rows += _flow_rows(widths, usable) * depth
        return max(1, rows)

    def _pin_top_space(self, fig):
        """Re-reserve the top band (suptitle + above-legend) against the
        figure's *final* width, and return the recomputed top margin.

        ``_base_layout`` sizes that band from ``figsize``: the legend's row
        count is estimated at the figsize width, and the title/legend anchors
        are stored as fractions of the figsize height. ``set_plot_size`` then
        changes both dimensions — by a lot in per-subplot mode, where the
        figure grows with the grid. The stale estimates let the legend wrap to
        more rows than were reserved, and slide the title and legend down the
        taller figure, until Plotly's margin autoexpand pushes the top margin
        out to keep them clear of the plot — quietly taking that space out of
        the plot area and shrinking the pin.

        Only called from ``_enforce_plot_size``, so figures without a pinned
        size keep their previous geometry exactly."""
        has_above = _has_above_legend(fig)
        rows = self._legend_row_estimate(fig) if has_above else 1
        top_margin, _, _ = self._top_space_for(fig, has_above, legend_rows=rows)
        # Plotly measures the rendered legend, whose rows run taller than the
        # _LEGEND_ROW_PX estimate (~31px vs 26px) and by a little more with each
        # row. Without this slack autoexpand fires for the difference and the
        # height pin lands a few px short.
        if has_above:
            top_margin += _PINNED_TOP_SLACK + _PINNED_ROW_SLACK * rows
        fig.update_layout(margin=dict(t=top_margin))
        return top_margin

    def _anchor_top(self, fig):
        """Re-pin the suptitle and above-legend to fixed pixel offsets from the
        top, now that the figure's final height is known. Their stored ``y``
        values are container *fractions*, so they only mean the intended offset
        at the height they were computed for."""
        has_above = _has_above_legend(fig)
        _, title_pos, legend_pos = self._top_space_for(fig, has_above)
        if fig.layout.title.text:
            fig.update_layout(title=dict(y=title_pos['y']))
        if legend_pos is not None:
            fig.update_layout(legend=dict(y=legend_pos['y']))
        return fig

    @staticmethod
    def _legend_items(fig):
        """The entries Plotly draws in ``fig``'s legend, in trace order (then
        legend shapes, e.g. ``line(legend=...)``), as
        ``(legendgroup, group title, name)`` with repeats dropped."""
        items, seen = [], set()
        for tr in _legend_entries(fig):
            name = getattr(tr, 'name', None)
            if not name:
                continue
            group = getattr(tr, 'legendgroup', None) or None
            if (group, name) in seen:
                continue
            seen.add((group, name))
            gt = getattr(tr, 'legendgrouptitle', None)
            gt = getattr(gt, 'text', None) if gt is not None else None
            items.append((group, gt or None, name))
        return items

    @staticmethod
    def _legend_metrics(fig):
        """``(font px, row px, group gap px)`` of ``fig``'s rendered legend."""
        leg = fig.layout.legend
        font = leg.font.size or fig.layout.font.size or 12
        row = max(_FULL_ROW_MIN_PX, font * _FULL_ROW_LINE_FACTOR) + _FULL_ROW_PAD_PX
        gap = _FULL_GROUP_GAP_PX if leg.tracegroupgap is None else leg.tracegroupgap
        return font, row, gap

    def _side_legend_height(self, fig):
        """Estimated rendered height (px) of a vertical legend showing every
        entry: a row per entry and per group title, and Plotly's
        ``tracegroupgap`` after each legend group."""
        _, row, gap = self._legend_metrics(fig)
        items = self._legend_items(fig)
        groups = {g for g, _, _ in items}
        titles = {(g, t) for g, t, _ in items if t}
        return (_FULL_LEGEND_PAD_PX + (len(items) + len(titles)) * row
                + len(groups) * gap)

    def _above_legend_height(self, fig):
        """Estimated rendered height (px) of a horizontal legend showing every
        entry, wrapped the way Plotly wraps it: across the plot-area width.

        Plain entries flow into rows, each an entry row plus the group gap. A
        grouped legend (traces with a ``legendgrouptitle``) flows whole group
        columns instead, each band as tall as its deepest group (title row plus
        entries) plus the gap. Unlike ``_legend_row_estimate`` — sized for the
        pinned path's top band — this is measured in px against rendered
        legends, so a very long legend doesn't pick up hundreds of px of
        whitespace above the plot."""
        font, row, gap = self._legend_metrics(fig)
        m = fig.layout.margin
        usable = max(200, (fig.layout.width or 1200)
                     - (80 if m.l is None else m.l) - (80 if m.r is None else m.r))

        def entry_w(text):
            return _FULL_ENTRY_BASE_PX + _FULL_ENTRY_CHAR_EM * font * len(str(text))

        columns, plain = {}, []
        for group, title, name in self._legend_items(fig):
            if title:
                columns.setdefault((group, title), []).append(name)
            else:
                plain.append(name)
        height = _FULL_LEGEND_PAD_PX
        if plain:
            height += _flow_rows([entry_w(n) for n in plain], usable) * (row + gap)
        if columns:
            widths = [max([_FULL_GROUP_BASE_PX + _FULL_GROUP_CHAR_EM * font * len(str(title))]
                          + [entry_w(n) for n in names])
                      for (_, title), names in columns.items()]
            depth = 1 + max(len(names) for names in columns.values())
            height += _flow_rows(widths, usable) * (depth * row + gap)
        return height

    def _title_band(self, fig):
        """Height (px) of the suptitle band an above-legend is pinned just
        below (the ``title_band`` of ``_top_space``, where it anchors the
        legend's top)."""
        _, _, legend_pos = self._top_space_for(fig, True)
        return (1 - legend_pos['y']) * (fig.layout.height or 800)

    def _top_space_for(self, fig, has_above, **kw):
        """``_top_space`` for ``fig`` at its own height, with the notebook's
        suptitle font and ``title_gap`` / ``legend_gap`` and the measured
        height of the top row's subplot titles. ``kw`` carries the legend's
        size (``legend_rows`` or ``legend_px``)."""
        return _top_space(
            fig.layout.title.text, (None, (fig.layout.height or 800) / 100),
            has_above, title_font_size=self._font_size('suptitle_size'),
            subplot_title_px=_subplot_title_px(fig),
            title_gap=self._gap('title_gap'), legend_gap=self._gap('legend_gap'),
            **kw)

    def _gap(self, key):
        """A top-band gap in px: the ``set_default_format`` value for ``key``
        (``'title_gap'`` / ``'legend_gap'``), else the built-in ``_LEGEND_GAP``."""
        value = self._plot_defaults.get(key)
        return _LEGEND_GAP if value is None else value

    def _fit_full_legend(self, fig):
        """Show every legend entry instead of letting Plotly scroll the legend,
        growing the figure so the plot area keeps its size. Mutates ``fig``.

        Plotly caps a horizontal legend at half the figure height and a side
        legend at the plot height, and scrolls past that — fine on screen, but
        an exported image just shows the clipped part. Short of the cap, an
        above-legend that overflows the band reserved for it isn't clipped but
        Plotly's margin autoexpand takes the overflow out of the plot area. So
        the cap is lifted, and a legend that outgrows its space gets room made:

        * an above-legend running past the top margin: the top margin and the
          height both grow to fit it (``_above_legend_height``), and the title
          and legend are re-anchored;
        * a side legend taller than the plot area: the bottom margin and the
          height grow by the difference, so it continues past the plot's bottom
          edge, beside the x-axis labels.

        A legend that already fits leaves the figure exactly as it was. Runs at
        most once per figure (``meta['uc_legend_fit']`` marks it), and not at
        all while ``_legend_fit_enabled`` is off (the dashboard's fixed-size
        panels)."""
        if fig is None or fig.layout.showlegend is False:
            return fig
        if not getattr(self, '_legend_fit_enabled', True):
            return fig
        meta = dict(fig.layout.meta or {})
        if 'uc_legend_fit' in meta:
            return fig
        try:
            fig.layout.legend.maxheight = _FULL_LEGEND_MAXHEIGHT
        except ValueError:
            return fig  # a Plotly without legend.maxheight: keep its scrolling

        leg, m = fig.layout.legend, fig.layout.margin
        height = fig.layout.height or 800
        top = 100 if m.t is None else m.t
        has_above = _has_above_legend(fig)
        delta = 0
        if has_above:
            # What has to fit above the plot: the legend, then the gap and
            # the top row's subplot titles under it.
            needed = (self._title_band(fig) + self._above_legend_height(fig)
                      + self._gap('legend_gap') + _subplot_title_px(fig))
            # Within a px is a fit: _reserve_top_band sized the band from the
            # same terms, which may not sum back to it exactly.
            if needed > top + 1:
                delta = needed + _PINNED_TOP_SLACK - top
                fig.update_layout(margin=dict(t=top + delta),
                                  height=height + delta)
        else:
            bottom = 80 if m.b is None else m.b
            delta = max(0, self._side_legend_height(fig) - (height - top - bottom))
            if delta:
                fig.update_layout(margin=dict(b=bottom + delta),
                                  height=height + delta)
        meta['uc_legend_fit'] = {'delta': delta}
        fig.update_layout(meta=meta)
        if delta:
            # The suptitle (and an above-legend) sit at container fractions of
            # the old height; re-pin them so the growth doesn't slide them down.
            self._anchor_top(fig)
        return fig

    def _full_legend_figure(self, fig):
        """``fig`` with its whole legend showing, for image output
        (``save_png``, static images). Fits a copy, so the interactive figure
        cached as ``last_fig`` keeps its scrolling legend; a figure that is
        already fitted (``legend_scroll=False``) is used as is."""
        if fig is None or 'uc_legend_fit' in dict(fig.layout.meta or {}):
            return fig
        return self._fit_full_legend(go.Figure(fig))

    @staticmethod
    def _extra_yaxes(fig):
        """The free-positioned right-hand y axes of a multi-axis plot
        (``plot_ymult``, ``bar``/``box`` with ``by='dataset_x'``), ordered
        left to right.

        The second y variable is anchored to the x axis's domain end and so
        follows it automatically; only the third and beyond carry an explicit
        paper ``position`` that has to be re-solved when the width changes.

        Ordered by axis number rather than by current ``position``, so the
        caller can overwrite positions as it walks the list without the order
        shifting underneath it."""
        defined = fig.to_plotly_json().get('layout', {})
        numbered = []
        for key in defined:
            if not key.startswith('yaxis'):
                continue
            ax = fig.layout[key]
            if ax.overlaying and ax.anchor == 'free' and ax.position is not None:
                numbered.append((int(key[5:] or 1), ax))
        return [ax for _, ax in sorted(numbered, key=lambda pair: pair[0])]

    @classmethod
    def _right_yaxis_slots(cls, fig):
        """``(slots, last_px)`` for a multi-axis plot's right-hand y axes.
        ``slots[k]`` is the px gap before the k-th free axis, i.e. the width
        the axis to its left needs for its own ticks and title (the anchored
        second axis first); ``last_px`` is what the outermost axis needs from
        the right margin. Empty slots when there are no free axes."""
        extras = cls._extra_yaxes(fig)
        if not extras:
            return [], 0
        keys = {id(fig.layout[k]): k for k in fig.to_plotly_json()['layout']
                if k.startswith('yaxis')}
        widths = [_yaxis_content_px(fig, 'yaxis2')]
        widths += [_yaxis_content_px(fig, keys[id(ax)]) for ax in extras]
        return widths[:-1], widths[-1]

    def _reflow_extra_yaxes(self, fig, panel_px, inner_px, slots):
        """Re-lay the extra y axes given a plot area of ``inner_px`` whose data
        region is ``panel_px`` wide, giving the k-th axis ``slots[k]`` px after
        its left neighbor. The last axis lands on paper 1.0, so ``margin.r``
        (sized for that axis) covers its labels."""
        axes = self._extra_yaxes(fig)
        if not axes:
            return
        # Normally panel_px + sum(slots) == inner_px. Where the 50% clamp left
        # less room than the axes want, scale every gap down evenly rather than
        # handing the first axes their full width and stacking the rest on the
        # edge.
        want = sum(slots)
        scale = min(1.0, (inner_px - panel_px) / want) if want else 1.0
        fig.update_layout(xaxis=dict(domain=[0, panel_px / inner_px]))
        edge = panel_px
        for ax, slot in zip(axes, slots):
            edge += slot * scale
            ax.position = min(1.0, edge / inner_px)

    @staticmethod
    def _legend_right_of_plot(fig):
        """True when the legend sits in the right margin: an explicit
        ``legend='right'`` placement, or Plotly's default vertical legend
        (orientation and x both unset, which Plotly puts at x=1.02)."""
        leg = fig.layout.legend
        return (fig.layout.showlegend is not False and leg.orientation != 'h'
                and (leg.x is None or leg.x >= 1))

    @staticmethod
    def _anchored_right_axis_px(fig):
        """Width (px) the second y axis's labels take in the right margin
        when it is anchored there (``plot_ymult`` or ``by='dataset_x'`` with
        two variables), else None."""
        ax = fig.layout.yaxis2 if 'yaxis2' in fig.layout.to_plotly_json() else None
        if ax is None or ax.side != 'right' or not ax.overlaying or ax.anchor == 'free':
            return None
        return _yaxis_content_px(fig, 'yaxis2')

    def _layout_right_yaxes(self, fig):
        """Space a multi-axis plot's right-hand y axes by what each one's tick
        labels and title actually need, once the style and font sizes are on
        the figure. The builders only know a fixed slot, so wide labels
        (``0.00125``, ``1540.5``) or a large tick font ran into the next axis.
        The right margin is sized for the outermost axis (plus a right-hand
        legend beyond it). A pinned plot size is handled afterward by
        ``_enforce_plot_size``, which reuses the same widths."""
        if fig is None:
            return fig
        slots, last_px = self._right_yaxis_slots(fig)
        if not slots:
            # Just the anchored second axis: it needs no re-laying, but a
            # right-hand legend has to clear its labels.
            px = (self._anchored_right_axis_px(fig)
                  if self._legend_right_of_plot(fig) else None)
            if px:
                r = max(fig.layout.margin.r or 80, px + 160)
                fig.update_layout(margin=dict(r=r))
                m = fig.layout.margin
                inner = (fig.layout.width or 1200) - (80 if m.l is None else m.l) - r
                fig.update_layout(legend=dict(x=1 + (px + 10) / inner))
            return fig
        right_legend = self._legend_right_of_plot(fig)
        r = last_px + (160 if right_legend else 0)
        fig.update_layout(margin=dict(r=r))
        m = fig.layout.margin
        width = fig.layout.width or 1200
        inner = width - (80 if m.l is None else m.l) - r
        panel = max(inner * 0.5, inner - sum(slots))
        self._reflow_extra_yaxes(fig, panel, inner, slots)
        if right_legend:
            fig.update_layout(legend=dict(x=1 + (last_px + 10) / inner))
        return fig

    def _enforce_plot_size(self, fig):
        """Resize the figure so its plot area matches the pinned ``plot_size`` — each
        panel in the default per-subplot mode, the whole grid otherwise.
        No-op unless a plot size is pinned.

        Runs in three steps, because the pieces depend on each other in one
        direction only: the width follows from the left/right margins, the top
        band follows from the width (how many rows the legend wraps to), and
        the height follows from the top band. The title and legend anchors are
        fixed up last, once the height they are expressed against is final.

        Extra right-hand y axes are the exception to "read the width off the
        domain": their slots are sized in px, so the domain that decides the
        width is itself a function of the width. That one is solved in closed
        form — ``plot area = data region + each extra axis's slot`` (from
        ``_right_yaxis_slots``) — and the axes are re-laid against the answer."""
        if fig is None or self._plot_size_px is None:
            return fig
        m = fig.layout.margin

        def mv(val, default):
            return default if val is None else val

        raw_w, raw_h = self._plot_size_px
        slots, last_px = self._right_yaxis_slots(fig)
        if raw_w is not None:
            if slots:
                if self.plot_size_per_subplot:
                    # The pin is the data region; the axes get their slots on top.
                    panel_px, inner_w = raw_w, raw_w + sum(slots)
                else:
                    # The pin is the whole plot area; the axes take their slots
                    # out of it, which is what whole-grid mode asks for.
                    inner_w = raw_w
                    panel_px = max(inner_w * 0.5, inner_w - sum(slots))
                self._reflow_extra_yaxes(fig, panel_px, inner_w, slots)
                if self._legend_right_of_plot(fig):
                    fig.update_layout(legend=dict(x=1 + (last_px + 10) / inner_w))
            else:
                inner_w = self._pinned_inner_size(fig)[0]
                px = (self._anchored_right_axis_px(fig)
                      if self._legend_right_of_plot(fig) else None)
                if px:
                    fig.update_layout(legend=dict(x=1 + (px + 10) / inner_w))
            fig.update_layout(width=inner_w + mv(m.l, 80) + mv(m.r, 80))
        top = self._pin_top_space(fig)
        if raw_h is not None:
            inner_h = self._pinned_inner_size(fig)[1]
            fig.update_layout(height=inner_h + top + mv(fig.layout.margin.b, 80))
        return self._anchor_top(fig)

    # ------------------------------------------------------------------
    # Gridline formatting
    # ------------------------------------------------------------------
    @staticmethod
    def _empty_grid_format():
        return {'x': {'major': {}, 'minor': {}},
                'y': {'major': {}, 'minor': {}}}

    def grid(self, visible=None, color=None, width=None, dash=None,
             axis='both', which='major', reset=False):
        """Configure gridline formatting. Settings persist across plots and sit
        on top of the active plot style (they survive ``set_plot_style`` and
        ``toggle_darkmode``).

        Only the options you pass are stored; repeated calls merge, so
        ``uc.grid(color='gray')`` then ``uc.grid(width=2)`` keeps both. Called
        with no arguments, returns the current settings without changing them.

        ``visible=True`` never re-enables grids that a plot deliberately hides
        (a per-call ``grid=False``, or the secondary axes of ``plot_ymult`` /
        secondary-y plots, whose grid is suppressed to avoid double gridlines);
        ``visible=False`` hides gridlines everywhere it targets.

        Parameters
        ----------
        visible : bool, optional
            Show or hide the targeted gridlines. Also accepts ``'reset'``,
            equivalent to ``reset=True``.
        color : str, optional
            Gridline color (named color, hex, or rgb/rgba string).
        width : float, optional
            Gridline width in px.
        dash : str, optional
            Dash pattern: one of GRID_DASH_OPTIONS ('solid', 'dot', 'dash',
            'longdash', 'dashdot', 'longdashdot') or a Matplotlib alias
            ('-', '--', '-.', ':').
        axis : {'both', 'x', 'y'}
            Which axes this call's options apply to (default 'both').
        which : {'major', 'minor', 'both'}
            Major gridlines (default), minor gridlines (off by default in
            Plotly — enable with ``uc.grid(which='minor', visible=True)``), or
            both.
        reset : bool
            Drop all stored gridline settings (equivalent to
            ``reset_format('grid')``). Note this resets *gridline* formatting;
            the subplot-grid defaults (ncols/nrows) live in
            ``set_default_format``.

        Examples
        --------
        uc.grid(False)                            # no gridlines
        uc.grid(color='lightgray', width=0.5, dash='dot')
        uc.grid(axis='x', visible=False)          # vertical gridlines off
        uc.grid(which='minor', visible=True)      # minor gridlines on
        uc.grid(reset=True)                       # back to the style's grid
        """
        if reset or visible == 'reset':
            self.grid_format = self._empty_grid_format()
            return

        if axis not in ('both', 'x', 'y'):
            raise ValueError(f"axis must be 'both', 'x' or 'y', got {axis!r}")
        if which not in ('major', 'minor', 'both'):
            raise ValueError(
                f"which must be 'major', 'minor' or 'both', got {which!r}")

        opts = {}
        if visible is not None:
            if not isinstance(visible, bool):
                raise TypeError(
                    f"visible must be True or False, got {visible!r}")
            opts['visible'] = visible
        if color is not None:
            if not validate_color(color):
                raise TypeError(
                    f"color must be a color string, got {type(color).__name__}")
            opts['color'] = color
        if width is not None:
            if isinstance(width, bool) or not isinstance(width, (int, float)):
                raise TypeError(
                    f"width must be numeric (px), got {type(width).__name__}")
            if width <= 0:
                raise ValueError(f"width must be positive, got {width}")
            opts['width'] = width
        if dash is not None:
            resolved = LINESTYLE_MAP_MPL_TO_PLOTLY.get(dash, dash)
            if resolved not in GRID_DASH_OPTIONS:
                valid = ', '.join(GRID_DASH_OPTIONS)
                raise ValueError(
                    f"dash must be one of {valid} (or a Matplotlib alias "
                    f"'-', '--', '-.', ':'), got {dash!r}")
            opts['dash'] = resolved

        if not opts:
            # Pure query: report what's set (deep copy so callers can't mutate).
            return {dim: {w: dict(o) for w, o in stored.items()}
                    for dim, stored in self.grid_format.items()}

        for dim in ('x', 'y') if axis == 'both' else (axis,):
            for w in ('major', 'minor') if which == 'both' else (which,):
                self.grid_format[dim][w].update(opts)

    def _apply_grid(self, fig):
        """Apply the sticky :meth:`grid` settings to a finished figure. Runs
        right after ``_apply_style`` so the explicit per-axis values land on
        top of the plot-style template.

        ``visible=True`` skips axes that carry an explicit ``showgrid=False``
        or overlay another axis — those grids were hidden deliberately (per-call
        ``grid=False``, secondary y axes) and re-enabling them would draw
        misaligned double grids.

        On polar subplots ``x`` is the angle and ``y`` the radius, as in
        :meth:`polar`: the x settings style the spokes, the y ones the
        circles. Polar axes have no minor grid."""
        if fig is None:
            return fig
        kinds = None
        for dim in ('x', 'y'):
            stored = self.grid_format[dim]
            if not (stored['major'] or stored['minor']):
                continue
            if kinds is None:
                kinds = _subplot_kinds(fig)
            cartesian, polar = kinds
            if polar:
                self._apply_polar_grid(fig, dim, stored['major'])
                if not cartesian:
                    continue
            axes = list(fig.select_xaxes() if dim == 'x' else fig.select_yaxes())
            for which, opts in stored.items():
                if not opts:
                    continue
                kw = {}
                if 'color' in opts: kw['gridcolor'] = opts['color']
                if 'width' in opts: kw['gridwidth'] = opts['width']
                if 'dash' in opts: kw['griddash'] = opts['dash']
                vis = opts.get('visible')
                for ax in axes:
                    ax_kw = dict(kw)
                    if vis is not None and not (
                            vis and (ax.overlaying or ax.showgrid is False)):
                        ax_kw['showgrid'] = vis
                    if ax_kw:
                        ax.update(**({'minor': ax_kw} if which == 'minor'
                                     else ax_kw))
        return fig

    @staticmethod
    def _apply_polar_grid(fig, dim, opts):
        """The major :meth:`grid` settings for ``dim`` on every polar subplot:
        'x' styles the angular grid (spokes), 'y' the radial one (circles)."""
        kw = {}
        if 'color' in opts: kw['gridcolor'] = opts['color']
        if 'width' in opts: kw['gridwidth'] = opts['width']
        if 'dash' in opts: kw['griddash'] = opts['dash']
        if opts.get('visible') is not None: kw['showgrid'] = opts['visible']
        if kw:
            key = 'angularaxis' if dim == 'x' else 'radialaxis'
            fig.update_polars(**{key: kw})

    # ------------------------------------------------------------------
    # Watermarks
    # ------------------------------------------------------------------
    def watermark(self, source=None, opacity=None, position=None, size=None,
                  layer=None, sizing=None, reset=False):
        """Stamp an image (logo, seal, 'DRAFT' graphic) onto every plot.

        Settings persist across plots and sit on top of the active plot style
        (they survive ``set_plot_style`` and ``toggle_darkmode``). Only the
        options you pass are stored; repeated calls merge, so
        ``uc.watermark('logo.png')`` then ``uc.watermark(opacity=0.3)`` keeps
        both. Called with no arguments, returns the current settings without
        changing them.

        Nothing is drawn until a ``source`` has been given. The image is
        inlined into the figure as base64, so it also shows up in
        ``save_png``, ``set_static_images`` mode, the '⧉ copy' button and the
        chart panels of a ``dashboard`` — not just the live notebook plot.
        (Table panels are rendered as HTML tables, not figures, so they carry
        no watermark.)

        Parameters
        ----------
        source : str | Path | bytes | PIL.Image, optional
            The watermark image: a local file path (png, jpg, jpeg, gif, webp,
            bmp, svg), an ``http(s)://`` URL, a ``data:`` URI, raw image bytes,
            or a PIL Image. Local files are read immediately, so a bad path
            raises here rather than silently drawing nothing later. A URL is
            passed through untouched and therefore only renders where the
            viewer can reach it — prefer a local file if you plan to export or
            copy the plot. The image is embedded in every figure, so keep it
            small; a multi-megabyte logo works against ``set_static_images``.
        opacity : float, optional
            0 (invisible) to 1 (fully opaque). Default 0.15.
        position : str | tuple, optional
            Where the image sits in the plot area: any combination of 'top' /
            'upper', 'bottom' / 'lower', 'left', 'right' and 'center' /
            'middle' — e.g. 'center' (default), 'bottom right', 'top',
            'center left'. Alternatively an explicit ``(x, y)`` pair in paper
            coordinates (0-1 across the plot area, ``(0, 0)`` = bottom left),
            which centers the image on that point.
        size : float | tuple, optional
            Size of the box the image is fitted into, as a fraction of the plot
            area. A scalar applies to both dimensions (default 0.3); pass
            ``(width, height)`` to set them separately. With the default
            ``sizing='contain'`` the image keeps its aspect ratio inside that
            box, so it never stretches.
        layer : {'below', 'above'}, optional
            Draw the watermark under the data (default 'below') or on top of
            it. 'above' plus a low opacity is the classic "tint the whole
            plot" look; 'below' keeps the data fully readable.
        sizing : {'contain', 'fill', 'stretch'}, optional
            How the image fills the size box — 'contain' (default) fits it
            whole, 'fill' crops to cover, 'stretch' distorts to fit exactly.
        reset : bool
            Remove the watermark and drop all stored settings (equivalent to
            ``reset_format('watermark')``). ``source='reset'`` does the same.

        Examples
        --------
        uc.watermark('logo.png')                          # faint, centered
        uc.watermark('logo.png', opacity=0.4, position='bottom right', size=0.15)
        uc.watermark('draft.png', layer='above', opacity=0.08)
        uc.watermark(position=(0.5, 0.1))                 # move the current one
        uc.watermark()                                    # show current settings
        uc.watermark(reset=True)                          # remove it
        """
        if reset or (isinstance(source, str) and source.lower() == 'reset'):
            self.watermark_format = {}
            return

        opts = {}
        if source is not None:
            # Resolve now so a bad path/type raises at the call site instead of
            # producing a figure with an image Plotly quietly declines to draw.
            opts['source'] = _watermark_data_uri(source)
            # Remember how the user named it, so the query form can echo
            # 'logo.png' instead of a multi-megabyte data URI.
            shown = os.fspath(source) if isinstance(source, os.PathLike) else source
            opts['source_repr'] = (
                shown if isinstance(shown, str) and not shown.startswith('data:')
                else f"<{type(source).__name__} image>")
        if opacity is not None:
            if isinstance(opacity, bool) or not isinstance(opacity, (int, float)):
                raise TypeError(
                    f"opacity must be numeric (0-1), got {type(opacity).__name__}")
            if not 0.0 <= opacity <= 1.0:
                raise ValueError(f"opacity must be between 0 and 1, got {opacity}")
            opts['opacity'] = float(opacity)
        if position is not None:
            _parse_watermark_position(position)     # validate now, resolve at draw
            opts['position'] = position
        if size is not None:
            if isinstance(size, (list, tuple)):
                if len(size) != 2:
                    raise ValueError("size tuple must be (width, height), got "
                                     f"{len(size)} values")
                dims = tuple(size)
            else:
                dims = (size, size)
            for val in dims:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise TypeError("size must be numeric (fraction of the plot "
                                    f"area), got {type(val).__name__}")
                if val <= 0:
                    raise ValueError(f"size must be positive, got {val}")
            opts['size'] = (float(dims[0]), float(dims[1]))
        if layer is not None:
            if layer not in ('below', 'above'):
                raise ValueError(f"layer must be 'below' or 'above', got {layer!r}")
            opts['layer'] = layer
        if sizing is not None:
            if sizing not in ('contain', 'fill', 'stretch'):
                raise ValueError("sizing must be 'contain', 'fill' or 'stretch', "
                                 f"got {sizing!r}")
            opts['sizing'] = sizing

        if not opts:
            # Pure query: report the resolved settings, with the source shown as
            # the user typed it rather than as a multi-megabyte data URI.
            current = dict(_WATERMARK_DEFAULTS)
            current['size'] = (current['size'], current['size'])
            current.update(self.watermark_format)
            current['source'] = current.pop('source_repr', None) or current['source']
            return current

        self.watermark_format.update(opts)

    def _apply_watermark(self, fig):
        """Draw the sticky :meth:`watermark` image on a finished figure.

        No-op until a source has been set. Any watermark already on the figure
        is removed first, so re-finalizing a figure replaces the image instead
        of stacking copies (which would compound the opacity)."""
        if fig is None:
            return fig
        keep = tuple(img for img in (fig.layout.images or ())
                     if getattr(img, 'name', None) != _WATERMARK_NAME)
        src = self.watermark_format.get('source')
        if src is None:
            if len(keep) != len(fig.layout.images or ()):
                fig.layout.images = keep
            return fig

        cfg = dict(_WATERMARK_DEFAULTS)
        cfg['size'] = (cfg['size'], cfg['size'])
        cfg.update(self.watermark_format)
        x, y, xanchor, yanchor = _parse_watermark_position(cfg['position'])
        sizex, sizey = cfg['size']
        fig.layout.images = keep + (dict(
            name=_WATERMARK_NAME, source=src,
            xref='paper', yref='paper', x=x, y=y,
            xanchor=xanchor, yanchor=yanchor,
            sizex=sizex, sizey=sizey, sizing=cfg['sizing'],
            opacity=cfg['opacity'], layer=cfg['layer']),)
        return fig

    def _font_size(self, name):
        """Resolved size for one font slot (e.g. ``'axes_tick_size'``): an
        explicit :meth:`set_font_sizes` value wins, else the active plot
        style's preference, else None (leave Plotly's own default).

        Keeping style sizes in ``_style_font_defaults`` rather than writing them
        into the ``*_size`` attributes means ``get_font_sizes`` keeps reporting
        what the *user* set, and ``set_font_sizes(reset=True)`` clears only that.
        """
        value = getattr(self, name, None)
        if value is not None:
            return value
        return self._style_font_defaults.get(name)

    def _apply_style(self, fig):
        """Re-theme a finished figure for the active plot style.

        Layout only: swapping the template restyles backgrounds, spines, ticks,
        grid and fonts, but cannot reach per-trace colors and markers (those are
        written explicitly from each Dataset) — :meth:`set_plot_style` owns that
        half.

        Skipped for the 'plotly' style: ``_base_layout`` already set
        plotly_white / plotly_dark on the way in, so there is nothing to swap
        and the figure comes out exactly as it did before plot styles existed.
        """
        if fig is None or self.plot_style == 'plotly':
            return fig
        fig.update_layout(template=self._template_name())
        return fig

    def _apply_footer(self, fig, footer):
        """Add a bottom text box (footer/caption) and reserve room for it below
        the x-axis labels. No-op when ``footer`` is falsy, so the default
        behavior (no footer) is unchanged. Uses ``self.footer_size`` if set.

        The footer is an annotation in paper coords with a negative ``y`` (i.e.
        in the bottom margin). Its position is computed against the *final* plot
        area height, including the ``set_plot_size`` height pin which is applied
        right after this in ``_finalize``."""
        if fig is None or not footer:
            return fig
        footer_size = self._font_size('footer_size')
        text = footer.replace('\n', '<br>')
        m = fig.layout.margin
        band = _bottom_space(text, footer_size)
        base_b = m.b if m.b is not None else 80
        new_b = base_b + band
        fig.update_layout(margin=dict(b=new_b))

        # Plot-area height in px (one paper-y unit). If the height is pinned via
        # set_plot_size, resolve it to the *paper* height the figure will be
        # given (in per-subplot mode the stored value is one panel); otherwise
        # derive it from the current figure height.
        pinned_h = self._pinned_inner_size(fig)[1]
        if pinned_h is not None:
            plot_h = pinned_h
        else:
            t = m.t if m.t is not None else 100
            plot_h = max(1.0, (fig.layout.height or 800) - t - new_b)

        # Sit the footer's bottom edge _FOOTER_PAD px above the figure's bottom,
        # below the axis labels (which occupy base_b); extra lines grow upward.
        y = -(new_b - _FOOTER_PAD) / plot_h
        ann = dict(text=text, showarrow=False, align='center',
                   x=0.5, xref='paper', xanchor='center',
                   y=y, yref='paper', yanchor='bottom')
        if footer_size is not None:
            ann['font'] = dict(size=footer_size)
        fig.add_annotation(**ann)
        return fig

    @staticmethod
    def _colorbars(fig):
        """The colorbars ``fig`` draws, on its traces and its coloraxes."""
        colorbars = []
        for trace in fig.data:
            cb = getattr(trace, 'colorbar', None)
            marker = getattr(trace, 'marker', None)
            if cb is None and marker is not None and getattr(marker, 'showscale', None):
                cb = marker.colorbar           # a polar contour field's colorbar
            if cb is not None:
                colorbars.append(cb)
        # A numeric hue's colorbar belongs to its layout coloraxis
        # (_apply_hue_coloraxes), not to any trace. Only the coloraxes a
        # trace draws with: the layout always lists a bare 'coloraxis'.
        used = {ca for tr in fig.data
                for ca in (getattr(tr, 'coloraxis', None),
                           getattr(getattr(tr, 'marker', None), 'coloraxis', None))
                if ca}
        colorbars += [fig.layout[ca].colorbar for ca in sorted(used)]
        return colorbars

    def _apply_fonts(self, fig):
        """Apply the resolved font sizes (user settings over plot-style
        defaults — see :meth:`_font_size`) to a Plotly figure."""
        if fig is None:
            return fig

        suptitle_size = self._font_size('suptitle_size')
        legend_size = self._font_size('legend_size')
        hover_size = self._font_size('hover_size')

        layout_updates = {}
        if suptitle_size is not None:
            layout_updates['title_font'] = dict(size=suptitle_size)
        if legend_size is not None:
            # Group titles (plot_ymult's grouped legend) otherwise take the
            # figure's base font, not the legend's. Same size as the entries,
            # as matplotlib draws legend titles, and as _legend_metrics sizes
            # a title row.
            layout_updates['legend'] = dict(font=dict(size=legend_size),
                                            grouptitlefont=dict(size=legend_size))
        if hover_size is not None:
            layout_updates['hoverlabel'] = dict(font=dict(size=hover_size))
        if layout_updates:
            fig.update_layout(**layout_updates)

        sp_size = self._font_size('subplot_title_size')
        if sp_size is not None and fig.layout.annotations:
            for ann in fig.layout.annotations:
                # Reference-line labels carry their own size; skip them so the
                # subplot-title sweep doesn't overwrite it.
                if (getattr(ann, 'name', None) or '').startswith(_LINE_LABEL_NAME):
                    continue
                ann.font = dict(size=sp_size)

        # With the real suptitle, legend and subplot-title fonts now applied,
        # re-reserve the top band: _base_layout sized it for default fonts and
        # a guessed legend, with no room for the top row's subplot titles.
        # Only where _base_layout set the top margin in the first place. With
        # no suptitle and no legend above (suptitle=False, legend='off') this
        # gives the band back, down to a small pad over the plot.
        if fig.layout.margin.t is not None:
            self._reserve_top_band(fig)

        axes_title_size = self._font_size('axes_title_size')
        axes_tick_size = self._font_size('axes_tick_size')
        x_updates, y_updates = {}, {}
        if axes_title_size is not None:
            x_updates['title_font'] = dict(size=axes_title_size)
            y_updates['title_font'] = dict(size=axes_title_size)
        if axes_tick_size is not None:
            x_updates['tickfont'] = dict(size=axes_tick_size)
            y_updates['tickfont'] = dict(size=axes_tick_size)
        cartesian, polar = _subplot_kinds(fig)
        if x_updates and (cartesian or not polar):
            fig.update_xaxes(**x_updates)
        if y_updates and (cartesian or not polar):
            fig.update_yaxes(**y_updates)
        if polar and x_updates:
            fig.update_polars(angularaxis=dict(tickfont=x_updates.get('tickfont', {})),
                              radialaxis=y_updates)

        cb_size = self._font_size('colorbar_size')
        if cb_size is not None:
            for cb in self._colorbars(fig):
                cb.tickfont = dict(size=cb_size)
                if cb.title is not None:
                    try:
                        cb.title.font = dict(size=cb_size)
                    except (AttributeError, ValueError):
                        cb.title = dict(text=str(cb.title), font=dict(size=cb_size))

        return fig

    def _reserve_top_band(self, fig):
        """Re-reserve the top band — suptitle, above-legend, the top row's
        subplot titles — at the figure's own height, the way ``_base_layout``
        first reserved it but with the real fonts and the notebook's gaps (see
        ``_top_space_for``). The legend is sized by its measured height
        (``_above_legend_height``) rather than ``_base_layout``'s row guess,
        so a legend that wraps further than guessed can't land on the subplot
        titles; capped at half the figure, where Plotly starts scrolling it."""
        has_above = _has_above_legend(fig)
        legend_px = None
        if has_above:
            legend_px = min(self._above_legend_height(fig),
                            0.5 * (fig.layout.height or 800))
        top_margin, title_pos, legend_pos = self._top_space_for(
            fig, has_above, legend_px=legend_px)
        geo = {'margin': dict(t=top_margin)}
        if fig.layout.title.text:
            geo['title'] = dict(y=title_pos['y'])
        if legend_pos is not None:
            geo['legend'] = dict(y=legend_pos['y'])
        fig.update_layout(**geo)

    def _add_legend_entries(self, fig):
        """Add the :meth:`legend_entry` entries to ``fig``'s legend, as
        traces with one ``None`` point (Plotly lists a trace with no points
        at all nowhere). Returns the traces added.

        Called from ``_finalize`` after the plot style is applied, since an
        entry without a color takes the template's text color, and before
        the font and plot-size steps, which size the above-legend's band
        from the entries it then holds (``_reserve_top_band``,
        ``_pin_top_space``)."""
        if fig is None or not self._custom_legend or fig.layout.showlegend is False:
            return []

        fmt = self.default_format
        text_color = (fig.layout.template.layout.font.color
                      or ('white' if self.darkmode else 'black'))
        # On a polar plot a Cartesian trace would draw empty x/y axes across
        # the discs, so the entries are polar there.
        if _subplot_kinds(fig) == (False, True):
            entry_cls, coords = go.Scatterpolar, dict(r=[None], theta=[None])
        else:
            entry_cls, coords = go.Scatter, dict(x=[None], y=[None])
        placed = dict.fromkeys(_LEGEND_ENTRY_RANKS, 0)
        added = []
        for name, spec in self._custom_legend.items():
            position = spec.get('position') or 'end'
            rank = _LEGEND_ENTRY_RANKS[position] + placed[position]
            placed[position] += 1
            color = spec.get('color') or text_color
            marker, dash = spec.get('marker'), spec.get('linestyle')
            width = spec.get('linewidth')
            size = spec.get('markersize')
            mode = '+'.join(['lines'] * (dash is not None)
                            + ['markers'] * (marker is not None)) or 'none'
            fig.add_trace(entry_cls(
                **coords, mode=mode, name=name, showlegend=True,
                legendrank=rank, hoverinfo='skip',
                line=dict(color=color, dash=dash or 'solid',
                          width=fmt.get('linewidth', 2) if width is None else width),
                marker=dict(color=color, symbol=marker or 'circle',
                            size=fmt.get('markersize', 10) if size is None else size,
                            line=dict(width=fmt.get('edgewidth', 1),
                                      color=fmt.get('edge_color', 'black')))))
            added.append(fig.data[-1])
        return added

    # legendgroup prefixes the plot builders tag a dataset's traces with.
    _SET_LEGEND_GROUPS = ('group_', 'set_', 'overlay_')

    def _hide_legend_sets(self, fig):
        """Drop the legend entries of sets hidden with :meth:`legend`, leaving
        their traces drawn. Returns the traces it changed.

        A dataset's traces are recognized by their per-set ``legendgroup`` tag,
        or by the ``'<index>: <title>'`` name (optionally with a
        ``' — <column>'`` suffix) the builders give them where the group is
        keyed by variable instead (``plot_ymult`` grouped by vars)."""
        hidden = [ds for ds in self.sets if not getattr(ds, 'show_legend', True)]
        if fig is None or not hidden:
            return []
        groups = {f'{p}{ds.index}' for ds in hidden for p in self._SET_LEGEND_GROUPS}
        names = {f'{ds.index}: {ds.title}' for ds in hidden}
        changed = []
        for tr in fig.data:
            name = getattr(tr, 'name', None) or ''
            if (getattr(tr, 'legendgroup', None) in groups or name in names
                    or name.split(' — ')[0] in names):
                tr.showlegend = False
                changed.append(tr)
        return changed

    def _finalize(self, fig, suppress_legends, footer=None):
        """Shared tail for every plotting method: apply the plot style and font
        sizes, add the optional footer, optionally collapse traces to
        legend-only, and cache the figure as ``last_fig``.

        This is the one step a new plotting method must not forget — keeping the
        ``self.last_fig`` cache contract in a single place. Grid sizing, decorations,
        and axis-limit ranges stay in each method, since those differ per plot type.

        ``footer`` is added after ``_apply_fonts`` (so the subplot-title font loop
        doesn't resize it) and before ``_enforce_plot_size`` (so the reserved
        bottom margin is included when pinning the plot area). The watermark
        follows it: sized in paper coords, it is unaffected by either, and
        running last keeps it out of the margin arithmetic entirely.

        With ``set_default_format(legend_scroll=False)`` the whole legend is
        shown (``_fit_full_legend``) once the plot size is final; static images
        always show it, via a fitted copy.

        The custom :meth:`legend_entry` entries are added here too, so a new
        plotting method lists them without doing anything.

        The figure's axis -> parameter map (for :meth:`freeze_scales`) is
        carried onto the figure that comes out, in case a step copies it.
        """
        axis_params = getattr(fig, _AXIS_PARAMS_ATTR, None)
        shared = getattr(fig, _AXIS_SHARED_ATTR, None)
        fig = self._apply_style(fig)
        fig = self._apply_grid(fig)
        entries = self._add_legend_entries(fig)
        fig = self._apply_fonts(fig)
        # Before the right-hand axes are spaced by the width of their labels.
        fig = self._apply_units(fig, axis_params, shared)
        fig = self._layout_right_yaxes(fig)
        fig = self._apply_footer(fig, footer)
        fig = self._apply_watermark(fig)
        # Before _enforce_plot_size, so the pinned top band isn't sized for
        # legend entries of hidden sets.
        unlisted = self._hide_legend_sets(fig)
        fig = self._enforce_plot_size(fig)
        if not self._apply_default('legend_scroll', None, True):
            fig = self._fit_full_legend(fig)
        if fig is not None and suppress_legends:
            fig.update_traces(visible='legendonly')
            # A set with no legend entry would have no way to be shown again,
            # and a custom entry has nothing to show: it would only grey out.
            for tr in unlisted + entries:
                tr.visible = True
        _guard_marker_interval(fig)
        if fig is not None and axis_params is not None:
            setattr(fig, _AXIS_PARAMS_ATTR, axis_params)
        self.last_fig = fig
        if self.static_images and fig is not None:
            # An image can't scroll: always render the whole legend.
            return self._render_static(self._full_legend_figure(fig))
        if fig is not None and self.copy_buttons and type(fig) is go.Figure:
            # The button shows when the figure does: see _CopyButtonFigure.
            # Reassigned in place rather than copied, which keeps the object
            # (and the links back to it from its traces and layout) and skips
            # go.Figure(fig)'s re-validation of all the data.
            fig.__class__ = _CopyButtonFigure
        return fig

    @staticmethod
    def _suppress_mathjax():
        """Disable Plotly's MathJax so static images don't carry the
        'Loading [MathJax]...' artifact. Shared by save_png and the static
        render path so the two can't drift."""
        import plotly.io as pio
        pio.defaults.mathjax = None

    def _render_static(self, fig):
        """Render ``fig`` to a flat inline PNG to keep notebook size down.

        Falls back to returning the interactive figure (warning once) if static
        rendering fails — e.g. 'kaleido' isn't installed — so a missing dep
        degrades to interactive plots rather than making every plot vanish."""
        try:
            from IPython.display import Image
            self._suppress_mathjax()
            return Image(fig.to_image(format="png", scale=self.static_scale))
        except Exception as e:
            if not getattr(self, '_static_warned', False):
                print(f"Static image render failed ({e}); falling back to "
                      "interactive plots. Is 'kaleido' installed?")
                self._static_warned = True
            return fig

    def set_static_images(self, enabled=True, scale=None):
        """Return plots as flat inline PNGs instead of interactive Plotly HTML.

        Interactive figures embed plotly.js in the notebook, bloating file size
        — especially with many plots. Enabling this makes every plotting method
        return a static PNG (via ``IPython.display.Image``) instead, while
        ``last_fig`` still caches the real figure so ``save_png`` and re-styling
        keep working. Requires the 'kaleido' package; if it's missing, plots
        fall back to interactive automatically. Static images always show the
        whole legend, made taller where it would otherwise scroll.

        Note: with static mode on, plotting methods return an ``Image``, not a
        Plotly ``Figure``, so you can't chain ``.update_layout(...)`` on the
        return value — use ``uc.last_fig`` for that.

        Parameters
        ----------
        enabled : bool — turn static images on (default) or off.
        scale : float > 0, optional — PNG resolution multiplier (default 2).

        Examples
        --------
        uc.set_static_images()            # on, keeps notebook small
        uc.set_static_images(scale=3)     # higher-resolution PNGs
        uc.set_static_images(False)       # back to interactive figures
        """
        self.static_images = bool(enabled)
        if scale is not None:
            if (isinstance(scale, bool) or not isinstance(scale, (int, float))
                    or scale <= 0):
                raise ValueError(f"scale must be a positive number, got {scale!r}")
            self.static_scale = scale
        state = "on" if self.static_images else "off"
        print(f"Static images {state} (scale={self.static_scale}).")

    @property
    def float32(self):
        """Whether loaded float columns are stored as float32 (default False).

        Setting it True converts what is already loaded as well, quietly;
        :meth:`set_float32` does the same and reports what it converted.
        Setting it False stores later loads as float64 again and leaves
        converted columns as they are, since the digits they lost don't come
        back.
        """
        return self._float32

    @float32.setter
    def float32(self, enabled):
        enabled = bool(enabled)
        if enabled and not self._float32:
            self._float32 = True
            self._convert_to_float32()
        self._float32 = enabled

    def _convert_to_float32(self):
        """Store the loaded float64 columns float32 allows as float32. Returns
        the labels kept as float64."""
        self._reconcile_columns()
        converted, kept = _to_float32(self._combined_df)
        if converted is not self._combined_df:
            self._combined_df = converted
            self._snapshot_columns()
        return kept

    def set_float32(self, enabled=True):
        """Store loaded float columns as float32 (``enabled=True``) instead of
        float64, halving the memory the data takes — and what a large load
        peaks at.

        float32 keeps about 7 significant digits, which no plot or table
        shows; float64's 15 or so matter only at the extremes. A column whose
        rounding would be visible stays float64 regardless: one whose values
        sit on a large offset from their spread, such as epoch-second
        timestamps, which float32 would round to minutes (see
        ``FLOAT32_TOLERANCE``). Each column is checked set by set as it loads,
        and a column float64 in any set is float64 in all of them.

        Turning it on converts what is already loaded, so it can be set before
        or after loading; set it first to also save the float64 peak of the
        load itself. Columns added later through ``ds['x'] = ...`` or
        :meth:`set_column` stay float64. Saved with the session.

        Examples
        --------
        uc.set_float32()          # before loading a large set of files
        uc.load(paths)
        uc.set_float32(False)     # later loads keep float64 again
        """
        enabled = bool(enabled)
        if not enabled:
            self._float32 = False
            print("Loaded floats stored as float64 from now on "
                  "(converted columns stay float32).")
            return
        before = self._combined_df.memory_usage(deep=False).sum()
        self._float32 = True
        kept = self._convert_to_float32()
        saved = before - self._combined_df.memory_usage(deep=False).sum()
        print(f"Loaded floats stored as float32"
              + (f"; {saved / 1e6:,.0f} MB freed" if saved > 0 else "") + ".")
        if kept:
            names = ', '.join(map(str, kept[:5])) + (', ...' if len(kept) > 5 else '')
            print(f"Kept {len(kept)} column(s) as float64, where float32 would "
                  f"round visibly: {names}")

    def set_copy_buttons(self, enabled=True):
        """Show (default) or hide the '⧉ copy' button above interactive plots.

        The button copies the rendered plot to the clipboard as a PNG image,
        entirely in the browser (no kaleido round trip) — handy for pasting
        plots into slides, docs, or chats. It applies to interactive figures
        only; static-image mode (``set_static_images``) has no button because
        the browser's native right-click → Copy Image already works on PNGs.

        The setting is read when a plot is made: a figure made with buttons on
        shows its button wherever it is displayed (``fig``, ``display(fig)``,
        ``fig.show()``), and a figure that is never displayed shows none.

        Examples
        --------
        uc.set_copy_buttons(False)   # hide the buttons
        uc.set_copy_buttons()        # show them again
        """
        self.copy_buttons = bool(enabled)
        print(f"Plot copy buttons {'on' if self.copy_buttons else 'off'}.")

    @staticmethod
    def _display_copy_button():
        """Display a small right-aligned '⧉ copy' button as its own HTML
        output, immediately before a :class:`_CopyButtonFigure` displays
        itself — so the button lands directly above the plot in the notebook.

        The button and the plot are separate outputs, so at click time the
        handler finds its plot geometrically: the nearest ``.js-plotly-plot``
        just below the button (within 300px, so it never grabs a plot from a
        later cell — ``fig.show(renderer='browser')``, say, puts the plot in
        another window).

        Rasterizing prefers ``Plotly.toImage`` when the page exposes a global
        ``Plotly`` (classic notebook renderer); otherwise — e.g. JupyterLab's
        mime extension keeps plotly.js module-scoped — it composites the
        plot's stacked ``svg.main-svg`` layers *and* WebGL ``.gl-canvas``
        layers onto a canvas, in DOM (= paint) order. Two traps the fallback
        handles:

        * WebGL traces (``scattergl``, used past ``WEBGL_POINT_THRESHOLD``)
          live on ``<canvas>``, not in the SVG layers, and their drawing
          buffer may already be cleared at click time — so the handler forces
          a synchronous scene redraw and snapshots the gl canvases in the
          same task, before any async SVG work.
        * When the page has a ``<base>`` tag (JupyterLab does), plotly writes
          ``clip-path``/``fill`` references as absolute page URLs. Those
          can't resolve inside a serialized standalone SVG — Chrome then
          skips the clip, Firefox drops the whole clipped group (no markers /
          no bars) — so the handler rewrites them back to local ``#id``
          fragments before serializing.

        The clipboard ``ClipboardItem`` wraps the PNG *promise* so the write
        starts inside the click gesture (required by Safari)."""
        # Only under a live IPython kernel: in plain scripts the `display`
        # shim degrades to print, which would dump this HTML to stdout.
        try:
            from IPython.core.getipython import get_ipython
        except ImportError:
            return
        if get_ipython() is None:
            return

        import uuid
        uid = f"unichart-copy-{uuid.uuid4().hex}"

        snippet = """
        <div id="__UID__" style="display:flex; justify-content:flex-start; margin:2px 0 0 0;">
            <button type="button" class="uc-plot-copy-btn"
                    title="Copy this plot as a PNG image to the clipboard"
                    style="font: inherit; font-size: 12px; padding: 2px 10px;
                           cursor: pointer; color: inherit; opacity: 0.75;
                           background: transparent; border-radius: 6px;
                           border: 1px solid rgba(128, 128, 128, 0.5);"
            >&#x29C9; copy</button>
        </div>
        <script>
        (function() {
            var btn = document.querySelector("#__UID__ .uc-plot-copy-btn");
            if (!btn) { return; }
            var flash = function(msg) {
                btn.textContent = msg;
                setTimeout(function() { btn.textContent = "\\u29C9 copy"; }, 1400);
            };
            // Fallback rasterizer for pages without a window.Plotly global:
            // composite the plot's stacked SVG layers and WebGL canvases onto
            // one canvas, in document order (= plotly's paint order: plot
            // layer, gl traces, annotations above). See the Python docstring
            // for the two traps handled here (gl buffer readback, absolute
            // url() references under a <base> tag).
            var svgToPng = async function(gd) {
                var layers = gd.querySelectorAll(
                    "svg.main-svg, canvas.gl-canvas-context, canvas.gl-canvas-focus");
                var firstSvg = gd.querySelector("svg.main-svg");
                if (!firstSvg) { throw new Error("no svg layers"); }
                var rect = firstSvg.getBoundingClientRect();
                var scale = 2;
                var canvas = document.createElement("canvas");
                canvas.width = Math.round(rect.width * scale);
                canvas.height = Math.round(rect.height * scale);
                var ctx = canvas.getContext("2d");
                ctx.scale(scale, scale);
                // WebGL drawing buffers may already be cleared (plotly doesn't
                // always preserveDrawingBuffer), so force a synchronous scene
                // redraw and snapshot the gl canvases NOW, in this same task —
                // before the async SVG loads below let the browser composite
                // (and clear) them again.
                try {
                    var plots = (gd._fullLayout || {})._plots || {};
                    for (var k in plots) {
                        var scene = plots[k]._scene;
                        if (scene && scene.draw) { scene.draw(); }
                    }
                } catch (e) { /* internal API — best effort */ }
                var snaps = [];
                for (var i = 0; i < layers.length; i++) {
                    if (layers[i].tagName !== "CANVAS") { snaps.push(null); continue; }
                    var s = null;
                    if (layers[i].width && layers[i].height) {
                        try {
                            s = document.createElement("canvas");
                            s.width = layers[i].width;
                            s.height = layers[i].height;
                            s.getContext("2d").drawImage(layers[i], 0, 0);
                        } catch (e) { s = null; }
                    }
                    snaps.push(s);
                }
                // Under a <base> tag plotly writes url() refs (clip-path,
                // gradient fills) as absolute page URLs, which break inside a
                // standalone serialized SVG; rewrite them to local #fragments.
                var URL_ATTRS = ["clip-path", "fill", "stroke", "filter", "mask"];
                var toLocal = function(v) {
                    return v.replace(/url\\((['"]?)[^#)]*#/g, "url($1#");
                };
                var fixRefs = function(root) {
                    var els = root.querySelectorAll("*");
                    for (var i = 0; i < els.length; i++) {
                        for (var j = 0; j < URL_ATTRS.length; j++) {
                            var v = els[i].getAttribute(URL_ATTRS[j]);
                            if (v && v.indexOf("url(") !== -1 && v.indexOf("#") !== -1) {
                                els[i].setAttribute(URL_ATTRS[j], toLocal(v));
                            }
                        }
                        var st = els[i].getAttribute("style");
                        if (st && st.indexOf("url(") !== -1 && st.indexOf("#") !== -1) {
                            els[i].setAttribute("style", toLocal(st));
                        }
                    }
                };
                for (var i = 0; i < layers.length; i++) {
                    var r = layers[i].getBoundingClientRect();
                    var x = r.left - rect.left, y = r.top - rect.top;
                    if (layers[i].tagName === "CANVAS") {
                        if (snaps[i]) { ctx.drawImage(snaps[i], x, y, r.width, r.height); }
                        continue;
                    }
                    var clone = layers[i].cloneNode(true);
                    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
                    clone.setAttribute("xmlns:xlink", "http://www.w3.org/1999/xlink");
                    fixRefs(clone);
                    var url = URL.createObjectURL(new Blob(
                        [new XMLSerializer().serializeToString(clone)],
                        {type: "image/svg+xml;charset=utf-8"}));
                    try {
                        await new Promise(function(res, rej) {
                            var img = new Image();
                            img.onload = function() {
                                ctx.drawImage(img, x, y, r.width, r.height);
                                res();
                            };
                            img.onerror = rej;
                            img.src = url;
                        });
                    } finally { URL.revokeObjectURL(url); }
                }
                return new Promise(function(res, rej) {
                    canvas.toBlob(function(b) {
                        if (b) { res(b); } else { rej(new Error("toBlob failed")); }
                    }, "image/png");
                });
            };
            btn.addEventListener("click", function() {
                // Nearest rendered plot just below the button = this plot.
                var b = btn.getBoundingClientRect();
                var best = null, bestTop = Infinity;
                document.querySelectorAll(".js-plotly-plot").forEach(function(el) {
                    var r = el.getBoundingClientRect();
                    if (r.height > 0 && r.top >= b.bottom - 1 &&
                            r.top - b.bottom < 300 && r.top < bestTop) {
                        best = el; bestTop = r.top;
                    }
                });
                if (!best) { flash("\\u2717 no plot"); return; }
                if (!navigator.clipboard || !window.ClipboardItem) {
                    flash("\\u2717 no clipboard"); return;
                }
                // ClipboardItem wraps the promise so the write starts inside
                // the click gesture even though rasterizing takes a moment.
                var png = (window.Plotly && window.Plotly.toImage)
                    ? window.Plotly.toImage(best, {format: "png", scale: 2})
                          .then(function(u) { return fetch(u); })
                          .then(function(r) { return r.blob(); })
                    : svgToPng(best);
                navigator.clipboard.write([new ClipboardItem({"image/png": png})])
                    .then(function() { flash("\\u2713 copied"); },
                          function() { flash("\\u2717 failed"); });
            });
        })();
        </script>
        """.replace("__UID__", uid)

        display(HTML(snippet))

    # ------------------------------------------------------------------
    # Main Plot Function
    # ------------------------------------------------------------------
    @_uses_method_defaults
    def plot(self, x=None, y=None, *, by='vars', subplot_sets=None, subplot_queries=None,
             subplot_scales=None, labels='all', subplot_titles=None, suptitle=None,
             footer=None, figsize=None, ncols=None, nrows=None, hspace=None, vspace=None,
             legend=None, suppress_legends=None, **kwargs):
        """
        Main plotting wrapper.

        Parameters:
        -----------
        x, y : str or list of str
            Columns to plot; lists pair up, a single one is shared.
            ``by='sets'`` and ``'ymult'`` take a single x. Left out, they fall
            back to the previous plotting call's.
        by : str, optional
            'vars'    (default) - Subplot per Y variable.
            'sets' / 'datasets' - Subplot per Dataset.
            'ymult'           - Single plot, multiple Y axes (delegates to plot_ymult).
            'marginal'        - Scatter with marginal distribution strips
                                (delegates to plot_marginal).
            Any other value raises ``ValueError``.
        subplot_titles : list of str, optional
            Titles of the ``by='vars'`` or ``'marginal'`` subplots.
        subplot_sets : list, optional
            The datasets each subplot draws, in subplot order like
            ``subplot_titles``: one entry per subplot, each anything
            :meth:`select` takes (``2``, ``[0, 3]``, ``'0:3'``, ``'all'``) or
            ``None`` for the current selection. A named set is drawn even when
            deselected, and the selection itself is left as it is (a set whose
            query matched no rows still draws nothing). With a single ``y``,
            each entry gets its own panel of that variable, titled by its
            sets::

                uc.plot('time', ['T', 'P'], subplot_sets=['0:3', '3:6'])
                uc.plot('time', 'T', subplot_sets=[[0, 1], [2, 3]])

            For ``by='vars'`` only; other ``by`` values ignore it with a
            warning.
        subplot_queries : list, optional
            A query for each subplot's rows, in subplot order: one entry per
            subplot, each a query string like :meth:`query` takes, or ``None``
            for no query of its own. It applies on top of each set's own
            :meth:`query` and leaves those as they are. A set without a column
            the query names sits that subplot out (a query no set can
            evaluate raises). With a single ``y``, each entry gets its own
            panel of that variable, titled by its query::

                uc.plot('time', 'T', subplot_queries=['phase == "climb"',
                                                      'phase == "cruise"'])

            For ``by='vars'`` and ``'marginal'`` (see :meth:`plot_marginal`);
            other ``by`` values ignore it with a warning.
        subplot_scales : list, optional
            Axis ranges for each subplot, in subplot order, overriding
            :meth:`scale` there: one entry per subplot, each ``None`` (the
            ``scale()`` limits) or a dict of parameter -> range, as
            ``scale()`` takes them, applied to whichever axis of that subplot
            shows the parameter. A range is a ``(lo, hi)`` pair, ``None`` (the
            ``scale()`` limit) or ``'auto'`` (autorange, ignoring
            ``scale()``). With a single ``y``, each entry gets its own panel
            of that variable — a zoomed view beside the full one::

                uc.plot('time', 'T', subplot_scales=[None, {'time': (0, 60)}])
                uc.plot('time', ['T', 'P'],
                        subplot_scales=[{'T': (0, 500), 'time': (0, 60)}, None])

            For ``by='vars'`` only, like ``subplot_sets``. When several of
            ``subplot_sets``, ``subplot_queries`` and ``subplot_scales`` are
            given, each needs the same number of entries.
        labels : str, optional
            Which subplots carry axis titles (default 'all'):
            'all'   - every subplot titles both its axes.
            'auto'  - a title the subplots of a grid column (x) or row (y) all
                      share goes only on the outer one, the bottom subplot of
                      the column or the first of the row; a column or row
                      whose titles differ keeps them all::

                          uc.plot('time', ['T', 'P', 'V', 'Q'], ncols=2,
                                  labels='auto')   # 'time' on the bottom row

            'outer' - only the outer subplots carry titles, as with 'auto'
                      but whether or not the others' titles match.
            With ``by='sets'`` a secondary y title goes on the last subplot of
            its row. Tick labels stay on every subplot, since subplots may
            show different ranges. ``plot_defaults(labels='auto')`` makes it
            the default. For ``by='vars'`` and ``by='sets'``; ``'ymult'`` and
            ``'marginal'`` ignore it with a warning.
        legend : str, optional
            Legend placement, matching ``plot_ymult`` (default 'above', or the
            ``set_default_format(legend=)`` default):
            'above' - horizontal legend above the plot.
            'right' - vertical legend to the right of the plot.
            'off'   - hide the legend, giving its room to the plot.
        suptitle : str or False, optional
            Figure title (default: the notebook's ``suptitle``, else one made
            from the columns). ``False`` draws none and gives its room to the
            plot; ``uc.suptitle = False`` does that for every plot.
        footer, figsize, ncols, nrows, suppress_legends : optional
            Text under the plot, size in inches, grid shape, and whether the
            traces start hidden (shown in the legend only).
        hspace, vspace : number or str, optional
            Gap between subplot columns / rows: pixels if 1 or more (``60``,
            ``'60px'``), a fraction of the plot area if below 1. Defaults to
            ``set_default_format(hspace=, vspace=)`` or, unset, a fixed pixel
            budget per gap (80 px / 70 px) whatever the grid size. The bar,
            box, histogram and contour methods take the same two arguments.
        marker_interval : optional (keyword)
            Show only some of each trace's markers; the line and hover still
            use every point. ``2`` = every other marker, ``(1, 2)`` = every
            other starting from the second, ``'10:-10:5'`` = a slice, a list
            = those point numbers. Overrides :meth:`marker_interval` for this call
            (``1`` brings every marker back). Works with every ``by``.

        Remaining keyword arguments go to the layout ``by`` picks: ``uniplot``'s
        (``color=``, ``hue=``, ...) for 'vars', :meth:`plot_marginal`'s for
        'marginal', ``style_by=`` / ``legend_group_by=`` for 'ymult'. One the
        layout doesn't use is ignored with a warning; an unknown one raises
        ``TypeError``.
        """
        if figsize is None: figsize = self.figsize
        _check_by('plot', by)
        legend = _check_legend(self._apply_default('legend', legend, 'above'))
        suppress_legends = self._apply_default('suppress_legends', suppress_legends, False)
        if kwargs.get('marker_interval') is not None:
            # Stored form before the call is recorded: a (start, N) tuple would
            # come back from a session's JSON as two point numbers.
            kwargs['marker_interval'] = _check_marker_interval(kwargs['marker_interval'])
        # Likewise: a Dataset or slice in it has no JSON form.
        subplot_sets = _check_subplot_sets(subplot_sets)
        subplot_queries = _check_subplot_queries(subplot_queries)
        subplot_scales = _check_subplot_scales(subplot_scales)
        labels = _check_axis_labels(labels)
        if by in ('ymult', 'marginal') and labels != 'all':
            warnings.warn(f"plot() ignores labels={labels!r} with by={by!r}: it "
                          "places the axis titles of a by='vars' or by='sets' "
                          "subplot grid.", UserWarning, stacklevel=3)
        if by in ('sets', 'datasets', 'ymult', 'marginal'):
            for name, value, what in (
                    ('subplot_sets', subplot_sets, "picks the sets of"),
                    ('subplot_queries', subplot_queries, "queries the rows of"),
                    ('subplot_scales', subplot_scales, "sets the axis ranges of")):
                if value and not (by == 'marginal' and name == 'subplot_queries'):
                    # stacklevel 3: past the _uses_method_defaults wrapper, to
                    # the caller's line.
                    warnings.warn(f"plot() ignores {name} with by={by!r}: it "
                                  f"{what} each by='vars' subplot.", UserWarning,
                                  stacklevel=3)
            subplot_sets = subplot_scales = None
            if by != 'marginal':
                subplot_queries = None
        # **kwargs: a name no layout takes is a mistake, one this layout
        # doesn't is ignored aloud, like the named arguments it can't use.
        used = _plot_kwargs(by)
        for name in kwargs:
            if not any(name in _plot_kwargs(b) for b in _BY_LAYOUTS['plot']):
                raise TypeError(f"plot() got an unexpected keyword argument {name!r}")
        ignored = [k for k, v in kwargs.items() if k not in used and v is not None]
        named = {'subplot_titles': subplot_titles, 'ncols': ncols, 'nrows': nrows,
                 'hspace': hspace, 'vspace': vspace}
        ignored += [k for k in {'ymult': tuple(named), 'sets': ('subplot_titles',),
                                'datasets': ('subplot_titles',)}.get(by, ())
                    if named[k] is not None]
        if ignored:
            hint = ("; its colors are per variable: use var_format(<variable>, color=...)"
                    if by in ('sets', 'datasets') and 'color' in ignored else "")
            _warn_caller(f"plot(by={by!r}) ignores {', '.join(ignored)}{hint}.")
        kwargs = {k: v for k, v in kwargs.items() if k in used}

        # Delegate to the multi-y wrapper if requested
        if by == 'ymult':
            return self.plot_ymult(x=x, y=y, suptitle=suptitle,
                                     footer=footer, figsize=figsize, legend=legend,
                                     suppress_legends=suppress_legends,
                                     **kwargs)

        if by == 'marginal':
            return self.plot_marginal(x=x, y=y, figsize=figsize, ncols=ncols, nrows=nrows,
                                      subplot_queries=subplot_queries,
                                      subplot_titles=subplot_titles, suptitle=suptitle,
                                      footer=footer, legend=legend,
                                      suppress_legends=suppress_legends,
                                      hspace=hspace, vspace=vspace, **kwargs)

        self._clear_last_fig()

        if x is None: x = self.last_x
        if y is None: y = self.last_y
        self.last_x = x
        self.last_y = y
        self._record_plot_call('plot', locals())

        if self._missing_inputs('plot', x=x, y=y): return None
        if by in ('sets', 'datasets'):
            x = _single_column("plot(by='sets')", 'x', x)

        ncols, nrows = self._resolve_grid(ncols, nrows)

        if by == 'sets' or by == 'datasets':
            active_sets = self._active_sets()
            if not active_sets: return None
            self._check_columns(active_sets, [x] + (y if isinstance(y, list) else [y]),
                                any_case=(x,))
            fig = uniplot_per_dataset(
                list_of_datasets=self.sets,
                x=x,
                y=y,
                display_parms=self.display_parms,
                suptitle=self._suptitle(suptitle),
                figsize=figsize,
                ncols=ncols,
                nrows=nrows,
                darkmode=self.darkmode,
                x_lim=self.axis_limits.get(x) if isinstance(x, str) else None,
                y_lim=None,
                axis_limits=self.axis_limits, 
                return_axes=True,
                marker_interval=kwargs.get('marker_interval'),
                variable_formats=self.variable_formats,
                labels=labels,
                xlabel=self.x_label, ylabel=self.y_label,
                **self._spacing_kwargs(hspace, vspace),
            )
            mode = 'sets'
            
        else:
            panel_sets = None
            if subplot_sets or subplot_queries or subplot_scales:
                x, y, panel_sets = self._subplot_panels(
                    x, y, subplot_sets, subplot_queries, subplot_scales)
                if subplot_titles is None:
                    subplot_titles = self._subplot_panel_titles(
                        _xy_pairs(x, y), panel_sets, subplot_queries)
            pairs = _xy_pairs(x, y)
            if panel_sets is None:
                active_sets = self._active_sets()
                if not active_sets: return None
                self._check_columns(active_sets, [c for pair in pairs for c in pair],
                                    any_case=[xi for xi, _ in pairs])
            else:
                # Each column against the sets whose subplots show it.
                drawn = {}
                for pair, sets in zip(pairs, panel_sets):
                    for col in pair:
                        drawn.setdefault(col, {}).update({id(d): d for d in sets})
                for col, sets in drawn.items():
                    if sets:
                        self._check_columns(list(sets.values()), [col], what='set of its subplots',
                                            any_case=[xi for xi, _ in pairs])
            plot_args = {
                'list_of_datasets': self.sets,
                'x': x,
                'y': y,
                'subplot_sets': panel_sets,
                'subplot_queries': subplot_queries,
                'darkmode': self.darkmode,
                'display_parms': self.display_parms,
                'suptitle': self._suptitle(suptitle),
                'xlabel': self.x_label,
                'ylabel': self.y_label,
                'subplot_titles': subplot_titles,
                'return_axes': True,
                'figsize': figsize,
                'ncols': ncols,
                'nrows': nrows,
                'axis_limits': self.axis_limits,
                'variable_formats': self.variable_formats,
                'labels': labels,
                **self._spacing_kwargs(hspace, vspace),
            }
            plot_args.update(kwargs)
            fig = uniplot(**plot_args)
            mode = 'vars'

        if fig is None: return

        x_list = x if isinstance(x, list) else [x]
        y_list = y if isinstance(y, list) else [y]
        active_sets = [d for d in self.sets if d.select]

        if len(x_list) == len(y_list):
            plot_pairs = list(zip(x_list, y_list))
        elif len(x_list) == 1:
            plot_pairs = [(x_list[0], yi) for yi in y_list]
        elif len(y_list) == 1:
            plot_pairs = [(xi, y_list[0]) for xi in x_list]
        else:
            plot_pairs = [(x_list[0], yi) for yi in y_list]

        n_items = len(plot_pairs) if mode == 'vars' else len(active_sets)
        calc_ncols = max(1, _calc_grid(n_items, nrows, ncols)[1])

        fig = self._apply_decorations(
            fig, x_list, y_list, mode, calc_ncols,
            plot_pairs if mode == 'vars' else None
        )

        if mode == 'vars':
            if subplot_scales:
                shown = {v for pair in plot_pairs for v in pair}
                unused = [p for s in subplot_scales for p in (s or {}) if p not in shown]
                if unused:
                    warnings.warn("plot() ignores subplot_scales for "
                                  f"{list(dict.fromkeys(unused))}: no subplot has "
                                  "it on an axis.", UserWarning, stacklevel=3)
            for idx, (xi, yi) in enumerate(plot_pairs):
                r, c = (idx // calc_ncols) + 1, (idx % calc_ncols) + 1
                own = (subplot_scales[idx] or {}) if subplot_scales else {}
                x_rng = own.get(xi) or self.axis_limits.get(xi)
                y_rng = own.get(yi) or self.axis_limits.get(yi)
                if x_rng and x_rng != 'auto':
                    fig.update_xaxes(range=x_rng, row=r, col=c)
                if y_rng and y_rng != 'auto':
                    fig.update_yaxes(range=y_rng, row=r, col=c)

        self._place_legend(fig, legend, suptitle, figsize)
        return self._finalize(fig, suppress_legends, footer=footer or self.footer)

    plot_defaults = _method_defaults_setter(
        plot, "x='time', legend='right', ncols=2",
        note="``by='ymult'`` and ``by='marginal'`` hand off without "
             "``plot_ymult``'s or ``plot_marginal``'s stored defaults: only "
             "the method you call fills in.")

    def _subplot_panels(self, x, y, subplot_sets, subplot_queries, subplot_scales):
        """``plot``'s x, y and the datasets of each subplot (None without
        ``subplot_sets``), for stored-form ``subplot_sets`` /
        ``subplot_queries`` / ``subplot_scales``. Each given list needs one
        entry per subplot, the same number in each; a single x/y pair gets one
        panel per entry. A ``subplot_sets`` entry of None draws the selected
        sets, any other the sets it names, selected or not — leaving out a set
        whose query matched no rows: ``query`` turned it off and dropped its
        mask, so drawing it would show every row.
        """
        given = {name: len(v) for name, v in (('subplot_sets', subplot_sets),
                                               ('subplot_queries', subplot_queries),
                                               ('subplot_scales', subplot_scales)) if v}
        n = max(given.values())
        if len(set(given.values())) > 1:
            raise ValueError("subplot_sets, subplot_queries and subplot_scales "
                             "need the same number of entries, one per subplot; got "
                             + ", ".join(f"{k}: {v}" for k, v in given.items()))
        pairs = _xy_pairs(x, y)
        if len(pairs) == 1 and n > 1:
            x, y = pairs[0][0], [pairs[0][1]] * n
        elif n != len(pairs):
            name = next(iter(given))
            raise ValueError(f"{name} has {n} entries for {len(pairs)} subplots; "
                             "give one per subplot (None keeps that subplot's "
                             "usual behavior).")
        if not subplot_sets:
            return x, y, None
        panels = []
        for entry in subplot_sets:
            if entry is None:
                panels.append([ds for ds in self.sets if ds.select])
            else:
                panels.append([ds for ds in self._get_uset_slice(entry)
                               if not (ds._query and ds._query_mask is None)])
        return x, y, panels

    @staticmethod
    def _subplot_panel_titles(pairs, panel_sets, subplot_queries):
        """Titles for ``plot``'s and ``bar``'s subplots when some are queried or
        the same variable fills several of them: each named by its sets and its
        query, as given, else its y — or None when every pair is distinct and
        unqueried, or nothing tells the repeats apart (subplots differing only
        in ``subplot_scales`` show it on their axes)."""
        if len(set(pairs)) == len(pairs) and not any(subplot_queries or ()):
            return None
        titles = []
        for i, (_, yi) in enumerate(pairs):
            parts = []
            if panel_sets:
                parts.append(_sets_label(d.index for d in panel_sets[i]))
            if subplot_queries and subplot_queries[i]:
                parts.append(subplot_queries[i])
            titles.append(" · ".join(parts) or None)
        if not any(titles):
            return None
        return [t or str(yi) for t, (_, yi) in zip(titles, pairs)]

    # ------------------------------------------------------------------
    # Multi-Y plot wrapper
    # ------------------------------------------------------------------
    @_uses_method_defaults
    def plot_ymult(self, x=None, y=None, *, style_by=None, legend_group_by='sets',
                   marker_interval=None, suptitle=None, footer=None, figsize=None,
                   legend=None, suppress_legends=None):
        """
        Single plot, multiple Y-axes. All selected datasets overlay on the same x-axis.
        Applies all notebook-level formatting: axis_limits, variable_formats, lines, highlights.

        ``legend`` (default 'above') and ``suppress_legends`` (default False) fall
        back to the ``set_default_format`` defaults when not passed.

        ``style_by`` auto-differentiates the y variables by cycling one or more
        attributes per variable: ``'color'``, ``'marker'``, ``'linestyle'``, or
        a combination (``'color+marker'``, ``['marker', 'linestyle']``, ...).
        Colors and markers cycle ``color_map`` / ``marker_map``, so they follow
        the active palette and :meth:`set_plot_style`.
        Any attribute set via :meth:`var_format` still overrides the auto value
        for that variable, and unstyled attributes fall back to the dataset as
        usual. With ``'color'``, each variable's y-axis is tinted to match.

        ``marker_interval`` shows only some of each trace's markers, as in ``plot``,
        overriding the variables' and the datasets' own (:meth:`marker_interval`).
        """
        if figsize is None: figsize = self.figsize
        legend = _check_legend(self._apply_default('legend', legend, 'above'))
        suppress_legends = self._apply_default('suppress_legends', suppress_legends, False)
        marker_interval = _check_marker_interval(marker_interval)
        self._clear_last_fig()
        if x is None: x = self.last_x
        if y is None: y = self.last_y
        self.last_x, self.last_y = x, y
        self._record_plot_call('plot_ymult', locals())

        if self._missing_inputs('plot_ymult', x=x, y=y): return None
        x = _single_column('plot_ymult()', 'x', x)
        active_sets = self._active_sets()
        if not active_sets: return None
        self._check_columns(active_sets, [x] + (y if isinstance(y, list) else [y]))

        y_list = y if isinstance(y, list) else [y]

        fig = uniplot_ymultaxis(
            list_of_datasets=self.sets,
            x=x, y=y_list,
            variable_formats=self.variable_formats,
            display_parms=self.display_parms,
            suptitle=self._suptitle(suptitle),
            xlabel=self.x_label,
            darkmode=self.darkmode,
            figsize=figsize,
            x_lim=self.axis_limits.get(x) if isinstance(x, str) else None,
            axis_limits=self.axis_limits,
            legend=legend,
            legend_group_by=legend_group_by,
            style_by=style_by,
            color_cycle=self.color_map,
            marker_cycle=self.marker_map,
            return_axes=True,
            marker_interval=marker_interval,
        )
        if fig is None:
            return None

        # Apply line/highlight decorations using the y_list → axis map.
        # Vertical lines on x span all axes; horizontal lines on a y-var
        # are drawn on the y-axis assigned to that variable.
        yref_for = {yi: ('y' if i == 0 else f'y{i+1}') for i, yi in enumerate(y_list)}
        legend_kw = self._line_legend_kwargs()
        setattr(fig, _AXIS_PARAMS_ATTR,
                {**({'xaxis': x} if isinstance(x, str) else {}),
                 **{_ref_axis_key(ref): yi for yi, ref in yref_for.items()}})

        for col, lines in self.lines.items():
            if col == x:
                for l in lines:
                    fig.add_vline(x=l['level'],
                                  line_dash=l['dash'] or 'solid',
                                  line_color=l['color'],
                                  **_prefix_annotation(self._line_label(l, 'vertical')),
                                  **legend_kw(l))
            elif col in yref_for:
                yref = yref_for[col]
                for l in lines:
                    fig.add_shape(type='line', x0=0, x1=1,
                                  y0=l['level'], y1=l['level'],
                                  xref='paper', yref=yref,
                                  line=dict(color=l['color'], dash=l['dash'] or 'solid'),
                                  **legend_kw(l))
                    # The shape spans paper so it reaches across the stacked
                    # y-axes; the label is placed against the x-axis domain
                    # instead, so it lands inside the plot area, not a margin.
                    ann = self._line_label(l, 'horizontal')
                    if ann:
                        fig.add_annotation(xref='x domain', yref=yref, **ann)

        for col, hls in self.highlights.items():
            if col == x:
                for h in hls:
                    fig.add_vrect(x0=h['range'][0], x1=h['range'][1],
                                  fillcolor=h['color'], opacity=h['alpha'],
                                  layer='below', line_width=0)
            elif col in yref_for:
                yref = yref_for[col]
                for h in hls:
                    fig.add_shape(type='rect', x0=0, x1=1,
                                  y0=h['range'][0], y1=h['range'][1],
                                  xref='paper', yref=yref,
                                  fillcolor=h['color'], opacity=h['alpha'],
                                  layer='below', line_width=0)

        return self._finalize(fig, suppress_legends, footer=footer or self.footer)

    plot_ymult_defaults = _method_defaults_setter(
        plot_ymult, "x='time', style_by='color'",
        note="``plot(by='ymult')`` doesn't use these: only the method you call "
             "fills in.")

    # ------------------------------------------------------------------
    # Interactive Dash dashboard wrapper
    # ------------------------------------------------------------------
    def dashboard(self, panels, **kwargs):
        """Launch an interactive Dash board combining multiple unichart figures.

        Thin wrapper around :func:`unichart.dashboard.dashboard`; imported lazily
        so Dash only loads when a board is actually built — not for the rest of the
        toolkit. See that function for ``panels`` and keyword options.
        """
        from .dashboard import dashboard as _dashboard
        return _dashboard(self, panels, **kwargs)

    def explore(self, **kwargs):
        """Open the explorer GUI on this notebook — build plots on the fly.

        Where :meth:`dashboard` renders a board you specified in code, this
        opens a workspace you drive by typing: a sidebar with a drop zone and
        the loaded sets and parameters, a chart pane showing the latest figure,
        and a Python terminal where this notebook's methods are bare names
        (``plot(x='time', y='temp')``) and ``uc`` is the notebook itself. What
        you load, select or restyle there stays on this notebook afterward.

        From a kernel the board has no close button: it would have to end the
        process, and here that process is the kernel. Standalone — the
        ``unichart`` command, or a script — it does, and so does ``exit()`` in
        the terminal pane.

        Parameters
        ----------
        data : str, DataFrame or list, optional
            Loaded onto this notebook before the board opens, as with ``load``.
        sessions : str, Path or list, optional
            Saved session file(s) to restore at startup, after ``data``.
        panels : list of dict, optional
            Plots to draw at startup: ``method`` (default 'plot'), ``x``, ``y``,
            ``z``, and ``kwargs`` for that method's other arguments. Each runs
            as a command in the terminal pane; the last one stays on the chart.
        jupyter_mode : str, optional
            Where the board opens from a kernel: 'inline' (default) below the
            cell, 'tab' in a new browser tab, or 'external' to only print a
            link.
        jupyter_height : int, optional
            Height in px of the inline board (default 860).
        app_window : bool, optional
            True opens a standalone desktop window instead (needs Chrome,
            Chromium, Brave or Edge; otherwise an ordinary tab).
        open_browser : bool, optional
            False serves the board without opening a browser. Applies to
            ``app_window`` and outside Jupyter.
        dark : bool, optional
            Plot theme to use after restoring ``sessions``, overriding the one
            they were saved in. Without ``sessions`` it has no effect: the board
            switches this notebook to dark mode, and ``toggle_darkmode(False)``
            switches it back.
        cheat_sheet : bool, optional
            Show the sidebar's example datasets and cheat sheet. By default
            only when this notebook has no datasets yet.
        title : str, optional
            Name shown in the top bar and the page title.
        port : int, optional
            Preferred port (default 8050); a free one is used if it is taken.

        Any other keyword goes to ``Dash.run``.

        Examples
        --------
        >>> uc.explore()                              # inline in Jupyter
        >>> uc.explore(data='runs.csv')               # load a file first
        >>> uc.explore(jupyter_mode='tab')            # in a new browser tab
        >>> uc.explore(app_window=True)               # in its own window
        >>> uc.explore(sessions='session.json')       # pick up a saved session
        >>> uc.explore(panels=[{'method': 'plot', 'x': 'time', 'y': 'temp',
        ...                     'kwargs': {'by': 'sets'}}])

        Thin wrapper around :func:`unichart.dashboard.explore`; imported lazily
        so Dash only loads when a board is actually built — not for the rest of the
        toolkit.
        """
        from .dashboard import explore as _explore
        return _explore(self, **kwargs)

    def dashboard_to_html(self, panels, path, **kwargs):
        """Export a dashboard to a self-contained static HTML file.

        Thin wrapper around :func:`unichart.dashboard.to_html`; imported lazily.
        Renders each panel once and writes an offline board whose charts stay
        interactive (hover / zoom / modebar) and, by default, keep a global
        dataset filter in the header (``global_select=True``) that re-slices
        every panel client-side, seeded from the notebook's current selection.
        The rest of the editing chrome (dropdowns, theme switch) is dropped.
        See that function for the keyword options (``ncols``, ``width``,
        ``height``, ``title``, ``embed_js``, ``global_select``).
        """
        from .dashboard import to_html as _to_html
        return _to_html(self, panels, path, **kwargs)

    # ------------------------------------------------------------------
    # Marginal distribution plot wrapper
    # ------------------------------------------------------------------
    @_uses_method_defaults
    def plot_marginal(self, x=None, y=None, *, by='vars', marginal=None, marginal_x=None,
                      marginal_y=None, marginal_size=None, nbins=None, bin_size=None,
                      bin_start=None, bin_end=None, histnorm=None, alpha=None, color=None,
                      subplot_queries=None, subplot_titles=None, suptitle=None, footer=None, figsize=None,
                      ncols=None, nrows=None, hspace=None, vspace=None, legend=None,
                      suppress_legends=None, **kwargs):
        """Scatter of ``y`` against ``x`` with marginal distribution plots: the
        distribution of ``x`` in a strip above the plot and of ``y`` in a strip
        to its right, each sharing the main panel's axis.

        Also reachable as ``plot(x, y, by='marginal')``. The scatter itself is
        styled like ``plot`` (per-dataset color / marker / alpha / hue /
        reg_order, hover parms, lines and highlights); the strips take the
        dataset color.

        Parameters
        ----------
        by : str, optional
            'vars' (default) - one block per (x, y) pair, datasets overlaid.
            'sets' / 'datasets' - one block per dataset, single x / y.
        marginal : str, optional
            Kind of distribution drawn in both strips (default 'histogram'):
            'histogram', 'box', 'violin', 'rug' or 'kde' (Gaussian kernel
            density, via scipy).
        marginal_x, marginal_y : str or False, optional
            Override the kind for one side, or ``False`` to drop that strip.
        marginal_size : float, optional
            The strips' share of each block (default 0.2, must be below 0.6).
        nbins, bin_size, bin_start, bin_end, histnorm : optional
            Histogram binning / normalization for ``marginal='histogram'``,
            as in ``histogram()``; ``histnorm`` falls back to the
            ``set_default_format`` default.
        alpha : float, optional
            Opacity of the strips (default 0.7); the scatter keeps each
            dataset's own alpha.
        color : str, optional
            One color for every dataset (scatter and strips).
        subplot_queries : list, optional
            A query for each subplot's rows, as :meth:`plot` takes it: one entry
            per subplot, each a query string like :meth:`query` takes, or
            ``None``. It applies on top of each set's own :meth:`query`. A set
            that can't evaluate one (a column it lacks) sits that subplot out; a
            query no set can evaluate raises. The strips
            show the same rows as the main panel, and histogram strips of a
            column share their bins. With a single ``x`` / ``y`` pair, each entry
            gets its own block of it, titled by its query.

            With ``by='sets'``, one entry per dataset's subplot; a lone dataset
            gets a subplot per entry.
        legend : str, optional
            'above' (default), 'right' or 'off', as in ``plot``.
        hspace, vspace : number or str, optional
            Gap between blocks, as in ``plot``. The gap between a main panel
            and its strips is fixed (a few px).

        Remaining keyword arguments (``hue=``, ``marker=``, ``markersize=``,
        ``marker_interval=``, ``display_parms=``) pass through to ``unimarginal``.
        """
        if figsize is None: figsize = self.figsize
        _check_by('plot_marginal', by)
        per_set = by in ('sets', 'datasets')
        if kwargs.get('marker_interval') is not None:
            # Stored form before the call is recorded, as in plot.
            kwargs['marker_interval'] = _check_marker_interval(kwargs['marker_interval'])
        # Stored form before the call is recorded, as in plot().
        subplot_queries = _check_subplot_queries(subplot_queries)
        legend = _check_legend(self._apply_default('legend', legend, 'above'))
        suppress_legends = self._apply_default('suppress_legends', suppress_legends, False)
        histnorm = self._apply_default('histnorm', histnorm, '')
        alpha = self._apply_default('alpha', alpha, 0.7)
        if marginal is None: marginal = 'histogram'
        if marginal_size is None: marginal_size = 0.2

        self._clear_last_fig()

        if x is None: x = self.last_x
        if y is None: y = self.last_y
        self.last_x = x
        self.last_y = y
        self._record_plot_call('plot_marginal', locals())

        if self._missing_inputs('plot_marginal', x=x, y=y): return None
        if per_set:
            x = _single_column("plot_marginal(by='sets')", 'x', x)
            y = _single_column("plot_marginal(by='sets')", 'y', y)
            if subplot_titles is not None:
                _warn_caller("plot_marginal(by='sets') ignores subplot_titles: each "
                             "subplot is titled by its dataset.")
        active_sets = self._active_sets()
        if not active_sets: return None
        self._check_columns(active_sets, [c for pair in _xy_pairs(x, y) for c in pair])

        ncols, nrows = self._resolve_grid(ncols, nrows)

        if subplot_queries and not per_set:
            x, y, _ = self._subplot_panels(x, y, None, subplot_queries, None)

        common = dict(
            list_of_datasets=self.sets, x=x, y=y, subplot_queries=subplot_queries,
            marginal=marginal, marginal_x=marginal_x, marginal_y=marginal_y,
            marginal_size=marginal_size, nbins=nbins, bin_size=bin_size,
            bin_start=bin_start, bin_end=bin_end, histnorm=histnorm, alpha=alpha,
            color=color, display_parms=self.display_parms,
            suptitle=self._suptitle(suptitle), xlabel=self.x_label, ylabel=self.y_label,
            darkmode=self.darkmode, figsize=figsize, ncols=ncols, nrows=nrows,
            axis_limits=self.axis_limits, legend=legend, return_axes=True,
            variable_formats=self.variable_formats,
            **self._spacing_kwargs(hspace, vspace),
        )
        common.update(kwargs)

        if per_set:
            fig = unimarginal_per_dataset(**common)
            pairs = [(x, y)] * len(_set_query_panels(active_sets, subplot_queries))
        else:
            fig = unimarginal(subplot_titles=subplot_titles, **common)
            pairs = _xy_pairs(x, y)

        if fig is None: return

        x_list = x if isinstance(x, list) else [x]
        y_list = y if isinstance(y, list) else [y]
        calc_ncols = max(1, _calc_grid(len(pairs), nrows, ncols)[1])

        # Decorations go on the main panel and on the strip that shares the
        # decorated axis: an x line is drawn on the main panel and the top
        # strip, a y line on the main panel and the right strip.
        plot_items, refs = [], []
        for idx, (xi, yi) in enumerate(pairs):
            main, top, right = _marginal_block_refs(idx, calc_ncols)
            plot_items += [(xi, yi), (xi, None), (None, yi)]
            refs += [main, top, right]
        fig = self._apply_decorations(fig, x_list, y_list, 'vars', calc_ncols,
                                      plot_items, refs=refs)

        self._place_legend(fig, legend, suptitle, figsize)
        return self._finalize(fig, suppress_legends, footer=footer or self.footer)

    plot_marginal_defaults = _method_defaults_setter(
        plot_marginal, "marginal='box', nbins=30",
        note="``plot(by='marginal')`` doesn't use these: only the method you "
             "call fills in.")

    # ------------------------------------------------------------------
    # The bar Command
    # ------------------------------------------------------------------
    @_uses_method_defaults
    def bar(self, x=None, y=None, *, by='vars', markers=None, barmode=None, agg=None,
            overlay_sets=None, color=None, subplot_queries=None, subplot_titles=None,
            suptitle=None, footer=None, figsize=None, ncols=None, nrows=None, hspace=None,
            vspace=None, legend=None, suppress_legends=None):
        """
        Bar chart: one bar per (dataset, ``x`` category), whose height is the
        ``agg`` of ``y`` over the rows in that category.

        Parameters
        ----------
        x : str
            Column holding the categories. Not used for ``by='dataset_x'``,
            where the datasets themselves are the categories.
        y : str or list of str
            Column(s) to reduce and draw as bars.
        markers : str or list of str, optional
            Column(s) overlaid on the bars, reduced with the same ``agg``, as a
            marker symbol, a tick or a whisker (the ``style`` key of
            ``var_format``). See "Overlay columns" below.
        by : {'vars', 'sets', 'dataset_x'}
            'vars'      (default) one subplot per y column, bars colored by
                        dataset, hollow for a set with ``fill`` off, and
                        outlined once its ``edge_color``/``edgewidth`` is
                        changed.
            'sets'      one subplot per dataset, bars colored by variable
                        ('datasets' is accepted as an alias).
            'dataset_x' one plot whose categories are the datasets, one bar and
                        one y-axis per variable. Each bar takes its set's
                        formatting (``color``, ``fill``, ``alpha``,
                        ``edge_color``/``edgewidth``, ``sig_figs``/``decimals``),
                        except that a variable's ``var_format`` ``color``
                        replaces the sets' on its bars and axis;
                        the variables are told apart by a fill pattern (the
                        first plain), shown in the legend beside the sets.
            Any other value raises ``ValueError``.
        barmode : {'group', 'stack'}
            Default 'group'. Not meaningful for ``by='dataset_x'`` (each
            variable has its own axis), where it is ignored with a warning.
        agg : str, callable or False
            How the rows of a category are reduced: 'mean' (default), 'sum',
            'min', 'max', 'median', 'std', 'var', 'count', 'first', 'last', any
            other pandas ``Series`` reducer name ('nunique', 'sem', ...), or a
            callable taking a Series. ``agg=False`` draws the rows as they are
            (one bar per row) for data that is already one row per category.
            Unknown values raise ``ValueError``.
        color : str, optional
            Single bar color for ``by='vars'``. The other views ignore it
            with a warning: ``by='sets'`` colors by variable, and
            ``by='dataset_x'`` by set.
        suptitle, footer, figsize, ncols, nrows, suppress_legends
            The usual layout options. ``ncols``/``nrows`` do not apply to the
            single-panel ``by='dataset_x'`` view. ``suptitle=False`` draws no
            suptitle and gives its room to the plot.
        legend : {'above', 'right', 'off'}, optional
            Legend placement, as in ``plot`` (default 'above', or the
            ``set_default_format(legend=)`` default). 'off' hides it and
            gives its room to the plot.
        subplot_titles : list of str, optional
            Titles of the ``by='vars'`` subplots. The other layouts title
            theirs themselves and ignore it with a warning.
        overlay_sets : int, list, str, 'all', Dataset or dict, optional
            Dataset(s), by the usual selector, drawn as markers instead of
            bars, to compare the same ``y`` across sets; or a dict
            ``{bar set: overlay set(s)}`` pairing them with particular bar
            sets. See "Overlay sets" below. Ignored, with a warning, by
            ``by='dataset_x'``.
        subplot_queries : list, optional
            A query for each subplot's rows, as :meth:`plot` takes it: one
            entry per subplot, each a query string like :meth:`query` takes,
            or ``None`` for no query of its own. Each set's rows (overlay
            sets' too) are narrowed by it before they are reduced with
            ``agg``, on top of the set's own :meth:`query`. A set that can't
            evaluate a query (a column it lacks) sits that subplot out; a
            query no set can evaluate raises. Per ``by``:

            - ``'vars'``: one entry per y subplot. With a single ``y``, each
              entry gets its own panel of it, titled by its query, and the
              ``markers`` paired with that variable go on each::

                  uc.bar('PHASE', 'EGT', markers='EGT_LIMIT',
                         subplot_queries=['ALT < 10000', 'ALT >= 10000'])

            - ``'sets'``: one entry per bar set's panel, added to its title.
              With a single bar set, each entry gets its own panel of it.
            - ``'dataset_x'``: one group of datasets along the x-axis per
              entry, labeled by its query ('all rows' for ``None``)::

                  uc.bar(y=['EGT', 'FF'], by='dataset_x',
                         subplot_queries=['PHASE == "climb"', 'PHASE == "cruise"'])

        ``barmode``, ``agg`` and ``suppress_legends`` fall back to the
        ``set_default_format`` defaults when not passed. ``x`` and ``y`` fall
        back to the ones used by the previous plotting call.

        Hovering a bar or overlay reports ``<agg> <column>: <value> (n=<rows>)``,
        where n is the number of valid (non-NaN) rows behind that value.

        A column (``x``, ``y`` or ``markers``) missing from every selected
        dataset raises ``ValueError`` naming it; one missing from only some
        datasets is drawn where present and warned about.

        The x-axis is drawn as categories (evenly spaced bars, even for a
        numeric ``x``) unless ``scale()`` has been set on ``x``, in which case
        the axis stays numeric so the range applies.

        Overlay columns
        ~~~~~~~~~~~~~~~
        Formatting comes from ``var_format``::

            uc.var_format('EGT_LIMIT', color='red', marker='*', markersize=18)
            uc.bar(x='PHASE', y='EGT', markers='EGT_LIMIT')

            uc.var_format('EGT_LIMIT', style='tick')     # horizontal dash at the value
            uc.var_format('EGT_LIMIT', style='whisker')  # dash + stem to the bar top

        In the default ``by='vars'`` view each panel names its variable on the
        y-axis; setting ``uc.y_label`` reverts to one shared y title on the
        first column. In a multi-panel chart, overlay columns pair positionally
        with the y variables: the i-th marker column draws only on the i-th y
        variable's panel (each of its panels, when ``subplot_queries`` gives it
        several), attached to that variable's bars (extras fall back to the
        first variable). So ``y=['EGT', 'RU'], markers=['EGT_LIMIT',
        'RU_LIMIT']`` puts each limit on its own variable's panel and scale.
        In ``by='sets'`` the pairing is the same, within each dataset's panel:
        the i-th tick/whisker sits on the i-th y variable's bar.

        ``scale()`` accepts an overlay column too, since the overlay shares the
        bar's y-axis. Its range is unioned with the paired bar variable's own
        scale so both the bars and the limit line stay in frame.

        Overlay sets
        ~~~~~~~~~~~~
        ``overlay_sets`` compares the bars against other datasets' values of
        the same variable::

            uc.bar(x='PHASE', y='EGT', overlay_sets=[1, 2])

        Set 0 (and any other selected set) draws bars; sets 1 and 2 each draw
        a marker per category at the ``agg`` of their own rows, so the marker
        is the height their bar would have had. Hover reports that set's own
        row count. Each overlay set keeps its own style (``color``,
        ``marker``, ``markersize``, ``fill``, ``alpha``); one with markers
        turned off falls back to its default symbol. Overlay sets are drawn
        whether or not they are selected and are never drawn as bars, and
        only their ``y`` columns are drawn (not ``markers``).

        The glyph follows the ``y`` variable's ``var_format`` ``style``, as an
        overlay column's does::

            uc.var_format('EGT', style='whisker', linestyle='--', linewidth=3)

        draws each overlay set as a dash at its value, in the set's color,
        with a stem to the bar it sits on: its paired bar set's bar, the
        panel's bar in ``by='sets'``, or the bar when a single set draws
        bars. An unpaired overlay over several bar sets has no one bar to
        stem to and is drawn as a bare tick.

        In ``by='vars'`` the markers sit at the category center, over the bar
        when a single set draws bars. In ``by='sets'`` they appear on every
        panel, over the matching variable's bar.

        To pair overlay sets with particular bar sets, pass a dict mapping
        each bar set to the overlay set(s) drawn on it (both sides take the
        usual selector)::

            uc.bar(x='PHASE', y='EGT', overlay_sets={0: 1, 3: [2, 4]})

        Set 1's markers sit over set 0's bars, sets 2 and 4 over set 3's. An
        overlay set may be paired with several bar sets (``{0: 1, 3: 1}``) and
        is drawn over each. In ``by='sets'`` a paired overlay set appears only
        on its bar sets' panels. Every key must be a selected set that draws
        bars, or ``ValueError`` says which pairing has nothing to sit on.
        Bar sets left out of the dict simply get no markers.
        """
        if figsize is None: figsize = self.figsize

        _check_by('bar', by)

        # Arguments that the chosen view cannot honor: say so instead of
        # silently dropping them. Only explicitly passed values are reported
        # (the stored defaults are not the caller's intent for this call).
        if by == 'dataset_x':
            ignored = [name for name, val in (('x', x), ('barmode', barmode),
                                              ('color', color), ('ncols', ncols),
                                              ('nrows', nrows),
                                              ('hspace', hspace), ('vspace', vspace),
                                              ('subplot_titles', subplot_titles),
                                              ('overlay_sets', overlay_sets))
                       if val is not None]
            # stacklevel 3: past the _uses_method_defaults wrapper, to the
            # caller's line.
            if ignored:
                warnings.warn(f"bar(by='dataset_x') ignores {', '.join(ignored)}: "
                              "the datasets are the x categories, colored by set, "
                              "each variable has its own axis, and there is a "
                              "single panel.",
                              UserWarning, stacklevel=3)
        elif by in ('sets', 'datasets') and color is not None:
            warnings.warn("bar(by='sets') colors bars by variable and ignores color=; "
                          "use var_format(<variable>, color=...) instead.",
                          UserWarning, stacklevel=3)

        if by in ('sets', 'datasets') and subplot_titles is not None:
            _warn_caller("bar(by='sets') ignores subplot_titles: each subplot is "
                         "titled by its dataset.")

        # Stored form before the call is recorded, as in plot().
        subplot_queries = _check_subplot_queries(subplot_queries)
        barmode = self._apply_default('barmode', barmode, 'group')
        agg = self._apply_default('agg', agg, 'mean')
        _resolve_agg(agg)                      # validate up front, before any drawing
        suppress_legends = self._apply_default('suppress_legends', suppress_legends, False)
        legend = _check_legend(self._apply_default('legend', legend, 'above'))
        ncols, nrows = self._resolve_grid(ncols, nrows)
        self._clear_last_fig()

        if x is None: x = self.last_x
        if y is None: y = self.last_y
        self.last_x, self.last_y = x, y
        self._record_plot_call('bar', locals())

        needs_x = by != 'dataset_x'
        if self._missing_inputs('bar', **({'x': x} if needs_x else {}), y=y):
            return None
        if needs_x:
            x = _single_column('bar()', 'x', x)

        y_list = y if isinstance(y, list) else [y]
        markers_list = markers if isinstance(markers, list) else ([markers] if markers else [])

        # Overlay sets draw markers, never bars (by='dataset_x' ignores them,
        # warned above).
        overlay_datasets, overlay_anchors = (
            self._resolve_overlay_sets(overlay_sets)
            if overlay_sets is not None and by != 'dataset_x' else ([], {}))
        overlay_ids = {id(d) for d in overlay_datasets}
        active_sets = [d for d in self.sets if d.select and id(d) not in overlay_ids]
        if not active_sets:
            print("No datasets left to draw as bars: every selected set is an "
                  "overlay set." if overlay_datasets else "No datasets selected.")
            return None
        bar_ids = {id(d) for d in active_sets}
        for o_ds in overlay_datasets:
            for a_ds in overlay_anchors.get(id(o_ds), ()):
                if id(a_ds) not in bar_ids:
                    why = ("is itself an overlay set" if id(a_ds) in overlay_ids
                           else "is not selected")
                    raise ValueError(f"overlay_sets pairs {o_ds.title_format} with "
                                     f"{a_ds.title_format}, which {why}, so it has "
                                     "no bars to sit on.")
        self._check_columns(active_sets, ([x] if needs_x else []) + y_list + markers_list)
        if overlay_datasets:
            self._check_columns(overlay_datasets, [x] + y_list, what='overlay set')

        categorical_x = needs_x and x not in self.axis_limits

        # by='vars' subplots: one per y, or with a single y one per query.
        panel_y = y_list
        if subplot_queries and by == 'vars':
            _, panel_y, _ = self._subplot_panels(x, y_list, None, subplot_queries, None)
            panel_y = panel_y if isinstance(panel_y, list) else [panel_y]
            if subplot_titles is None:
                subplot_titles = self._subplot_panel_titles(
                    [(x, yi) for yi in panel_y], None, subplot_queries)

        if by == 'dataset_x':
            fig = unibar_datasets_as_x(
                xlabel=self.x_label,
                list_of_datasets=self.sets, y=y_list, agg=agg, markers=markers,
                variable_formats=self.variable_formats,         # <-- pass through
                suptitle=self._suptitle(suptitle), figsize=figsize,
                darkmode=self.darkmode, axis_limits=self.axis_limits, return_axes=True,
                subplot_queries=subplot_queries,
            )
            if fig:
                fig = self._apply_decorations(fig, [], y_list, 'global', 1)
                if fig is not None and legend != 'above':
                    # 'above' is how the builders lay the legend out already.
                    self._place_legend(fig, legend, suptitle, figsize)
                fig = self._finalize(fig, suppress_legends, footer=footer or self.footer)
            return fig

        elif by in ['sets', 'datasets']:
            fig = unibar_per_dataset(
                list_of_datasets=self.sets, x=x, y=y, markers=markers,
                variable_formats=self.variable_formats,         # <-- pass through
                barmode=barmode, agg=agg, categorical_x=categorical_x,
                suptitle=self._suptitle(suptitle), xlabel=self.x_label, ylabel=self.y_label,
                figsize=figsize, ncols=ncols, nrows=nrows,
                darkmode=self.darkmode, return_axes=True,
                overlay_sets=overlay_datasets, overlay_anchors=overlay_anchors,
                subplot_queries=subplot_queries,
                **self._spacing_kwargs(hspace, vspace),
            )
        else:
            fig = unibar(
                list_of_datasets=self.sets, x=x, y=panel_y, markers=markers,
                subplot_titles=subplot_titles, subplot_queries=subplot_queries,
                variable_formats=self.variable_formats,         # <-- pass through
                barmode=barmode, color=color, agg=agg, categorical_x=categorical_x,
                suptitle=self._suptitle(suptitle), xlabel=self.x_label, ylabel=self.y_label,
                figsize=figsize, ncols=ncols, nrows=nrows,
                darkmode=self.darkmode, return_axes=True,
                overlay_sets=overlay_datasets, overlay_anchors=overlay_anchors,
                **self._spacing_kwargs(hspace, vspace),
            )

        if fig:
            if x in self.axis_limits:
                fig.update_xaxes(range=self.axis_limits[x])

            if by in ['sets', 'datasets']:
                n_items = (len(subplot_queries)
                           if subplot_queries and len(active_sets) == 1
                           else len(active_sets))
            else:
                n_items = len(panel_y)
            calc_ncols = max(1, _calc_grid(n_items, nrows, ncols)[1])

            # Overlay columns (markers=) share the bar's y-axis, so a scale()
            # on one of them widens that axis (unioned with the bar variable's
            # own scale) rather than being ignored. In the by='sets' view every
            # overlay rides the shared axis; in by='vars' each overlay pairs
            # positionally with one y variable and widens only its panels.
            if by in ['sets', 'datasets']:
                marker_lims = [self.axis_limits[m] for m in markers_list if m in self.axis_limits]
                primary_y = y_list[0]
                yr = _union_ranges([self.axis_limits.get(primary_y)] + marker_lims)
                if yr is not None:
                    fig.update_yaxes(range=yr)
            else:
                y_vars = list(dict.fromkeys(y_list))
                for idx, yi in enumerate(panel_y):
                    paired_lims = [self.axis_limits[m]
                                   for m_idx, m in enumerate(markers_list)
                                   if m in self.axis_limits
                                   and y_vars[m_idx if m_idx < len(y_vars) else 0] == yi]
                    yr = _union_ranges([self.axis_limits.get(yi)] + paired_lims)
                    if yr is not None:
                        r = (idx // calc_ncols) + 1
                        c = (idx % calc_ncols) + 1
                        fig.update_yaxes(range=yr, row=r, col=c)

            dec_mode = 'sets' if by in ['sets', 'datasets'] else 'vars'
            dec_items = [(x, yi) for yi in panel_y] if dec_mode == 'vars' else None
            fig = self._apply_decorations(fig, [], y_list, dec_mode, calc_ncols, dec_items,
                                          category=[x])

            if fig is not None and legend != 'above':
                # 'above' is how the builders lay the legend out already.
                self._place_legend(fig, legend, suptitle, figsize)
            fig = self._finalize(fig, suppress_legends, footer=footer or self.footer)

        return fig

    bar_defaults = _method_defaults_setter(bar, "barmode='stack', agg='sum'")

    # ------------------------------------------------------------------
    # The box Command
    # ------------------------------------------------------------------
    @_uses_method_defaults
    def box(self, x=None, y=None, *, by='vars', boxmode=None, points=None, notched=False,
            color=None, subplot_queries=None, subplot_titles=None, suptitle=None, footer=None, figsize=None,
            ncols=None, nrows=None, hspace=None, vspace=None, legend=None,
            suppress_legends=None):
        """
        Unified interface for Box Plots.

        `boxmode` (default 'group'), `points` (default 'outliers') and
        `suppress_legends` (default False) fall back to the `set_default_format`
        defaults when not passed.

        Parameters
        ----------
        x : str
            Column holding the categories. Not used for ``by='dataset_x'``.
        y : str or list of str
            Column(s) whose distribution is drawn. ``x`` and ``y`` fall back to
            the previous plotting call's.
        by : {'vars', 'sets', 'dataset_x'}
            'vars' (default): a subplot per y column, boxes colored by dataset.
            'sets' ('datasets'): a subplot per dataset, boxes colored by
            variable. 'dataset_x': one plot with the datasets as categories and
            a y-axis per variable. Any other value raises ``ValueError``.
        color : str, optional
            One box color for ``by='vars'``. The other layouts color by
            variable (``var_format`` sets those) and ignore it with a warning.
        subplot_queries : list, optional
            A query for each subplot's rows, as :meth:`plot` takes it: one entry
            per subplot, each a query string like :meth:`query` takes, or
            ``None``. It applies on top of each set's own :meth:`query`. A set
            that can't evaluate one (a column it lacks) sits that subplot out; a
            query no set can evaluate raises. With a single ``y``, each
            entry gets its own subplot of it, titled by its query::

                uc.box('PHASE', 'EGT', subplot_queries=['ALT < 10000',
                                                        'ALT >= 10000'])

            With ``by='sets'``, one entry per dataset's subplot; a lone dataset
            gets a subplot per entry.
            With ``by='dataset_x'``, one group of datasets along the x-axis per
            entry, labeled by its query ('all rows' for ``None``).
        subplot_titles : list of str, optional
            Titles of the ``by='vars'`` subplots. The other layouts title
            theirs themselves and ignore it with a warning.
        legend : {'above', 'right', 'off'}, optional
            Legend placement, as in ``plot`` (default 'above', or the
            ``set_default_format(legend=)`` default). 'off' hides it and
            gives its room to the plot.
        suptitle : str or False, optional
            ``False`` draws no suptitle and gives its room to the plot.
        """
        if figsize is None: figsize = self.figsize
        _check_by('box', by)
        # As in bar: say which passed arguments the chosen view cannot honor.
        if by == 'dataset_x':
            ignored = [name for name, val in (('x', x), ('color', color), ('ncols', ncols),
                                              ('nrows', nrows), ('hspace', hspace),
                                              ('vspace', vspace),
                                              ('subplot_titles', subplot_titles))
                       if val is not None]
            if ignored:
                _warn_caller(f"box(by='dataset_x') ignores {', '.join(ignored)}: the "
                             "datasets are the x categories, each variable has its own "
                             "axis and color (var_format), and there is a single panel.")
        elif by in ('sets', 'datasets'):
            if color is not None:
                _warn_caller("box(by='sets') colors boxes by variable and ignores color=; "
                             "use var_format(<variable>, color=...) instead.")
            if subplot_titles is not None:
                _warn_caller("box(by='sets') ignores subplot_titles: each subplot is "
                             "titled by its dataset.")
        # Stored form before the call is recorded, as in plot().
        subplot_queries = _check_subplot_queries(subplot_queries)
        boxmode = self._apply_default('boxmode', boxmode, 'group')
        points = self._apply_default('points', points, 'outliers')
        suppress_legends = self._apply_default('suppress_legends', suppress_legends, False)
        legend = _check_legend(self._apply_default('legend', legend, 'above'))
        ncols, nrows = self._resolve_grid(ncols, nrows)
        self._clear_last_fig()

        if x is None: x = self.last_x
        if y is None: y = self.last_y
        self.last_x, self.last_y = x, y
        self._record_plot_call('box', locals())

        needs_x = by != 'dataset_x'
        if self._missing_inputs('box', **({'x': x} if needs_x else {}), y=y):
            return None
        if needs_x:
            x = _single_column('box()', 'x', x)

        y_list = y if isinstance(y, list) else [y]
        active_sets = self._active_sets()
        if not active_sets: return None
        self._check_columns(active_sets, ([x] if needs_x else []) + y_list)

        # by='vars' subplots: one per y, or with a single y one per query.
        panel_y = y_list
        if subplot_queries and by == 'vars':
            _, panel_y, _ = self._subplot_panels(x, y_list, None, subplot_queries, None)
            panel_y = panel_y if isinstance(panel_y, list) else [panel_y]

        if by == 'dataset_x':
            fig = unibox_datasets_as_x(
                xlabel=self.x_label,
                list_of_datasets=self.sets, y=y_list, boxmode=boxmode,
                points=points, notched=notched, variable_formats=self.variable_formats,
                suptitle=self._suptitle(suptitle),
                figsize=figsize, darkmode=self.darkmode, axis_limits=self.axis_limits, return_axes=True,
                subplot_queries=subplot_queries,
            )
            if fig:
                fig = self._apply_decorations(fig, [], y_list, 'global', 1)
                _legend, _top = _above_legend_layout(self._suptitle(suptitle), figsize)
                fig.update_layout(legend=_legend,
                              margin=dict(r=self._keep_right_margin(fig, 80),
                                          t=_top))
                if fig is not None and legend != 'above':
                    # 'above' is how the builders lay the legend out already.
                    self._place_legend(fig, legend, suptitle, figsize)
                fig = self._finalize(fig, suppress_legends, footer=footer or self.footer)
            return fig

        elif by in ['sets', 'datasets']:
            primary_y = y_list[0]
            y_limit = self.axis_limits.get(primary_y)
            fig = unibox_per_dataset(
                list_of_datasets=self.sets, x=x, y=y, boxmode=boxmode,
                points=points, notched=notched,
                suptitle=self._suptitle(suptitle), figsize=figsize, ncols=ncols, nrows=nrows,
                darkmode=self.darkmode, y_lim=y_limit, return_axes=True,
                variable_formats=self.variable_formats,
                xlabel=self.x_label, ylabel=self.y_label, subplot_queries=subplot_queries,
                **self._spacing_kwargs(hspace, vspace),
            )
        else:
            fig = unibox(
                list_of_datasets=self.sets, x=x, y=panel_y, boxmode=boxmode,
                points=points, notched=notched, color=color,
                suptitle=self._suptitle(suptitle), figsize=figsize, ncols=ncols, nrows=nrows,
                darkmode=self.darkmode, y_lim=None, return_axes=True,
                xlabel=self.x_label, ylabel=self.y_label, subplot_titles=subplot_titles,
                subplot_queries=subplot_queries,
                **self._spacing_kwargs(hspace, vspace),
            )
            
            if fig:
                calc_ncols = max(1, _calc_grid(len(panel_y), nrows, ncols)[1])

                for idx, yi in enumerate(panel_y):
                    if yi in self.axis_limits:
                        r = (idx // calc_ncols) + 1
                        c = (idx % calc_ncols) + 1
                        fig.update_yaxes(range=self.axis_limits[yi], row=r, col=c)

        if fig:
            if x in self.axis_limits:
                fig.update_xaxes(range=self.axis_limits[x])
            if by in ['sets', 'datasets']:
                fig = self._apply_decorations(fig, [], y_list, 'sets', 1, category=[x])
            else:
                _nc = max(1, _calc_grid(len(panel_y), nrows, ncols)[1])
                fig = self._apply_decorations(fig, [], y_list, 'vars', _nc,
                                              [(x, yi) for yi in panel_y])
            _legend, _top = _above_legend_layout(self._suptitle(suptitle), figsize)
            fig.update_layout(legend=_legend,
                              margin=dict(r=self._keep_right_margin(fig, 80),
                                          t=_top))
            if fig is not None and legend != 'above':
                # 'above' is how the builders lay the legend out already.
                self._place_legend(fig, legend, suptitle, figsize)
            fig = self._finalize(fig, suppress_legends, footer=footer or self.footer)

        return fig

    box_defaults = _method_defaults_setter(box, "points='all', notched=True")

    # ------------------------------------------------------------------
    # The histogram Command
    # ------------------------------------------------------------------
    @_uses_method_defaults
    def histogram(self, x=None, y=None, *, by='vars', histfunc=None, nbins=None,
                  bin_size=None, bin_start=None, bin_end=None, histnorm=None, barmode=None,
                  alpha=None, color=None, subplot_queries=None, subplot_titles=None, suptitle=None, footer=None,
                  figsize=None, ncols=None, nrows=None, hspace=None, vspace=None,
                  legend=None, suppress_legends=None, opacity=None):
        """
        Unified interface for Histograms.

        `histfunc` (default 'sum'), `histnorm` (default ''), `barmode`
        (default 'overlay'), `alpha` (default 0.7) and `suppress_legends`
        (default False) fall back to the `set_default_format` defaults when not passed.

        Parameters
        ----------
        x : str or list of str
            Column(s) to bin. Falls back to the previous plotting call's.
        y : str, optional
            Column reduced per bin with ``histfunc`` instead of counting rows.
            Unlike in the other methods it is not remembered: leaving it out
            always counts.
        by : {'vars', 'sets'}
            'vars' (default): a subplot per x column, the datasets overlaid.
            'sets' ('datasets'): a subplot per dataset. Any other value raises
            ``ValueError``.
        subplot_queries : list, optional
            A query for each subplot's rows, as :meth:`plot` takes it: one entry
            per subplot, each a query string like :meth:`query` takes, or
            ``None``. It applies on top of each set's own :meth:`query`. A set
            that can't evaluate one (a column it lacks) sits that subplot out; a
            query no set can evaluate raises. With a single ``x``, each
            entry gets its own subplot of it::

                uc.histogram('EGT', subplot_queries=['ALT < 10000',
                                                     'ALT >= 10000'])

            With ``by='sets'``, one entry per dataset's subplot; a lone dataset
            gets a subplot per entry.
            The subplots of a column then share their bins, and so do the
            datasets, so the shapes compare.
        subplot_titles : list of str, optional
            Titles of the ``by='vars'`` subplots. The other layouts title
            theirs themselves and ignore it with a warning.
        legend : {'above', 'right', 'off'}, optional
            Legend placement, as in ``plot`` (default 'above', or the
            ``set_default_format(legend=)`` default). 'off' hides it and
            gives its room to the plot.
        suptitle : str or False, optional
            ``False`` draws no suptitle and gives its room to the plot.
        """
        if figsize is None: figsize = self.figsize
        _check_by('histogram', by)
        if by != 'vars' and subplot_titles is not None:
            _warn_caller("histogram(by='sets') ignores subplot_titles: each subplot is "
                         "titled by its dataset.")
        if opacity is not None:
            # stacklevel 3: past the _uses_method_defaults wrapper, to the
            # caller's line (only warnings aimed at __main__ show by default).
            warnings.warn("'opacity' is deprecated, use 'alpha'", DeprecationWarning, stacklevel=3)
            alpha = opacity
        # Stored form before the call is recorded, as in plot().
        subplot_queries = _check_subplot_queries(subplot_queries)
        histfunc = self._apply_default('histfunc', histfunc, 'sum')
        histnorm = self._apply_default('histnorm', histnorm, '')
        barmode = self._apply_default('barmode', barmode, 'overlay')
        alpha = self._apply_default('alpha', alpha, 0.7)
        suppress_legends = self._apply_default('suppress_legends', suppress_legends, False)
        legend = _check_legend(self._apply_default('legend', legend, 'above'))
        ncols, nrows = self._resolve_grid(ncols, nrows)
        self._clear_last_fig()

        if x is None: x = self.last_x
        self.last_x = x
        self._record_plot_call('histogram', locals())

        if self._missing_inputs('histogram', x=x): return None
        y = _single_column('histogram()', 'y', y)

        limit = None
        if isinstance(x, str):
            limit = self.axis_limits.get(x)
        elif isinstance(x, list) and len(x) == 1:
            limit = self.axis_limits.get(x[0])

        x_list = x if isinstance(x, list) else [x]
        active_sets = self._active_sets()
        if not active_sets: return None
        self._check_columns(active_sets, x_list + [y])

        # by='vars' subplots: one per x, or with a single x one per query.
        panel_x = x_list
        if subplot_queries and by == 'vars' and len(x_list) == 1:
            panel_x = x_list * len(subplot_queries)

        if by in ['sets', 'datasets']:
            fig = unihistogram_by_dataset(
                list_of_datasets=self.sets, x=x, y=y, histfunc=histfunc, nbins=nbins,
                bin_size=bin_size, bin_start=bin_start, bin_end=bin_end,
                histnorm=histnorm, barmode=barmode, alpha=alpha,
                variable_formats=self.variable_formats, color=color,
                suptitle=self._suptitle(suptitle), figsize=figsize, ncols=ncols, nrows=nrows,
                darkmode=self.darkmode, x_lim=limit, return_axes=True,
                xlabel=self.x_label, ylabel=self.y_label, subplot_queries=subplot_queries,
                **self._spacing_kwargs(hspace, vspace),
            )
            if fig:
                fig = self._apply_decorations(fig, x_list, [], 'sets', 1)
        else:
            fig = unihistogram(
                list_of_datasets=self.sets, x=panel_x, y=y, histfunc=histfunc, nbins=nbins,
                bin_size=bin_size, bin_start=bin_start, bin_end=bin_end,
                histnorm=histnorm, barmode=barmode, alpha=alpha, color=color,
                subplot_titles=subplot_titles,
                suptitle=self._suptitle(suptitle), figsize=figsize, ncols=ncols, nrows=nrows,
                darkmode=self.darkmode, x_lim=limit, return_axes=True,
                xlabel=self.x_label, ylabel=self.y_label, subplot_queries=subplot_queries,
                **self._spacing_kwargs(hspace, vspace),
            )
            if fig:
                _nc = max(1, _calc_grid(len(panel_x), nrows, ncols)[1])
                fig = self._apply_decorations(fig, x_list, [], 'vars', _nc,
                                              [(xi, None) for xi in panel_x])

        if fig is not None and legend != 'above':
            # 'above' is how the builders lay the legend out already.
            self._place_legend(fig, legend, suptitle, figsize)
        return self._finalize(fig, suppress_legends, footer=footer or self.footer)

    histogram_defaults = _method_defaults_setter(histogram, "nbins=40, histnorm='percent'")

    # ------------------------------------------------------------------
    # The contour Command
    # ------------------------------------------------------------------
    @_uses_method_defaults
    def contour(self, x=None, y=None, z=None, *, by='vars', contours_coloring='fill',
                colorscale=None, interpolate=True, interp_res=100, interp_method='linear',
                ncontours=None, overlay_sets=None, color=None, linestyle=None,
                linewidth=None, subplot_queries=None, subplot_titles=None, suptitle=None,
                footer=None,
                figsize=None, ncols=None, nrows=None, hspace=None, vspace=None, legend=None,
                suppress_legends=None):
        """
        Unified interface for Contour Plots.

        ``x`` and ``y`` are single columns and ``z`` one or more; left out,
        each falls back to the previous call's. ``by='vars'`` (default) draws a
        subplot per ``z`` column, titled by ``subplot_titles`` if given, and
        ``by='sets'`` one per dataset. Any other ``by`` raises ``ValueError``.

        ``overlay_sets`` selects dataset(s) — using the usual selector (int /
        list / 'all' / ``Dataset``) — whose ``(x, y)`` data is drawn on top of
        the contour, honoring each set's full plot style. A set with a
        ``linestyle`` is drawn as a connected line (so it can trace a boundary
        over the field); otherwise its points show as markers. Color, marker,
        size, linewidth and ``fill`` are all respected. The same overlay sets
        are drawn on every subplot (including ``by='sets'``, where each subplot
        is a different dataset). Defaults to ``None`` (no overlay).

        ``color``, ``linestyle`` and ``linewidth`` style the contour
        boundaries of every set. Left at ``None`` they are black, solid
        (``'-'``) and 2 wide; ``'set'`` for any of them uses each set's own
        instead (e.g. ``color='set'`` to tell several sets apart, or all
        three for the sets' full line style). Overlay sets keep their own
        style.

        ``contours_coloring`` defaults to ``'fill'``; when a single plot
        would stack several filled fields on each other (more than one set
        with ``by='vars'``, or more than one ``z`` with ``by='sets'``) it
        drops to bare boundaries so they stay readable — all black unless
        ``color='set'``. The one mode where ``color`` has no effect is
        ``contours_coloring='lines'``, which is Plotly's "color the lines
        from the colorscale by z" mode.

        ``subplot_queries`` narrows each subplot's rows with a query of its
        own, as in :meth:`plot`: a list with one query string (or ``None``) per
        subplot, on top of each set's own :meth:`query`. With a single ``z``,
        each entry gets its own subplot of it; with ``by='sets'``, there is one
        entry per dataset's subplot, or a subplot per entry for a lone dataset.
        Every subplot of a ``z`` then has the same color range (``scale(z,
        ...)`` if set). A set that can't evaluate a query sits that subplot
        out, and a query no set can evaluate raises. Overlay sets are narrowed
        too, but one that can't evaluate a query, such as a boundary line, is
        drawn whole. A query that leaves too few points to contour prints so::

            uc.contour('rpm', 'torque', 'eff', subplot_queries=['T < 20', 'T >= 20'])

        ``suppress_legends`` (default False) falls back to the
        ``set_default_format`` default when not passed.

        ``legend`` ('above', 'right' or 'off') places the legend as in
        ``plot``; 'off' gives its room to the plot, as ``suptitle=False``
        does the suptitle's.
        """
        if figsize is None: figsize = self.figsize
        _check_by('contour', by)
        _check_contour_line_overrides(color, linestyle, linewidth)
        if by != 'vars' and subplot_titles is not None:
            _warn_caller("contour(by='sets') ignores subplot_titles: each subplot is "
                         "titled by its dataset.")
        # Stored form before the call is recorded, as in plot().
        subplot_queries = _check_subplot_queries(subplot_queries)
        suppress_legends = self._apply_default('suppress_legends', suppress_legends, False)
        legend = _check_legend(self._apply_default('legend', legend, 'above'))
        ncols, nrows = self._resolve_grid(ncols, nrows)
        self._clear_last_fig()

        if x is None: x = self.last_x
        if y is None: y = self.last_y
        if z is None: z = getattr(self, 'last_z', None)

        self.last_x, self.last_y, self.last_z = x, y, z
        self._record_plot_call('contour', locals())

        if self._missing_inputs('contour', x=x, y=y, z=z): return None
        x = _single_column('contour()', 'x', x)
        y = _single_column('contour()', 'y', y)
        active_sets = self._active_sets()
        if not active_sets: return None
        self._check_columns(active_sets, [x, y] + (z if isinstance(z, list) else [z]))

        overlay_datasets = (self._get_uset_slice(overlay_sets)
                            if overlay_sets is not None else [])

        limit_x = self.axis_limits.get(x)
        limit_y = self.axis_limits.get(y)

        # by='vars' subplots: one per z, or with a single z one per query.
        z_list = z if isinstance(z, list) else [z]
        if subplot_queries and by == 'vars' and len(z_list) == 1:
            z_list = z_list * len(subplot_queries)

        if by in ['sets', 'datasets']:
            fig = unicontour_per_dataset(
                list_of_datasets=self.sets, x=x, y=y, z=z,
                contours_coloring=contours_coloring, colorscale=colorscale,
                interpolate=interpolate, interp_res=interp_res, interp_method=interp_method,
                ncontours=ncontours, overlay_datasets=overlay_datasets,
                suptitle=self._suptitle(suptitle), figsize=figsize, ncols=ncols, nrows=nrows,
                darkmode=self.darkmode, axis_limits=self.axis_limits, return_axes=True,
                xlabel=self.x_label, ylabel=self.y_label, subplot_queries=subplot_queries,
                color=color, linestyle=linestyle, linewidth=linewidth,
                **self._spacing_kwargs(hspace, vspace),
            )
        else:
            fig = unicontour(
                subplot_titles=subplot_titles,
                list_of_datasets=self.sets, x=x, y=y, z=z_list,
                contours_coloring=contours_coloring, colorscale=colorscale,
                interpolate=interpolate, interp_res=interp_res, interp_method=interp_method,
                ncontours=ncontours, overlay_datasets=overlay_datasets,
                suptitle=self._suptitle(suptitle), figsize=figsize, ncols=ncols, nrows=nrows,
                darkmode=self.darkmode, axis_limits=self.axis_limits, return_axes=True,
                xlabel=self.x_label, ylabel=self.y_label, subplot_queries=subplot_queries,
                color=color, linestyle=linestyle, linewidth=linewidth,
                **self._spacing_kwargs(hspace, vspace),
            )
            
        if fig:
            if by in ['sets', 'datasets']:
                fig = self._apply_decorations(fig, [x], [y], 'sets', 1,
                                              highlight_layer='above')
            else:
                _nc = max(1, _calc_grid(len(z_list), nrows, ncols)[1])
                fig = self._apply_decorations(fig, [x], [y], 'vars', _nc,
                                              [(x, y) for _ in z_list],
                                              highlight_layer='above')
            if limit_x: fig.update_xaxes(range=limit_x)
            if limit_y: fig.update_yaxes(range=limit_y)
            if fig is not None and legend != 'above':
                # 'above' is how the builders lay the legend out already.
                self._place_legend(fig, legend, suptitle, figsize)
            fig = self._finalize(fig, suppress_legends, footer=footer or self.footer)

        return fig

    contour_defaults = _method_defaults_setter(
        contour, "colorscale='Viridis', ncontours=20, color='set', linewidth=1")

    # ------------------------------------------------------------------
    # The polar Command
    # ------------------------------------------------------------------
    @_uses_method_defaults
    def polar(self, x=None, y=None, z=None, *, by='vars', thetaunit='degrees',
              direction='counterclockwise', rotation=None, hole=None,
              contours_coloring='fill', colorscale=None, interpolate=True, interp_res=100,
              interp_method='linear', ncontours=None, overlay_sets=None, color=None,
              linestyle=None, linewidth=None, marker_interval=None, subplot_queries=None,
              subplot_titles=None, suptitle=None, footer=None, figsize=None, ncols=None, nrows=None, hspace=None,
              vspace=None, legend=None, suppress_legends=None):
        """Polar plot: ``x`` is the angle and ``y`` the radius. Given ``z``, a
        polar contour map of ``z`` over the angle/radius plane instead.

        Without ``z`` the samples are drawn as points and lines, each dataset
        styled the way ``plot`` styles it (color, marker, linestyle, alpha,
        fill, hue, reg_order, hover parms). With ``z`` they are gridded and
        contoured, the way ``contour`` does it, on polar axes.

        Parameters
        ----------
        x : str or list of str
            Angle column(s), in ``thetaunit``.
        y : str or list of str
            Radius column(s).
        z : str or list of str, optional
            Column(s) to contour. Unlike in ``contour``, a ``z`` is not
            remembered from an earlier call: passing it is what turns the
            contour map on.
        by : {'vars', 'sets'}
            'vars' (default): a subplot per (x, y) pair, or per ``z`` column
            with ``z``, the datasets overlaid. 'sets' ('datasets'): a subplot
            per dataset, its ``y`` columns (or ``z`` columns) overlaid, each
            in a color of its own (``var_format`` colors win).
        thetaunit : {'degrees', 'radians'}
            Unit of the angle column, and of the angle labels.
        direction : {'counterclockwise', 'clockwise'}
            Which way the angle grows.
        rotation : float, optional
            Where angle 0 sits, in degrees counterclockwise from 3 o'clock.
            Plotly's default puts it east when counterclockwise and north
            (90) when clockwise, so ``direction='clockwise'`` alone gives a
            compass.
        hole : float, optional
            Fraction of the radius left empty in the middle (0 to below 1).
        contours_coloring : {'fill', 'lines', 'none'}
            With ``z``. 'fill' (default) fills the bands between levels and
            outlines them in the boundary style (``color``, ``linestyle``,
            ``linewidth``); 'lines' draws each level in its colorscale
            color; 'none' draws the levels in the boundary color alone. As in ``contour``, more than one set (by='vars') or
            ``z`` column (by='sets') turns 'fill' into 'none' / 'lines', so
            the fields don't hide each other.
        colorscale : str or list, optional
            With ``z``: a Plotly colorscale name ('Viridis', 'RdBu_r', ...) or
            a list of colors. Defaults to each set's ``hue_palette``.
        interpolate : bool
            With ``z``. True (default) grids the samples on ``interp_res``
            radii by ``2 * interp_res`` angles. Samples at every angle of
            every radius (rakes x rings) are interpolated along the rings and
            radii; any others are triangulated. Data round the whole circle
            wraps seamlessly; data on part of it is gridded over that sector.
            False contours the samples' own angle x radius grid.
        interp_res : int
            Grid resolution for ``interpolate`` (default 100).
        interp_method : {'linear', 'cubic', 'nearest'}
            Interpolation for ``interpolate``. 'cubic' gives smoother
            contours from a few rakes.
        ncontours : int, optional
            With ``z``: at most this many levels (default 15), at a round
            step. The sets overlaid in a panel share them and one colorbar.
        overlay_sets : int, list, 'all' or Dataset, optional
            With ``z``: datasets drawn over the field as points or lines, as
            in ``contour``.
        color : str, optional
            Without ``z`` (by='vars'): one color for every dataset. With
            ``z``: the color of every set's contour boundaries — black when
            ``None``, each set's own with ``'set'`` (no effect under
            ``contours_coloring='lines'``).
        linestyle, linewidth : optional
            With ``z``: the linestyle / linewidth of every set's contour
            boundaries, as in ``contour``: solid (``'-'``) and 2 when
            ``None``, each set's own with ``'set'``.
        marker_interval : optional
            Without ``z``: show only some of each trace's markers, as in
            ``plot``.
        subplot_queries : list, optional
            A query for each subplot's rows, as :meth:`plot` takes it: one entry
            per subplot, each a query string like :meth:`query` takes, or
            ``None``. It applies on top of each set's own :meth:`query`. A set
            that can't evaluate one (a column it lacks) sits that subplot out; a
            query no set can evaluate raises. With a single ``y``
            (or, for a contour map, a single ``z``), each entry gets its own
            subplot of it.

            With ``by='sets'``, one entry per dataset's subplot; a lone dataset
            gets a subplot per entry.
            Overlay sets are narrowed too, but one that can't evaluate a query,
            such as a boundary line, is drawn whole.
        subplot_titles : list of str, optional
            Titles of the by='vars' subplots (default: the radius column, or
            the ``z`` column, of each).
        legend : {'above', 'right', 'off'}
            Legend placement, as in ``plot`` (default 'above', or the
            ``set_default_format(legend=)`` default).
        suptitle, footer, figsize, ncols, nrows, suppress_legends, hspace, vspace
            As in ``plot``.

        The notebook-wide formatting reads as polar: ``scale(y, (lo, hi))``
        sets the radial range, ``scale(x, (lo, hi))`` shows only that sector
        of angles, and ``scale(z, ...)`` sets the color range. ``line(y, r)``
        draws a circle and ``line(x, angle)`` a spoke; ``highlight(y, (r0,
        r1))`` shades a ring and ``highlight(x, (a0, a1))`` a wedge.
        ``grid(axis='x')`` styles the spokes and ``grid(axis='y')`` the
        circles.

        Examples
        --------
        uc.polar(x='angle_deg', y='spl_db')
        uc.polar(x='wind_dir', y='wind_speed', direction='clockwise')
        uc.polar(x='theta', y='radius', z='pt_ratio', interp_method='cubic')
        uc.polar(x='theta', y='radius', z='pt_ratio', overlay_sets=0)
        """
        if figsize is None: figsize = self.figsize
        _check_by('polar', by)
        for name, val, allowed in (('thetaunit', thetaunit, _POLAR_THETAUNITS),
                                   ('direction', direction, _POLAR_DIRECTIONS)):
            if val not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {val!r}")
        for name, val in (('rotation', rotation), ('hole', hole)):
            if val is not None and (isinstance(val, bool)
                                    or not isinstance(val, numbers.Real)):
                raise TypeError(f"{name} must be a number, got {type(val).__name__}")
        if hole is not None and not 0 <= hole < 1:
            raise ValueError(f"hole must be from 0 to below 1, got {hole}")
        contour = z is not None
        if contour:
            if contours_coloring not in _POLAR_COLORINGS:
                raise ValueError(f"contours_coloring must be one of {_POLAR_COLORINGS}, "
                                 f"got {contours_coloring!r}")
            if interp_method not in _POLAR_INTERP_METHODS:
                raise ValueError(f"interp_method must be one of {_POLAR_INTERP_METHODS}, "
                                 f"got {interp_method!r}")
            for name, val, low in (('interp_res', interp_res, 4), ('ncontours', ncontours, 1)):
                if val is not None and (isinstance(val, bool)
                                        or not isinstance(val, numbers.Integral)
                                        or val < low):
                    raise ValueError(f"{name} must be a whole number of at least {low}, "
                                     f"got {val!r}")
            _check_contour_line_overrides(color, linestyle, linewidth)

        # Stored form before the call is recorded, as in plot().
        subplot_queries = _check_subplot_queries(subplot_queries)
        legend = _check_legend(self._apply_default('legend', legend, 'above'))
        suppress_legends = self._apply_default('suppress_legends', suppress_legends, False)
        marker_interval = _check_marker_interval(marker_interval)
        ncols, nrows = self._resolve_grid(ncols, nrows)
        self._clear_last_fig()

        if x is None: x = self.last_x
        if y is None: y = self.last_y
        self.last_x, self.last_y = x, y
        if contour:
            self.last_z = z
        self._record_plot_call('polar', locals())

        if self._missing_inputs('polar', x=x, y=y): return None
        if contour and (isinstance(x, list) or isinstance(y, list)):
            raise ValueError("polar() with z takes one x (angle) and one y (radius) "
                             f"column, got x={x!r}, y={y!r}; put several fields in z.")
        per_set = by in ('sets', 'datasets')
        if per_set:
            x = _single_column("polar(by='sets')", 'x', x)
            if subplot_titles is not None:
                _warn_caller("polar(by='sets') ignores subplot_titles: each subplot is "
                             "titled by its dataset.")
        ignored = [name for name, val, unused in (
            ('color', color, per_set and not contour),
            ('marker_interval', marker_interval, contour),
            ('overlay_sets', overlay_sets, not contour),
            ('linestyle', linestyle, not contour),
            ('linewidth', linewidth, not contour)) if val is not None and unused]
        if ignored:
            # stacklevel 3: past the _uses_method_defaults wrapper, to the
            # caller's line.
            warnings.warn(f"polar() ignores {', '.join(ignored)} here: marker_interval= is "
                          "for points/lines (without z), color= is for "
                          "points/lines with by='vars' (by='sets' colors by variable; "
                          "use var_format) or for contour boundaries (with z), "
                          "overlay_sets=, linestyle= and linewidth= are for contours "
                          "(with z).",
                          UserWarning, stacklevel=3)

        x_list = x if isinstance(x, list) else [x]
        y_list = y if isinstance(y, list) else [y]
        z_list = (z if isinstance(z, list) else [z]) if contour else []
        active_sets = self._active_sets()
        if not active_sets:
            return None
        self._check_columns(active_sets, x_list + y_list + z_list)

        # by='vars' subplots: one per z or x/y pair, or with only one of those
        # one per query.
        panel_x, panel_y, panel_z = x, y, z_list
        if subplot_queries and not per_set:
            if not contour:
                panel_x, panel_y, _ = self._subplot_panels(x, y, None, subplot_queries, None)
            elif len(z_list) == 1:
                panel_z = z_list * len(subplot_queries)

        common = dict(
            subplot_queries=subplot_queries,
            thetaunit=thetaunit, direction=direction, rotation=rotation, hole=hole,
            suptitle=self._suptitle(suptitle), darkmode=self.darkmode, legend=legend,
            figsize=figsize, ncols=ncols, nrows=nrows, axis_limits=self.axis_limits,
            return_axes=True, **self._spacing_kwargs(hspace, vspace),
        )
        n_set_panels = len(_set_query_panels(active_sets, subplot_queries)) if per_set else 0
        if contour:
            contour_kw = dict(
                list_of_datasets=self.sets, x=x, y=y, z=z,
                contours_coloring=contours_coloring, colorscale=colorscale,
                interpolate=interpolate, interp_res=interp_res,
                interp_method=interp_method, ncontours=ncontours,
                overlay_datasets=(self._get_uset_slice(overlay_sets)
                                  if overlay_sets is not None else []),
                color=color, linestyle=linestyle, linewidth=linewidth,
                **common)
            if per_set:
                fig = unipolar_contour_per_dataset(**contour_kw)
                cells = [(x, y)] * n_set_panels
            else:
                fig = unipolar_contour(subplot_titles=subplot_titles,
                                       **{**contour_kw, 'z': panel_z})
                cells = [(x, y)] * len(panel_z)
        elif per_set:
            fig = unipolar_per_dataset(
                list_of_datasets=self.sets, x=x, y=y,
                variable_formats=self.variable_formats, color_cycle=self.color_map,
                display_parms=self.display_parms, marker_interval=marker_interval, **common)
            cells = [(x_list[0], y_list[0])] * n_set_panels
        else:
            fig = unipolar(list_of_datasets=self.sets, x=panel_x, y=panel_y,
                           color=None if color == 'set' else color,
                           display_parms=self.display_parms,
                           subplot_titles=subplot_titles, marker_interval=marker_interval,
                           variable_formats=self.variable_formats, **common)
            cells = _xy_pairs(panel_x, panel_y)
        if fig is None:
            return None

        # Contour fills are opaque, so a highlight goes over them (as in
        # contour); over points and lines it stays underneath.
        fig = self._apply_polar_decorations(fig, cells,
                                            highlight_layer='above' if contour else 'below')
        setattr(fig, _AXIS_SHARED_ATTR,
                {_polar_subplot_key(i): y_list if per_set else [r_col]
                 for i, (_, r_col) in enumerate(cells)})

        self._place_legend(fig, legend, suptitle, figsize)
        return self._finalize(fig, suppress_legends, footer=footer or self.footer)

    polar_defaults = _method_defaults_setter(
        polar, "direction='clockwise', interp_method='cubic', linestyle='--'")

    def table_read(self, uset_slice, x_col, y_col, x_in,
                   kind=None, fill_value='extrapolate', bounds_error=False):
        """Interpolate y values at ``x_in`` from the selected dataset(s).

        Wraps the module-level :func:`table_read`, calling it once per dataset
        in ``uset_slice`` against the dataset's (query-masked) ``df``.

        The interpolation ``kind`` defaults to each dataset's ``reg_order``
        (falling back to ``'linear'`` when that is unset/falsy), unless the
        caller passes an explicit ``kind``. Note this low-level wrapper passes
        ``kind`` straight to scipy's ``interp1d``, so it only accepts interp1d
        kinds — regression-only specs ('poly2', 'log', tuples) will raise here.
        Use :meth:`table` (which routes through the regression machinery) to
        read values that match a ``reg_order`` curve.

        Returns a dict keyed by ``ds.index`` mapping to the interpolated values.
        """
        results = {}
        for ds in self._get_uset_slice(uset_slice):
            ds_kind = kind if kind is not None else (ds.reg_order or 'linear')
            results[ds.index] = table_read(
                ds.cols([x_col, y_col]), x_col, y_col, x_in,
                kind=ds_kind, fill_value=fill_value, bounds_error=bounds_error,
            )
        return results

    # ------------------------------------------------------------------
    # Column statistics
    # ------------------------------------------------------------------
    def _aggregate(self, uset_slice, column, func, name):
        """Reduce ``column`` over the selected dataset(s) with ``func``.

        Datasets are chosen with the usual selector (int / list / 'all' / None /
        ``Dataset``). The query-masked ``column`` from every matching set is
        concatenated, NaNs are dropped, and ``func`` is applied. With multiple
        sets selected the statistic is computed over their combined values.
        Returns a scalar, or ``None`` (with a message) when no data is found.
        """
        parts = [ds[column] for ds in self._get_uset_slice(uset_slice)
                 if column in ds.columns]
        if not parts:
            print(f"{name}: column {column!r} not found in the selected dataset(s).")
            return None
        data = pd.concat(parts, ignore_index=True).dropna()
        if data.empty:
            print(f"{name}: no values for {column!r} in the selected dataset(s).")
            return None
        return func(data)

    def max(self, uset_slice, column):
        """Highest value of ``column`` in the selected dataset(s). E.g.
        ``uc.max(6, 'T4F')`` returns the maximum of column T4F in set 6."""
        return self._aggregate(uset_slice, column, lambda s: s.max(), 'max')

    def min(self, uset_slice, column):
        """Lowest value of ``column`` in the selected dataset(s)."""
        return self._aggregate(uset_slice, column, lambda s: s.min(), 'min')

    def mean(self, uset_slice, column):
        """Mean of ``column`` in the selected dataset(s)."""
        return self._aggregate(uset_slice, column, lambda s: s.mean(), 'mean')

    def median(self, uset_slice, column):
        """Median of ``column`` in the selected dataset(s)."""
        return self._aggregate(uset_slice, column, lambda s: s.median(), 'median')

    # ------------------------------------------------------------------
    # The table Command
    # ------------------------------------------------------------------
    @_uses_method_defaults
    def table(self, cols=None, title=None, x_col=None, x_in=None, kind=None,
              sig_figs=None, decimals=None, output=None, max_rows=None):
        """
        Build a table of column values from the currently selected datasets.

        The method has two modes:

        * **Raw mode** (default) — show the actual rows from each dataset.
        * **Interpolation mode** (when ``x_in`` is given) — show y values
          looked up at the x values you ask for, interpolating or extrapolating
          as needed so they line up with the plotted curve.

        Parameters
        ----------
        cols : str or list of str, optional
            Column(s) to include. Defaults to the columns from the last plot
            (``self.last_x`` + ``self.last_y``). In interpolation mode these are
            the y column(s) to look up.
        title : str, optional
            Reserved for a table title (currently unused).
        x_col : str, optional
            The x column to interpolate against. Defaults to ``self.last_x``.
            Only used in interpolation mode.
        x_in : scalar or list-like, optional
            One or more x values to look up. Supplying this switches the method
            into interpolation mode.
        kind : str or tuple, optional
            Regression/curve spec used for the lookup, accepting the same values
            as a dataset's ``reg_order`` (e.g. ``'poly2'``, ``'log'``, ``'exp'``,
            ``'power'``, ``'spline'``, ``'lowess'``, ``'ma'``, or
            ``(kind, param)`` tuples). Defaults to each dataset's own
            ``reg_order`` so the table matches the plotted curve. When no spec is
            set, values are interpolated piecewise-linearly through the raw
            points.
        sig_figs : int, optional
            Round every float column to this many significant figures for
            display, keeping ordinary decimal notation (no scientific notation).
            Affects the rendered HTML table and Markdown output only; the
            ``output='df'`` DataFrame keeps its full-precision numeric values.
            Mutually exclusive with ``decimals``. Left out, each set's own
            ``sig_figs`` / ``decimals`` (see :meth:`sig_figs`,
            :meth:`decimals`) formats its rows, and a set carrying neither
            keeps the built-in ``.5g`` display.
        decimals : int, optional
            The fixed-decimal-places alternative to ``sig_figs``: round every
            float column to this many places after the point, keeping trailing
            zeros in the rendered table (``decimals=2`` shows ``1.5`` as
            ``1.50``); use ``decimals=0`` for whole numbers. Affects display
            only, exactly as ``sig_figs`` does, and with the same caveat that
            Markdown output re-renders plain numeric columns without the
            trailing zeros. Mutually exclusive with ``sig_figs``.
        output : {None, 'df', 'md', 'fig'}, optional
            What to return:

            - ``None`` (default): render and display the styled HTML table.
              Column headers are clickable to sort the table by that column
              (click again to reverse the order); numeric columns sort
              numerically, with missing values (``'-'``) always last. A
              ``Copy`` button above the table copies it (in the current sort
              order) to the clipboard as tab-separated text plus an HTML
              table, so it pastes into Excel/Sheets one value per cell. Cell
              text can also be selected and copied directly. Clicking the
              small ``⌕`` icon in a column header opens a filter box under
              that column, hiding non-matching rows as you type: plain text
              is a case-insensitive substring match, ``*``/``?`` wildcards
              match the whole cell (``alt*`` starts-with, ``*ft``
              ends-with, ``?`` any one character), and numeric columns
              also accept ``>10``, ``>=10``, ``<10``, ``<=10``, ``=10``, or
              ``5..20`` (inclusive range). Terms can be combined with ``&``
              (AND) and ``|`` or ``,`` (OR), e.g. ``>=5 & <20`` or
              ``idle, cruise``. :meth:`pandas.DataFrame.query`-style syntax
              also works: ``and``/``or``/``not`` keywords, ``==`` / ``!=``,
              quoted strings for exact (rather than substring) matches,
              ``in ['idle', 'cruise']`` lists, and a redundant leading
              column name — so ``power > 5 and power < 20`` typed in the
              ``power`` box behaves like the equivalent ``df.query``.
              Clicking ``⌕`` again collapses the box but keeps its filter
              applied; a filtered column stays marked with an accent-colored
              ``⌕`` and header underline, and hovering ``⌕`` shows the
              active filter. Esc clears and closes a filter. The Copy button
              copies only the rows currently shown. Next to it, ``Copy
              query`` copies the active filters on all columns, AND-ed in
              table order, as one :meth:`pandas.DataFrame.query` string,
              ready for :meth:`query`: ``>5 & <20`` in ``power`` plus
              ``idle, cruise`` in ``mode`` copies as ``power > 5 and power < 20 and
              mode.str.contains("idle|cruise", case=False, na=False)``.
              Text tests stay case-insensitive like the filter boxes
              (``mode.str.lower() == "idle"``). ``Set`` and ``Dataset``
              (and ``INTERPOLATED``/``METHOD``) exist only in the table, so
              drop filters on those before passing the string to
              :meth:`query`, which takes the sets as its first argument.
            - ``'df'``: return the assembled :class:`pandas.DataFrame`.
            - ``'md'``: return a GitHub-flavored Markdown string.
            - ``'fig'``: return the styled Plotly ``go.Figure`` (a ``go.Table``),
              with ``sig_figs``/``decimals`` and dark-mode already applied.
              Useful for embedding the table alongside other figures (e.g. in a
              dashboard panel) without triggering the HTML display side
              effect.
        max_rows : int, optional
            Cap how tall the displayed HTML table is: only this many rows
            are visible at once and the rest scroll inside the table, with
            the header row pinned at the top. Every row is still there, so
            sorting, filtering and Copy cover the whole table. Applies to
            the default display only; ``output='df'``, ``'md'`` and
            ``'fig'`` always return every row. Left out, the table shows
            all rows.

        Interpolation mode details
        --------------------------
        For each selected dataset, every numeric y column is evaluated at each
        value in ``x_in``. Non-numeric y columns instead carry the value from
        the row whose x is nearest the requested x. Two extra columns describe
        each looked-up value:

        ``INTERPOLATED``
            Where the requested x sits relative to the raw data:

            - ``'In set'`` — x matches an existing data point.
            - ``'Interpolated'`` — x falls between raw points.
            - ``'Extrapolated'`` — x falls outside the data range.

            Values read off a fitted curve never come from a raw point, so they
            are only ever ``'Interpolated'`` or ``'Extrapolated'``.

        ``METHOD``
            How the value was produced:

            - the regression type (e.g. ``'Linear'``, ``'LS2'``, ``'Log'``) when
              a ``reg_order``/``kind`` spec is used,
            - ``'1d interp vs <x_col>'`` for piecewise-linear table
              interpolation between raw points (no spec),
            - ``None`` for exact, in-set points.

        Examples
        --------
        Show the raw columns from the last plot::

            chart.table()

        Show specific columns::

            chart.table(cols=['speed', 'power'])

        Look up ``power`` at a few speeds using each dataset's fitted curve::

            chart.table(cols='power', x_col='speed', x_in=[10, 15, 20])

        Force a quadratic fit and return the result as a DataFrame::

            df = chart.table(cols='power', x_in=[10, 15, 20],
                             kind='poly2', output='df')

        Show every float to two decimal places instead::

            chart.table(cols=['speed', 'power'], decimals=2)

        Keep a long table short in the notebook (scroll for the rest)::

            chart.table(max_rows=15)
        """
        if output is not None and output not in ('df', 'md', 'fig'):
            print(f"Unknown output mode '{output}'. Use None, 'df', 'md', or 'fig'.")
            return
        if sig_figs is not None and (not isinstance(sig_figs, int) or
                                     isinstance(sig_figs, bool) or sig_figs < 1):
            print("sig_figs must be a positive integer.")
            return
        if decimals is not None and (not isinstance(decimals, int) or
                                     isinstance(decimals, bool) or decimals < 0):
            print("decimals must be a non-negative integer.")
            return
        if sig_figs is not None and decimals is not None:
            print("Pass either sig_figs or decimals, not both.")
            return
        if max_rows is not None and (not isinstance(max_rows, int) or
                                     isinstance(max_rows, bool) or max_rows < 1):
            print("max_rows must be a positive integer.")
            return
        combined_dfs = []

        if x_in is not None:
            xc = x_col or self.last_x
            if xc is None:
                print("Interpolation mode requires an x column (pass x_col= or run a plot first).")
                return

            if cols is not None:
                y_cols = cols if isinstance(cols, list) else [cols]
            elif self.last_y is not None:
                y_cols = self.last_y if isinstance(self.last_y, list) else [self.last_y]
            else:
                print("No y column(s) specified for interpolation.")
                return
            y_cols = [c for c in y_cols if c != xc]

            x_arr = np.atleast_1d(x_in)

            for ds in self.sets:
                if not ds.select:
                    continue

                ds_cols = ds.columns
                if xc not in ds_cols:
                    continue
                valid_ycols = [c for c in y_cols if c in ds_cols]
                if not valid_ycols:
                    continue
                df = ds.cols([xc] + valid_ycols)

                spec = kind if kind is not None else ds.reg_order
                existing = df[xc].to_numpy(dtype=float)

                # Track whether any displayed numeric value was read off a
                # fitted regression curve. When it was, the value comes from the
                # model rather than a raw row, so the point is interpolated even
                # if its x matches an existing data point. ``reg_label`` records
                # the regression type (matching the plot label) for the METHOD
                # column.
                curve_used = False
                reg_label = None

                subset = pd.DataFrame({xc: x_arr})
                for yc in valid_ycols:
                    if pd.api.types.is_numeric_dtype(df[yc]):
                        # Use the same regression model as the plot (any
                        # reg_order kind), reading values off the fitted curve.
                        # Fall back to piecewise-linear interpolation through the
                        # raw points when no regression spec is set.
                        rx, ry, fit_label = (_calculate_regression(df, xc, yc, spec)
                                             if spec else (None, None, None))
                        if rx is not None:
                            subset[yc] = np.interp(x_arr, rx, ry)
                            curve_used = True
                            reg_label = fit_label
                        else:
                            subset[yc] = table_read(df, xc, yc, x_arr, kind='linear')
                    else:
                        # Non-interpolatable (string/categorical) column: carry the
                        # value from the row whose x is nearest to each requested x.
                        order = np.argsort(existing)
                        x_sorted = existing[order]
                        y_sorted = df[yc].to_numpy()[order]
                        nearest = np.abs(x_sorted[:, None] - x_arr[None, :]).argmin(axis=0)
                        subset[yc] = y_sorted[nearest]
                # INTERPOLATED classifies each requested x relative to the
                # dataset: ``'In set'`` when x matches an existing data point,
                # ``'Extrapolated'`` when x falls outside the data range, and
                # ``'Interpolated'`` when x falls between raw points. A value
                # read off a fitted curve never comes from a raw point, so it is
                # only ever ``'Interpolated'`` or ``'Extrapolated'``.
                # METHOD records how each row's value was produced: the
                # regression type for fitted curves, ``'1d interp vs <x_col>'``
                # for 1-D table interpolation between raw points, and ``None``
                # for exact (in-set) points.
                xmin = np.nanmin(existing)
                xmax = np.nanmax(existing)
                if curve_used:
                    subset['INTERPOLATED'] = [
                        'Extrapolated' if (xv < xmin or xv > xmax)
                        else 'Interpolated'
                        for xv in x_arr
                    ]
                    subset['METHOD'] = reg_label
                else:
                    status = []
                    for xv in x_arr:
                        if np.any(np.isclose(existing, xv)):
                            status.append('In set')
                        elif xv < xmin or xv > xmax:
                            status.append('Extrapolated')
                        else:
                            status.append('Interpolated')
                    subset['INTERPOLATED'] = status
                    subset['METHOD'] = [
                        None if s == 'In set' else f"1d interp vs {xc}"
                        for s in status
                    ]
                subset.insert(0, 'Dataset', ds.title)
                subset.insert(0, 'Set', ds.index)
                combined_dfs.append(subset)

            if not combined_dfs:
                print("No data found for the specified columns in selected datasets.")
                return
        else:
            if cols is None:
                if self.last_x is None or self.last_y is None:
                    print("No columns specified and no previous plot variables defined.")
                    return

                y_part = self.last_y if isinstance(self.last_y, list) else [self.last_y]
                target_cols = [self.last_x] + y_part
            else:
                target_cols = cols if isinstance(cols, list) else [cols]

            for ds in self.sets:
                if not ds.select:
                    continue

                valid_cols = [c for c in target_cols if c in ds.columns]

                if not valid_cols:
                    continue

                subset = ds.cols(valid_cols)        # fresh narrow copy — safe to mutate
                subset.insert(0, 'Dataset', ds.title)
                subset.insert(0, 'Set', ds.index)
                combined_dfs.append(subset)

            if not combined_dfs:
                print("No data found for the specified columns in selected datasets.")
                return

        final_df = pd.concat(combined_dfs, ignore_index=True)

        # With neither argument given, each set's own ``sig_figs`` /
        # ``decimals`` (see :meth:`sig_figs`, :meth:`decimals`) decides its
        # rows' precision, so the format can vary row by row — the 'Set' column
        # says which set a row came from.
        set_fmt = ({ds.index: self._set_display_fmt(ds.sig_figs, ds.decimals)
                    for ds in self.sets}
                   if sig_figs is None and decimals is None else {})
        per_set_sig = any(f is not None for f in set_fmt.values())

        # Capture float columns before fillna (which can turn columns
        # containing NaN into object dtype) so the sig_figs / decimals
        # formatting below knows which columns to round.
        float_cols = (list(final_df.select_dtypes(include='float').columns)
                      if sig_figs is not None or decimals is not None or per_set_sig
                      else [])
        # Same reason: the Copy query button needs each column's raw kind.
        query_cols = self._query_columns(final_df) if output is None else None

        final_df = final_df.fillna('-')

        if output == 'df':
            return final_df

        if sig_figs is not None or decimals is not None:
            fmt = ((lambda v: self._sig_fig_str(v, sig_figs))
                   if sig_figs is not None
                   else (lambda v: self._decimals_str(v, decimals)))
            for c in float_cols:
                final_df[c] = final_df[c].map(fmt)
        elif per_set_sig:
            row_fmt = [set_fmt.get(i) for i in final_df['Set']]
            for c in float_cols:
                final_df[c] = [f(v) if f else v
                               for v, f in zip(final_df[c], row_fmt)]

        if output == 'md':
            try:
                return final_df.to_markdown(index=False)
            except ImportError:
                print("Markdown output requires the 'tabulate' package "
                      "(pip install tabulate).")
                return

        fig = self._build_table_figure(final_df, title=title)

        if output == 'fig':
            return fig

        self._display_html_table(self._format_table_display(final_df),
                                 title=title, max_rows=max_rows,
                                 query_cols=query_cols)

    table_defaults = _method_defaults_setter(table, "cols=['speed', 'power'], sig_figs=3")

    @staticmethod
    def _query_columns(frame):
        """
        Per-column facts the table's Copy query button needs and can't read
        back from the displayed cells: ``ref``, the column as
        :meth:`pandas.DataFrame.query` spells it (backtick-quoted unless a
        plain identifier), and ``kind``: ``'num'``, ``'bool'``, ``'str'``
        (``.str`` methods work as-is) or ``'other'`` (dates, mixed objects —
        stringified first). Read from the raw frame, before ``fillna('-')``
        turns a numeric column with gaps into an object one.
        """
        cols = []
        for i, name in enumerate(frame.columns):
            text = str(name)
            ref = (text if text.isidentifier() and not keyword.iskeyword(text)
                   else f"`{text}`")
            values = frame.iloc[:, i]
            if isinstance(values.dtype, pd.CategoricalDtype):
                values = values.cat.categories
            inferred = pd.api.types.infer_dtype(values, skipna=True)
            if inferred == 'boolean':
                kind = 'bool'
            elif inferred in ('integer', 'floating', 'mixed-integer-float', 'decimal'):
                kind = 'num'
            elif inferred in ('string', 'empty'):
                kind = 'str'
            else:
                kind = 'other'
            cols.append({'ref': ref, 'kind': kind})
        return cols

    def _set_display_fmt(self, sig_figs, decimals):
        """Formatter for one set's displayed values, from its ``sig_figs`` /
        ``decimals`` attributes — or None when the set carries neither and the
        caller's own built-in precision should stand."""
        if sig_figs:
            return lambda v: self._sig_fig_str(v, sig_figs)
        if decimals is not None:
            return lambda v: self._decimals_str(v, decimals)
        return None

    @staticmethod
    def _sig_fig_str(v, sig_figs):
        """
        Round ``v`` to ``sig_figs`` significant figures, rendered as a plain
        decimal string (never scientific notation). Non-floats (e.g. the ``'-'``
        fill value or string columns) pass through unchanged.
        """
        if not isinstance(v, (float, np.floating)) or not np.isfinite(v):
            return v
        if v == 0:
            return f"{0:.{sig_figs - 1}f}"
        digits = sig_figs - int(np.floor(np.log10(abs(v)))) - 1
        if digits <= 0:
            return f"{round(v, digits):.0f}"
        return f"{v:.{digits}f}"

    @staticmethod
    def _decimals_str(v, decimals):
        """
        Round ``v`` to ``decimals`` places after the decimal point, keeping
        trailing zeros (``decimals=0`` gives a whole number). Non-floats (e.g.
        the ``'-'`` fill value or string columns) pass through unchanged, as in
        :meth:`_sig_fig_str`.
        """
        if not isinstance(v, (float, np.floating)) or not np.isfinite(v):
            return v
        return f"{v:.{decimals}f}"

    @staticmethod
    def _format_table_display(final_df, fmt='.5g'):
        """
        Copy of ``final_df`` with float columns rendered for display. Values
        already turned into strings (by ``sig_figs``/``decimals``) are left
        alone — including in a column where only *some* rows were formatted,
        which a per-set ``sig_figs`` produces and which pandas stores as an
        object column.
        """
        display_df = final_df.copy()
        for col in display_df.columns:
            if display_df[col].dtype.kind in ('f', 'O'):
                display_df[col] = display_df[col].apply(
                    lambda x: f"{x:{fmt}}" if isinstance(x, (float, np.floating)) else x)
        return display_df

    def _build_table_figure(self, final_df, title=None):
        """
        Build the Plotly ``go.Table`` figure for ``final_df``, styled to match
        ``self.darkmode`` and the current template/fonts. Shared by
        :meth:`table` and :meth:`summary` (both accept ``output='fig'``).
        """
        if self.darkmode:
            header_color = 'rgb(30, 30, 30)'
            cell_color = 'rgb(50, 50, 50)'
            font_color = 'white'
            line_color = 'rgb(70, 70, 70)'
        else:
            header_color = 'rgb(230, 230, 230)'
            cell_color = 'white'
            font_color = 'black'
            line_color = 'rgb(200, 200, 200)'

        # Bold header text via HTML — works in all Plotly versions
        header_values = [f"<b>{c}</b>" for c in final_df.columns]

        fig = go.Figure(data=[go.Table(
            header=dict(
                values=header_values,
                fill_color=header_color,
                align='left',
                font=dict(color=font_color, size=12),     # <-- removed weight='bold'
                line_color=line_color
            ),
            cells=dict(
                values=[final_df[k].tolist() for k in final_df.columns],
                fill_color=cell_color,
                align='left',
                font=dict(color=font_color, size=11),
                line_color=line_color,
                height=25
            )
        )])

        layout_args = {
            'title': {'text': title or "Data Table", 'x': 0.5},
            'template': self._template_name(),
            'margin': dict(l=20, r=20, t=50, b=20),
        }
        fig.update_layout(**layout_args)

        self.last_fig = fig
        return self._apply_fonts(fig)

    def _display_html_table(self, display_df, title=None, max_rows=None,
                            query_cols=None):
        """
        Render ``display_df`` (values already formatted for display) as the
        shared styled HTML table: click-to-sort headers, per-column ``⌕``
        filter boxes, a Copy-to-clipboard button (TSV + HTML, visible rows
        only), and a light/dark palette following ``self.darkmode``. Used by
        :meth:`table`, :meth:`summary`, :meth:`list_sets` and
        :meth:`list_parms`. ``max_rows`` caps the visible height at that many
        rows, scrolling the rest under a pinned header. ``query_cols`` (from
        :meth:`_query_columns`, one entry per column) adds a Copy query
        button that copies the active filters as a ``DataFrame.query``
        string; only :meth:`table` passes it, since the other tables' columns
        aren't data columns.
        """
        header_size = self.table_header_size or 22
        cell_size = self.table_cell_size or 20
        title_size = self.suptitle_size or header_size + 4

        import uuid
        table_uid = f"unichart-table-{uuid.uuid4().hex}"

        # Palette for the styled HTML table, following self.darkmode like the
        # Plotly outputs do.
        if self.darkmode:
            pal = dict(
                text='#e8e8e8', wrap_border='#464646',
                th_bg='#2b2b2b', th_hover='#383838', th_sorted='#31405a',
                th_border='#4a4a4a', cell_border='#343434',
                row_odd='#1f1f1f', row_even='#262626', row_hover='#2b3648',
                shadow='0 1px 4px rgba(0,0,0,0.5)', copied='#7bc67e',
                accent='#6b93c9',
            )
        else:
            pal = dict(
                text='#000', wrap_border='#cfcfcf',
                th_bg='#ececec', th_hover='#e0e0e0', th_sorted='#dbe6f5',
                th_border='#c9c9c9', cell_border='#e3e3e3',
                row_odd='#ffffff', row_even='#f6f6f6', row_hover='#edf3fb',
                shadow='0 1px 4px rgba(0,0,0,0.10)', copied='#2e7d32',
                accent='#4a80c4',
            )

        # escape=True so cell text like a dataset query "speed < 20" can't
        # break the markup or inject HTML.
        html_table = display_df.to_html(index=False, escape=True)

        # Past the first chunk, rows ride as cell text for the script to draw
        # as they're asked for (Show more, or scrolling in max_rows mode);
        # sort, filter and Copy work on that text, so they still cover every
        # row. Cut from the one to_html render rather than rendered apart, so
        # a cell reads exactly as pandas formatted it either way — its float
        # formatting is per column. The first chunk stays markup, which is
        # also what a viewer without scripts sees.
        chunk = max(TABLE_CHUNK_ROWS, (max_rows or 0) + 1)
        rest_rows = []
        if len(display_df) > chunk:
            head, _, body = html_table.partition('<tbody>')
            body, _, tail = body.partition('</tbody>')
            rows = list(re.finditer(r'<tr>(.*?)</tr>', body, flags=re.S))
            rest_rows = [[html.unescape(cell).strip()
                          for cell in re.findall(r'<td>(.*?)</td>', m.group(1), flags=re.S)]
                         for m in rows[chunk:]]
            html_table = (f'{head}<tbody>{body[:rows[chunk - 1].end()]}\n'
                          f'  </tbody>{tail}')
        if title:
            caption_html = (
                f'<caption style="caption-side:top;text-align:center;'
                f'font-weight:600;color:{pal["text"]};font-size:{title_size}px;'
                f'padding:6px 10px;background-color:{pal["th_bg"]};'
                f'border-bottom:1px solid {pal["th_border"]};'
                f'font-family:-apple-system, BlinkMacSystemFont, \'Segoe UI\', Arial, sans-serif;">'
                f'{title}</caption>'
            )
            html_table = html_table.replace('<table', '<table', 1)
            html_table = html_table.replace('>', f'>{caption_html}', 1)

        # Click-to-sort behavior for the displayed table. The script is scoped
        # to this render's unique container id so several tables in one
        # notebook sort independently. Numeric columns sort numerically (the
        # '-' fill value always sinks to the bottom); everything else sorts as
        # text. Clicking a header toggles ascending/descending. The sort state
        # is shown purely via CSS classes (a fixed-width ::after arrow slot on
        # every header), so sorting never changes the header text or column
        # widths and the layout stays put.
        sort_script = """
        <script>
        (function() {
            var container = document.getElementById("__UID__");
            if (!container) return;
            var table = container.querySelector("table");
            if (!table) return;
            var tbody = table.querySelector("tbody");
            var headers = table.querySelectorAll("thead th");

            // The rows as cell text: those drawn as markup, then the rest
            // Python sent as text. `order` is every row in the current sort,
            // `view` the ones the filters keep; only the first `shown` of
            // `view` are in the DOM, CHUNK more at a time, so a table over
            // every set's rows doesn't freeze the page building them all.
            var CHUNK = __CHUNK__;
            var DATA = Array.prototype.map.call(tbody.querySelectorAll("tr"), function(tr) {
                return Array.prototype.map.call(tr.cells, function(c) {
                    return c.textContent.trim();
                });
            }).concat(__REST_ROWS__);
            var order = DATA.map(function(_, i) { return i; });
            var view = order;
            var shown = tbody.rows.length;
            var more = container.querySelector(".uc-table-more");

            function escCell(s) {
                return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
            }

            // Zebra striping is applied as classes over the *visible* rows so
            // it stays alternating after any combination of sort and filter
            // (CSS nth-child would keep counting hidden rows).
            function restripe() {
                Array.prototype.forEach.call(tbody.rows, function(tr, i) {
                    tr.classList.remove("uc-odd", "uc-even");
                    tr.classList.add((i % 2 === 0) ? "uc-odd" : "uc-even");
                });
            }

            // Column widths only ever grow, so drawing more rows, or a sort
            // bringing others to the top, never shifts the layout narrower.
            function pinWidths() {
                if (DATA.length <= CHUNK) return;
                headers.forEach(function(th) {
                    var cs = getComputedStyle(th);
                    th.style.minWidth = (th.clientWidth - parseFloat(cs.paddingLeft)
                                         - parseFloat(cs.paddingRight)) + "px";
                });
            }

            function draw(count) {
                var end = Math.min(view.length, shown + count), html = "";
                for (var k = shown; k < end; k++) {
                    html += '<tr class="' + (k % 2 === 0 ? "uc-odd" : "uc-even") + '">' +
                        DATA[view[k]].map(function(c) {
                            return "<td>" + escCell(c) + "</td>";
                        }).join("") + "</tr>";
                }
                tbody.insertAdjacentHTML("beforeend", html);
                shown = end;
                if (more) {
                    var left = view.length - shown;
                    more.style.display = left > 0 ? "" : "none";
                    more.firstChild.textContent = "Showing " + shown.toLocaleString() +
                        " of " + view.length.toLocaleString() + " rows ";
                    more.querySelector("button").textContent =
                        "Show " + Math.min(left, CHUNK).toLocaleString() + " more";
                }
                pinWidths();
            }

            function redraw() {
                tbody.innerHTML = "";
                shown = 0;
                draw(CHUNK);
            }

            if (more) {
                more.innerHTML = '<span></span><button type="button"></button>';
                more.querySelector("button").addEventListener("click", function() {
                    draw(CHUNK);
                });
            }

            function reEsc(s) {
                return s.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&");
            }

            // Split on top-level separator chars only — separators inside
            // quotes or brackets don't count, so `in ['a', 'b']` lists and
            // quoted strings survive the OR-split on commas.
            function splitTop(s, seps) {
                var parts = [], cur = "", depth = 0, quote = null;
                for (var i = 0; i < s.length; i++) {
                    var ch = s.charAt(i);
                    if (quote) {
                        cur += ch;
                        if (ch === quote) quote = null;
                    } else if (ch === '"' || ch === "'") {
                        quote = ch; cur += ch;
                    } else if (ch === "[" || ch === "(") {
                        depth++; cur += ch;
                    } else if (ch === "]" || ch === ")") {
                        depth = Math.max(0, depth - 1); cur += ch;
                    } else if (depth === 0 && seps.indexOf(ch) !== -1) {
                        parts.push(cur); cur = "";
                    } else {
                        cur += ch;
                    }
                }
                parts.push(cur);
                return parts;
            }

            function unquote(s) {
                s = s.trim();
                if (s.length >= 2 && (s.charAt(0) === '"' || s.charAt(0) === "'") &&
                        s.charAt(s.length - 1) === s.charAt(0)) {
                    return { text: s.slice(1, -1), quoted: true };
                }
                return { text: s, quoted: false };
            }

            // Equality that compares numerically when both sides are
            // numbers, else as case-insensitive exact text.
            function eqMatch(value, text) {
                var nv = parseFloat(value), nt = parseFloat(text);
                if (!isNaN(nv) && !isNaN(nt) && /^-?[0-9.]+$/.test(value)) {
                    return nt === nv;
                }
                return text.toLowerCase() === value.toLowerCase();
            }

            // Parse a single filter term into a node ({op: ...}). The row
            // matcher (termMatches) and the Copy query writer (termQuery)
            // both walk these, so a copied query can't drift from what the
            // table shows. Accepts both the shorthand and
            // DataFrame.query-style forms:
            //   >10  >=10  <10  <=10  =10  ==10  !=10  5..20
            //   == "idle"   != 'idle'   "idle" (quoted = exact match)
            //   in ['idle', 'cruise']   not <term>
            // A redundant leading column name (as in `power > 5` typed in
            // the power column's box) is stripped when followed by an
            // operator, `in`, or `not`. Unquoted terms containing `*`/`?`
            // are fnmatch-style wildcards matched against the whole cell
            // (`alt*` = starts with, `*ft` = ends with). Anything else is
            // a case-insensitive substring match. Returns null for an
            // empty term.
            function parseTerm(term, label) {
                term = term.trim();
                if (label) {
                    term = term.replace(new RegExp(
                        "^" + reEsc(label) + "\\\\s*(?=[<>=!]|in\\\\b|not\\\\b)", "i"), "").trim();
                }
                if (!term) return null;
                var m = term.match(/^not\\s+(.+)$/i);
                if (m) {
                    var inner = parseTerm(m[1], null);
                    return inner && {op: "not", term: inner};
                }
                m = term.match(/^in\\s*[\\[(]([^\\])]*)[\\])]$/i);
                if (m) {
                    return {op: "in", values: splitTop(m[1], ",").map(function(item) {
                        return unquote(item).text;
                    })};
                }
                m = term.match(/^(==|!=|>=|<=|>|<|=)\\s*(.+)$/);
                if (m) return {op: m[1] === "=" ? "==" : m[1], value: unquote(m[2]).text};
                m = term.match(/^(-?[0-9.]+)\\s*\\.\\.\\s*(-?[0-9.]+)$/);
                if (m) return {op: "range", lo: m[1], hi: m[2]};
                var uq = unquote(term);
                if (uq.quoted) return {op: "==", value: uq.text};
                if (term.indexOf("*") !== -1 || term.indexOf("?") !== -1) {
                    var pattern = reEsc(term).replace(/\\\\\\*/g, ".*")
                                             .replace(/\\\\\\?/g, ".");
                    return {op: "like", text: term, pattern: pattern,
                            re: new RegExp("^" + pattern + "$", "i")};
                }
                return {op: "has", text: term};
            }

            function termMatches(node, text) {
                var op = node.op;
                if (op === "not") return !termMatches(node.term, text);
                if (op === "in") {
                    return node.values.some(function(v) { return eqMatch(v, text); });
                }
                if (op === "==") return eqMatch(node.value, text);
                if (op === "!=") return !eqMatch(node.value, text);
                if (op === "range") {
                    var n = parseFloat(text);
                    if (isNaN(n)) return false;
                    return n >= parseFloat(node.lo) && n <= parseFloat(node.hi);
                }
                if (op === "like") return node.re.test(text);
                if (op === "has") {
                    return text.toLowerCase().indexOf(node.text.toLowerCase()) !== -1;
                }
                var num = parseFloat(text), v = parseFloat(node.value);
                if (isNaN(num) || isNaN(v)) return false;
                if (op === ">") return num > v;
                if (op === ">=") return num >= v;
                if (op === "<") return num < v;
                return num <= v;
            }

            // A column's filter box can combine terms: "|" or "," separate
            // OR alternatives, and "&" joins AND terms within an
            // alternative, e.g. ">=5 & <20" or "idle, cruise". The
            // DataFrame.query keywords `and`/`or` (surrounded by spaces)
            // work as synonyms. Parsed into a list of alternatives, each a
            // list of AND-ed term nodes. Empty alternatives (a trailing
            // comma while typing) are dropped, so an all-empty filter
            // parses to [] and matches everything.
            function parseFilter(filter, label) {
                filter = filter.replace(/\\s+and\\s+/gi, " & ")
                               .replace(/\\s+or\\s+/gi, " | ");
                var groups = [];
                splitTop(filter, "|,").forEach(function(group) {
                    var terms = splitTop(group, "&").map(function(t) {
                        return parseTerm(t, label);
                    }).filter(Boolean);
                    if (terms.length) groups.push(terms);
                });
                return groups;
            }

            function matches(groups, text) {
                return !groups.length || groups.some(function(terms) {
                    return terms.every(function(node) { return termMatches(node, text); });
                });
            }

            var filterInputs = [];
            var filterBtns = [];
            function parsedFilters() {
                return filterInputs.map(function(inp, i) {
                    return parseFilter(inp.value, headers[i].getAttribute("data-uc-label"));
                });
            }
            function applyFilters() {
                var parsed = parsedFilters();
                view = order.filter(function(r) {
                    return parsed.every(function(groups, i) {
                        return matches(groups, DATA[r][i]);
                    });
                });
                redraw();
                filterInputs.forEach(function(inp, i) {
                    var active = inp.value.trim() !== "";
                    filterBtns[i].classList.toggle("uc-filter-active", active);
                    headers[i].classList.toggle("uc-filtered", active);
                    filterBtns[i].title = active
                        ? "Filtered: " + inp.value.trim() + " (click to edit, Esc to clear)"
                        : "Filter this column";
                });
            }

            headers.forEach(function(th, colIdx) {
                th.addEventListener("click", function() {
                    // Header text is selectable: when the click ends a text
                    // selection inside this header, the user was copying the
                    // column name, not asking for a sort.
                    var sel = window.getSelection();
                    if (sel && !sel.isCollapsed && th.contains(sel.anchorNode)) return;
                    var asc = !th.classList.contains("uc-sort-asc");
                    headers.forEach(function(h) {
                        h.classList.remove("uc-sort-asc", "uc-sort-desc");
                    });
                    th.classList.add(asc ? "uc-sort-asc" : "uc-sort-desc");
                    order.sort(function(a, b) {
                        var av = DATA[a][colIdx];
                        var bv = DATA[b][colIdx];
                        if (av === "-" && bv === "-") return 0;
                        if (av === "-") return 1;
                        if (bv === "-") return -1;
                        var an = parseFloat(av), bn = parseFloat(bv);
                        var cmp;
                        if (!isNaN(an) && !isNaN(bn)) {
                            cmp = an - bn;
                        } else {
                            cmp = av.localeCompare(bv, undefined, {numeric: true});
                        }
                        return asc ? cmp : -cmp;
                    });
                    applyFilters();
                });
            });

            // Filter row: one text input per column, inserted below the
            // headers. Built here (after the sort listeners are bound to the
            // static `headers` NodeList) so these cells never get sort
            // handlers. The row starts hidden; a small ⌕ toggle in each
            // header opens the filter box for just that column. Toggling a
            // box closed collapses it but KEEPS its filter applied — the
            // column stays clearly marked (accent ⌕ + accent underline on
            // the header, filter text in the ⌕ tooltip) so a collapsed
            // filter is never silently active. Esc clears and closes.
            var filterRow = document.createElement("tr");
            filterRow.className = "uc-filter-row";
            filterRow.style.display = "none";
            function closeFilter(i) {
                filterInputs[i].style.display = "none";
                if (filterInputs.every(function(inp) {
                    return inp.style.display === "none";
                })) {
                    filterRow.style.display = "none";
                }
            }
            headers.forEach(function(th, colIdx) {
                // Keep the pristine column label for the Copy payload, since
                // the toggle glyph below becomes part of th.textContent.
                th.setAttribute("data-uc-label", th.textContent.trim());

                var cell = document.createElement("th");
                var inp = document.createElement("input");
                inp.type = "text";
                inp.placeholder = "filter";
                inp.title = "Text matches as substring; wildcards: alt* (starts with), *ft (ends with), ? = any char; numeric: >10, >=10, <10, <=10, =10, 5..20. Combine: & (and), | or , (or). df.query style works too: power > 5 and power < 20, == \\"idle\\", != 3, in ['a', 'b'], not x";
                inp.style.display = "none";
                inp.addEventListener("input", applyFilters);
                inp.addEventListener("blur", function() {
                    if (inp.value.trim() === "") closeFilter(colIdx);
                });
                inp.addEventListener("keydown", function(e) {
                    if (e.key === "Escape") {
                        inp.value = "";
                        applyFilters();
                        closeFilter(colIdx);
                        inp.blur();
                    }
                });
                cell.appendChild(inp);
                filterRow.appendChild(cell);
                filterInputs.push(inp);

                var fbtn = document.createElement("span");
                fbtn.className = "uc-filter-btn";
                // Glyph comes from CSS ::before so the active state can swap
                // it (⌕ -> filled ●) without touching the DOM or the
                // header's copyable text.
                fbtn.title = "Filter this column";
                fbtn.addEventListener("click", function(e) {
                    e.stopPropagation();   // don't trigger the sort
                    if (inp.style.display === "none") {
                        filterRow.style.display = "";
                        inp.style.display = "";
                        inp.focus();
                    } else {
                        // Collapse only — the filter (if any) stays applied
                        // and the header stays marked.
                        closeFilter(colIdx);
                    }
                });
                th.appendChild(fbtn);
                filterBtns.push(fbtn);
            });
            table.querySelector("thead").appendChild(filterRow);
            restripe();
            draw(0);

            // max_rows: cap the visible height at the header plus the first
            // N body rows, measured after render so it follows the actual
            // font sizes and padding. Rows past N scroll inside the wrapper
            // (the header is sticky), drawing more as the scroll nears the
            // end; sort, filter and Copy cover the whole table either way.
            var maxRows = __MAX_ROWS__;
            var bodyRows = tbody.querySelectorAll("tr");
            if (maxRows > 0 && bodyRows.length > maxRows) {
                var wrap = container.querySelector(".uc-table-wrap");
                var cap = bodyRows[maxRows].getBoundingClientRect().top
                        - table.getBoundingClientRect().top;
                if (wrap && cap > 0) {
                    wrap.style.maxHeight = cap + "px";
                    wrap.style.overflowY = "auto";
                    wrap.classList.add("uc-scroll");
                    wrap.addEventListener("scroll", function() {
                        if (shown < view.length && wrap.scrollTop + wrap.clientHeight
                                > wrap.scrollHeight - 400) {
                            draw(CHUNK);
                        }
                    });
                }
            }

            // Copy button: puts the table on the clipboard as displayed —
            // current sort order, filtered-out rows skipped — as both TSV
            // (text/plain) and a clean HTML table
            // (text/html), so pasting into Excel/Sheets lands one value per
            // cell with the header row intact. Header text comes from
            // textContent, so the CSS-drawn sort arrows are never included.
            var btn = container.querySelector(".uc-copy-btn");
            if (btn) {
                btn.addEventListener("click", function() {
                    var data = [];
                    data.push(Array.prototype.map.call(headers, function(h) {
                        return h.getAttribute("data-uc-label") || h.textContent.trim();
                    }));
                    view.forEach(function(r) { data.push(DATA[r]); });
                    var tsv = data.map(function(r) { return r.join("\\t"); }).join("\\n");
                    var esc = function(s) {
                        return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
                    };
                    var htmlTable = "<table>" + data.map(function(r, i) {
                        var tag = i === 0 ? "th" : "td";
                        return "<tr>" + r.map(function(c) {
                            return "<" + tag + ">" + esc(c) + "</" + tag + ">";
                        }).join("") + "</tr>";
                    }).join("") + "</table>";
                    var done = function() {
                        btn.textContent = "Copied \\u2713";
                        btn.classList.add("uc-copied");
                        setTimeout(function() {
                            btn.textContent = "Copy";
                            btn.classList.remove("uc-copied");
                        }, 1500);
                    };
                    if (navigator.clipboard && window.ClipboardItem) {
                        navigator.clipboard.write([new ClipboardItem({
                            "text/plain": new Blob([tsv], {type: "text/plain"}),
                            "text/html": new Blob([htmlTable], {type: "text/html"})
                        })]).then(done, function() {
                            navigator.clipboard.writeText(tsv).then(done);
                        });
                    } else if (navigator.clipboard) {
                        navigator.clipboard.writeText(tsv).then(done);
                    }
                });
            }

            // Copy query button (table() only): every column's active
            // filter, collapsed ones included, written out as one pandas
            // DataFrame.query string from the same parsed nodes the rows
            // were filtered with. The cells are display text, so Python
            // passes what they can't tell us per column: `ref`, the name as
            // query spells it (backticked where needed), and the raw
            // column's `kind` -- "num", "bool", "str" (.str works as-is) or
            // "other" (dates, mixed objects: stringified first). The table
            // matches text case-insensitively, so text tests fold case
            // whenever the typed value has letters; numbers and codes stay
            // plain (`rpm == 2500`, `code == "001"`). JSON string syntax is
            // valid Python string-literal syntax, hence JSON.stringify.
            var QUERY_COLS = __QUERY_COLS__;
            var NUM_RE = /^[-+]?([0-9]+\\.?[0-9]*|\\.[0-9]+)(e[-+]?[0-9]+)?$/i;

            function cased(s) { return s.toLowerCase() !== s.toUpperCase(); }

            // A filter value as a Python number literal, or null. `loose`
            // reads it the way the table's numeric comparisons do
            // (parseFloat: "5kW" -> 5); otherwise it must be all number.
            function pyNum(s, loose) {
                var n = (loose || NUM_RE.test(s.trim())) ? parseFloat(s) : NaN;
                return isFinite(n) ? String(n) : null;
            }

            function eqLit(v, kind) {
                if (kind === "bool" && /^(true|false)$/i.test(v)) {
                    return v.toLowerCase() === "true" ? "True" : "False";
                }
                return (kind !== "str" && pyNum(v, false)) || JSON.stringify(v);
            }

            function strOf(col) {
                return col.ref + (col.kind === "str" ? ".str" : '.astype("str").str');
            }

            function termQuery(node, col) {
                var op = node.op, ref = col.ref;
                if (op === "not") return "not (" + termQuery(node.term, col) + ")";
                if (op === "in" || op === "==" || op === "!=") {
                    var vals = op === "in" ? node.values : [node.value];
                    var fold = col.kind === "str" && vals.some(cased);
                    var lits = vals.map(function(v) {
                        return fold ? JSON.stringify(v.toLowerCase()) : eqLit(v, col.kind);
                    });
                    var lhs = fold ? ref + ".str.lower()" : ref;
                    if (op !== "in") return lhs + " " + op + " " + lits[0];
                    return fold ? lhs + ".isin([" + lits.join(", ") + "])"
                                : lhs + " in [" + lits.join(", ") + "]";
                }
                if (op === "range") {
                    return (pyNum(node.lo, true) || JSON.stringify(node.lo)) + " <= " + ref +
                           " <= " + (pyNum(node.hi, true) || JSON.stringify(node.hi));
                }
                if (op === "like") {
                    return strOf(col) + ".fullmatch(" + JSON.stringify(node.pattern) +
                           (cased(node.text) ? ", case=False" : "") + ", na=False)";
                }
                if (op === "has") {
                    return strOf(col) + ".contains(" + JSON.stringify(node.text) +
                           (cased(node.text) ? ", case=False" : "") +
                           ", na=False, regex=False)";
                }
                var loose = col.kind === "num" || col.kind === "bool";
                return ref + " " + op + " " +
                       (pyNum(node.value, loose) || JSON.stringify(node.value));
            }

            // One column's filter. `nested` (other columns are filtered too)
            // wraps an OR in parentheses so the AND joining the columns can't
            // split it.
            function filterQuery(groups, col, nested) {
                // Plain substrings OR-ed together ("idle, cruise") read best
                // as a single regex alternation.
                if (groups.length > 1 && groups.every(function(terms) {
                    return terms.length === 1 && terms[0].op === "has";
                })) {
                    var texts = groups.map(function(terms) { return terms[0].text; });
                    return strOf(col) + ".contains(" +
                           JSON.stringify(texts.map(function(t) { return reEsc(t); }).join("|")) +
                           (texts.some(cased) ? ", case=False" : "") + ", na=False)";
                }
                var alts = groups.map(function(terms) {
                    var q = terms.map(function(node) {
                        return termQuery(node, col);
                    }).join(" and ");
                    return (groups.length > 1 && terms.length > 1) ? "(" + q + ")" : q;
                });
                var q = alts.join(" or ");
                return (nested && alts.length > 1) ? "(" + q + ")" : q;
            }

            var qbtn = container.querySelector(".uc-query-btn");
            if (qbtn && QUERY_COLS) {
                // Pin the width so the shorter flash messages don't shrink it.
                qbtn.style.minWidth = qbtn.offsetWidth + "px";
                var qflash = function(msg, ok) {
                    qbtn.textContent = msg;
                    qbtn.classList.toggle("uc-copied", ok);
                    setTimeout(function() {
                        qbtn.textContent = "Copy query";
                        qbtn.classList.remove("uc-copied");
                    }, 1500);
                };
                qbtn.addEventListener("click", function() {
                    var active = [];
                    parsedFilters().forEach(function(groups, i) {
                        if (groups.length) active.push({groups: groups, col: QUERY_COLS[i]});
                    });
                    if (!active.length) { qflash("No filter", false); return; }
                    var query = active.map(function(a) {
                        return filterQuery(a.groups, a.col, active.length > 1);
                    }).join(" and ");
                    // The async clipboard API is missing outside secure
                    // contexts (a notebook served over plain http), so fall
                    // back to a selected textarea + execCommand.
                    var legacy = function() {
                        var ta = document.createElement("textarea");
                        ta.value = query;
                        ta.style.position = "fixed";
                        ta.style.opacity = "0";
                        document.body.appendChild(ta);
                        ta.select();
                        var ok = false;
                        try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
                        document.body.removeChild(ta);
                        qflash(ok ? "Copied \\u2713" : "Copy failed", ok);
                    };
                    if (navigator.clipboard) {
                        navigator.clipboard.writeText(query).then(function() {
                            qflash("Copied \\u2713", true);
                        }, legacy);
                    } else {
                        legacy();
                    }
                });
            }
        })();
        </script>
        """.replace("__UID__", table_uid).replace("__MAX_ROWS__", str(max_rows or 0)) \
           .replace("__CHUNK__", str(chunk))
        # Last, and in one pass, so nothing inside a column name or a cell
        # gets taken for a placeholder; escaping '<' keeps a name like
        # '</script>' from closing the tag.
        data = {"__QUERY_COLS__": query_cols, "__REST_ROWS__": rest_rows}
        sort_script = re.sub(
            "__QUERY_COLS__|__REST_ROWS__",
            lambda m: json.dumps(data[m.group(0)]).replace("<", "\\u003c"),
            sort_script)
        more_bar = (f'<div class="uc-table-more">Showing {chunk:,} of '
                    f'{len(display_df):,} rows</div>' if rest_rows else '')

        query_btn = ("""
                    <button class="uc-query-btn" type="button"
                            title="Copy the column filters as a pandas DataFrame.query string (e.g. for uc.query)"
                            >Copy query</button>""" if query_cols else "")

        # All CSS is scoped under this render's #id so it can't restyle other
        # tables in the notebook (or be restyled by a later chart.table()
        # call). Zebra striping keys off tbody position, so it stays
        # alternating after any sort.
        styled_html = f"""
        <div id="{table_uid}" style="margin-top:8px; margin-bottom:8px; overflow-x:auto;">
            <div class="uc-table-holder">
                <div class="uc-table-toolbar">
                    <button class="uc-copy-btn" type="button"
                            title="Copy table to clipboard (paste into Excel)">Copy</button>{query_btn}
                </div>
                <div class="uc-table-wrap">
                    {html_table}
                </div>{more_bar}
            </div>
        </div>
        <style>
        #{table_uid} .uc-table-holder {{
            display: inline-block;
        }}
        #{table_uid} .uc-table-toolbar {{
            text-align: left;
            margin-bottom: 4px;
        }}
        #{table_uid} .uc-copy-btn,
        #{table_uid} .uc-query-btn {{
            background-color: {pal['th_bg']};
            color: {pal['text']};
            border: 1px solid {pal['wrap_border']};
            border-radius: 6px;
            padding: 2px 10px;
            font-size: 12px;
            min-width: 80px;
            cursor: pointer;
            user-select: none;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif;
        }}
        #{table_uid} .uc-query-btn {{ margin-left: 4px; }}
        #{table_uid} .uc-table-more {{
            margin-top: 6px;
            color: {pal['text']};
            opacity: 0.75;
            font-size: 12px;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif;
        }}
        #{table_uid} .uc-table-more button {{
            background-color: {pal['th_bg']};
            color: {pal['text']};
            border: 1px solid {pal['wrap_border']};
            border-radius: 6px;
            padding: 1px 10px;
            margin-left: 6px;
            font-size: 12px;
            cursor: pointer;
        }}
        #{table_uid} .uc-table-more button:hover {{ background-color: {pal['th_hover']}; }}
        #{table_uid} .uc-copy-btn:hover,
        #{table_uid} .uc-query-btn:hover {{ background-color: {pal['th_hover']}; }}
        #{table_uid} .uc-copy-btn.uc-copied,
        #{table_uid} .uc-query-btn.uc-copied {{
            color: {pal['copied']};
            border-color: {pal['copied']};
        }}
        #{table_uid} .uc-table-wrap {{
            display: inline-block;
            border: 1px solid {pal['wrap_border']};
            border-radius: 8px;
            overflow: hidden;
            box-shadow: {pal['shadow']};
        }}
        #{table_uid} table {{
            border-collapse: collapse;
            width: auto;
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif;
        }}
        #{table_uid} th {{
            background-color: {pal['th_bg']};
            color: {pal['text']};
            font-weight: 600;
            font-size: {header_size}px;
            padding: 4px 10px;
            text-align: center;
            border: none;
            border-bottom: 2px solid {pal['th_border']};
            border-right: 1px solid {pal['cell_border']};
            cursor: pointer;
            white-space: nowrap;
        }}
        #{table_uid} th:last-child {{ border-right: none; }}
        #{table_uid} th::after {{
            content: "⇅";
            display: inline-block;
            width: 1em;
            margin-left: 6px;
            font-size: 0.7em;
            opacity: 0.35;
        }}
        #{table_uid} th.uc-sort-asc::after {{ content: "▲"; opacity: 0.9; }}
        #{table_uid} th.uc-sort-desc::after {{ content: "▼"; opacity: 0.9; }}
        #{table_uid} th:hover {{ background-color: {pal['th_hover']}; }}
        #{table_uid} th.uc-sort-asc,
        #{table_uid} th.uc-sort-desc {{ background-color: {pal['th_sorted']}; }}
        #{table_uid} td {{
            color: {pal['text']};
            font-size: {cell_size}px;
            padding: 3px 10px;
            text-align: center;
            border: none;
            border-bottom: 1px solid {pal['cell_border']};
            border-right: 1px solid {pal['cell_border']};
        }}
        #{table_uid} td:last-child {{ border-right: none; }}
        #{table_uid} tbody tr:last-child td {{ border-bottom: none; }}
        #{table_uid} th .uc-filter-btn {{
            display: inline-block;
            width: 1.5em;
            text-align: center;
            margin-left: 4px;
            font-size: 0.75em;
            line-height: 1;
            opacity: 0.35;
            cursor: pointer;
            user-select: none;
        }}
        #{table_uid} th .uc-filter-btn::before {{ content: "⌕"; }}
        #{table_uid} th .uc-filter-btn:hover {{ opacity: 0.85; }}
        #{table_uid} th .uc-filter-btn.uc-filter-active {{
            color: {pal['accent']};
            opacity: 1;
        }}
        #{table_uid} th .uc-filter-btn.uc-filter-active::before {{
            content: "●";
            font-size: 1.6em;
            vertical-align: middle;
        }}
        #{table_uid} th.uc-filtered {{
            border-bottom: 2px solid {pal['accent']};
        }}
        #{table_uid} tr.uc-filter-row th {{
            padding: 3px 6px;
            cursor: default;
            background-color: {pal['row_even']};
        }}
        #{table_uid} tr.uc-filter-row th::after {{ content: none; }}
        #{table_uid} tr.uc-filter-row input {{
            width: 100%;
            min-width: 4em;
            box-sizing: border-box;
            font-size: 12px;
            font-weight: 400;
            padding: 2px 6px;
            border: 1px solid {pal['wrap_border']};
            border-radius: 4px;
            background-color: {pal['row_odd']};
            color: {pal['text']};
            font-family: inherit;
        }}
        #{table_uid} tr.uc-filter-row input::placeholder {{ opacity: 0.45; }}
        #{table_uid} tr.uc-filter-row input:focus {{
            outline: none;
            border-color: {pal['accent']};
        }}
        /* nth-child striping is the no-JS fallback; once the script runs,
           the uc-odd/uc-even classes (set over visible rows only) take over
           via these later, equal-specificity rules. */
        #{table_uid} tbody tr:nth-child(odd) td {{ background-color: {pal['row_odd']}; }}
        #{table_uid} tbody tr:nth-child(even) td {{ background-color: {pal['row_even']}; }}
        #{table_uid} tbody tr.uc-odd td {{ background-color: {pal['row_odd']}; }}
        #{table_uid} tbody tr.uc-even td {{ background-color: {pal['row_even']}; }}
        #{table_uid} tbody tr:hover td {{ background-color: {pal['row_hover']}; }}
        /* max_rows scroll mode: sticky header. Collapsed borders don't
           travel with a sticky header (rows bleed past its edges and the
           underline vanishes); cells only draw right/bottom borders, so
           separate borders with no spacing look the same. */
        #{table_uid} .uc-scroll table {{
            border-collapse: separate;
            border-spacing: 0;
        }}
        #{table_uid} .uc-scroll thead {{
            position: sticky;
            top: 0;
            z-index: 1;
        }}
        </style>
        {sort_script}
        """

        display(HTML(styled_html))

    @_uses_method_defaults
    def save_png(self, filename="plot.png", scale=3, width=None, height=None,
                 embed_session=False, parms=None):
        """
        Save the last generated plot to a PNG file.
        Requires the 'kaleido' package to be installed.

        The image always shows the whole legend: where the on-screen legend
        would scroll, the image is made taller instead (the plot area keeps its
        size). Passing ``height`` overrides that and can clip the legend again.

        By default the image is plain. With ``embed_session`` it also carries
        everything needed to remake the plot: the full plotting session
        (every set's rows, queries and formatting, the notebook-level
        formatting) plus the plotting call that produced the figure, stored
        as a PNG text chunk. Image viewers ignore it;
        ``uc.load_session('plot.png')`` (or
        ``UnichartNotebook.from_session('plot.png')``) reads it back and
        replots. :func:`read_png_session` shows what an image contains.

        Parameters
        ----------
        embed_session : False | 'all' | True
            ``False`` (default): plain image, no metadata. ``'all'``: embed
            every set's rows so the image is fully self-contained. ``True``:
            like ``save_session(data=True)`` — sets loaded from a file that still
            exists are stored as a file reference (smaller image, but
            replotting needs the file). Ignored when ``filename`` isn't a PNG.
        parms : str | list of str, optional
            With ``embed_session``, a whitelist of columns to embed, as in
            :meth:`save_session`: only
            these columns are stored for embedded sets (the plotted columns
            and any a set's query/hue/style needs are always kept), so a wide
            table doesn't bloat the image. Default: every column.
        """
        if self.last_fig is None:
            print("No plot to save. Please run .plot() first.")
            return

        try:
            self._suppress_mathjax()

            self._full_legend_figure(self.last_fig).write_image(
                filename, scale=scale, width=width, height=height)
            note = ''
            if embed_session:
                note = self._embed_png_session(filename, embed_session,
                                               dict(scale=scale, width=width, height=height),
                                               parms=parms)
            print(f"Plot saved to {filename}{note}")

        except ValueError as e:
            print(f"Error saving image (ensure 'kaleido' is installed): {e}")
        except Exception as e:
            print(f"Error saving image: {e}")

    save_png_defaults = _method_defaults_setter(save_png, "scale=2, embed_session='all'")

    def _embed_png_session(self, filename, data_mode, image_kwargs, parms=None):
        """Write the current session + last plot call into the PNG at
        ``filename`` (see :func:`png_embed_text`). Returns a note for the
        save message, empty if the file isn't a PNG."""
        with open(filename, 'rb') as fh:
            data = fh.read()
        if not data.startswith(_PNG_SIGNATURE):
            return ''
        session, stats = self._build_session(data_mode, Path(filename),
                                             plot_call=self._last_plot_call, parms=parms)
        session['image'] = {k: v for k, v in image_kwargs.items() if v is not None}
        text = json.dumps(session, separators=(',', ':'),
                          default=self._session_json_default)
        with open(filename, 'wb') as fh:
            fh.write(png_embed_text(data, _PNG_SESSION_KEYWORD, text))
        return (" (session embedded: " + self._session_summary(stats)
                + self._plot_call_note() + ")")

    def list_sets(self, search=None, output=None):
        """
        Display a table of the loaded datasets (styled HTML: sortable,
        filterable, copyable — same look as :meth:`table`).

        ``search`` doubles as a set selector: pass a dataset selector — an
        int, a ``slice``/``range``, range shorthand such as ``'1:4'`` or
        ``'0,3,7:'``, a :class:`Dataset`, ``'all'``, or a list of those — and
        only those sets are listed. Pass any *other* string and it is taken
        as a parameter search instead, listing the parameters matching it
        across all loaded sets (delegates to :meth:`list_parms`).

        The int/string split follows the rest of the library (see
        :meth:`_get_uset_slice`): titles are never selectors, and a bare
        numeric string stays a parameter name — so ``list_sets(2)`` shows set
        2 while ``list_sets('2')`` searches parameters for '2'.

        Parameters
        ----------
        search : int, str, slice, range, Dataset or list, optional
            A dataset selector narrows the table to those sets; any other
            string searches the parameters of all loaded sets instead (on
            that path ``output`` does not apply — :meth:`list_parms` returns
            its parameter names).
        output : {None, 'df', 'md', 'fig'}, optional
            What to return, following :meth:`table` and :meth:`summary`:

            - ``None`` (default): display the styled HTML table and return
              ``None``.
            - ``'df'``: return the listed sets as a :class:`pandas.DataFrame`
              with raw, unformatted values — ``Selected`` is a real ``bool``
              and the shape is split into integer ``Rows`` / ``Cols`` columns
              (the display path renders these as ``✓``/``✗`` and
              ``"rows x cols"``). Nothing is displayed.
            - ``'md'``: return a GitHub-flavored Markdown string.
            - ``'fig'``: return the styled Plotly ``go.Figure`` (a
              ``go.Table``), with dark-mode already applied.

        Examples
        --------
        Work with the set table as data, or narrow it to a few sets::

            df = chart.list_sets(output='df')
            df[df['Selected']]['Title'].tolist()

            chart.list_sets('0,3:5')        # sets 0, 3 and 4
            chart.list_sets(-1, output='df')
        """
        if output not in (None, 'df', 'md', 'fig'):
            print("output must be one of None, 'df', 'md' or 'fig'.")
            return

        # A selector narrows the sets listed; any other string means the
        # caller wants a parameter search (_var_targets draws the same line
        # the formatting setters do).
        title = "Loaded Datasets"
        if search is None:
            target_sets = list(self.sets)
        elif self._var_targets(search) is not None:
            return self.list_parms(set_number='all', search_string=search)
        else:
            target_sets = self._get_uset_slice(search)
            if target_sets and len(target_sets) < len(self.sets):
                # Name the sets actually listed, not the selector's spelling —
                # a list of Dataset objects would repr badly.
                title = ("Loaded Datasets: set"
                         f"{'' if len(target_sets) == 1 else 's'} "
                         f"{_compact_indices(ds.index for ds in target_sets)}")

        columns = ["Set", "Title", "Selected", "Rows", "Cols", "Query"]

        if not target_sets:
            if output is None:
                print("No datasets loaded." if not self.sets else
                      f"No datasets match selector {search!r}.")
                return
            empty = pd.DataFrame(columns=columns)
            empty = empty.astype({"Selected": bool, "Rows": int, "Cols": int})
            if output == 'df':
                return empty
            return self._list_sets_render(empty, output, title)

        rows = []
        for ds in target_sets:
            # Shape from cached row positions and own-column count — no
            # full-width materialization.
            rows.append([ds.index, ds.title, bool(ds.select),
                         len(ds._masked_positions()), len(ds._own_col_positions()),
                         ds.query])

        df = pd.DataFrame(rows, columns=columns)
        # Keep ``Query`` as plain objects so an unfiltered set stays ``None``
        # rather than being coerced to NaN by the string dtype.
        df["Query"] = pd.Series([r[-1] for r in rows], dtype=object)

        if output == 'df':
            return df

        return self._list_sets_render(df, output, title)

    def _list_sets_render(self, df, output, title="Loaded Datasets"):
        """
        Turn the raw frame built by :meth:`list_sets` into its display form
        (``✓``/``✗``, ``"rows x cols"``) and emit it per ``output``.
        """
        display_df = pd.DataFrame({
            "Set": df["Set"],
            "Title": df["Title"],
            "Selected": df["Selected"].map(lambda s: "✓" if s else "✗"),
            "Shape": [f"{r} x {c}" for r, c in zip(df["Rows"], df["Cols"])],
            "Query": df["Query"].map(str),
        })

        if output == 'md':
            try:
                return display_df.to_markdown(index=False)
            except ImportError:
                print("Markdown output requires the 'tabulate' package "
                      "(pip install tabulate).")
                return

        if output == 'fig':
            return self._build_table_figure(display_df, title=title)

        self._display_html_table(display_df, title=title)

    def list_parms(self, set_number=None, search_string=None, use_regex=False):
        """
        List the parameters (columns) available in the loaded datasets.

        With more than one dataset in scope, each parameter is annotated with
        the sets that actually own it ('in all sets' when every set in scope
        does), so a parameter calculated in only some sets is visible at a
        glance. Displays as the styled HTML table (sortable, filterable,
        copyable — same look as :meth:`table`); the filter boxes are handy
        for narrowing long parameter lists. Returns the parameter names, as
        before.

        A bare string as the first argument is taken as the search
        substring (set selectors are ints/'all'/Datasets, never names), so
        ``list_parms('egt')`` searches all sets in scope for 'egt'.
        """
        import fnmatch

        if (isinstance(set_number, str) and set_number != 'all'
                and search_string is None):
            set_number, search_string = None, set_number

        if set_number is None:
            target_sets = self.selected()
            if not target_sets:
                target_sets = self.sets
        else:
            target_sets = self._get_uset_slice(set_number)

        if not target_sets:
            print("No datasets available to list parameters from.")
            return []

        # ds.columns is the cheap ownership-aware view: no rows materialized,
        # and all-NaN phantom columns introduced by other sets are excluded.
        owners = {}
        for ds in target_sets:
            for col in ds.columns:
                owners.setdefault(col, []).append(ds.index)
        all_cols = set(owners)

        if search_string:
            try:
                if not use_regex:
                    if not any(c in search_string for c in ['*', '?', '[', ']']):
                        search_string = f"*{search_string}*"
                    pattern_str = fnmatch.translate(search_string)
                else:
                    pattern_str = search_string
                    
                pattern = re.compile(pattern_str, re.IGNORECASE)
                filtered_cols = [col for col in all_cols if pattern.search(str(col))]
                
            except re.error as e:
                print(f"Invalid search pattern '{search_string}': {e}")
                return []
        else:
            filtered_cols = list(all_cols)
            
        filtered_cols.sort(key=lambda x: str(x).lower())

        title = f"Found {len(filtered_cols)} parameters"
        if search_string:
            title += f" matching '{search_string}'"
        if set_number == 'all':
            title += " across all sets"
        elif set_number is not None:
            title += f" in set(s) {set_number}"
        else:
            title += " in active datasets"

        # The ownership column only earns its space when sets can differ.
        tags = {}
        if len(target_sets) > 1:
            n_scope = len(target_sets)
            tags = {c: ("in all sets" if len(owners[c]) == n_scope
                        else f"in set{'' if len(owners[c]) == 1 else 's'} "
                             f"{_compact_indices(owners[c])}")
                    for c in filtered_cols}

        rows = []
        for col in filtered_cols:
            desc = self.parm_description_dict.get(col, "No description available.")
            if tags:
                rows.append([str(col), tags[col], desc])
            else:
                rows.append([str(col), desc])

        columns = (["Parameter", "Sets", "Description"] if tags
                   else ["Parameter", "Description"])
        self._display_html_table(pd.DataFrame(rows, columns=columns), title=title)

        return filtered_cols

    @_uses_method_defaults
    def summary(self, cols=None, title=None, sig_figs=None, decimals=None,
                output=None, print_table=None):
        """
        Summarize the given columns across the currently selected datasets.

        Reports count / min / mean / max / std per dataset and column. Like
        :meth:`table`, this displays the styled HTML table by default and offers
        the same alternative output modes.

        Parameters
        ----------
        cols : str or list of str, optional
            Column(s) to summarize. Defaults to the columns from the last plot
            (``self.last_x`` + ``self.last_y``).
        title : str, optional
            Table title. Defaults to ``"Statistical Summary: <cols>"``.
        sig_figs : int, optional
            Round every statistic to this many significant figures for display,
            keeping ordinary decimal notation (no scientific notation). Affects
            the rendered HTML table, the Markdown output and the ``'fig'``
            table only; the ``output='df'`` DataFrame keeps its full-precision
            numeric values. Without it (or ``decimals``), each set's own
            ``sig_figs`` / ``decimals`` (see :meth:`sig_figs`,
            :meth:`decimals`) formats its rows, and a set carrying neither
            displays its statistics as ``.4g``. Mutually exclusive with
            ``decimals``.
        decimals : int, optional
            The fixed-decimal-places alternative to ``sig_figs``: round every
            statistic to this many places after the point, keeping trailing
            zeros in the rendered table. Affects display only, exactly as
            ``sig_figs`` does. Mutually exclusive with ``sig_figs``.
        output : {None, 'df', 'md', 'fig'}, optional
            What to return:

            - ``None`` (default): render and display the styled HTML table —
              sortable, filterable and copyable, exactly as :meth:`table` does
              (see that method for the full list of interactions). Returns
              ``None``.
            - ``'df'``: return the summary :class:`pandas.DataFrame` with full
              numeric precision.
            - ``'md'``: return a GitHub-flavored Markdown string.
            - ``'fig'``: return the styled Plotly ``go.Figure`` (a ``go.Table``),
              with ``sig_figs``/``decimals`` and dark-mode already applied.
              Useful for embedding the summary alongside other figures (e.g. in
              a dashboard panel) without triggering the HTML display side
              effect.
        print_table : bool, optional
            Backwards-compatible switch from the older signature, where
            ``summary()`` always returned the DataFrame and only displayed the
            table when asked. When given (and ``output`` is not), the
            DataFrame is still returned: ``True`` also displays the styled HTML
            table, ``False`` displays nothing. Prefer ``output=`` in new code.

        Examples
        --------
        Display statistics for the columns from the last plot::

            chart.summary()

        Summarize specific columns to 3 significant figures::

            chart.summary(cols=['speed', 'power'], sig_figs=3)

        Or to two decimal places::

            chart.summary(cols=['speed', 'power'], decimals=2)

        Get the numbers back instead of displaying them::

            df = chart.summary(cols='power', output='df')
        """
        if output is not None and output not in ('df', 'md', 'fig'):
            print(f"Unknown output mode '{output}'. Use None, 'df', 'md', or 'fig'.")
            return
        if sig_figs is not None and (not isinstance(sig_figs, int) or
                                     isinstance(sig_figs, bool) or sig_figs < 1):
            print("sig_figs must be a positive integer.")
            return
        if decimals is not None and (not isinstance(decimals, int) or
                                     isinstance(decimals, bool) or decimals < 0):
            print("decimals must be a non-negative integer.")
            return
        if sig_figs is not None and decimals is not None:
            print("Pass either sig_figs or decimals, not both.")
            return

        # ``output`` drives the new behavior; ``print_table`` keeps the old
        # "always return the DataFrame" contract alive when it is passed.
        if output is None:
            show = True if print_table is None else bool(print_table)
            return_df = print_table is not None
        else:
            show = False
            return_df = output == 'df'

        headers = ["Set", "Title", "Query", "Variable", "Count", "Min", "Mean", "Max", "Std"]
        empty = pd.DataFrame(columns=headers)

        if cols is None:
            y_part = self.last_y if isinstance(self.last_y, list) else [self.last_y] if self.last_y else []
            x_part = [self.last_x] if self.last_x else []
            target_cols = x_part + y_part
        else:
            target_cols = cols if isinstance(cols, list) else [cols]

        if not target_cols:
            if show:
                print("No columns specified and no previous plot variables defined.")
            return empty if return_df else None

        active_ds = self.selected()
        if not active_ds:
            if show:
                print("No datasets selected. Cannot generate summary.")
            return empty if return_df else None

        records = []
        for ds in active_ds:
            query_disp = str(ds.query) if ds.query else "-"
            ds_cols = ds.columns

            for col in target_cols:
                if col in ds_cols:
                    data = ds[col].dropna()

                    if data.empty:
                        records.append({
                            "Set": ds.index, "Title": ds.title, "Query": query_disp,
                            "Variable": col, "Count": 0,
                            "Min": np.nan, "Mean": np.nan, "Max": np.nan, "Std": np.nan,
                        })
                    elif pd.api.types.is_numeric_dtype(data):
                        records.append({
                            "Set": ds.index, "Title": ds.title, "Query": query_disp,
                            "Variable": col, "Count": len(data),
                            "Min": data.min(), "Mean": data.mean(),
                            "Max": data.max(), "Std": data.std(),
                        })
                    else:
                        records.append({
                            "Set": ds.index, "Title": ds.title, "Query": query_disp,
                            "Variable": col, "Count": len(data),
                            "Min": np.nan, "Mean": np.nan, "Max": np.nan, "Std": np.nan,
                        })

        df = pd.DataFrame(records, columns=headers)

        if df.empty:
            if show:
                print(f"None of the selected datasets contain the specified columns: {target_cols}")
            return df if return_df else None

        if output == 'df':
            return df

        # Build the rendered frame the same way :meth:`table` does: NaN becomes
        # '-', then sig_figs / decimals (or the default .4g) formats the
        # statistics.
        stat_cols = ["Min", "Mean", "Max", "Std"]
        final_df = df.copy()
        final_df["Count"] = final_df["Count"].astype(int)
        final_df = final_df.fillna('-')
        if sig_figs is not None:
            stat_fmt = lambda v, f: self._sig_fig_str(v, sig_figs)
        elif decimals is not None:
            stat_fmt = lambda v, f: self._decimals_str(v, decimals)
        else:
            # No explicit argument: each set's own sig_figs / decimals (see
            # :meth:`sig_figs`, :meth:`decimals`), falling back to .4g.
            stat_fmt = lambda v, f: (f(v) if f else
                                     (f"{v:.4g}" if isinstance(v, (float, np.floating)) else v))
        set_fmt = {ds.index: self._set_display_fmt(ds.sig_figs, ds.decimals)
                   for ds in self.sets}
        row_fmt = [set_fmt.get(i) for i in final_df["Set"]]
        for c in stat_cols:
            final_df[c] = [stat_fmt(v, f) for v, f in zip(final_df[c], row_fmt)]

        if output == 'md':
            try:
                return final_df.to_markdown(index=False)
            except ImportError:
                print("Markdown output requires the 'tabulate' package "
                      "(pip install tabulate).")
                return

        table_title = title or f"Statistical Summary: {', '.join(map(str, target_cols))}"

        if output == 'fig':
            # Only built on demand: unlike :meth:`table`, the display path must
            # not overwrite ``self.last_fig`` (which save_png and the dashboard
            # read back), since a summary is informational rather than a plot.
            return self._build_table_figure(final_df, title=table_title)

        if show:
            self._display_html_table(final_df, title=table_title)

        return df if return_df else None
        return df

    summary_defaults = _method_defaults_setter(summary, "sig_figs=3")

    # Method groupings for help(). A method left out of every list still shows,
    # under "Other" (help() fills that bucket by set-difference), so a newly
    # added method is never silently hidden; names here that no longer exist are
    # simply skipped.
    _HELP_CATEGORIES = [
        ("Loading & data",   ['load', 'register_reader', 'load_df',
                              'load_clipboard', 'combine_sets',
                              'combine', 'add_column', 'set_column',
                              'add_equations', 'clear_default_equations',
                              'save_session', 'load_session']),
        ("Selection",        ['select', 'selected', 'omit', 'query', 'restore',
                              'clear_data']),
        ("Plotting",         ['plot', 'plot_ymult', 'plot_marginal', 'plot_type',
                              'bar', 'box', 'contour', 'polar', 'histogram', 'line',
                              'highlight', 'legend_entry', 'save_png', 'dashboard']),
        ("Method defaults",  ['plot_defaults', 'plot_ymult_defaults',
                              'plot_marginal_defaults', 'bar_defaults',
                              'box_defaults', 'histogram_defaults',
                              'contour_defaults', 'polar_defaults', 'table_defaults',
                              'summary_defaults', 'save_png_defaults']),
        ("Styling & format", ['color', 'marker', 'markersize', 'marker_interval', 'alpha',
                              'alpha_marker', 'alpha_line', 'fill',
                              'linestyle', 'linewidth', 'edgewidth', 'hue',
                              'hue_palette', 'reg_order', 'copy_format',
                              'sig_figs', 'decimals',
                              'set_color_palette',
                              'var_format', 'clear_var_format', 'list_var_formats',
                              'set_display_parms', 'set_title', 'set_default_format',
                              'reset_format', 'set_font_sizes', 'get_font_sizes',
                              'toggle_darkmode', 'set_plot_style', 'scale', 'unit',
                              'set_plot_size', 'grid', 'watermark',
                              'set_static_images', 'set_copy_buttons']),
        ("Analysis & stats", ['delta', 'table', 'table_read', 'summary', 'reg_info',
                              'min', 'max', 'mean', 'median']),
        ("Info",             ['list_sets', 'list_parms', 'refresh_own_columns',
                              'help']),
    ]

    def _help_sig(self, name):
        """Signature of a public method with ``self`` dropped (rendered off the
        bound method), falling back gracefully when inspect can't build one."""
        try:
            return str(inspect.signature(getattr(self, name)))
        except (ValueError, TypeError):
            return "(...)"

    def _help_method_line(self, name, func):
        """Two-line overview entry: signature + first docstring line."""
        doc = inspect.getdoc(func)
        preview = doc.split('\n')[0] if doc else "No description available."
        # The preview is one docstring line, so its ``literals`` get the same
        # treatment as the full docstring in help('<name>').
        preview = _DOC_LITERAL_RE.sub(
            lambda m: _hc(m.group(0)[2:-2], 'lit'), preview)
        print(f"  • {_hc(name, 'name')}{_hc(self._help_sig(name), 'sig')}")
        print(f"      → {preview}")

    @staticmethod
    def _help_attr_line(name, val):
        s = str(val)
        if len(s) > 100:
            s = s[:100] + "..."
        return f"  • {_hc(name, 'name')}: {type(val).__name__} = {s}"

    def _help_topic(self, key):
        """Detailed help for a single method or a category (see :meth:`help`)."""
        cls = self.__class__
        func = getattr(cls, key, None)
        if callable(func) and not key.startswith('_'):
            print("=" * 70)
            print(f"📖 {_hc(key, 'name')}{_hc(self._help_sig(key), 'sig')}")
            print("=" * 70)
            print(_color_docstring(inspect.getdoc(func)
                                  or "No description available."))
            return
        for label, names in self._HELP_CATEGORIES:
            if key.lower() == label.lower():
                print("📂 " + _hc(label, 'head'))
                print("-" * 70)
                for n in names:
                    f = getattr(cls, n, None)
                    if f is not None:
                        self._help_method_line(n, f)
                return
        import difflib
        public = [n for n, _ in inspect.getmembers(cls, inspect.isfunction)
                  if not n.startswith('_')]
        close = difflib.get_close_matches(key, public, n=5)
        print(f"No method or category named {key!r}.")
        print("Did you mean: " + ", ".join(close) + " ?" if close
              else "Call uc.help() for the full list.")

    def help(self, topic=None):
        """Show a categorized overview of the notebook API, or detailed help
        for a single method or category.

        Parameters
        ----------
        topic : str | None
            ``None`` (default) prints the categorized method and attribute
            overview. A method name (e.g. ``'delta'``) prints that method's full
            signature and docstring; a category name (e.g. ``'Plotting'``) lists
            just that group. An unknown topic suggests the closest matches.

        Notes
        -----
        Headings, category labels, method names and signatures are colored with
        ANSI wherever that renders: a terminal, a Jupyter kernel, and the
        explorer's web terminal (which turns the codes into styled spans). A
        method's docstring is painted too — its section headings, parameter
        names and types, and its ``literals``, whose backticks the color
        replaces.
        Output that is piped or redirected stays plain. ``NO_COLOR=1`` turns it
        off; ``unichart._HELP_COLOR = True/False`` forces it either way.
        """
        if topic is not None:
            self._help_topic(str(topic).strip())
            return

        print("=" * 70)
        print(_hc("📚 UnichartNotebook HELP", 'head'))
        print("=" * 70)

        cls = self.__class__
        doc = inspect.getdoc(cls)
        if doc:
            print("\n" + _hc("📋 CLASS DESCRIPTION:", 'head'))
            print(_color_docstring(doc))

        # Methods, grouped. Anything not mapped falls into "Other" via
        # set-difference so nothing is ever hidden.
        public = {n: f for n, f in inspect.getmembers(cls, inspect.isfunction)
                  if not n.startswith('_')}
        print("\n" + _hc("🔍 PUBLIC METHODS  (call uc.help('name') for "
                          "full details):", 'head'))
        print("-" * 70)
        shown = set()
        for label, names in self._HELP_CATEGORIES:
            entries = [n for n in names if n in public]
            if not entries:
                continue
            print("\n" + _hc(label, 'label'))
            for n in entries:
                self._help_method_line(n, public[n])
                shown.add(n)
        leftover = sorted(set(public) - shown)
        if leftover:
            print("\n" + _hc("Other", 'label'))
            for n in leftover:
                self._help_method_line(n, public[n])

        # Attributes, split into user-facing config vs internal plot memory
        # (the volatile ``last_*`` cache). The rule is prefix-based rather than a
        # fixed list, so a new attribute defaults to Config and stays visible.
        print("\n" + _hc("🛠️  ATTRIBUTES:", 'head'))
        print("-" * 70)
        attrs = {a: v for a, v in self.__dict__.items() if not a.startswith('_')}
        # Settable properties (color_map, hspace, ...) are config too, but live
        # on the class rather than in __dict__. uset is only the old name of sets.
        for name, prop in inspect.getmembers(cls, lambda m: isinstance(m, property)):
            if prop.fset is not None and not name.startswith('_') and name != 'uset':
                attrs[name] = getattr(self, name)
        if not attrs:
            print("No public instance attributes found.")
        else:
            config = {a: v for a, v in attrs.items() if not a.startswith('last_')}
            state = {a: v for a, v in attrs.items() if a.startswith('last_')}
            if config:
                print("\n" + _hc("Config", 'label'))
                for name in sorted(config):
                    print(self._help_attr_line(name, config[name]))
            if state:
                print("\n" + _hc("State (last-plot memory)", 'label'))
                for name in sorted(state):
                    print(self._help_attr_line(name, state[name]))

        print("\n" + _hc("💡 QUICK START:", 'head'))
        print("-" * 70)
        print("1. Load data:       uc.load_df(df, title='MyData')")
        print("2. Select datasets: uc.select([0, 1])")
        print("3. Plot:            uc.plot(x='time', y='value')")
        print("4. Multi-Y plot:    uc.plot_ymult(x='time', y=['Temp', 'Pressure'])")
        print("5. Variable format: uc.var_format('Temp', linestyle='--')")
        print("6. Method details:  uc.help('delta')")

        print("\n" + "=" * 70)

    # ------------------------------------------------------------------
    # Interactive "GUI" Replacement
    # ------------------------------------------------------------------
    def _clear_last_fig(self):
        """Drop the previous figure's trace data to free memory before the next plot."""
        if self.last_fig is not None:
            self.last_fig.data = []
            self.last_fig.layout = {}
            self.last_fig = None

    def _line_label(self, line_spec, orientation):
        """Annotation kwargs for a reference line's label, or None if unlabeled.
        Falls back to the axes-tick font size so labels track the plot's scale."""
        return _line_label_annotation(line_spec, orientation,
                                      getattr(self, 'axes_tick_size', None))

    @staticmethod
    def _line_legend_kwargs():
        """Per-figure factory for the legend kwargs of a reference line's shape.

        A line with a ``legend`` name gets a legend entry on the first shape
        drawn for it. Pass ``repeated=True`` where the line is copied onto
        several subplots: the copies then share a ``legendgroup`` so clicking
        the entry toggles them all. A single shape gets no group, since any
        legendgroup switches Plotly to a grouped legend, which spaces out every
        ungrouped trace entry. Lines without a name get no kwargs."""
        seen = set()

        def legend_kw(line_spec, repeated=False):
            name = line_spec.get('legend')
            if not name:
                return {}
            key = id(line_spec)
            # legendrank past the trace default (1000) keeps the line entries
            # after the data entries; grouped legends otherwise interleave them.
            kw = dict(name=name, showlegend=key not in seen,
                      legendrank=_LINE_LEGEND_RANK)
            seen.add(key)
            if repeated:
                kw['legendgroup'] = f'{_LINE_LEGEND_GROUP}{key}'
            return kw

        return legend_kw

    @staticmethod
    def _decoration_axis_params(fig, x_list, y_list, mode, plot_items, item_refs):
        """``{axis layout key: parameter}`` for a figure, from the arguments
        :meth:`_apply_decorations` gets.

        'vars' with ``plot_items``: each item names its panel's ``(x, y)``
        (None for an axis showing no parameter). 'global' (``by='dataset_x'``):
        one y axis per variable, in order; the x axis holds the datasets.
        Otherwise ('sets'): every panel shows the same pair, so a lone x or y
        parameter is on every x or y axis; several sharing one axis map to
        none of them."""
        params = {}
        if mode == 'vars' and plot_items:
            for idx, (xi, yi) in enumerate(plot_items):
                xref, yref = item_refs(idx)
                if xi is not None:
                    params[_ref_axis_key(xref)] = xi
                if yi is not None:
                    params[_ref_axis_key(yref)] = yi
        elif mode == 'global':
            for idx, yi in enumerate(y_list):
                params['yaxis' if idx == 0 else f'yaxis{idx + 1}'] = yi
        else:
            for letter, names in (('x', x_list), ('y', y_list)):
                if len(names) == 1:
                    for key in _layout_axis_keys(fig, letter):
                        params[key] = names[0]
        return params

    @staticmethod
    def _shared_axis_params(fig, x_list, y_list):
        """``{axis layout key: [parameters]}`` for a by='sets' figure, whose
        panels all show the same parameters. With secondary y axes, the first
        y is on the primary ones and the rest on the secondary."""
        shared = {}
        if x_list:
            shared.update(dict.fromkeys(_layout_axis_keys(fig, 'x'), x_list))
        if y_list:
            keys = _layout_axis_keys(fig, 'y')
            second = {k for k in keys if fig.layout[k].overlaying}
            for k in keys:
                shared[k] = (y_list[1:] if k in second
                             else y_list[:1] if second else y_list)
        return shared

    def _apply_decorations(self, fig, x_vars, y_vars, mode, calc_ncols, plot_items=None,
                           highlight_layer='below', refs=None, category=None):
        """
        Apply stored lines and highlights to a figure.

        ``refs`` optionally gives each ``plot_items`` entry its own
        ``(xref, yref)`` pair, for figures whose panels don't sit on a regular
        ``calc_ncols`` grid (``plot_marginal``'s main panel plus its two
        marginals). Without it, an item's position is computed from its index.

        ``category`` lists the x parameter of a by='sets' bar or box plot,
        which takes no decorations but can carry a :meth:`unit`.

        ``highlight_layer`` controls whether highlight rectangles are drawn below
        or above the traces. It defaults to ``'below'`` so data marks stay on top
        (correct for scatter/line/bar/box/histogram). Contour plots pass
        ``'above'`` because their opaque filled field would otherwise hide a
        highlight; the highlight's ``alpha`` keeps the contours visible through it.
        """
        x_list = x_vars if isinstance(x_vars, list) else ([x_vars] if x_vars else [])
        y_list = y_vars if isinstance(y_vars, list) else ([y_vars] if y_vars else [])

        def _item_refs(idx):
            if refs is not None:
                return refs[idx]
            r, c = (idx // calc_ncols) + 1, (idx % calc_ncols) + 1
            return _subplot_refs(r, c, calc_ncols)

        # Every Cartesian plot method comes through here with the same
        # parameter -> panel resolution the decorations need, so the figure's
        # axis -> parameter map (for freeze_scales) is recorded here too.
        setattr(fig, _AXIS_PARAMS_ATTR,
                self._decoration_axis_params(fig, x_list, y_list, mode,
                                             plot_items, _item_refs))
        if mode == 'sets':
            setattr(fig, _AXIS_SHARED_ATTR,
                    self._shared_axis_params(fig, category or x_list, y_list))

        legend_kw = self._line_legend_kwargs()

        def _add_spanning_line(add, l, orientation, **pos):
            # add_vline/add_hline copy one set of kwargs onto every subplot, so
            # on a grid each copy would get its own legend entry. Group the
            # copies afterward and keep the entry on the first one only.
            n0 = len(fig.layout.shapes)
            kw = legend_kw(l)
            add(**pos, line_dash=l['dash'] or 'solid', line_color=l['color'],
                **_prefix_annotation(self._line_label(l, orientation)), **kw)
            copies = fig.layout.shapes[n0:]
            if kw and len(copies) > 1:
                group = legend_kw(l, repeated=True)['legendgroup']
                for i, shape in enumerate(copies):
                    shape.legendgroup = group
                    if i:
                        shape.showlegend = False

        for col_name, col_lines in self.lines.items():
            if col_name in x_list:
                if mode == 'vars' and plot_items:
                    for idx, (xi, yi) in enumerate(plot_items):
                        if xi == col_name:
                            xref, yref = _item_refs(idx)
                            for l in col_lines:
                                fig.add_shape(
                                    type='line', x0=l['level'], x1=l['level'], y0=0, y1=1,
                                    xref=xref, yref=f'{yref} domain',
                                    line=dict(color=l['color'], dash=l['dash'] or 'solid'),
                                    **legend_kw(l, repeated=True)
                                )
                                ann = self._line_label(l, 'vertical')
                                if ann:
                                    fig.add_annotation(xref=xref, yref=f'{yref} domain', **ann)
                else:
                    for l in col_lines:
                        _add_spanning_line(fig.add_vline, l, 'vertical', x=l['level'])

            if col_name in y_list:
                if mode == 'vars' and plot_items:
                    for idx, (xi, yi) in enumerate(plot_items):
                        if yi == col_name:
                            xref, yref = _item_refs(idx)
                            for l in col_lines:
                                fig.add_shape(
                                    type='line', x0=0, x1=1, y0=l['level'], y1=l['level'],
                                    xref=f'{xref} domain', yref=yref,
                                    line=dict(color=l['color'], dash=l['dash'] or 'solid'),
                                    **legend_kw(l, repeated=True)
                                )
                                ann = self._line_label(l, 'horizontal')
                                if ann:
                                    fig.add_annotation(xref=f'{xref} domain', yref=yref, **ann)
                else:
                    for l in col_lines:
                        _add_spanning_line(fig.add_hline, l, 'horizontal', y=l['level'])

        for col_name, hls in self.highlights.items():
            if col_name in x_list:
                if mode == 'vars' and plot_items:
                    for idx, (xi, yi) in enumerate(plot_items):
                        if xi == col_name:
                            xref, yref = _item_refs(idx)
                            for h in hls:
                                fig.add_shape(
                                    type='rect', x0=h['range'][0], x1=h['range'][1], y0=0, y1=1,
                                    xref=xref, yref=f'{yref} domain',
                                    fillcolor=h['color'], opacity=h['alpha'], layer=highlight_layer, line_width=0
                                )
                else:
                    for h in hls:
                        fig.add_vrect(x0=h['range'][0], x1=h['range'][1], fillcolor=h['color'],
                                      opacity=h['alpha'], layer=highlight_layer, line_width=0)

            if col_name in y_list:
                if mode == 'vars' and plot_items:
                    for idx, (xi, yi) in enumerate(plot_items):
                        if yi == col_name:
                            xref, yref = _item_refs(idx)
                            for h in hls:
                                fig.add_shape(
                                    type='rect', x0=0, x1=1, y0=h['range'][0], y1=h['range'][1],
                                    xref=f'{xref} domain', yref=yref,
                                    fillcolor=h['color'], opacity=h['alpha'], layer=highlight_layer, line_width=0
                                )
                else:
                    for h in hls:
                        fig.add_hrect(y0=h['range'][0], y1=h['range'][1], fillcolor=h['color'],
                                      opacity=h['alpha'], layer=highlight_layer, line_width=0)

        return fig

    def _apply_polar_decorations(self, fig, cells, highlight_layer='below'):
        """Draw the stored :meth:`line` and :meth:`highlight` decorations on a
        polar figure, as :meth:`_apply_decorations` does on a Cartesian one.

        Plotly shapes can't sit on polar axes, so each is a trace on the
        subplots whose angle (``x``) or radius (``y``) column it names: a line
        on the radius column is a circle, one on the angle column a spoke from
        the center to the rim; a highlight on the radius column is a ring, one
        on the angle column a wedge. ``cells`` gives each subplot's
        ``(angle column, radius column)``.

        A spoke or wedge has to end on the rim, so a subplot that gets one
        also gets an explicit radial range (unless ``scale()`` set one) at
        about what Plotly's autorange gives: the furthest radius drawn, a touch
        further when markers show. Highlights go under the data (``'below'``)
        or over an opaque contour fill (``'above'``). A line's ``label`` sits
        at its far end, or ``label_position``'s fraction along it, and
        ``legend=`` gives it an entry, as on a Cartesian plot."""
        if fig is None or not (self.lines or self.highlights):
            return fig
        thetaunit = fig.layout[_polar_subplot_key(0)].angularaxis.thetaunit or 'degrees'
        to_deg = np.degrees if thetaunit == 'radians' else (lambda a: a)
        legend_kw = self._line_legend_kwargs()
        turn = np.linspace(0.0, 360.0, 361)
        under = []

        def add(trace, key, below=False):
            fig.add_trace(trace.update(subplot=key))
            if below:
                under.append(len(fig.data) - 1)

        def screen(key, theta):
            """Screen angle (counterclockwise from 3 o'clock) of data angle
            ``theta`` in degrees, after the subplot's rotation and direction."""
            axis = fig.layout[key].angularaxis
            clockwise = axis.direction == 'clockwise'
            start = axis.rotation if axis.rotation is not None else (90 if clockwise else 0)
            return start - theta if clockwise else start + theta

        def add_label(l, key, theta, r, toward):
            """``l``'s label at (theta, r), set off its point toward the screen
            direction ``toward``."""
            text = l.get('label')
            if not text:
                return
            size = l.get('label_size') or getattr(self, 'axes_tick_size', None)
            color = l.get('label_color') or l.get('color')
            add(go.Scatterpolar(theta=[theta], r=[r], thetaunit='degrees', mode='text',
                                text=[str(text)], textposition=_polar_text_position(toward),
                                hoverinfo='skip', showlegend=False,
                                textfont={k: v for k, v in (('size', size), ('color', color))
                                          if v is not None}), key)

        for cell, (t_col, r_col) in enumerate(cells):
            key = _polar_subplot_key(cell)
            spokes = self.lines.get(t_col, [])
            circles = self.lines.get(r_col, [])
            wedges = self.highlights.get(t_col, [])
            rings = self.highlights.get(r_col, [])
            if not (spokes or circles or wedges or rings):
                continue
            t_lim = self.axis_limits.get(t_col)
            sweep = (to_deg(np.array(sorted(float(v) for v in t_lim))) if t_lim
                     else np.array([0.0, 360.0]))
            if spokes or wedges:
                r_lo, r_hi = self._polar_rim(fig, key, r_col, circles, rings)

            for h in rings:
                r0, r1 = sorted(float(v) for v in h['range'])
                theta = np.r_[turn, np.nan, turn[::-1]] if r0 > 0 else turn
                radius = (np.r_[np.full(361, r1), np.nan, np.full(361, r0)] if r0 > 0
                          else np.full(361, r1))
                add(go.Scatterpolar(theta=theta, r=radius, thetaunit='degrees',
                                    mode='none', fill='toself', fillcolor=h['color'],
                                    opacity=h['alpha'], hoverinfo='skip',
                                    showlegend=False), key, highlight_layer == 'below')
            for h in wedges:
                a0, a1 = to_deg(np.array(sorted(float(v) for v in h['range'])))
                arc = np.linspace(a0, a1, max(2, int(abs(a1 - a0)) + 1))
                add(go.Scatterpolar(theta=np.r_[a0, arc, a1],
                                    r=np.r_[r_lo, np.full(len(arc), r_hi), r_lo],
                                    thetaunit='degrees', mode='none', fill='toself',
                                    fillcolor=h['color'], opacity=h['alpha'],
                                    hoverinfo='skip', showlegend=False),
                        key, highlight_layer == 'below')
            for l in circles:
                add(go.Scatterpolar(theta=turn, r=np.full(361, float(l['level'])),
                                    thetaunit='degrees', mode='lines',
                                    line=dict(color=l['color'], dash=l['dash'] or 'solid', width=2),
                                    hoverinfo='skip',
                                    **{'showlegend': False, **legend_kw(l, repeated=True)}), key)
                # A circle reads as a horizontal line: 'top' (the default)
                # puts the label outside it, 'bottom' inside.
                along, side = _parse_line_label_position(l.get('label_position'), 'horizontal')
                at = sweep[0] + along * (sweep[1] - sweep[0])
                add_label(l, key, at, float(l['level']),
                          screen(key, at) + (0 if side == 'top' else 180))
            for l in spokes:
                level = float(to_deg(float(l['level'])))
                add(go.Scatterpolar(theta=[level, level], r=[r_lo, r_hi],
                                    thetaunit='degrees', mode='lines',
                                    line=dict(color=l['color'], dash=l['dash'] or 'solid', width=2),
                                    hoverinfo='skip',
                                    **{'showlegend': False, **legend_kw(l, repeated=True)}), key)
                # A spoke reads as a vertical line: the label sits beside it
                # ('right', the default, is clockwise of it looking out), and
                # at either end is turned in along it, so it stays on the disc.
                along, side = _parse_line_label_position(l.get('label_position'), 'vertical')
                off = 135 if along > 0.9 else 45 if along < 0.1 else 90
                add_label(l, key, level, r_lo + along * (r_hi - r_lo),
                          screen(key, level) + (-off if side == 'right' else off))

        if under:
            # Under the data: first in the draw order.
            first = set(under)
            order = under + [i for i in range(len(fig.data)) if i not in first]
            fig.data = tuple(fig.data[i] for i in order)
        return fig

    def _polar_rim(self, fig, key, r_col, circles, rings):
        """``(r_lo, r_hi)`` radial range of the polar subplot ``key``, made
        explicit so spokes and wedges can be drawn to its rim: ``scale()``'s
        limits for the radius column, else from the center out to the
        furthest radius drawn (circles and rings included), 3% further when
        markers show, about where Plotly's autorange puts the rim."""
        lim = self.axis_limits.get(r_col)
        if lim:
            return float(lim[0]), float(lim[1])
        far, markers = 0.0, False
        for tr in fig.data:
            if (getattr(tr, 'subplot', None) or 'polar') != key or tr.r is None:
                continue
            r = np.abs(np.asarray(tr.r, dtype=float))
            if np.isfinite(r).any():
                far = max(far, float(np.nanmax(r)))
                if 'markers' in (tr.mode or '') and tr.marker.opacity != 0:
                    markers = True
        far = max([far] + [abs(float(l['level'])) for l in circles]
                  + [abs(float(v)) for h in rings for v in h['range']])
        r_hi = (far * (1.03 if markers else 1.0)) or 1.0
        fig.layout[key].radialaxis.range = [0.0, r_hi]
        return 0.0, r_hi

# ======================================================================
# new_uc — one-call notebook factory
# ======================================================================

class _Auto:
    """Sentinel for a ``new_uc`` knob left alone: the value is decided by the
    plot style (``markersize``, ``hue_palette``, ``color_map``, ``marker_map``)
    or differs per plot method (``alpha``, ``barmode``), so there is no single
    literal that could sit in the signature without being wrong somewhere.
    Renders as ``auto`` in ``help(new_uc)``."""
    __slots__ = ()
    def __repr__(self):
        return 'auto'


AUTO = _Auto()


def new_uc(
    # ---- overall look ------------------------------------------------
    plot_style='matplotlib',
    darkmode=False,
    color_map=AUTO,
    marker_map=AUTO,
    # ---- per-dataset styles (applied to datasets as they load) -------
    # Sourced from _DATASET_FORMAT_DEFAULTS rather than retyped, so these can
    # never drift out of sync with the constructor. Signature defaults are
    # evaluated at def time, so help(new_uc) still shows the literal values.
    marker='map',                                      # _MARKER_BY_INDEX, as the API spells it
    markersize=AUTO,
    linestyle=_DATASET_FORMAT_DEFAULTS['linestyle'],
    linewidth=_DATASET_FORMAT_DEFAULTS['linewidth'],
    edgewidth=_DATASET_FORMAT_DEFAULTS['edgewidth'],
    edge_color=_DATASET_FORMAT_DEFAULTS['edge_color'],
    alpha=AUTO,
    alpha_marker=_DATASET_FORMAT_DEFAULTS['alpha_marker'],
    alpha_line=_DATASET_FORMAT_DEFAULTS['alpha_line'],
    marker_interval=_DATASET_FORMAT_DEFAULTS['marker_interval'],
    fill=_DATASET_FORMAT_DEFAULTS['fill'],
    hue_palette=AUTO,
    sig_figs=_DATASET_FORMAT_DEFAULTS['sig_figs'],
    decimals=_DATASET_FORMAT_DEFAULTS['decimals'],
    # ---- figure / per-call plot defaults -----------------------------
    figsize=(12, 8),
    legend='above',
    suppress_legends=False,
    legend_scroll=True,
    ncols=None,
    nrows=None,
    hspace=None,
    vspace=None,
    title_gap=None,
    legend_gap=None,
    barmode=AUTO,
    agg='mean',
    histfunc='sum',
    histnorm='',
    boxmode='group',
    points='outliers',
    # ---- fonts, decorations, plot area -------------------------------
    font_sizes=None,
    suptitle=None,
    footer=None,
    plot_size=None,
    plot_size_per_subplot=True,
    # ---- output ------------------------------------------------------
    static_images=False,
    static_scale=2,
    copy_buttons=True,
    # ---- data --------------------------------------------------------
    data=None,
    **load_kwargs,
):
    """Return a configured :class:`UnichartNotebook` in one call.

    Every keyword is a *preset*: its default is unichart's current built-in, so
    ``new_uc()`` is equivalent to ``UnichartNotebook()`` and the signature
    doubles as the list of what those built-ins are. Override any of them to
    start a notebook already styled the way you want, instead of following the
    constructor with a run of ``set_*`` calls::

        uc = new_uc()                                  # today's defaults
        uc = new_uc(plot_style='plotly', darkmode=True) # dark plotly look
        uc = new_uc(markersize=5, linewidth=1, figsize=(10, 6), legend='right')
        uc = new_uc(data=df, set_name_column='ENGINE')  # styled, then loaded

    Settings are applied in dependency order — style first (it installs its own
    palette and format defaults), then palettes, then the format and per-call
    defaults, and ``data`` last, so loaded datasets pick up the finished look.

    Parameters
    ----------
    plot_style : 'matplotlib' | 'plotly'
        Overall look. Installs the style's ``color_map``, its ``markersize`` /
        ``hue_palette``, and its font-size fallbacks — which is why those knobs
        default to ``auto`` rather than a literal.
    darkmode : bool
        Dark or light variant of the style.
    color_map, marker_map : list
        Per-index color / marker sequences. ``auto`` keeps the style's own
        (matplotlib: the mpl color cycle; plotly: ``px.colors.qualitative.Plotly``).
    marker, markersize, linestyle, linewidth, edgewidth, edge_color, alpha,
    alpha_marker, alpha_line, marker_interval, fill, hue_palette
        Per-dataset styles, exactly as :meth:`UnichartNotebook.set_default_format`
        takes them. ``markersize`` and ``hue_palette`` are style-owned
        (matplotlib: 8.3 / 'Viridis'; plotly: 10 / 'Jet'). ``alpha`` is ``auto``
        because it is double-booked: it sets the per-dataset opacity (built-in 1)
        *and* the histogram / marginal-strip opacity (built-in 0.7), so passing a
        value changes both.
    figsize, legend, suppress_legends, legend_scroll, ncols, nrows, hspace,
    vspace, title_gap, legend_gap, barmode, agg, histfunc, histnorm, boxmode, points
        Figure and per-call plot defaults, as in ``set_default_format``. An
        explicit argument to a plot method still wins over any of them.
        ``barmode`` is ``auto`` because its built-in differs per method
        (``bar`` 'group', ``histogram`` 'overlay'); setting it pins both.
    font_sizes : dict, optional
        Forwarded to :meth:`UnichartNotebook.set_font_sizes`, e.g.
        ``{'all': 16, 'suptitle': 24}``. ``None`` keeps the style's fallbacks.
    suptitle, footer : str, optional
        Standing figure title / footnote (the ``suptitle`` and ``footer``
        attributes), used whenever a plot call doesn't pass its own.
    plot_size : (width, height), optional
        Pin the plot area, in inches, via :meth:`set_plot_size`. Either element
        may be ``None`` to leave that dimension free. Distinct from ``figsize``,
        which sizes the whole figure.
    plot_size_per_subplot : bool
        Whether ``plot_size`` sizes one panel (default) or the whole grid.
    static_images : bool
        Render plots as flat PNGs instead of interactive figures (needs kaleido).
    static_scale : float
        Resolution multiplier for those PNGs.
    copy_buttons : bool
        Show the copy-to-clipboard button on interactive plots.
    data : DataFrame, optional
        Loaded with ``uc.load_df(data, **load_kwargs)`` *after* everything above,
        so the datasets are styled by the presets.
    **load_kwargs
        Remaining keywords go to ``load_df`` (``set_name_column=``,
        ``set_idx_column=``, ...). Passing any without ``data`` is an error,
        which is also how a misspelled preset name gets caught.

    Returns
    -------
    UnichartNotebook

    See Also
    --------
    uc_defaults : the same presets as a plain dict.
    UnichartNotebook.set_default_format : change these on an existing notebook.
    """
    if load_kwargs and data is None:
        raise TypeError(
            f"new_uc() got unexpected keyword argument(s) {sorted(load_kwargs)}. "
            f"Load arguments are only accepted alongside data=; for a preset, "
            f"check the spelling against uc_defaults().")

    uc = UnichartNotebook()

    # Style first: _apply_style_defaults overwrites color_map and the
    # style-owned default_format entries, so anything set before it is lost.
    if plot_style != uc.plot_style:
        uc.set_plot_style(plot_style)
    if bool(darkmode) != uc.darkmode:
        uc.toggle_darkmode(bool(darkmode))

    if color_map is not AUTO:
        uc.color_map = list(color_map)
    if marker_map is not AUTO:
        uc.marker_map = list(marker_map)

    # One set_default_format call so a bad value fails before anything else is
    # touched. AUTO knobs are dropped; the rest pass None through harmlessly
    # (set_default_format reads None as "leave unchanged", and for these that
    # is also the built-in).
    fmt = {
        'marker': marker, 'markersize': markersize, 'linestyle': linestyle,
        'linewidth': linewidth, 'edgewidth': edgewidth, 'edge_color': edge_color,
        'alpha': alpha, 'alpha_marker': alpha_marker, 'alpha_line': alpha_line,
        'marker_interval': marker_interval, 'fill': fill, 'hue_palette': hue_palette,
        'sig_figs': sig_figs, 'decimals': decimals,
        'figsize': figsize, 'legend': legend, 'suppress_legends': suppress_legends,
        'legend_scroll': legend_scroll, 'ncols': ncols, 'nrows': nrows,
        'hspace': hspace, 'vspace': vspace, 'title_gap': title_gap,
        'legend_gap': legend_gap, 'barmode': barmode, 'agg': agg,
        'histfunc': histfunc, 'histnorm': histnorm, 'boxmode': boxmode,
        'points': points,
    }
    uc.set_default_format(**{k: v for k, v in fmt.items() if v is not AUTO})

    if font_sizes:
        uc.set_font_sizes(**font_sizes)
    if suptitle is not None:
        uc.suptitle = suptitle
    if footer is not None:
        uc.footer = footer
    if plot_size is not None:
        if not isinstance(plot_size, (tuple, list)) or len(plot_size) != 2:
            raise ValueError("plot_size must be a (width, height) tuple in "
                             f"inches, got {plot_size!r}")
        uc.set_plot_size(plot_size[0], plot_size[1],
                         per_subplot=plot_size_per_subplot)

    if bool(static_images) != uc.static_images or static_scale != uc.static_scale:
        uc.set_static_images(static_images, scale=static_scale)
    if bool(copy_buttons) != uc.copy_buttons:
        uc.set_copy_buttons(copy_buttons)

    if data is not None:
        uc.load_df(data, **load_kwargs)
    return uc


def uc_defaults():
    """Return ``new_uc``'s presets — every setting and the built-in it defaults
    to — as a plain dict. The values are read off the signature, so this is the
    same list ``new_uc()`` applies, with ``auto`` for the style-dependent ones.

    Handy for seeing what unichart's current defaults are, and for building a
    named preset on top of them::

        report = {**uc_defaults(), 'figsize': (10, 6), 'markersize': 5}
        report.pop('data')
        uc = new_uc(**report)
    """
    return {name: p.default
            for name, p in inspect.signature(new_uc).parameters.items()
            if p.kind is not inspect.Parameter.VAR_KEYWORD}
