# unichart

A stateful, multi-dataset plotting and dashboard toolkit for Jupyter notebooks,
built on [Plotly](https://plotly.com/python/).

`unichart` is designed for the common real-world workflow of comparing **many
datasets** (test runs, simulation cases, measurement series) that share the same
schema. Instead of hand-assembling Plotly traces, you load your data once,
choose what to show, and get publication-ready interactive figures with a short,
memory-ful API. A companion module, `unichart.dashboard`, wires those same
figures into interactive Dash boards or self-contained HTML files.

- **`unichart`** — the `UnichartNotebook` plotting environment (core).
- **`unichart.dashboard`** — Dash dashboards built from notebook panels.
- **`unichart.terminal`** — the `explore()` GUI: a sidebar, a chart pane and a
  Python terminal for plotting on the fly.
- **`unichart.cli`** — the `unichart` command: open that GUI on a data file
  straight from a terminal.

See every plot type, with the code that made it, in the
**[example gallery](https://cunon.github.io/unichart/)**.

---

## Installation

```bash
pip install unichart
```

Optional extras:

```bash
# Trend lines / regressions (LOWESS smoothing via statsmodels)
pip install "unichart[trend]"

# High-resolution PNG export (kaleido)
pip install "unichart[png]"

# Everything
pip install "unichart[all]"
```

The `unichart` command comes with the package:

```bash
unichart runs.csv
```

For the latest development version, install from GitHub:

```bash
pip install "unichart[all] @ git+https://github.com/Cunon/unichart.git"
```

### Requirements

- Python >= 3.10
- `pandas`, `numpy`, `plotly`, `scipy`, `ipywidgets`, `ipython` and `dash` (installed automatically)
- Optional: `statsmodels` for trend lines, `kaleido` for static-image / PNG export.
  The `png` extra installs kaleido 1.x, which renders through Chrome; if none is
  installed, run `plotly_get_chrome` once.

---

## Core concepts

A `UnichartNotebook` holds any number of **datasets** (`uc.sets`, each a
`Dataset`) backed by a single shared DataFrame. Each dataset carries its own
style state (color, marker, line style, selection flag, query, title). The
typical loop is:

| Step | Methods |
|------|---------|
| **1. Load** | `load_df` · `load` · `load_clipboard` |
| **2. Select** | `select` · `omit` · `query` · `restore` |
| **3. Plot** | `plot` · `plot_ymult` · `plot_marginal` · `bar` · `box` · `histogram` · `contour` · `polar` · `table` |
| **4. Style** | `color` · `marker` · `var_format` · `set_default_format` · `toggle_darkmode` · `set_plot_style` |
| **5. Analyze** | `delta` · `table` · `summary` · `reg_info` · `combine_sets` |

Two conveniences run through the whole API:

- **Sticky arguments.** Plot calls remember their last `x`/`y` (`uc.last_x`,
  `uc.last_y`, grid, format), so follow-up styling and analysis calls don't need
  to re-specify them.
- **Built-in help.** `uc.help()` prints a categorized method + attribute
  overview; `uc.help('delta')` prints one method's full signature and docstring;
  `uc.help('Plotting')` lists a single category. Headings, method names and
  signatures are colored in a terminal, in Jupyter and in the explorer's
  terminal (plain when piped; `NO_COLOR=1` disables it).

---

## Quick start

```python
from unichart import UnichartNotebook

uc = UnichartNotebook()

# 1. Load — one DataFrame split into one Dataset per unique set id,
#    or a list of DataFrames loaded as separate sets.
uc.load_df(df, set_idx_column='run_id', set_name_column='run_name')

# 2. Select which datasets participate in the next plot
uc.select([0, 1, 2])          # or uc.omit(3), uc.query('all', 'temp > 100')
uc.select('1:10')             # range shorthand — sets 1-9 (exclusive stop,
                              # like a Python slice). Also '0,3,7:', '::2', '-3:'.
                              # Works anywhere a set selector is accepted:
                              # uc.omit('5:8'), uc.color('0:3', 'red'), ...

# 3. Plot — one subplot per Y variable by default
uc.plot(x='time', y=['temperature', 'pressure'])

# 4. Style
uc.color(0, 'red')                        # dataset 0 red
uc.var_format('temperature', linestyle='--')   # every temperature line dashed
uc.toggle_darkmode(True)

# 5. Analyze
uc.plot(x='time', y='temperature', by='ymult')   # shared X, multiple Y axes
uc.delta(base_idx=0, study_indices='all', delta_parms='temperature')
```

### Loading data

- `load_df(df, ...)` — split one DataFrame into one dataset per unique
  `set_idx_column` value, or load a **list** of DataFrames as separate sets
  (`combined=True` concatenates them into one). Auto-detects `SETNUMBER` /
  `INDEX` / `TITLE` columns if you don't name them.
- `load(source, ...)` — load from a file path (CSV/Excel/etc.) or other source.
  A `Dataset` loads as a copy of itself — rows, formatting, query and source
  file — so `uc2.load(uc1.sets[0])` (or `uc2.load(uc1.sets)`) brings sets
  across from another notebook.
- `register_reader(ext, func)` / `load(path, reader=func)` — read any other file
  type with your own function: it takes the file's path and returns a
  DataFrame. Register it once to read that extension from then on, or pass it
  for one load. Loading a type with no reader raises an error that spells out a
  reader to start from:

  ```python
  def read_dat(path):
      return pd.read_csv(path, sep=r'\s+', comment='#')

  uc.register_reader('.dat', read_dat)
  uc.load('run1.dat')
  ```
- `load_clipboard()` — pull a table straight from the system clipboard.
- `add_column`, `set_column`, `combine_sets` / `combine`, `clear_data` — manage
  the shared frame after loading.
- `add_equations(equations, uset_slice='all', default=False)` — create columns
  from a dictionary of functions. Each function gets one set's DataFrame, and
  equations can use each other's columns in any order:

  ```python
  eqs = {'PR':  lambda d: d['P3'] / d['P2'],
         'PCT': lambda d: 100 * d['PR'] / d['PR'].max()}

  uc.add_equations(eqs)                  # every loaded set
  uc.add_equations(eqs, [0, 2])          # only sets 0 and 2
  uc.add_equations(eqs, default=True)    # loaded sets and every later load
  uc.add_equations(eqs, default='only')  # later loads only
  ```

  `uc.default_equations` shows what later loads will get, and
  `clear_default_equations()` stops it.

### Selecting & querying

Every plot draws only the **selected** datasets, so selection is how you slice:

```python
uc.select([0, 2])          # show only sets 0 and 2
uc.omit(1)                 # hide set 1
uc.restore()               # re-select everything
uc.query(1, 'rpm > 5000')  # row-level filter on set 1 (pandas query syntax)
uc.selected()              # list currently selected sets
```

Most styling/analysis methods accept the same `uset_slice` argument: an int, a
list of ints, `'all'`, or `'selected'`.

---

## Plot types

All plotting methods return an interactive Plotly `go.Figure` (cached in
`uc.last_fig`) and share layout options (`figsize`, `ncols`/`nrows`,
`hspace`/`vspace`, `suptitle`, `footer`, `legend`, `by`). Only the columns
(`x`, `y`, `z`) can be passed by position; the rest are keywords. They also share how
they answer bad input: an unknown `by` or a column no selected set has raises
`ValueError`, an argument the chosen `by` can't use is ignored with a warning,
and with nothing selected the call says so and returns `None`.

| Method | What it draws |
|--------|---------------|
| `plot(x, y, by=...)` | Line / scatter. `by='vars'` = one subplot per Y variable (default); `by='sets'` = one subplot per dataset; `by='ymult'` = single plot with multiple Y axes. |
| `plot_ymult(x, y)` | One plot, multiple stacked/overlaid Y axes for differently-scaled variables. |
| `plot_marginal(x, y, marginal=)` | Scatter with marginal distribution strips: `x`'s distribution above the plot, `y`'s to its right (`'histogram'` default, or `'box'`, `'violin'`, `'rug'`, `'kde'`; `marginal_x`/`marginal_y` set one side or drop it with `False`). Also `plot(x, y, by='marginal')`. |
| `bar(x, y, barmode=, agg=, overlay_sets=, subplot_queries=)` | Bar charts: one bar per dataset and `x` category, height = `agg` of `y` over that category's rows (`'mean'` default; any pandas reducer name, a callable, or `agg=False` for pre-reduced rows). Grouped or stacked; hover shows the reducer and row count. `overlay_sets` draws other datasets' values of the same `y` as markers over the bars; a dict (`{0: 1, 3: 2}`) pairs each with particular bar sets. `subplot_queries` gives each subplot (or, with `by='dataset_x'`, each group of datasets) a query of its own. `by='dataset_x'` puts the datasets on x, in their own colors, with a fill pattern and y-axis per variable. |
| `box(x, y, points=, notched=, subplot_queries=)` | Box / distribution plots. |
| `histogram(x, histfunc=, nbins=, subplot_queries=)` | Histograms with configurable binning and normalization. |
| `contour(x, y, z, overlay_sets=)` | Filled/line contour maps from scattered data, with optional scatter overlays. |
| `polar(x, y, z=, direction=)` | Polar axes: `x` is the angle (`thetaunit='degrees'` or `'radians'`), `y` the radius, styled like `plot`. With `z`, a polar contour map instead, the way `contour` draws one: samples round the whole circle wrap seamlessly, and rake × ring surveys are interpolated along the rings and radii. `direction='clockwise'` gives a compass (0° at the top); `rotation=` and `hole=` move the start and open the middle. |
| `table(cols=, x_in=, kind=)` | Rendered data table; optionally interpolate values at given `x_in` points. |

```python
uc.plot(x='time', y='temp', by='sets', ncols=2, suptitle='Per run')
uc.plot_marginal(x='rpm', y='torque', marginal='kde')
uc.bar(x='config', y='efficiency', barmode='group', agg='mean')
uc.bar(x='config', y='efficiency', overlay_sets=[1, 2])   # sets 1, 2 as markers
uc.bar(x='config', y='efficiency', overlay_sets={0: 1, 3: 2})  # 1 on 0's bars, 2 on 3's
uc.bar(x='config', y='efficiency', subplot_queries=['rpm < 3000', 'rpm >= 3000'])
uc.box(x='config', y='efficiency', subplot_queries=['rpm < 3000', 'rpm >= 3000'])  # also histogram,
                                                          # contour, polar and plot_marginal
uc.histogram(x='error', nbins=40, histnorm='probability')
uc.contour(x='rpm', y='torque', z='efficiency', overlay_sets=[1, 2])
uc.polar(x='angle', y='spl', direction='clockwise')
uc.polar(x='theta', y='radius', z='pt_ratio', interp_method='cubic')
```

On polar axes the notebook-wide formatting reads as angle and radius:
`scale(y, (lo, hi))` sets the radial range and `scale(x, (lo, hi))` shows just
that sector of angles; `line(y, r)` draws a circle and `line(x, angle)` a
spoke; `highlight` shades a ring or a wedge; `grid(axis='x')` styles the spokes
and `axis='y'` the circles.

### Defaults per method

Every plotting method has a `_defaults` sister that takes the same arguments
and stores them for later calls: `plot_defaults`, `plot_ymult_defaults`,
`plot_marginal_defaults`, `bar_defaults`, `box_defaults`,
`histogram_defaults`, `contour_defaults`, `polar_defaults` and `table_defaults`, plus
`summary_defaults` and `save_png_defaults`. Each later call fills in whatever
it leaves out from what is stored, so the arguments that stay the same are
typed once:

```python
uc.plot_defaults(x='time', ncols=2, legend='right')
uc.plot(y=['temp', 'pressure'])     # x='time', ncols=2, legend='right'
uc.plot(y='temp', legend='off')     # legend='off' for this call only
uc.plot_defaults(ncols=None)        # drop one stored value ('reset' works too)
uc.plot_defaults()                  # what is stored: {'x': 'time', 'legend': 'right'}
uc.plot_defaults(reset=True)        # drop them all

uc.bar_defaults(x='config', agg='sum', barmode='stack')
uc.histogram_defaults(nbins=40, histnorm='percent')
uc.save_png_defaults(scale=2, embed_session='all')
```

- **The call wins.** An argument the call passes, by keyword, positionally or
  as `None`, is used for that call only. Calls to a `_defaults` method add up:
  each changes only the arguments it passes.
- **Ahead of the notebook-wide defaults.** A stored value counts as if it were
  typed into the call, so it outranks `set_default_format`, `uc.figsize`,
  `uc.ncols` and the remembered `last_x` / `last_y`. Those still fill whatever
  is left (see [How the defaults combine](#how-the-defaults-combine)).
- **Pairs.** A call that passes `ncols` or `nrows` skips the other's stored
  value. `sig_figs` / `decimals` work the same way, and storing one drops the
  other.
- **Only the method you call.** `plot(by='ymult')` hands off to `plot_ymult`
  without `plot_ymult_defaults`. Dashboard panels pass their own `x`, `y` and
  `legend`, so only the other stored values reach a panel.
- **Kept and cleared.** Sessions (JSON and PNG) save the stored defaults; a
  value with no JSON form, such as a function, is left out with a warning.
  `reset_format('defaults')` or `set_default_format(reset=True)` clears every
  method's. Values are checked when the method runs, not when they are stored.

### How the defaults combine

There are two families of defaults. Some `set_default_format` arguments feed
one family and some feed the other.

**Call arguments** (`ncols`, `nrows`, `figsize`, `legend`, `hspace`,
`barmode`, `agg`, `x`, …) are resolved on every call. The first layer that has
a value wins:

1. The argument as typed in the call.
2. The method's `_defaults` sister (`plot_defaults`, `bar_defaults`, …). Its
   values are put into the call as if you had typed them.
3. The notebook-wide setting: `set_default_format(...)` or its attribute
   spelling (`uc.ncols`, `uc.nrows`, `uc.hspace`, `uc.figsize`, …). For `x`
   and `y`, the columns the last plot used. This layer reaches every method
   that takes the argument, so `set_default_format(barmode='stack')` affects
   both `bar` and `histogram`, while `bar_defaults(barmode='stack')` affects
   only `bar`.
4. The method's built-in value. The built-in can differ by method; for
   example, `barmode` is `'group'` for `bar` but `'overlay'` for `histogram`.

```python
uc.ncols = 3                      # notebook-wide
uc.plot_defaults(ncols=2)         # plot only
uc.plot(x='t', y=['a', 'b', 'c', 'd'])            # 2 columns: plot_defaults outranks uc.ncols
uc.bar(x='cfg', y=['a', 'b', 'c', 'd'])           # 3 columns: bar has no stored ncols
uc.plot(x='t', y=['a', 'b', 'c', 'd'], ncols=1)   # 1 column, this call only
```

Points that follow from this order:

- **`ncols` and `nrows` are resolved as a pair, across layers.** If one of them
  comes from the call or the method layer, neither notebook-wide value is used.
  With `uc.nrows = 3` and `uc.plot_defaults(ncols=2)`, a `plot` call gets
  2 columns and as many rows as the panels need. It does not get a 2 × 3 grid.
  The method layer treats `sig_figs` / `decimals` and `alpha` / `opacity`
  the same way.
- **An explicit `None` skips only the method layer.** `uc.plot(legend=None)`
  ignores the `legend` stored by `plot_defaults` and uses
  `set_default_format(legend=)` if that is set. The built-in is used only when
  neither is set. So `None` means "as if `plot_defaults` didn't exist", not
  "use the built-in". To get the built-in for one call, pass its value
  (`legend='above'`).
- **`uc.plot_size` beats `figsize`, even one typed in the call.** A pinned
  plot-area width or height sets that dimension of the figure. `figsize`, from
  any layer, controls only the dimensions left unpinned.
- **Nested calls see only what they are passed.** `plot(by='ymult')` hands off
  to `plot_ymult` without `plot_ymult_defaults`. The `plot` call's own layers
  have already been resolved by then.

**Dataset style** (`markersize`, `linestyle`, `linewidth`, `marker`, `alpha`,
`fill`, `sig_figs` / `decimals`, …) is resolved per attribute when a trace is
drawn:

1. `var_format(column, ...)`: every line of that column.
2. Per-dataset: `uc.markersize(0, 12)`, `uc.sig_figs(1, 4)`, ….
3. `set_default_format(...)`. These values are copied into each dataset **as
   it loads**, so changing them later doesn't restyle the sets already loaded.
   After `uc.set_default_format(markersize=15)`, only sets you load from then
   on get 15. The one-argument forms `uc.sig_figs(4)` and `uc.decimals(2)`
   are the exceptions: they change the default and every loaded set too.

The two families meet in a few places:

- **`alpha`** is in both. `set_default_format(alpha=)` sets new datasets'
  opacity and also the default `alpha` argument of `histogram` and
  `plot_marginal`.
- **A `sig_figs` or `decimals` call argument replaces every set's own
  precision for that call.** Leave it out of `table()`, `summary()` and their
  `_defaults` to let each set's precision show. Pass it, directly or through
  `table_defaults(sig_figs=3)`, and every row uses the passed value.
- **The plot style owns some defaults.** `set_plot_style` / `uc.plot_style`
  install their own `markersize`, `hue_palette`, color map and font sizes,
  replacing any earlier `set_default_format(markersize=)`. Call
  `set_plot_style` first, then the defaults that should survive it.

**Resets:** `reset_format('defaults')` and `set_default_format(reset=True)`
clear both families' notebook-wide layers at once: `set_default_format`
values, the attributes, every `_defaults` sister, `figsize` and the plot
style. Loaded datasets keep their style until `reset_format('sets')`. To clear
only one method's stored defaults, use `uc.plot_defaults(reset=True)`.

---

## Styling & formatting

Style resolves in layers — **per-variable** overrides beat **per-dataset**
style, which beats **notebook defaults** — each on a per-attribute basis.

**Per-dataset** (by `uset_slice`):

```python
uc.color(0, 'red'); uc.marker([1, 2], 's'); uc.linestyle('all', '--')
uc.markersize(0, 12); uc.alpha('selected', 0.5); uc.fill(1, True)
uc.linewidth(0, 3); uc.edgewidth(0, 1); uc.hue(0, 'category')
uc.alpha_marker(0, 0.3); uc.alpha_line(1, 0.2)   # opacity of just the markers / just the line
uc.zorder(2, 1)       # draw set 2 on top of the rest (higher = later = on top)
uc.legend(3, False)   # still plot set 3, but leave it out of the legend
uc.sig_figs(0, 4)     # set 0's values display to 4 significant figures
uc.decimals(1, 2)     # set 1's to two decimal places instead
```

`sig_figs` and `decimals` are the display-precision knob, in its two
spellings: significant figures, or places after the point (trailing zeros
kept, `0` = whole numbers). They round what is *shown* — `table()` cells,
`summary()` statistics and the plot hover readouts (x/y/z and the
`display_parms` lines) — and never the stored data, so `output='df'` and
`ds.df` keep full precision. A value is rounded one way or the other, so
setting either clears the other. One argument is the notebook-wide form (it
also restyles the sets already loaded), two are selector-then-value, and
`'reset'` restores the built-in precision:

```python
uc.sig_figs(4)          # 4 sig figs everywhere, and for sets loaded later
uc.decimals(2)          # ... or two decimal places everywhere
uc.sig_figs(0, 6)       # just set 0 (use this form when you mean a set index)
uc.sig_figs('reset')    # back to the built-in precision
uc.sig_figs()           # report the current setting
```

**Per-variable** (applies wherever that column is plotted):

```python
uc.var_format('Temperature', linestyle='--')          # all Temp lines dashed
uc.var_format('Pressure', color='blue', marker='s')   # Pressure = blue squares
uc.var_format('Pressure', color='reset')              # drop just the color override
uc.var_format(['CHT1', 'CHT2'], marker='x')           # a list gets the same overrides
uc.var_format(['CHT1', 'CHT2'], reset=True)           # drop all their overrides
```

**Notebook-wide defaults & appearance:**

- `set_default_format(...)` — persistent defaults (markersize, linestyle,
  sig_figs/decimals, legend, grid, subplot spacing, barmode, agg, alpha, …)
  applied to future plots/datasets.
- `plot_defaults(...)`, `bar_defaults(...)`, … — standing arguments for one
  method, ahead of the notebook-wide ones (see
  [Defaults per method](#defaults-per-method)).
- The common settings are also attributes, checked as you assign them:
  `uc.figsize = (10, 6)`, `uc.plot_size = (4, 3)` (both in inches),
  `uc.ncols` / `uc.nrows`, `uc.hspace` / `uc.vspace`,
  `uc.legend_scroll`, `uc.suppress_legends`, `uc.plot_style = 'plotly'`, and
  the font sizes (`uc.legend_size = 'large'`: each `set_font_sizes` argument
  plus `_size`). Each is the same setting its method sets (`set_plot_size`,
  `set_default_format`, `set_font_sizes`, `set_plot_style`), and `None` puts
  it back to its built-in.
- `set_color_palette` / `color_map` / `marker_map` — the ordered lists assigned
  to datasets by index (integer lookups cycle).
- `toggle_darkmode(True/False)` — dark theme.
- `set_plot_style('matplotlib')` — Matplotlib-look figures (see below).
- `set_font_sizes` / `get_font_sizes` — named sizes (`'sm'`, `'lg'`, `'xl'`, …)
  for title, legend, axes, ticks, table cells, hover, etc.
- `set_plot_size` — pin the plot area so every panel comes out the same size
  and aspect ratio regardless of titles, legends or subplot count (see below).
- `grid(...)` — gridline formatting: visibility, color, width, dash pattern,
  per axis (`axis='x'/'y'/'both'`) and major/minor (`which=`), e.g.
  `uc.grid(color='lightgray', dash=':')` or `uc.grid(which='minor', visible=True)`.
- `watermark(...)` — stamp a logo or seal onto every plot, with control over
  opacity, position and size (see below).
- `set_static_images(True)` / `save_png(...)` — render flat PNGs inline (keeps
  notebook file size down) or export a high-resolution PNG (needs `kaleido`:
  `pip install "unichart[png]"`).
  Saved PNGs are plain images by default. `save_png(..., embed_session='all')`
  also stores the full plotting session (data, queries, formatting and the
  plot call) in a metadata chunk, so
  `UnichartNotebook.from_session('plot.png')` or `uc.load_session('plot.png')`
  remakes the plot from the image alone; `read_png_session('plot.png')` shows
  what is embedded (`embed_session=True` stores file references instead of
  rows where it can).
  `parms=['x', 'y']` whitelists the columns embedded (plotted, query and hue
  columns are always kept) so a wide table doesn't bloat the file.
- `save_session(path)` / `load_session(path)` — a session as a standalone
  `.json`. By default it is **formatting only**: each set's formatting
  dictionary with its title, query, select flag and order, plus the
  notebook-level formatting — no rows and no file paths. Load the data, then
  `load_session` puts the formatting back on the loaded sets, matched by index.
  `data=` ties the data in so the file reloads on its own: `'link'` stores file
  references, `'embed'` the rows themselves, `True` references where it can and
  rows where it can't (the same `parms=` whitelist applies to embedded sets,
  and it likewise keeps the columns the recorded plot needs). A session records
  the last plotting call just as a PNG does, so `load_session` brings the
  figure back too; pass `replay=False` for the formatting alone. A call that
  won't replay — a `figsize` JSON could only store as text, say — warns and
  leaves everything else restored.

Both formats are openable from the `unichart` command and droppable on the
explorer's sidebar; see [Command line](#command-line) below.

Marker and line-style strings are **Matplotlib-compatible** (`'o'`, `'s'`,
`'^'`, `'--'`, `'-.'`, `':'`) and translated to Plotly automatically.

### Matplotlib look

Plots are drawn with Plotly but, by default, styled to sit next to Matplotlib
output — a paper, a report, a deck already full of `pyplot`. Switch the whole
environment to Plotly's own look, and back:

```python
uc.set_plot_style('plotly')       # Plotly's own look
uc.set_plot_style('matplotlib')   # back to the default; or 'mpl' / 'plt'
uc.plot_style = 'plotly'          # the same switch, as an attribute
```

The Matplotlib style approximates Matplotlib's defaults: a white (or black, in
dark mode) plot area framed by spines on all four sides, outward ticks, no zero
lines, a gray grid, DejaVu Sans at Matplotlib's point sizes, the **tab10** color
cycle, and **viridis** for contours and hue-colored scatters.

- It is **orthogonal to `toggle_darkmode`** — each style has a light and a dark
  variant — and to the rest of the formatting API: `color`, `markersize`,
  `var_format`, `set_font_sizes` and friends still win wherever you set them.
- Existing datasets are restyled too. That clears manual `color()` /
  `markersize()` / `hue_palette()` overrides on them; pass `sets=False` to keep
  those and apply the style only to the layout and to future loads.
- Two Matplotlib habits stay opt-in: it draws lines *without* markers
  (`uc.set_default_format(marker=None)` if you want that), and dashboards keep
  the board's UI font so charts and chrome read as one surface.
- `reset_format('all')` (or `'defaults'`) returns to the `'matplotlib'` style
  along with the other stored defaults.

### Decorations

```python
uc.line('rpm', level=5000, color='red', linestyle='--')  # reference line
uc.highlight('time', (10, 20), color='yellow', alpha=0.2) # shaded band
uc.scale('pressure', (0, 100))                            # fix an axis range
uc.get_scales()                                           # {'pressure': (0, 100)}
uc.scale({'pressure': (0, 100), 'rpm': 'reset'})         # several at once; takes get_scales()' dict
uc.freeze_scales()                                        # keep the last plot's ranges for later plots
uc.unit('efficiency', '%')                                # tick labels read 50%; also a list or a dict
uc.suptitle = 'Overview'; uc.footer = 'source: rig A'      # figure text
```

To give the plot the room the title and legend take, switch them off, per
call or for every plot:

```python
uc.plot(x='time', y='temp', suptitle=False, legend='off')  # no title, no legend
uc.suptitle = False; uc.set_default_format(legend='off')   # the same for every plot
```

`suptitle=False` and `legend='off'` work on every plot method. With
`set_plot_size` pinned, the figure gets shorter and the panels keep their size.

Reference lines can carry a **label**, drawn on the line inside the plot area:

```python
uc.line('rpm', 5000, label='redline')                     # default: far end of the line
uc.line('cht', 400, color='orange', label='limit',
        label_size='lg', label_position='left')           # named size + position
uc.line('time', 12.5, label='event', label_position=0.25) # 0-1 fraction along the line
uc.line('cht', 350, label='target', label_position='center below', label_color='gray')
```

- `label_size` — a number or a size name (`'small'`, `'lg'`, …, same vocabulary
  as `set_font_sizes`). Defaults to the `axes_tick` size when one is set.
- `label_position` — a `0`–`1` fraction along the line, or position tokens
  (which may be combined with a fraction, e.g. `'0.25 left'`). A vertical line
  slides with `'top'`/`'middle'`/`'bottom'` and picks its side with
  `'left'`/`'right'`; a horizontal line slides with `'left'`/`'center'`/`'right'`
  and picks its side with `'above'`/`'below'` (`'top'`/`'bottom'`).
- `label_color` — defaults to the line's `color`.
- `legend` — add the line to the legend: `True` names the entry after `label`
  (or `'<column> = <level>'` without one), a string names it explicitly, e.g.
  `uc.line('egt', 900, color='orange', legend='EGT limit')`. Line entries sit
  after the data entries, and clicking one toggles the line.

#### Custom legend entries

`legend_entry` adds a legend entry that no dataset draws, such as a key for a
convention or a symbol explained in a caption. You pick its color, marker and
line style. It is listed with the sets on every plot until you remove it:

```python
uc.legend_entry('Spec limit', color='red', linestyle='--')    # a dashed line
uc.legend_entry('Test point', color='black', marker='x')      # a marker alone
uc.legend_entry('Model', marker='circle-open', linestyle='-')  # both
uc.legend_entry('Rig A, sea level', linestyle='none')         # text only
uc.legend_entry('Key', marker='s', position='start')          # before the sets
```

- **Style:** `color` defaults to the legend's text color, so the entry follows
  dark mode. `marker` and `linestyle` take Matplotlib shorthand (`'o'`, `'--'`)
  or any Plotly name (`'circle-open'`, `'longdash'`), and `'none'` turns either
  off. `markersize` and `linewidth` default to the datasets' defaults.
- **Glyph:** a new entry draws a solid line, unless you give it a marker and no
  `linestyle`, which makes a marker-only entry.
- **Order:** entries sit after the sets (`position='end'`) or before them
  (`'start'`), in the order they were made. They come ahead of any reference-line
  entries.

The entry's text is its name. Calling `legend_entry` again with the same name
edits just the arguments you pass:

```python
uc.legend_entry('Spec limit', color='orange')        # change one field
uc.legend_entry('Spec limit', rename='Redline')      # new text, same place
uc.legend_entry('all', markersize=8)                 # edit every entry
uc.legend_entry('Model', 'reset')                    # remove one ('clear' works too)
uc.legend_entry('all', 'reset')                      # remove them all
uc.legend_entry()                                    # what is stored, as a dict
```

The second argument is only ever the remove switch, and the style arguments
are keywords. On a style argument, `'reset'` restores that field's default:
`uc.legend_entry('Model', color='reset')`. The entries are also the
`uc.legend_entries` attribute. They are saved with the session, cleared by
`reset_format()`, and left out with `legend='off'`. In an interactive plot,
clicking an entry only greys it out, since it has no data to hide.
Double-clicking hides everything else, as with any legend entry.

### Fixed plot size / aspect ratio

`figsize` sets the size of the whole *figure*, so the actual drawing area moves
around as titles wrap, legends grow or a plot splits into more subplots — and
two plots in the same notebook end up different shapes. `set_plot_size` pins
the **plot area** instead:

```python
uc.set_plot_size(4, 3)          # every panel exactly 4x3in, in every plot
uc.plot(x='t', y='CHT')                   # 1 panel,  4x3in
uc.plot(x='t', y=['CHT', 'EGT', 'RPM'])   # 3 panels, 4x3in each
uc.set_plot_size(height=3)      # pin height only; width follows figsize
uc.set_plot_size(reset=True)    # back to figsize-driven sizing
uc.plot_size = (4, 3)           # the same pin as an attribute, also in inches
uc.plot_size = None             # ...and cleared
```

The size applies to **one subplot panel** by default, and the figure grows to
fit the grid plus its margins — so panels keep the same size and aspect ratio no
matter how many variables you plot or how tall the title and legend get. Pass
`per_subplot=False` to pin the combined grid area instead (the behavior this
method had before per-panel sizing), which holds the figure size steady but
shrinks each panel as the grid grows.

Multi-axis plots (`plot_ymult`, or `bar`/`box` with `by='dataset_x'`) are
handled too: each stacked right-hand Y axis keeps a fixed pixel slot for its
tick labels and title, so a narrow or pinned plot pushes the axes further out
instead of crushing them into each other.

Each call replaces the previous setting, `per_subplot` included — a later
`set_plot_size(height=3)` returns to per-panel mode unless you pass
`per_subplot=False` again. Assigning `uc.plot_size` changes only the size; the
mode is `uc.plot_size_per_subplot`.

Note that in per-panel mode a wide grid makes a wide figure — five 6in panels
side by side is a ~22in figure. Use a smaller per-panel size or `ncols=1` when
that is inconvenient. Dashboard panels are rendered at the size the board gives
them, so the pin governs notebook figures, not board tiles.

### Subplot spacing

The gap between subplots is a fixed pixel budget — 80px between columns, 70px
between rows (enough for the neighboring panel's tick labels, axis title and
subplot title) — whatever the grid size, so a 6-row plot doesn't overlap and a
2-row plot doesn't waste a third of the figure on the gap. Contour plots and
secondary-axis plots reserve more for their colorbars and extra axes. When a
grid is too crowded for its figure the gaps are clamped and a warning says so;
a bigger `figsize` or `set_plot_size` is the cure.

To change it, every gridded plot method (`plot`, `bar`, `box`, `histogram`,
`contour`, `polar`) takes `hspace` (columns) and `vspace` (rows). The `uc.hspace` and
`uc.vspace` attributes set the standing default, the way `uc.figsize` does for
the figure size; `set_default_format` sets the same thing in one call, and a
per-call value always wins:

```python
uc.plot(x='t', y=['CHT', 'EGT', 'RPM'], ncols=1, vspace=100)   # 100px rows
uc.plot(x='t', y=['CHT', 'EGT'], hspace=0.05)     # 5% of the plot width
uc.hspace = '60px'                                # for every plot from now on
uc.vspace = 40
uc.set_default_format(hspace='60px', vspace=40)   # the same, in one call
uc.hspace = None                                  # back to the built-in 80px
```

A value of 1 or more is pixels (`60` or `'60px'`); below 1 it is a fraction of
the plot area, the way Plotly's `horizontal_spacing`/`vertical_spacing` take
it. With `set_plot_size` pinned, the pixel gap is exact and the figure grows to
hold it.

### Watermarks

Stamp a logo, seal or "DRAFT" graphic onto every plot:

```python
uc.watermark('logo.png')                                   # faint, centered
uc.watermark('logo.png', opacity=0.4,
             position='bottom right', size=0.15)           # corner logo
uc.watermark('draft.png', opacity=0.08, layer='above')     # tint over the data
uc.watermark(opacity=0.3)                                  # tweak; other settings kept
uc.watermark()                                             # show current settings
uc.watermark(reset=True)                                   # remove it
```

- **`opacity`** — `0`–`1` (default `0.15`).
- **`position`** — any combination of `'top'`/`'upper'`, `'bottom'`/`'lower'`,
  `'left'`, `'right'`, `'center'`/`'middle'` — e.g. `'center'` (default),
  `'bottom right'`, `'top'`, `'center left'`. Or an explicit `(x, y)` pair in
  paper coordinates (`0`–`1` across the plot area, `(0, 0)` = bottom left),
  which centers the image on that point.
- **`size`** — fraction of the plot area the image is fitted into (default
  `0.3`); pass `(width, height)` to set the two separately. `sizing='contain'`
  (default) preserves the image's aspect ratio inside that box; `'fill'` crops
  to cover, `'stretch'` distorts to fit.
- **`layer`** — `'below'` (default) draws under the data, `'above'` over it.
- **`source`** — a file path (png, jpg, gif, webp, bmp, svg), an `http(s)` URL,
  a `data:` URI, raw bytes, or a PIL image. Local files are read and inlined as
  base64 at call time, so the watermark also appears in `save_png`,
  `set_static_images` mode, the ⧉ copy button and a dashboard's chart panels —
  and a bad path raises immediately instead of silently drawing nothing. A URL
  is passed through as-is and only renders where the viewer can reach it. The
  image rides along in every figure, so keep the file small.

Settings persist across plots and merge across calls, like `grid()`.

### Resetting formatting

Two consistent rules cover every reset:

1. **Any formatting setter accepts `'reset'` as its value** to restore the
   default for whatever it targets — a dataset attribute, a variable override,
   or a decoration:

   ```python
   uc.color(0, 'reset')             # dataset 0 back to its color_map color
   uc.marker('all', 'reset')        # every set back to its marker_map marker
   uc.color('Pressure', 'reset')    # drop the Pressure color override
   uc.var_format('CHT', color='reset')  # same, per attribute
   uc.line('all', 'reset')          # remove reference lines ('clear' also works)
   uc.highlight('rpm', 'reset')     # remove highlights on one column
   uc.legend_entry('all', 'reset')  # remove custom legend entries
   uc.scale('all', 'reset')         # clear every fixed axis range
   uc.unit('all', 'reset')          # clear every axis unit
   ```

2. **`reset_format()` is the single bulk-reset hub**, with optional scopes
   `'sets'`, `'vars'`, `'lines'`, `'highlights'`, `'legend_entries'`,
   `'scales'`, `'units'`, `'fonts'`, `'plot_size'`, `'grid'`, `'watermark'`,
   `'defaults'`, `'all'`:

   ```python
   uc.reset_format()                     # all applied formatting
   uc.reset_format('lines', 'scales')    # just those
   uc.reset_format([0, 1])               # just datasets 0 and 1
   uc.reset_format(vars='CHT')           # just one variable's overrides
   uc.reset_format('all')                # everything, incl. set_default_format state
   ```

   `set_font_sizes(reset=True)`, `set_plot_size(reset=True)`,
   `set_default_format(reset=True)`, and `clear_var_format()` still work and
   are equivalent to the matching `reset_format` scope.

---

## Analysis & stats

- **`delta(base_idx, study_indices, delta_parms=...)`** — compute absolute
  (`DL_<P>`) and percentage (`DLPCT_<P>`) differences of each study dataset
  against a baseline, aligned on one or more key columns (with optional
  interpolation at specified `x_ins`). Each `DLPCT_<P>` gets the unit `'%'`
  on its tick labels, as if by `uc.unit`, and `DL_<P>` takes the unit of `P`
  when it has one. `align_on=['altitude', 'mach_number']`
  compares across a flight envelope. `match=` picks how rows are paired:
  `'nearest'` (the default), `'interp'` (base values interpolated at each
  study point), `'exact'`, or `'row'` (by position, for sets with no usable
  key). The delta set inherits the study set's color/marker so it reads as a
  continuation of that series.
- **`table(...)` / `table_read(...)`** — tabulate columns, or interpolate a
  Y column at arbitrary X inputs (`kind='linear'`, extrapolation controllable).
  `sig_figs=` / `decimals=` round the displayed cells; without them each set's
  own `sig_figs` / `decimals` (see `uc.sig_figs`, `uc.decimals`) applies.
- **`reg_info(...)`** / `reg_order` — fit and report regressions / trend lines
  (polynomial or LOWESS; LOWESS needs `statsmodels`).
- **`summary(cols=...)`** — per-dataset descriptive statistics (count / min /
  mean / max / std), displayed as the same sortable, filterable, copyable
  table as `table(...)`; `output='df' | 'md' | 'fig'`, `sig_figs=` and
  `decimals=` work the same way too.
- **`min` / `max` / `mean` / `median`** — quick per-column aggregates.

---

## Dashboards (`unichart.dashboard`)

The same figures compose into an interactive **Dash** board with one shared data
context: a header bar owns the dataset selection and the light/dark theme for
*every* panel, and each panel keeps only the controls that are genuinely its own
(plot type, x / y / z variables, title, legend position).

```python
# Inline in a Jupyter notebook:
uc.dashboard(panels=[
    {'method': 'plot', 'x': 'time', 'y': 'temp'},
    {'method': 'bar',  'x': 'config', 'y': 'efficiency',
     'kwargs': {'barmode': 'group', 'agg': 'mean'}},
    {'method': 'contour', 'x': 'rpm', 'y': 'torque', 'z': 'eff',
     'datasets': [0], 'kwargs': {'overlay_sets': [1, 2]}},
], ncols=2, title='Test-rig overview')
```

Panel spec keys:

- `method` — one of `plot`, `plot_ymult`, `plot_marginal`, `bar`, `box`,
  `histogram`, `contour`, `polar`, `table` (default `plot`).
- `x`, `y`, `z` — variables (the `z` / legend controls appear only for the
  methods that use them).
- `suptitle` — the card title (also names CSV exports).
- `datasets=[...]` — **pin** the panel to specific datasets; it then ignores the
  header picker and carries a "pinned" badge.
- `kwargs={...}` — method-specific passthrough (e.g. `{'nbins': 20}`,
  `{'barmode': 'stack'}`, `{'overlay_sets': [1, 2]}`); each is applied only when
  the active method accepts it, so it survives plot-type switches.

Key options:

- `controls=False` — render a locked **presentation** board: a clean grid of
  titled figure cards with all editing chrome hidden.
- `jupyter_mode` — `'inline'` (default), or `'external'` / `'tab'` to open a
  browser. Ports are auto-selected if the preferred one is busy.

### Explorer — a plotting terminal

`dashboard()` renders a board you specified in code. `explore()` opens a
workspace you drive by **typing**: a sidebar with a drop zone, tables of the
loaded sets and their parameters, and a clickable cheat sheet; a chart pane showing the latest figure;
and a Python terminal underneath.

```python
from unichart.dashboard import explore

explore(data='runs.csv')   # standalone — serves the board and opens your browser
explore()                  # empty; drop a file on the sidebar, or pick an example
uc.explore()               # on a notebook you already have (inline in Jupyter)
uc.explore(app_window=True)  # in its own desktop window instead of a browser tab
```

The notebook's methods are bound as bare names in the terminal, so the cheat
sheet reads the way the library does, and `uc` covers everything else:

```python
>>> uc.load('runs.csv')
>>> plot(x='time', y=['temperature', 'pressure'])
>>> select([0, 1]); color(0, 'red')
>>> summary()
```

- **Enter** runs, **Shift+Enter** adds a line, **↑ / ↓** walks history.
- **Sets and Parameters tables** in the sidebar: `list_sets()` and
  `list_parms('all')` in compact form, sized to the sidebar's default width
  (full titles, shapes, queries and parameter descriptions are in the
  tooltips; unselected sets are dimmed). Each has a search box. The parameter
  search works like `list_parms`: a substring, or `*` / `?` wildcards for the
  whole name. The set search takes set numbers in the usual shorthand
  (`2`, `0:3`, `0,3,7:`, `-1`, `::2`) or otherwise matches titles the same way. Click a parameter to put it in the input at the caret, quoted (or bare
  if the caret is already inside a string); click a set to put its number in.
  Picking several in a row adds the commas, so `plot(x='time', y=[` plus two
  clicks gives `y=['temperature', 'pressure'`.
- **⧉ copy chart** in the top bar puts the current figure on the clipboard as a
  2× PNG, rasterized from what's on screen (no `kaleido` needed). The same
  `⧉ copy` affordance unichart shows under plots in a notebook — `uc.plot()` in
  Jupyter still has its own; this is the board's.
- **Syntax highlighting** everywhere Python appears: the cheat-sheet snippets,
  every command in the transcript, and the input line as you type. The
  transcript is colored by Python's own tokenizer, so f-strings, comments and
  nested quotes are handled properly; half-typed input degrades to plain text
  rather than breaking.
- **Drag the pane edges** to resize: the sidebar's right edge and the divider
  between the chart and the terminal. Double-click an edge to reset it. Sizes
  are remembered per browser, and the chart reflows as you drag.
- **Example datasets** under the drop zone, each picked to show off a family
  of methods, with a cheat sheet that swaps to match:

  | Example | Shape | Try |
  |---|---|---|
  | Engine warm-up | three runs over time | `plot`, `by='sets'`, `plot_ymult`, `delta` |
  | Battery discharge | four C-rates, different lengths | `table(x_in=...)`, `plot_ymult`, `line`, `delta` |
  | Compressor map | four speed lines of scattered points | `contour`, `hue`, `reg_order`, `plot_marginal` |
  | Weather stations | a year of days at four sites | `box`, `bar(agg=...)`, `histogram`, `query` |
  | Inlet survey | rakes round a duct at three throttle settings | `polar`, `polar(z=...)`, `line` spokes, `scale` |

  An example is appended to what is already loaded, not swapped in: your data
  stays, deselected, and the example's snippets name the set numbers it landed
  on.

  The examples and the cheat sheet are for a first look, so they show only
  when the notebook has no data yet: `uc.explore()` on a notebook you have
  already loaded leaves them out. Pass `cheat_sheet=True` to get them anyway,
  or `cheat_sheet=False` to hide them on an empty board.
- A trailing expression echoes its value, like any REPL — `1 + 1` prints `2`.
  End the line with `;` to hide it, as in Jupyter: `list_parms();`.
- Plots go to the chart pane; `table()` / `summary()` / `list_parms()` render as
  their real sortable, filterable HTML tables inline in the transcript.
- Errors show a traceback trimmed to the line you typed.
- Dropping a file loads it through a visible `uc.load(...)` command, so the
  transcript is a real record of the session. Drop a **saved session** —
  `.json` or a `save_png(..., embed_session='all')` image — and it restores
  through an equally visible `uc.load_session(...)`, bringing its formatting and plot back
  (and its datasets, when it was saved with them). The
  file's contents decide, not its extension, so a data `.json` still loads as
  data.
- Drop a file of a type unichart can't read and a reader for it is staged in
  the input: a stub function plus the `uc.register_reader(...)` and
  `uc.load(...)` that use it. Edit the stub to parse the file and press Enter;
  later drops of that type then load right away.
- **✕ close** in the top bar shuts the board down: it asks first, then stops
  the server and ends the process — so `unichart runs.csv` in a shell returns
  to the prompt without a `Ctrl-C`. Typing `exit()` in the terminal pane does
  the same. Inside a Jupyter kernel neither is offered, because the process
  they would end is the kernel.
- **💾 save session** in the top bar downloads the board as a session file:
  everything loaded, however it is styled, and whatever is currently plotted.
  Reopen it with `unichart that-file.json`, by dropping it back on the sidebar,
  or with `uc.load_session(...)` from Python.
- The board runs against **your** notebook: what you load or restyle there is
  on `uc` afterward.

The board is dark, and `explore()` switches the notebook to dark mode to match
unless it already is. Options: `data=`, `panels=` (dashboard-style specs,
replayed as startup commands), `title=`, `port=`, `open_browser=False` for
headless hosts, and `jupyter_mode=`.

> **The terminal executes real Python in your process.** It can do anything you
> could do at a Python prompt, so the server binds to `127.0.0.1` only. It is
> not a sandbox — don't expose it to a network.

### Command line

Installing the package puts a `unichart` command on your PATH, so a quick look
at a data file never needs a Python session at all:

```bash
unichart                                # empty explorer; load from the data bar
unichart runs.csv                       # open the explorer on one file
unichart runs.csv --app                 # ...in its own window, like a desktop app
unichart a.csv b.csv --combine          # several files, merged into one dataset
unichart runs.csv --set-col run_id      # split into one dataset per run
unichart runs.csv --info                # print datasets + columns, then exit
unichart runs.csv --html board.html     # write a static board instead of serving
```

A `FILE` can also be a **saved session** — a `.json` from `save_session`, or a
PNG from `save_png(..., embed_session='all')`, which carries its session in a
metadata chunk. Those are restored rather than read as data. A session holds
formatting by default — queries, styling *and the plot* — and goes on top of
the data files on the line; one saved with its data (`--session-data`, the
board's **💾 save session**, an embedded PNG) brings the datasets back as well:

```bash
unichart runs.csv board.json            # data first, then the session on top
unichart plot.png                       # reopen the plot that PNG came from
unichart board.json --info              # inspect a session without serving
unichart runs.csv --panel plot:time:temp --save-session board.json
unichart runs.csv --save-session board.json --session-data embed
```

Any other file type needs a reader, a Python function that takes the file's
path and returns a DataFrame. Name one with `--reader` (from a script or an
importable module), or just open the file and the explorer starts with a reader
staged for you to finish. `--info`, `--html` and `--save-session` have no
explorer to ask from, so there an unreadable file is an error that points at
`--reader`:

```bash
unichart run1.dat --reader readers.py:read_dat
unichart run1.dat                       # the explorer asks for a reader
```

Data files load first (as one batch, so `--combine` still means what it says),
then sessions in the order given — so a session's own formatting is the one that
sticks, and any `--panel` draws on top of the restored state. A session records
its own theme, which the explorer honors; `--dark` overrides it. `--combine`,
`--set-col`, `--name-col` and `--reader` describe how to *read* a data file, so
passing one with nothing but a session on the line is an error rather than a
no-op.

Seed the board with panels (repeat `--panel`, as `method:x:y[,y2][:z]`). For
the GUI each one is replayed as a startup command in the transcript; for
`--html` each becomes a card:

```bash
unichart runs.csv --panel plot:time:temp,press --panel histogram:temp
unichart map.csv  --panel contour:rpm:torque:eff --html map.html --embed-js inline
```

`unichart --help` is colored when it's printing to a terminal — flags in cyan,
metavars and choices in green, section headings in bold — and plain the moment
it's piped or redirected. `NO_COLOR=1` turns it off; `FORCE_COLOR=1` forces it
back on.

#### A standalone Windows exe

[`windows_exe/`](https://github.com/Cunon/unichart/tree/main/windows_exe) has the recipe for `unichart.exe`: the explorer, Python and
every dependency in one file, for Windows machines without Python.
Double-click it, or drop data files on its icon.

#### A window of its own (`--app`)

By default the explorer opens in a browser tab, next to everything else you had
open. `--app` opens it as a **standalone window** instead — no tabs, no address
bar, no bookmarks: just the board, titled and iconed as itself, with its own
entry in the taskbar.

```bash
unichart runs.csv --app
```

```python
explore(data='runs.csv', app_window=True)   # the same thing from Python
uc.explore(app_window=True)
```

It works by handing the URL to a Chromium-family browser's `--app` mode (Chrome,
Chromium, Brave or Edge — whichever is found first; `UNICHART_APP_BROWSER=/path/to/browser`
names one the search misses). There is no extra dependency and no packaging
step: it's the browser you already have, wearing a different window. On a
machine with none of them — a Firefox-only box — the board opens in an ordinary
tab and says why.

Two things to know. `--no-browser` still wins, so a headless host is unaffected.
And closing the *window* does not stop the server — the board is still running
in the terminal you launched it from. To end it, use the top bar's **✕ close**
(or type `exit()` in the terminal pane), which asks first and then stops the
server and the program; `Ctrl-C` in the launching terminal still works too.
Inside a Jupyter kernel there is no close button, because the process it would
end is the kernel.

A note on the icon. The board serves its own — a line over three bars, in the
board's palette — and the browser paints it in the window's title bar, the tab
and the page. Whether it also reaches the *taskbar* is the desktop's call, not
the browser's: X11 and Windows take the icon from the window, so it follows;
Wayland matches windows to `.desktop` files instead, so an `--app` window there
shows the browser's generic icon. The fix on those desktops is to install the
board, which the served web app manifest exists for: Chrome's *Install page as
app* (in the ⋮ menu) writes a real launcher entry carrying the unichart icon,
and starting the board from it gets you the icon everywhere.

Other flags: `--title`, `--port`, `--no-browser` (serve without opening a
browser — headless or remote hosts), `--save-session` (with `--session-data`
to tie the data in), and `--version`;
`--ncols` `--width` `--height` apply to `--html`, and `--dark` to `--html` and
to a session's stored theme (the terminal board's own chrome is always dark).
`unichart --help` lists them all.

Panel options beyond `method` / `x` / `y` / `z` — `kwargs` like `nbins` or
`barmode`, dataset pins — aren't expressible as a flag; use `uc.dashboard` /
`uc.explore` from Python, where the spec dict is clearer than any encoding
would be. A missing file or malformed `--panel` prints one line and exits
non-zero rather than raising.

If `unichart` isn't found after installing, the module is runnable directly:
`python -m unichart runs.csv`.

#### Tab completion

Completion is built in — no extra package to install. Add one line to your
shell's rc file:

```bash
eval "$(unichart --completion bash)"    # ~/.bashrc
eval "$(unichart --completion zsh)"     # ~/.zshrc
```

Then `--<TAB>` lists the flags, and `--panel` completes field by field against
the **real column names of the files already on the command line** — so a board
can be built without opening the data first:

```
$ unichart runs.csv --panel <TAB>
plot:  plot_ymult:  plot_marginal:  bar:  box:  histogram:  contour:  polar:  table

$ unichart runs.csv --panel plot:<TAB>
time   temp   press   rpm

$ unichart runs.csv --panel plot:time:te<TAB>
$ unichart runs.csv --panel plot:time:temp,<TAB>     # y takes a list
```

`--set-col` / `--name-col` complete column names the same way, `--embed-js` and
`--completion` complete their choices, and filenames fall through to the
shell's own completion. Only the column lookups read a file (header row only),
so completing a flag costs nothing.

### Export to standalone HTML

```python
uc.dashboard_to_html(panels, path='board.html')
```

Renders each panel once and writes a self-contained HTML file (the frozen
presentation view). The Plotly charts stay fully interactive (hover, zoom, pan,
modebar), a global dataset filter is recreated as offline chips
(`global_select=True`), and `table` panels become real HTML tables with
click-to-sort headers. `embed_js` controls how plotly.js is included:
`'cdn'` (small, needs internet), `True` (embeds the full library for a truly
offline file), or `'directory'`.

Dash is imported lazily, so the core toolkit never requires it.

---

## Utility & design notes

- **One shared frame, many views.** All datasets live in a single backing
  DataFrame with per-set style/selection state, so cross-dataset operations
  (deltas, combined sets, consistent color/marker assignment) are cheap and
  consistent.
- **Notebook-friendly memory management.** Static-image mode and last-figure
  clearing keep notebook file sizes manageable even with many large plots, while
  `uc.last_fig` still caches the real interactive figure for re-styling or PNG
  export.
- **Discoverable.** `uc.help()`, `uc.list_sets()`, `uc.list_parms()`, and
  `uc.summary()` let you inspect the environment without leaving the notebook.

---

## Learning more

- **`uc.help()`** — live, categorized API reference inside the notebook.
- **[`PLOTTING_STYLE_GUIDE.md`](https://github.com/Cunon/unichart/blob/main/PLOTTING_STYLE_GUIDE.md)** — conventions for
  producing clean, consistent figures.
- **[`demo_notebooks/`](https://github.com/Cunon/unichart/tree/main/demo_notebooks)** — runnable examples covering the main
  features:
  - `UnichartNotebook_Tutorial.ipynb`, `unichart_data_model_tutorial.ipynb` — start here.
  - `add_equations_demo.ipynb` — calculated columns from a dictionary of functions.
  - `dashboard_demo.ipynb`, `dashboard_contour_demo.ipynb`,
    `dashboard_progression_demo.ipynb` — dashboards.
  - `delta_complete_demo.ipynb` (every `delta()` option, including multi-key
    `align_on` and `match=`), `delta_demo.ipynb`, `interpolation_table_tests.ipynb` — analysis.
  - `variable_color_formatting_demo.ipynb`, `marker_map_tests.ipynb`,
    `color_map_tests.ipynb`, `environment_presets_demo.ipynb` — styling.
  - `plot_style_demo.ipynb` — the Matplotlib look (`set_plot_style`).
  - `contour_overlay_demo.ipynb`, `static_images_demo.ipynb`,
    `large_data_showcase.ipynb` — specialized plotting.
