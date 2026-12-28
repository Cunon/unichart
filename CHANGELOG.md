# Changelog

## 0.1.0 — unreleased

First release on PyPI.

- `UnichartNotebook`: stateful, multi-dataset Plotly plotting for Jupyter.
- `unichart.dashboard`: Dash boards and self-contained HTML from notebook panels.
- `unichart.terminal`: the `explore()` GUI — sidebar, chart pane and Python terminal.
  Its example datasets and cheat sheet only show when the notebook starts
  empty; `explore(cheat_sheet=True)` brings them back. Its sidebar lists the
  sets and the parameters in searchable tables; clicking a name puts it in the
  terminal.
- `unichart` command (also `python -m unichart`): open the explorer on a data or
  session file, or print `--info` / write `--html` without serving.
- `windows_exe/`: PyInstaller recipe for a standalone `unichart.exe`.
- Sessions save to JSON or embed in PNGs, and restore with `load_session`.
  `save_session` writes formatting only by default — each set's formatting
  dictionary, title, query, select flag and order, plus the notebook's — and
  `load_session` applies it to the sets already loaded, by index.
  `save_session(data='link' | True | 'embed')` ties the data in (`embed_data=`
  still works: `False` is `'link'`, `'all'` is `'embed'`). The board's save
  button embeds the rows, and `save_png(embed_session=...)` keeps the data.
- `add_equations({'PR': lambda d: d['P3'] / d['P2'], ...})` creates columns from
  a dictionary of functions, run per set and in whatever order they depend on
  each other. `uset_slice=` limits it to some sets, and `default=True` (or
  `'only'`) applies the equations to every set loaded later.
  `default_equations` and `clear_default_equations()` show and clear those.
- `unit('efficiency', '%')` shows a unit on the tick labels of a parameter's
  axes and colorbars, in every plot method. It takes a list or a dict too, is
  saved with the session, and is cleared by `'reset'` or `reset_format('units')`.
  `delta()` sets `'%'` on each `DLPCT_<P>` column it creates, and gives
  `DL_<P>` the unit of `P`.
- `plot_defaults()` and its siblings (`bar_defaults()`, `table_defaults()`,
  `save_png_defaults()`, ...) store default arguments for their method; a later
  call uses them for whatever it leaves out. `uc.plot_defaults` used to be the
  dict `set_default_format` writes, which is now internal (older sessions still
  load).
- `legend_entry()` adds custom legend entries that no dataset draws, with your
  own color, marker and line style. Call it again by name to edit an entry, or
  with `'reset'` to remove it. The entries are saved with the session and
  cleared by `reset_format('legend_entries')`.
- `polar()` draws on polar axes, with `x` as the angle and `y` as the radius,
  styled like `plot`. Given a `z`, it draws a polar contour map instead,
  interpolated all the way round the circle, or over the sector the data
  covers. `scale`, `line`, `highlight` and `grid` work on it as angle and
  radius. It has a `polar_defaults()` sister, and works as a dashboard panel and
  a CLI `--panel` method. The explorer has a new "Inlet survey" example for it,
  and the gallery an "In the round" section.
- Subplot titles no longer land on the legend. The top row's titles get room
  of their own above the plot, sized from their font and line count, and the
  above-legend is sized by its measured height. Without an above-legend the
  titles clear the suptitle instead. `title_gap` and `legend_gap` (px, default
  12) set the space under the suptitle and under the legend:
  `uc.legend_gap = 24`, `set_default_format(title_gap=, legend_gap=)` or
  `new_uc(...)`. See `demo_notebooks/subplot_title_spacing_demo.ipynb`.
- `markersize(..., 0)` now turns that set's (or variable's) markers off, as
  `marker('none')` does. Before, Plotly still drew each size-0 marker's outline.
- `bar(..., overlay_sets=)` compares bars against other datasets' values of
  the same variable: the chosen sets draw one marker per category (the `agg`
  of their own rows) in their own color and symbol instead of bars, selected
  or not. In `by='sets'` they appear on every panel over the matching bar.
  A dict pairs them with particular bar sets instead,
  `overlay_sets={0: 1, 3: [2, 4]}`: set 1's markers sit over set 0's bars and
  sets 2 and 4 over set 3's (in `by='sets'`, on those sets' panels only).
  The markers follow the `y` variable's `var_format` `style`, so
  `var_format('EGT', style='whisker')` draws each overlay set as a dash with a
  stem to the bar it sits on (`linestyle` / `linewidth` style the stem),
  still in the set's own color.
  `by='dataset_x'` ignores them with a warning.
- `bar(by='dataset_x')` bars carry their dataset's formatting: each bar takes its set's `color` (hollow with `fill=False`),
  `alpha`, `edge_color` / `edgewidth`, and `sig_figs` / `decimals` in the
  hover. The variables are told apart by a fill pattern (the first plain), and
  the legend lists the sets plus one patterned swatch per variable; clicking a
  set hides all its bars. A variable's `var_format` `color` replaces the sets'
  on its bars, axis and swatch, and its `alpha` multiplies the set's.
- `bar(by='vars')` honors a set's `fill` (hollow bars when off), and its
  `edge_color` / `edgewidth` once either is changed from the default.
- Fixed: in `bar(by='dataset_x')`, `markers=` overlays were drawn behind the
  bars of later variables; `bar` and `box` with `by='dataset_x'` ignored
  `uc.x_label`.
- `bar(..., subplot_queries=)` narrows each subplot's rows with a query of its
  own before they are reduced, as `plot` does. In `by='vars'` there is one
  entry per y panel, and a single `y` gets a panel per query, titled by it,
  with its `markers` on each. In `by='sets'` there is one entry per bar set's
  panel, or a panel per query for a lone set. In `by='dataset_x'` the datasets
  are grouped along the x-axis by query. Overlay sets are narrowed too.
- `plot` and `bar` title their queried subplots by query with several `y`
  columns too, not only when one `y` fills them all.
- `box`, `histogram`, `contour`, `polar` and `plot_marginal` take
  `subplot_queries=` the same way, `by='sets'` (and `box`'s `by='dataset_x'`)
  included, as does `plot(by='marginal')`. Histogram panels of a column then
  share their bins, and contour panels of a `z` their color range. An overlay
  set that can't evaluate a query, such as a boundary line, is drawn whole.
- `delta(align_on=)` takes a list of keys, e.g.
  `align_on=['altitude', 'mach_number']` to compare across a flight envelope.
  Each study row is paired with the nearest base point in key space, with each
  key scaled by the base set's span. String keys are matched exactly, and the
  numeric keys are matched within each group, as in `align_on=['config', 'alpha']`.
  The new `match=` option sets how rows are paired: `'nearest'` (the default,
  unchanged for one key), `'interp'` (base values interpolated at each study
  point, linear over the triangulated keys when there are several, NaN outside
  the base data), `'exact'` (a left join on the keys) or `'row'` (pair row *i*
  with row *i* when the sets have no usable key). `tolerance` also takes a
  dict per key, and `x_ins` takes a DataFrame, a dict or a list of tuples when
  there are several keys. Rows with missing key values now come through with
  NaN deltas, where they used to raise.
- `freeze_scales()` keeps the last plot's axis ranges as `scale()` limits, so
  later plots showing the same parameters use them. Autoranged axes are read
  back exactly through kaleido when it can render, else estimated from the
  plotted values; `column=` and `overwrite=False` narrow what changes.
  `get_scales()` returns the stored limits as a dict, and `scale()` now takes
  such a dict to set (or, with `'reset'`, clear) several at once.
- `suptitle=False` (or `uc.suptitle = False`) draws no suptitle, and
  `legend='off'` now gives the legend's room back too: the top band shrinks to
  a small pad, so the plot grows into it (or, with `set_plot_size` pinned, the
  figure gets shorter). `bar`, `box`, `histogram` and `contour` take `legend=`
  ('above', 'right' or 'off') like `plot`, and follow
  `set_default_format(legend=)`. An unknown `legend` value now raises.
- A `legend='right'` no longer covers the second y axis's labels in
  `plot_ymult` (or `bar`/`box` with `by='dataset_x'`) with two variables, nor
  a colorbar (a contour's `z`, a numeric `hue`): it goes beyond them.
- The plot methods (`plot`, `plot_ymult`, `plot_marginal`, `bar`, `box`,
  `histogram`, `contour`, `polar`) now answer the same input the same way:
  - An unknown `by` or `legend` raises `ValueError`, leaving `last_fig` alone.
    `plot`, `plot_marginal`, `box`, `histogram` and `contour` used to draw
    `by='vars'` for any `by` they didn't know.
  - With no set selected, or no `x`/`y` given or remembered, the call says so
    and returns `None`; some drew an empty figure.
  - A column no selected set has raises `ValueError`, and one only some have
    is warned about, as `bar` and `polar` already did.
  - An argument that takes one column accepts a one-item list, and raises a
    `ValueError` for a longer one.
  - An argument the chosen `by` can't use is ignored with a warning.
    `plot(by='sets')` and `plot(by='ymult')` used to drop keywords silently;
    one no layout takes now raises `TypeError`.
  - `uc.x_label` / `uc.y_label` reach `box`, `histogram`, `contour` and
    `plot(by='sets')` (a lone `y`) too, and `bar`, `box`, `histogram` and
    `contour` take `subplot_titles=`.
  - `var_format` styles the variables of `plot(by='sets')` and colors those
    of `box(by='sets')`, as in the other `by='sets'` layouts.
- **Breaking:** the plot methods, and their `<method>_defaults`, take only the
  columns by position: `x, y`, plus `z` for `contour` and `polar`. Everything
  else is keyword-only, and listed in one order across the methods. Write
  `bar(x, y, markers='LIMIT')` for `bar(x, y, 'LIMIT')`, and
  `histogram(x, y, histfunc='avg')` for `histogram(x, y, 'avg')`.
- Fixed: `plot(by='ymult')` dropped `footer=` and `legend_group_by=`;
  `bar(by='sets')` ignored `hspace=` / `vspace=`, and now has the other
  methods' default gaps; `box` raised `KeyError` when one set lacked `x`;
  `by='sets'` legends lost a variable the first set lacked; `marker('none')`
  had no effect in `plot(by='sets')`; and a histogram's axis read "Sum of"
  whatever its `histfunc`.
