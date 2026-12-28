"""Smoke test for the plotting core: every plot method draws, nothing raises.

The rest of the suite covers the seams (CLI, sessions, quit, file picker); this
is the only file that drives the ~12k-line plotting API itself. It checks that
each call produces a figure with traces — not what the figure looks like; the
gallery (``gallery/make_gallery.py``) is where the looks get eyeballed.

Data is ``gallery/dyno_runs.csv``: four engine runs sharing one schema, loaded
the way the gallery loads it, so the calls here are ones known to make sense.

Runs under pytest, and standalone (``python tests/test_core_smoke.py``) for
environments without it.
"""

import inspect
import io
import json
import re
import sys
import tempfile
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unichart import UnichartNotebook
from unichart.dashboard import PLOT_METHODS, render_panel

warnings.filterwarnings('ignore')

DATA_CSV = Path(__file__).resolve().parent.parent / 'gallery' / 'dyno_runs.csv'


# ---------------------------------------------------------------------------
# Fixtures, hand-rolled so the module runs without pytest too
# ---------------------------------------------------------------------------

def _notebook():
    """A notebook holding the dyno runs, with its chatter swallowed."""
    with redirect_stdout(io.StringIO()):
        nb = UnichartNotebook()
        nb.set_copy_buttons(False)
        nb.load_df(pd.read_csv(DATA_CSV), set_idx_column='run_id',
                   set_name_column='run_name')
    return nb


def _draw(call):
    """Run ``call(nb)`` on a fresh notebook; return the figure it left behind."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        call(nb)
    fig = nb.last_fig
    assert isinstance(fig, go.Figure), f'no figure, got {type(fig).__name__}'
    assert len(fig.data) > 0, 'figure has no traces'
    return fig


# ---------------------------------------------------------------------------
# One test per plot method — every entry of dashboard.PLOT_METHODS
# ---------------------------------------------------------------------------

PLOT_CALLS = {
    'plot': lambda nb: nb.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2),
    'plot_ymult': lambda nb: nb.plot_ymult(x='time_s',
                                           y=['rpm', 'cht_c', 'fuel_kgh']),
    'plot_marginal': lambda nb: nb.plot_marginal(x='rpm', y='torque_nm',
                                                 marginal='box'),
    'bar': lambda nb: nb.bar(x='phase', y=['fuel_kgh', 'eta_pct'], agg='mean',
                             barmode='group'),
    'box': lambda nb: nb.box(x='phase', y='eta_pct', points='outliers'),
    'histogram': lambda nb: nb.histogram(x='cht_c', nbins=40),
    'contour': lambda nb: nb.contour(x='rpm', y='torque_nm', z='eta_pct'),
    # The runs have no angle column; time_s read as degrees still draws.
    'polar': lambda nb: nb.polar(x='time_s', y='rpm'),
    'table': lambda nb: nb.table(cols=['rpm', 'eta_pct'], output='fig'),
}


def _plot_test(method):
    def test():
        _draw(PLOT_CALLS[method])
    test.__name__ = f'test_plot_method_{method}'
    test.__doc__ = f'nb.{method} draws a figure with traces.'
    return test


for _method in PLOT_METHODS:
    globals()[f'test_plot_method_{_method}'] = _plot_test(_method)


def test_every_plot_method_is_covered():
    """A new entry in PLOT_METHODS needs a call here, or it goes untested."""
    assert set(PLOT_CALLS) == set(PLOT_METHODS)


# ---------------------------------------------------------------------------
# The rest of the everyday surface
# ---------------------------------------------------------------------------

def test_by_sets_with_selection_and_query():
    def call(nb):
        nb.select([0, 3])
        nb.query('all', 'phase == "climb"')
        nb.plot(x='time_s', y=['cht_c', 'egt_c'], by='sets')
    _draw(call)


def test_subplot_queries():
    """Each subplot keeps only the rows its query matches; a single y gets a
    panel per query, titled by it, and a set's legend entry lands on the
    first panel it is actually drawn in."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.plot('time_s', 'cht_c', subplot_queries=['rpm > 1e9', 'phase == "idle"'])
    fig = nb.last_fig
    assert [a.text for a in fig.layout.annotations][:2] == ['rpm > 1e9', 'phase == "idle"']
    assert {t.xaxis for t in fig.data} == {'x2'}       # nothing matched panel 1
    assert all(t.showlegend for t in fig.data)
    idle = pd.read_csv(DATA_CSV).query('phase == "idle"')
    assert sum(len(t.x) for t in fig.data) == len(idle)

    with redirect_stdout(io.StringIO()):
        nb.plot('time_s', ['cht_c', 'egt_c'], subplot_queries=[None, 'rpm > 3000'])
    full, part = ([t for t in nb.last_fig.data if t.xaxis == ax] for ax in ('x', 'x2'))
    assert sum(len(t.x) for t in part) < sum(len(t.x) for t in full)

    try:
        with redirect_stdout(io.StringIO()):
            nb.plot('time_s', 'cht_c', subplot_queries=['no_such_col > 1', None])
    except ValueError as e:
        assert 'no_such_col' in str(e)
    else:
        raise AssertionError('a query no set can evaluate should raise')


def test_get_scales():
    """get_scales returns scale()'s limits as a copy, optionally narrowed to
    some parameters, in a form scale() takes back."""
    nb = _notebook()
    assert nb.get_scales() == {}
    with redirect_stdout(io.StringIO()):
        nb.scale('egt_c', (0, 1000))
        nb.scale(['rpm', 'torque_nm'], [500, 6000])
    assert nb.get_scales() == {'egt_c': (0, 1000), 'rpm': (500, 6000),
                               'torque_nm': (500, 6000)}
    assert nb.get_scales('rpm') == {'rpm': (500, 6000)}
    assert nb.get_scales(['egt_c', 'no_limit']) == {'egt_c': (0, 1000)}

    scales = nb.get_scales()
    scales['egt_c'] = (1, 2)
    del scales['rpm']
    assert nb.axis_limits['egt_c'] == (0, 1000) and 'rpm' in nb.axis_limits

    other = _notebook()
    with redirect_stdout(io.StringIO()):
        other.scale(nb.get_scales())
    assert other.get_scales() == nb.get_scales()


def test_scale_takes_a_dict():
    """scale() takes a dict of parameter -> range, where 'reset' / None clears
    that one; a bad entry raises before any limit changes."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.scale({'egt_c': (0, 1000), 'rpm': [500, 6000]})
        assert nb.get_scales() == {'egt_c': (0, 1000), 'rpm': (500, 6000)}
        nb.scale({'egt_c': 'reset', 'rpm': None, 'torque_nm': (0, 400)})
    assert nb.get_scales() == {'torque_nm': (0, 400)}

    for bad in ({'egt_c': (0, 1000), 'rpm': (1, 2, 3)}, {'egt_c': (0, 1000), 'rpm': 'auto'}):
        with redirect_stdout(io.StringIO()):
            with pytest.raises(ValueError, match='rpm'):
                nb.scale(bad)
        assert nb.get_scales() == {'torque_nm': (0, 400)}
    with pytest.raises(TypeError):
        nb.scale({'egt_c': (0, 1)}, (0, 1))
    with pytest.raises(TypeError):
        nb.scale('egt_c')


def _suffixes(nb, call):
    """The tick suffix of each axis ``call`` draws, by layout key."""
    with redirect_stdout(io.StringIO()):
        call(nb)
    layout = nb.last_fig.layout
    out = {k: layout[k].ticksuffix for k in layout.to_plotly_json()
           if re.fullmatch(r'[xy]axis\d*', k)}
    out.update({k: layout[k].radialaxis.ticksuffix for k in layout.to_plotly_json()
                if k.startswith('polar')})
    return out


def test_unit_on_every_plot_method():
    """unit() reaches the axes showing its parameter, and only those."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.unit({'eta_pct': '%', 'rpm': 'rpm', 'phase': '%'})
    y_only = {
        'plot': lambda n: n.plot(x='time_s', y='eta_pct'),
        'plot sets': lambda n: n.plot(x='time_s', y='eta_pct', by='sets'),
        'box': lambda n: n.box(x='run_id', y='eta_pct'),
    }
    for name, call in y_only.items():
        got = _suffixes(nb, call)
        assert got['yaxis'] == '%' and not got['xaxis'], (name, got)
    got = _suffixes(nb, lambda n: n.plot_marginal(x='time_s', y='eta_pct'))
    shown = {k for k, p in nb.last_fig._uc_axis_params.items() if p == 'eta_pct'}
    assert shown and {k for k, v in got.items() if v} == shown, got
    got = _suffixes(nb, lambda n: n.plot(x='time_s', y=['cht_c', 'eta_pct', 'rpm']))
    assert (got['yaxis'], got['yaxis2'], got['yaxis3']) == (None, '%', ' rpm')
    got = _suffixes(nb, lambda n: n.plot_ymult(x='time_s', y=['cht_c', 'eta_pct', 'rpm']))
    assert (got['yaxis'], got['yaxis2'], got['yaxis3']) == (None, '%', ' rpm')
    got = _suffixes(nb, lambda n: n.bar(y=['fuel_kgh', 'eta_pct'], by='dataset_x'))
    assert (got['yaxis'], got['yaxis2']) == (None, '%')
    for by in ('vars', 'sets'):
        for method in ('bar', 'box'):
            got = _suffixes(nb, lambda n: getattr(n, method)(x='phase', y='eta_pct', by=by))
            assert set(got.values()) == {'%'}, (method, by, got)
        got = _suffixes(nb, lambda n: n.histogram(x='eta_pct', by=by))
        assert got['xaxis'] == '%' and not got['yaxis'], (by, got)
        got = _suffixes(nb, lambda n: n.polar(x='time_s', y='eta_pct', by=by))
        assert set(got.values()) == {'%'}, (by, got)
        got = _suffixes(nb, lambda n: n.contour(x='rpm', y='torque_nm', z='eta_pct', by=by))
        assert got['xaxis'] == ' rpm' and not got['yaxis'], (by, got)
        assert '%' in [t.colorbar.ticksuffix for t in nb.last_fig.data
                       if t.type == 'contour'], by


def test_unit_on_shared_axes():
    """An axis several parameters share needs them all to have the unit."""
    nb = _notebook()
    bar = lambda n: n.bar(x='phase', y=['eta_pct', 'fuel_kgh'], by='sets')
    plot = lambda n: n.plot(x='time_s', y=['cht_c', 'eta_pct', 'fuel_kgh'], by='sets')
    with redirect_stdout(io.StringIO()):
        nb.unit('eta_pct', '%')
    assert not any(_suffixes(nb, bar).values())
    assert not any(_suffixes(nb, plot).values())
    with redirect_stdout(io.StringIO()):
        nb.unit('fuel_kgh', '%')
    assert _suffixes(nb, bar)['yaxis'] == '%'
    got = _suffixes(nb, plot)
    assert (got['yaxis'], got['yaxis2']) == (None, '%'), got


def test_unit_set_reset_and_session():
    nb = _notebook()
    with redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as tmp:
        nb.unit(['eta_pct', 'cht_c'], '%')
        path = Path(tmp) / 's.json'
        nb.save_session(path)
        other = _notebook()
        other.load_session(path, replay=False)
        assert other.axis_units == {'eta_pct': '%', 'cht_c': '%'}
        nb.unit('cht_c', 'reset')
        assert nb.axis_units == {'eta_pct': '%'}
        for bad in (5, '', {'rpm': 'rpm', 'cht_c': 3}):
            with pytest.raises(ValueError):
                nb.unit(bad) if isinstance(bad, dict) else nb.unit('rpm', bad)
        for args in (('rpm',), ({'rpm': 'rpm'}, '%')):
            with pytest.raises(TypeError):
                nb.unit(*args)
        assert nb.axis_units == {'eta_pct': '%'}
        nb.unit('all', 'reset')
        other.reset_format('units')
    assert nb.axis_units == {} and other.axis_units == {}


def _redraw_carries(nb, call, frozen):
    """Redraw ``call`` and check every axis showing a frozen parameter now
    carries its frozen range (a marginal strip follows its main panel via
    ``matches`` instead)."""
    with redirect_stdout(io.StringIO()):
        call(nb)
    fig = nb.last_fig
    seen = set()
    for key, param in getattr(fig, '_uc_axis_params', {}).items():
        if param not in frozen:
            continue
        ax = fig.layout[key]
        if ax.matches:
            continue
        assert tuple(ax.range) == frozen[param], (key, param, ax.range, frozen[param])
        seen.add(param)
    assert seen == set(frozen), (seen, frozen)


def test_freeze_scales_round_trip():
    """For every plot method, freeze_scales stores a limit for each parameter
    on a numeric Cartesian axis, and redrawing uses exactly those limits;
    category axes are left alone and polar / table freeze nothing."""
    for name, call in PLOT_CALLS.items():
        nb = _notebook()
        with redirect_stdout(io.StringIO()):
            call(nb)
            frozen = nb.freeze_scales(exact=False)
        if name in ('polar', 'table'):
            assert frozen == {} and nb.get_scales() == {}, name
            continue
        assert frozen and nb.get_scales() == frozen, name
        assert 'phase' not in frozen, name     # bar / box category axis
        _redraw_carries(nb, call, frozen)


FREEZE_EXTRA_CALLS = {
    'plot sets': lambda nb: nb.plot(x='time_s', y='rpm', by='sets'),
    'bar sets': lambda nb: nb.bar(x='phase', y='fuel_kgh', agg='mean', by='sets'),
    'box sets': lambda nb: nb.box(x='phase', y='eta_pct', by='sets'),
    'histogram sets': lambda nb: nb.histogram(x='cht_c', by='sets'),
    'contour sets': lambda nb: nb.contour(x='rpm', y='torque_nm', z='eta_pct', by='sets'),
    'bar dataset_x': lambda nb: nb.bar(y=['fuel_kgh', 'egt_c'], by='dataset_x'),
    'box dataset_x': lambda nb: nb.box(y=['fuel_kgh', 'egt_c'], by='dataset_x'),
}


def test_freeze_scales_round_trip_by_sets_and_dataset_x():
    """by='sets' panels share one parameter pair, and by='dataset_x' has one
    y axis per variable: each is frozen and a redraw carries it."""
    expected = {'plot sets': {'time_s', 'rpm'}, 'bar sets': {'fuel_kgh'},
                'box sets': {'eta_pct'}, 'histogram sets': {'cht_c'},
                'contour sets': {'rpm', 'torque_nm'},
                'bar dataset_x': {'fuel_kgh', 'egt_c'},
                'box dataset_x': {'fuel_kgh', 'egt_c'}}
    for name, call in FREEZE_EXTRA_CALLS.items():
        nb = _notebook()
        with redirect_stdout(io.StringIO()):
            call(nb)
            frozen = nb.freeze_scales(exact=False)
        assert set(frozen) == expected[name], (name, frozen)
        _redraw_carries(nb, call, frozen)


def test_freeze_scales_keeps_limits_already_drawn():
    """Freezing a plot drawn at stored limits leaves them unchanged: a
    reversed limit on two subplots, and a marginal plot whose strips would
    otherwise widen the main panel's limit."""
    cases = [
        (lambda nb: nb.scale('time_s', (600, 0)),
         lambda nb: nb.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2)),
        (lambda nb: nb.scale('rpm', (1000, 2000)),
         lambda nb: nb.plot_marginal(x='rpm', y='torque_nm')),
    ]
    for setup, call in cases:
        nb = _notebook()
        with redirect_stdout(io.StringIO()):
            setup(nb)
            call(nb)
            before = nb.get_scales()
            nb.freeze_scales(exact=False)
        assert all(nb.get_scales()[k] == v for k, v in before.items()), nb.get_scales()


def test_freeze_scales_reads_axes_not_titles():
    """The axis -> parameter map doesn't depend on axis titles: an x_label
    rename and a histogram (no x title, a 'Count' y axis) freeze the right
    parameters, and only those."""
    nb = _notebook()
    nb.x_label = 'Time [s]'
    with redirect_stdout(io.StringIO()):
        nb.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2)
        frozen = nb.freeze_scales(exact=False)
    assert set(frozen) == {'time_s', 'rpm', 'cht_c'}

    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.histogram(x='cht_c', nbins=40)
        frozen = nb.freeze_scales(exact=False)
    assert set(frozen) == {'cht_c'}
    lo, hi = frozen['cht_c']
    data = pd.concat([d.cols(['cht_c'])['cht_c'] for d in nb.sets if d.select])
    assert lo <= data.min() and hi >= data.max()


def test_freeze_scales_options():
    """column narrows what is frozen, overwrite=False keeps existing limits,
    and with no plot drawn nothing happens."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        assert nb.freeze_scales() == {}
        nb.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2)
        assert set(nb.freeze_scales('rpm', exact=False)) == {'rpm'}
        assert set(nb.get_scales()) == {'rpm'}
        nb.scale('rpm', (0, 1))
        frozen = nb.freeze_scales(['rpm', 'cht_c', 'not_drawn'], overwrite=False,
                                  exact=False)
    assert set(frozen) == {'cht_c'} and nb.get_scales('rpm') == {'rpm': (0, 1)}


def test_freeze_scales_falls_back_without_kaleido():
    """When the figure can't be rendered, the default estimates the ranges
    from the plotted values and says so; exact=True raises instead."""
    def broken(self, *a, **k):
        raise RuntimeError('no browser')
    saved = go.Figure.full_figure_for_development
    go.Figure.full_figure_for_development = broken
    try:
        nb = _notebook()
        out = io.StringIO()
        with redirect_stdout(out):
            nb.plot(x='time_s', y='rpm')
            frozen = nb.freeze_scales()
        assert set(frozen) == {'time_s', 'rpm'} and 'estimated' in out.getvalue()
        with redirect_stdout(io.StringIO()):
            with pytest.raises(RuntimeError, match='kaleido'):
                nb.freeze_scales(exact=True)
    finally:
        go.Figure.full_figure_for_development = saved


def test_freeze_scales_exact():
    """With kaleido, the frozen ranges are the ones Plotly drew, and a redraw
    uses them. Skipped where kaleido can't render."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2)
    try:
        full = nb.last_fig.full_figure_for_development(warn=False)
    except Exception as err:
        pytest.skip(f'kaleido cannot render here: {err}')
    with redirect_stdout(io.StringIO()):
        frozen = nb.freeze_scales(exact=True)
    for key, param in (('xaxis', 'time_s'), ('yaxis', 'rpm'), ('yaxis2', 'cht_c')):
        drawn = full.layout[key].range
        # Rounded to ~5 significant digits of the span, not of each end.
        assert np.allclose(frozen[param], drawn, rtol=0,
                           atol=abs(drawn[1] - drawn[0]) * 1e-4), param
    _redraw_carries(nb, lambda n: n.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2),
                    frozen)

    # Legend-only traces (suppress_legends) still count: Plotly's own
    # autorange would skip them and leave a near-empty axis.
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.plot(x='time_s', y='rpm', suppress_legends=True)
        hidden = nb.freeze_scales(exact=True)
    assert np.allclose(hidden['rpm'], frozen['rpm'], rtol=0.05), (hidden, frozen)


def test_subplot_scales():
    """Per-subplot ranges, keyed by parameter like scale(), override scale()
    on whichever axis shows the parameter: None keeps scale()'s limit and
    'auto' drops it."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.scale('egt_c', (0, 1000))
        nb.plot('time_s', 'egt_c', subplot_scales=[
            None, {'egt_c': (100, 200), 'time_s': None},
            {'time_s': (0, 60), 'egt_c': 'auto'}])
    lay = nb.last_fig.layout
    assert tuple(lay.yaxis.range) == (0, 1000)
    assert tuple(lay.yaxis2.range) == (100, 200) and lay.xaxis2.range is None
    assert lay.yaxis3.range is None and tuple(lay.xaxis3.range) == (0, 60)
    assert not lay.annotations                       # scales alone: no titles

    with warnings.catch_warnings(record=True) as caught, \
            redirect_stdout(io.StringIO()):
        warnings.simplefilter('always')
        nb.plot('time_s', ['cht_c', 'egt_c'],
                subplot_scales=[{'cht_c': (0, 300)}, {'cht': (0, 1)}])
    assert any("['cht']" in str(w.message) for w in caught)
    assert tuple(nb.last_fig.layout.yaxis.range) == (0, 300)

    for bad in ([(1, 2)], [{'egt_c': (1, 2, 3)}], {'egt_c': (0, 1)}):
        try:
            nb.plot('time_s', 'egt_c', subplot_scales=bad)
        except TypeError:
            pass
        else:
            raise AssertionError(f'subplot_scales={bad!r} should raise')


def test_subplot_sets_queries_and_scales_together():
    """The three lists line up panel by panel, need the same length, are
    recorded in their JSON form, and are ignored (with a warning) by by='sets'."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.plot('time_s', 'egt_c', subplot_sets=['0:2', 3],
                subplot_queries=[None, 'rpm > 2000'], subplot_scales=[None, {'egt_c': (0, 900)}])
    fig = nb.last_fig
    assert [a.text for a in fig.layout.annotations][:2] == ['Sets 0, 1', 'Set 3 · rpm > 2000']
    assert tuple(fig.layout.yaxis2.range) == (0, 900)
    assert nb._last_plot_call['kwargs']['subplot_scales'] == [None, {'egt_c': [0, 900]}]

    try:
        nb.plot('time_s', 'egt_c', subplot_sets=[0, 1], subplot_queries=['rpm > 1'])
    except ValueError as e:
        assert 'same number of entries' in str(e)
    else:
        raise AssertionError('mismatched lists should raise')

    with warnings.catch_warnings(record=True) as caught, \
            redirect_stdout(io.StringIO()):
        warnings.simplefilter('always')
        nb.plot('time_s', 'egt_c', by='sets', subplot_queries=['rpm > 1'],
                subplot_scales=[{'egt_c': (0, 1)}])
    said = [str(w.message) for w in caught]
    assert any('ignores subplot_queries' in s for s in said)
    assert any('ignores subplot_scales' in s for s in said)


def test_subplot_queries_and_scales_session():
    """A saved session replays them, and a column whitelist keeps the columns
    a subplot query names."""
    nb = _notebook()
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        nb.plot('time_s', 'cht_c', subplot_queries=['rpm > 3000', None],
                subplot_scales=[{'cht_c': (0, 300)}, None])
        path = Path(tmp) / 'session.json'
        nb.save_session(path, embed_data='all', parms=['time_s', 'cht_c'])

        fresh = UnichartNotebook()
        fresh.set_copy_buttons(False)
        fresh.load_session(path)
    assert 'rpm' in fresh.sets[0].columns
    assert [len(t.x) for t in fresh.last_fig.data] == [len(t.x) for t in nb.last_fig.data]
    assert tuple(fresh.last_fig.layout.yaxis.range) == (0, 300)


def _axis_titles(fig, cells, secondary_y=False):
    """``(x title, y title)`` of each ``(row, col)`` subplot in ``cells``."""
    subs = [fig.get_subplot(r, c, secondary_y=secondary_y) for r, c in cells]
    return [(s.xaxis.title.text, s.yaxis.title.text) for s in subs]


def test_axis_labels():
    """labels='all' (the default) titles every subplot; 'auto' keeps a title
    its column / row shares only on the outer subplot, and 'outer' keeps only
    those whatever the others say."""
    nb = _notebook()
    cells = [(1, 1), (1, 2), (2, 1)]
    y = ['cht_c', 'egt_c', 'rpm']
    with redirect_stdout(io.StringIO()):
        nb.plot('time_s', y, ncols=2)
    assert _axis_titles(nb.last_fig, cells) == [('time_s', v) for v in y]

    with redirect_stdout(io.StringIO()):
        nb.plot('time_s', y, ncols=2, labels='auto')
    # Column 1's x title moves to its bottom subplot; column 2's single
    # subplot is its bottom one. Row 1's y titles differ, so both stay.
    assert _axis_titles(nb.last_fig, cells) == [
        (None, 'cht_c'), ('time_s', 'egt_c'), ('time_s', 'rpm')]
    assert nb._last_plot_call['kwargs']['labels'] == 'auto'

    with redirect_stdout(io.StringIO()):
        nb.plot('time_s', y, ncols=2, labels='outer')
    assert _axis_titles(nb.last_fig, cells) == [
        (None, 'cht_c'), ('time_s', None), ('time_s', 'rpm')]

    nb.y_label = 'Temperature'
    with redirect_stdout(io.StringIO()):
        nb.plot('time_s', ['cht_c', 'egt_c'], labels='auto')
    assert _axis_titles(nb.last_fig, [(1, 1), (1, 2)]) == [
        ('time_s', 'Temperature'), ('time_s', None)]

    try:
        nb.plot('time_s', y, labels='shared')
    except ValueError as e:
        assert 'shared' in str(e)
    else:
        raise AssertionError('an unknown labels mode should raise')


def test_axis_labels_by_sets_and_elsewhere():
    """by='sets' places its secondary y title on the last subplot of each row;
    'ymult' warns that it ignores labels; bar keeps its outer titles."""
    nb = _notebook()
    cells = [(1, 1), (1, 2), (2, 1), (2, 2)]
    with redirect_stdout(io.StringIO()):
        nb.plot('time_s', ['cht_c', 'egt_c'], by='sets', ncols=2, labels='auto')
    fig = nb.last_fig
    assert _axis_titles(fig, cells) == [
        (None, 'cht_c'), (None, None), ('time_s', 'cht_c'), ('time_s', None)]
    assert [y2 for _, y2 in _axis_titles(fig, cells, secondary_y=True)] == [
        None, 'egt_c', None, 'egt_c']

    with redirect_stdout(io.StringIO()):
        nb.plot('time_s', ['cht_c', 'egt_c'], by='sets', ncols=2)
    assert {t for pair in _axis_titles(nb.last_fig, cells) for t in pair} == {
        'time_s', 'cht_c'}

    with warnings.catch_warnings(record=True) as caught, \
            redirect_stdout(io.StringIO()):
        warnings.simplefilter('always')
        nb.plot('time_s', ['cht_c', 'egt_c'], by='ymult', labels='outer')
    assert any("ignores labels='outer'" in str(w.message) for w in caught)

    with redirect_stdout(io.StringIO()):
        nb.bar('phase', ['fuel_kgh', 'eta_pct', 'rpm'], ncols=2)
    assert [x for x, _ in _axis_titles(nb.last_fig, [(1, 1), (1, 2), (2, 1)])] == [
        None, 'phase', 'phase']


def test_formatting_and_decorations():
    def call(nb):
        nb.var_format('cht_c', color='firebrick', linestyle='--')
        nb.color(0, 'black')
        nb.marker('all', 'o')
        nb.markersize('all', 4)
        nb.line('cht_c', 150, color='firebrick', linestyle='--', label='limit')
        nb.highlight('time_s', (300, 450), color='orange', alpha=0.12)
        nb.plot(x='time_s', y='cht_c')
    _draw(call)


def test_markersize_zero_hides_markers():
    """markersize 0 turns a set's (or a variable's) markers off, as marker
    'none' does, in every builder that draws points."""
    def modes(nb, call):
        with redirect_stdout(io.StringIO()):
            call()
        return {tr.name: tr.mode for tr in nb.last_fig.data
                if tr.type in ('scatter', 'scattergl', 'scatterpolar')}

    nb = _notebook()
    nb.markersize(0, 0)
    got = modes(nb, lambda: nb.plot(x='time_s', y='cht_c'))
    off = [m for n, m in got.items() if n.startswith('0:')]
    assert off and all('markers' not in m for m in off), got
    assert any('markers' in m for n, m in got.items() if not n.startswith('0:')), got

    nb.linestyle(0, '-')
    got = modes(nb, lambda: nb.plot(x='time_s', y='cht_c'))
    assert all(m == 'lines' for n, m in got.items() if n.startswith('0:')), got

    nb.markersize('all', 0)
    for call in (lambda: nb.plot(x='time_s', y='cht_c', by='sets'),
                 lambda: nb.plot_marginal(x='rpm', y='torque_nm'),
                 lambda: nb.polar(x='time_s', y='rpm')):
        got = modes(nb, call)
        assert got and all('markers' not in m for m in got.values()), got

    nb = _notebook()
    nb.markersize('cht_c', 0)
    got = modes(nb, lambda: nb.plot_ymult(x='time_s', y=['cht_c', 'rpm']))
    assert all('markers' not in m for n, m in got.items() if 'cht_c' in n), got
    assert any('markers' in m for n, m in got.items() if 'rpm' in n), got


def test_full_legend_with_reference_line():
    """The full-legend fit (what save_png and static images use) counts a
    reference line's legend entry — a shape, so plotly>=5.16."""
    def call(nb):
        nb.set_default_format(legend_scroll=False)
        nb.line('cht_c', 150, color='firebrick', legend='CHT limit')
        nb.plot(x='time_s', y='cht_c')
    _draw(call)


def _custom_entries(fig):
    """The legend_entry traces: legend-only, one None point each (an ``r``
    point on a polar plot, an ``x`` one elsewhere)."""
    def one_none(tr):
        pts = getattr(tr, 'r' if tr.type == 'scatterpolar' else 'x', None)
        return pts is not None and len(pts) == 1 and pts[0] is None
    return {tr.name: tr for tr in fig.data if one_none(tr)}


def test_custom_legend_entries():
    """legend_entry() puts entries no set draws into every plot's legend,
    styled as asked, ordered around the sets, and edited or removed by name."""
    nb = _notebook()
    nb.legend_entry('Spec limit', color='red', linestyle='--')
    nb.legend_entry('Test point', marker='x')                  # marker only
    nb.legend_entry('Model', marker='circle-open', linestyle='-', linewidth=3)
    nb.legend_entry('Note', linestyle='none')                  # text only
    nb.legend_entry('Key', position='start', color='teal', marker='s')
    for method, call in PLOT_CALLS.items():
        if method == 'table':                   # a go.Table: no legend
            continue
        with redirect_stdout(io.StringIO()):
            call(nb)
        entries = _custom_entries(nb.last_fig)
        assert list(entries) == ['Spec limit', 'Test point', 'Model', 'Note',
                                 'Key'], method
        ranks = [tr.legendrank for tr in nb.last_fig.data
                 if tr.name not in entries and tr.legendrank is not None]
        assert entries['Key'].legendrank < min(ranks, default=1000), method
        assert entries['Spec limit'].legendrank > max(ranks, default=1000), method

    entries = _custom_entries(nb.last_fig)
    assert entries['Spec limit'].mode == 'lines'
    assert entries['Spec limit'].line.dash == 'dash'
    assert entries['Test point'].mode == 'markers'
    assert entries['Model'].mode == 'lines+markers'
    assert entries['Model'].marker.symbol == 'circle-open'
    assert entries['Model'].line.width == 3
    assert entries['Note'].mode == 'none'
    assert entries['Key'].marker.color == 'teal'
    # No color given: the legend's text color, so it follows dark mode.
    assert entries['Test point'].marker.color == 'black'
    with redirect_stdout(io.StringIO()):
        nb.toggle_darkmode(True)
        nb.plot(x='time_s', y='cht_c')
    assert _custom_entries(nb.last_fig)['Test point'].marker.color == 'white'

    # Edit one field, rename in place, remove, list.
    nb.legend_entry('Spec limit', color='orange')
    assert nb.legend_entries['Spec limit']['linestyle'] == 'dash'
    nb.legend_entry('Spec limit', rename='Redline')
    nb.legend_entry('Note', 'reset')
    listing = nb.legend_entry()
    assert list(listing) == ['Redline', 'Test point', 'Model', 'Key']
    assert listing['Redline']['color'] == 'orange'
    listing['Redline']['color'] = 'pink'                      # a copy
    assert nb.legend_entries['Redline']['color'] == 'orange'

    # Nothing to toggle: they stay lit when the sets start hidden, and go
    # with the legend.
    nb.suppress_legends = True
    with redirect_stdout(io.StringIO()):
        nb.plot(x='time_s', y='cht_c')
    assert {tr.visible for tr in _custom_entries(nb.last_fig).values()} == {True}
    assert {tr.visible for tr in nb.last_fig.data
            if tr.name not in listing} == {'legendonly'}
    with redirect_stdout(io.StringIO()):
        nb.plot(x='time_s', y='cht_c', legend='off')
    assert not _custom_entries(nb.last_fig)

    with redirect_stdout(io.StringIO()):
        nb.reset_format('lines')
        assert nb.legend_entries
        nb.reset_format('legend_entries')
    assert nb.legend_entries == {}


def test_custom_legend_entry_checks():
    """A bad legend_entry() argument raises and stores nothing; Plotly's own
    marker and dash names are accepted alongside Matplotlib's."""
    nb = _notebook()
    nb.legend_entry('A', color='red')
    for bad in (lambda: nb.legend_entry('B', 'red'),          # not a style slot
                lambda: nb.legend_entry('B', color='not-a-color'),
                lambda: nb.legend_entry('B', marker='q'),
                lambda: nb.legend_entry('B', linestyle='~'),
                lambda: nb.legend_entry('B', markersize=0),
                lambda: nb.legend_entry('B', position='middle'),
                lambda: nb.legend_entry('A', color='blue', marker='q'),
                lambda: nb.legend_entry('A', rename='all'),
                lambda: nb.legend_entry('missing', rename='C'),
                lambda: nb.legend_entry('A', 'reset', color='red')):
        try:
            bad()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError('expected an error')
    assert nb.legend_entries == {'A': {
        'color': 'red', 'marker': None, 'linestyle': 'solid',
        'markersize': None, 'linewidth': None, 'position': 'end'}}
    nb.legend_entry('B', marker='star-triangle-up-open', linestyle='longdashdot')
    nb.legend_entry('B', linestyle='5px,3px')
    try:
        nb.legend_entries = {'C': {'color': 'not-a-color'}}
    except ValueError:
        pass
    else:
        raise AssertionError('expected an error')
    assert list(nb.legend_entries) == ['A', 'B']
    nb.legend_entry('all', 'reset')
    assert nb.legend_entries == {}
    # Assigning follows legend_entry's rule: a marker alone draws no line.
    nb.legend_entries = {'Z': {'marker': 'o'}}
    assert nb.legend_entries['Z']['marker'] == 'circle'
    assert nb.legend_entries['Z']['linestyle'] is None


def test_custom_legend_entries_session():
    """Entries are saved with the session; a session saved before they
    existed leaves the current ones alone."""
    nb = _notebook()
    nb.legend_entry('Spec limit', color='red', linestyle='--')
    nb.legend_entry('Key', position='start', marker='x')
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        path = Path(tmp) / 'session.json'
        nb.plot(x='time_s', y='cht_c')
        nb.save_session(path, data=True)
        fresh = UnichartNotebook()
        fresh.load_session(path)
        assert fresh.legend_entries == nb.legend_entries
        assert list(fresh.legend_entries) == ['Spec limit', 'Key']
        assert set(_custom_entries(fresh.last_fig)) == {'Spec limit', 'Key'}

        session = json.loads(path.read_text())
        del session['notebook']['legend_entries']
        path.write_text(json.dumps(session))
        older = _notebook()
        older.legend_entry('Mine')
        older.load_session(path)
    assert list(older.legend_entries) == ['Mine']


def test_hue_and_polynomial_trend():
    def call(nb):
        nb.select(3)
        nb.hue(3, 'eta_pct')
        nb.reg_order('all', 2)
        nb.plot(x='rpm', y='torque_nm')
    _draw(call)


def test_delta_sets_plot():
    def call(nb):
        before = len(nb.list_sets(output='df'))
        nb.delta(base_idx=0, study_indices=[1, 2], align_on='time_s',
                 delta_parms=['cht_c', 'eta_pct'])
        assert len(nb.list_sets(output='df')) == before + 2
        nb.select([before, before + 1])
        nb.plot(x='time_s', y=['DL_cht_c', 'DLPCT_eta_pct'])
    _draw(call)


def test_delta_gives_dlpct_the_percent_unit():
    """delta() always sets '%' on each DLPCT_ column; a DL_ column takes its
    parameter's unit, unless it already has one."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.unit({'DLPCT_cht_c': 'pct', 'cht_c': '°C', 'rpm': 'rpm', 'DL_rpm': 'rev/min'})
        nb.delta(base_idx=0, study_indices=1, align_on='time_s',
                 delta_parms=['cht_c', 'eta_pct', 'rpm'])
        nb.select(len(nb.sets) - 1)
    assert nb.axis_units == {
        'cht_c': '°C', 'DL_cht_c': '°C', 'DLPCT_cht_c': '%',
        'DLPCT_eta_pct': '%',
        'rpm': 'rpm', 'DL_rpm': 'rev/min', 'DLPCT_rpm': '%'}
    got = _suffixes(nb, lambda n: n.plot(x='time_s', y=['DL_eta_pct', 'DLPCT_eta_pct']))
    assert (got['yaxis'], got['yaxis2']) == (None, '%'), got


def test_delta_multi_key_and_match_modes():
    """align_on takes several keys (a flight envelope); match= picks nearest,
    interp, exact or positional pairing. A study 2% above a linear base reads
    exactly 2% under N-D linear interpolation, at off-grid study points."""
    f = lambda h, m: 1000 + 0.01 * h + 500 * m
    A, M = np.meshgrid(np.arange(0, 40001, 5000), np.arange(0.3, 0.91, 0.1))
    base = pd.DataFrame({'altitude': A.ravel(), 'mach_number': M.ravel()})
    base['thrust'] = f(base.altitude, base.mach_number)
    rng = np.random.default_rng(0)
    study = pd.DataFrame({'altitude': rng.uniform(2000, 38000, 30),
                          'mach_number': rng.uniform(0.35, 0.85, 30)})
    study['thrust'] = 1.02 * f(study.altitude, study.mach_number)
    with redirect_stdout(io.StringIO()):
        nb = UnichartNotebook()
        nb.set_copy_buttons(False)
        nb.load_df(base, title='base')
        nb.load_df(study, title='study')
        keys = ['altitude', 'mach_number']
        interp = nb.delta(0, 1, align_on=keys, delta_parms='thrust', match='interp')[0]
        near = nb.delta(0, 1, align_on=keys, delta_parms='thrust', keep_parms=True)[0]
        tight = nb.delta(0, 1, align_on=keys, delta_parms='thrust',
                         tolerance={'altitude': 1, 'mach_number': 0.001})[0]
        grid = nb.delta(0, 1, align_on=keys, delta_parms='thrust',
                        x_ins=[(10000, 0.5), (50000, 0.5)])[0]
        row = nb.delta(0, 1, match='row', delta_parms='thrust')[0]
    np.testing.assert_allclose(interp.df['DLPCT_thrust'], 2.0)
    assert list(interp.df.columns[:2]) == keys
    assert near.df['thrust_BASE'].isin(base['thrust']).all()
    assert tight.df['DL_thrust'].isna().all()
    assert grid.df['DLPCT_thrust'].iloc[0] == pytest.approx(2.0)
    assert np.isnan(grid.df['DLPCT_thrust'].iloc[1])     # outside the envelope
    assert len(row.df) == len(study)
    assert interp.delta_sets['align_on'] == keys
    assert interp.delta_sets['match'] == 'interp'


def test_summary_and_table_frames():
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        summary = nb.summary(cols=['rpm', 'eta_pct'], output='df')
        table = nb.table(cols=['rpm', 'eta_pct'], output='df')
    assert isinstance(summary, pd.DataFrame) and not summary.empty
    assert isinstance(table, pd.DataFrame) and not table.empty


def test_table_copy_query_button():
    """table()'s toolbar gets a Copy query button, and the page gets each
    column's query spelling and raw kind (its cells are display text by
    then); summary() shares the widget but has no data columns to query."""
    import unichart._core as core
    nb = _notebook()
    shown = []
    real_display, core.display = core.display, shown.append
    try:
        with redirect_stdout(io.StringIO()):
            nb.table(cols=['phase', 'rpm'])
            nb.summary(cols=['rpm'])
            odd = pd.DataFrame({'</script>': [1.0]})
            nb._display_html_table(odd, query_cols=nb._query_columns(odd))
    finally:
        core.display = real_display
    table_html, summary_html, odd_html = (obj.data for obj in shown)

    assert '<button class="uc-query-btn"' in table_html
    assert ('var QUERY_COLS = [{"ref": "Set", "kind": "num"}, '
            '{"ref": "Dataset", "kind": "str"}, {"ref": "phase", "kind": "str"}, '
            '{"ref": "rpm", "kind": "num"}];') in table_html
    assert '<button class="uc-query-btn"' not in summary_html
    assert 'var QUERY_COLS = null;' in summary_html
    # A column name can't close the script tag early.
    assert odd_html.count('</script>') == 1

    frame = pd.DataFrame({'rpm': [1.0, None], 'Power (kW)': [1, 2],
                          'class': ['001', None], 'ok': [True, False],
                          'when': pd.to_datetime(['2024-01-05', None])})
    assert UnichartNotebook._query_columns(frame) == [
        {'ref': 'rpm', 'kind': 'num'}, {'ref': '`Power (kW)`', 'kind': 'num'},
        {'ref': '`class`', 'kind': 'str'}, {'ref': 'ok', 'kind': 'bool'},
        {'ref': 'when', 'kind': 'other'}]


def test_copy_button_shows_with_its_figure():
    """The ⧉ copy button belongs to the figure's display, not to the plot
    call: a plot that is never shown leaves no button behind, and a figure
    shown again (display(fig), fig.show(), uc.last_fig) gets one each time."""
    import copy
    import pickle

    import plotly.io as pio
    from plotly.basedatatypes import BaseFigure

    shown = []
    real_button = UnichartNotebook.__dict__['_display_copy_button']
    real_display, real_show = BaseFigure._ipython_display_, pio.show
    UnichartNotebook._display_copy_button = staticmethod(lambda: shown.append('button'))
    BaseFigure._ipython_display_ = lambda fig: shown.append('plot')
    pio.show = lambda fig, *args, **kwargs: shown.append('plot')
    try:
        nb = _notebook()
        with redirect_stdout(io.StringIO()):
            nb.set_copy_buttons(True)
            nb.plot(x='rpm', y='torque_nm')
            fig = nb.plot(x='rpm', y='eta_pct')
        assert shown == [], 'plotting alone must display nothing'
        assert isinstance(fig, go.Figure)
        fig._ipython_display_()
        fig.show()
        assert shown == ['button', 'plot'] * 2

        # Switched to the button class in place, the figure still edits,
        # copies and pickles like any other. Checked before the next plot,
        # which empties this one to free memory (_clear_last_fig).
        fig.update_layout(title_text='edited')
        fig.data[0].name = 'renamed'
        assert fig.layout.title.text == 'edited'
        assert json.loads(fig.to_json())['data'][0]['name'] == 'renamed'
        for twin in (copy.deepcopy(fig), pickle.loads(pickle.dumps(fig))):
            assert type(twin) is type(fig)
            assert json.loads(twin.to_json()) == json.loads(fig.to_json())

        shown.clear()
        with redirect_stdout(io.StringIO()):
            nb.set_copy_buttons(False)
            plain = nb.plot(x='rpm', y='eta_pct')
        assert type(plain) is go.Figure
        plain._ipython_display_()
        assert shown == ['plot']
    finally:
        UnichartNotebook._display_copy_button = real_button
        BaseFigure._ipython_display_, pio.show = real_display, real_show


def test_styles_and_dark_mode():
    def call(nb):
        nb.set_plot_style('plotly')
        nb.toggle_darkmode(True)
        nb.set_plot_size(5, 3)                 # inches, like figsize
        nb.plot(x='time_s', y=['torque_nm', 'eta_pct'])
    _draw(call)


def test_session_round_trip():
    """save_session → load_session restores the sets and redraws the plot."""
    nb = _notebook()
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        nb.select([0, 2])
        nb.color(0, 'red')
        nb.plot(x='time_s', y='rpm')
        path = Path(tmp) / 'session.json'
        nb.save_session(path, data=True)

        fresh = UnichartNotebook()
        fresh.set_copy_buttons(False)
        fresh.load_session(path)
    assert len(fresh.list_sets(output='df')) == len(nb.list_sets(output='df'))
    assert isinstance(fresh.last_fig, go.Figure)
    assert len(fresh.last_fig.data) == len(nb.last_fig.data)


TOP_BAND_CALLS = {
    'plot': lambda nb, **k: nb.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2, **k),
    'plot_ymult': lambda nb, **k: nb.plot_ymult(x='time_s', y=['rpm', 'cht_c'], **k),
    'plot_marginal': lambda nb, **k: nb.plot_marginal(x='rpm', y='torque_nm', **k),
    'bar': lambda nb, **k: nb.bar(x='phase', y='fuel_kgh', agg='mean', **k),
    'bar dataset_x': lambda nb, **k: nb.bar(y=['fuel_kgh', 'egt_c'], by='dataset_x', **k),
    'box': lambda nb, **k: nb.box(x='phase', y='eta_pct', **k),
    'histogram': lambda nb, **k: nb.histogram(x='cht_c', nbins=40, **k),
    'contour': lambda nb, **k: nb.contour(x='rpm', y='torque_nm', z='eta_pct', **k),
    'polar': lambda nb, **k: nb.polar(x='time_s', y='rpm', **k),
}


def _drawn(call, **kw):
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        call(nb, **kw)
    return nb.last_fig


def test_suptitle_and_legend_off_free_the_top_band():
    """suptitle=False draws no title and legend='off' no legend, for every
    plot method, and each gives its room back: the top margin shrinks with
    each one switched off, down to a small pad (plus any subplot titles)."""
    for name, call in TOP_BAND_CALLS.items():
        full = _drawn(call)
        untitled = _drawn(call, suptitle=False)
        unlisted = _drawn(call, legend='off')
        bare = _drawn(call, suptitle=False, legend='off')
        assert full.layout.title.text and not untitled.layout.title.text, name
        assert unlisted.layout.showlegend is False, name
        assert untitled.layout.margin.t < full.layout.margin.t, name
        assert unlisted.layout.margin.t < full.layout.margin.t, name
        assert bare.layout.margin.t < min(untitled.layout.margin.t,
                                          unlisted.layout.margin.t), name
        assert bare.layout.margin.t <= 40, (name, bare.layout.margin.t)


def test_suptitle_and_legend_off_as_notebook_defaults():
    """nb.suptitle = False and set_default_format(legend='off') reach every
    later plot; a call's own suptitle / legend still wins."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.suptitle = False
        nb.set_default_format(legend='off')
        for call in (lambda: nb.bar(x='phase', y='fuel_kgh', agg='mean'),
                     lambda: nb.histogram(x='cht_c'),
                     lambda: nb.plot(x='time_s', y='rpm')):
            call()
            assert not nb.last_fig.layout.title.text
            assert nb.last_fig.layout.showlegend is False
        nb.plot(x='time_s', y='rpm', suptitle='Mine', legend='above')
    assert nb.last_fig.layout.title.text == 'Mine'
    assert nb.last_fig.layout.showlegend is not False

    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        path = Path(tmp) / 'session.json'
        nb.save_session(path)
        fresh = _notebook()
        fresh.load_session(path, replay=False)
    assert fresh.suptitle is False


def test_legend_argument_checked():
    """The plot methods refuse a legend placement they don't know."""
    nb = _notebook()
    for call in (lambda: nb.bar(x='phase', y='fuel_kgh', legend='left'),
                 lambda: nb.plot(x='time_s', y='rpm', legend='below')):
        with redirect_stdout(io.StringIO()):
            with pytest.raises(ValueError, match='legend'):
                call()


def test_right_legend_clears_anchored_second_axis():
    """With two variables the second y axis sits in the right margin; a
    legend='right' goes beyond its labels instead of on top of them."""
    for call in (lambda nb: nb.plot_ymult(x='time_s', y=['rpm', 'cht_c'], legend='right'),
                 lambda nb: nb.bar(y=['fuel_kgh', 'egt_c'], by='dataset_x', legend='right')):
        fig = _drawn(call)
        m = fig.layout.margin
        inner = fig.layout.width - (80 if m.l is None else m.l) - m.r
        axis_px = (fig.layout.legend.x - 1) * inner
        assert axis_px > 30, axis_px          # past the axis's tick labels
        assert m.r >= axis_px + 150           # and the margin holds both


def test_right_legend_clears_colorbars():
    """A legend='right' goes beyond the colorbars in the right margin (a
    contour's z, a numeric hue) instead of on top of them."""
    def contour(nb):
        nb.select(0)
        nb.contour(x='rpm', y='torque_nm', z='eta_pct', legend='right', overlay_sets=1)
    for call in (contour,
                 lambda nb: nb.plot(x='time_s', y='rpm', hue='cht_c', legend='right')):
        fig = _drawn(lambda nb, **k: call(nb))
        bars = [tr.colorbar.x if tr.colorbar.x is not None else 1.02
                for tr in fig.data if getattr(tr, 'showscale', None) is True]
        bars += [ca.colorbar.x for k, ca in fig.layout.to_plotly_json().items()
                 if k.startswith('coloraxis') for ca in [fig.layout[k]]]
        m = fig.layout.margin
        inner = fig.layout.width - (80 if m.l is None else m.l) - m.r
        gap_px = (fig.layout.legend.x - max(bars)) * inner
        assert gap_px >= 70, gap_px


def test_pinned_plot_size_keeps_panels_when_top_band_freed():
    """With set_plot_size pinned, switching the title and legend off makes
    the figure shorter by the freed band; the panels keep their size."""
    figs = []
    for kw in ({}, dict(suptitle=False, legend='off')):
        nb = _notebook()
        with redirect_stdout(io.StringIO()):
            nb.set_plot_size(6, 4)
            nb.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2, **kw)
        figs.append(nb.last_fig)
    full, bare = figs
    freed = full.layout.margin.t - bare.layout.margin.t
    assert freed > 50
    assert abs((full.layout.height - bare.layout.height) - freed) < 1


GRID = dict(x='time_s', y=['rpm', 'torque_nm', 'cht_c', 'eta_pct'], ncols=2)


def _grid_domains(fig):
    """Where each panel of a 2x2 grid sits, which is what the gaps decide."""
    return [(tuple(fig.layout[f'xaxis{i}'].domain),
             tuple(fig.layout[f'yaxis{i}'].domain)) for i in ('', 2, 3, 4)]


def test_spacing_attributes_draw_like_the_arguments():
    """nb.hspace / nb.vspace draw what hspace= / vspace= draw, and a per-call
    value still wins over them."""
    builtin = _grid_domains(_draw(lambda nb: nb.plot(**GRID)))
    per_call = _grid_domains(_draw(
        lambda nb: nb.plot(**GRID, hspace=110, vspace='90px')))
    assert per_call != builtin

    def standing(nb):
        nb.hspace, nb.vspace = 110, '90px'
        nb.plot(**GRID)
    assert _grid_domains(_draw(standing)) == per_call

    def overridden(nb):
        nb.hspace, nb.vspace = 300, 300
        nb.plot(**GRID, hspace=110, vspace='90px')
    assert _grid_domains(_draw(overridden)) == per_call


# Attribute: (a good value, values its check must refuse).
PLOT_DEFAULT_ATTRS = {
    'hspace': (110, (-5, 'wide', True, [80])),
    'vspace': ('40px', (-1, 'tall')),
    'ncols': (2, (0, 1.5, True, '2')),
    'nrows': (3, (-1, 2.0)),
    'legend_scroll': (False, (0, 'no')),
    'suppress_legends': (True, (1, 'yes')),
    'title_gap': (20, (-1, 'wide', True)),
    'legend_gap': (24.5, (-3, '20px', False)),
}


def _refuses(nb, attr, bad):
    """Assigning ``bad`` raises and leaves the setting as it was."""
    before = getattr(nb, attr)
    try:
        setattr(nb, attr, bad)
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError(f'nb.{attr} = {bad!r} was accepted')
    assert getattr(nb, attr) == before, f'nb.{attr} changed on a refused value'


def _session_copy(nb):
    """A fresh notebook restored from ``nb``'s saved session."""
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        path = Path(tmp) / 'session.json'
        nb.save_session(path, data=True)
        fresh = UnichartNotebook()
        fresh.load_session(path)
    return fresh


def test_plot_default_attributes():
    """Each attribute is its set_default_format argument's setting: checked on
    assignment, cleared by None or reset_format('defaults'), kept by sessions."""
    nb = _notebook()
    for attr, (good, bads) in PLOT_DEFAULT_ATTRS.items():
        assert getattr(nb, attr) is None, attr
        other = _notebook()
        other.set_default_format(**{attr: good})
        assert getattr(other, attr) == good, attr
        setattr(nb, attr, good)
        assert nb._plot_defaults[attr] == good, attr
        for bad in bads:
            _refuses(nb, attr, bad)

    fresh = _session_copy(nb)
    for attr, (good, _) in PLOT_DEFAULT_ATTRS.items():
        assert getattr(fresh, attr) == good, attr
    # The store's session key is 'plot_defaults', now also a method's name:
    # restoring it must not shadow the method.
    assert fresh.plot_defaults() == {}

    nb.hspace = None
    assert nb.hspace is None and nb.vspace == '40px'
    with redirect_stdout(io.StringIO()):
        nb.reset_format('defaults')
    assert all(getattr(nb, attr) is None for attr in PLOT_DEFAULT_ATTRS)


def test_grid_and_legend_attributes_draw_like_the_arguments():
    four = dict(x='time_s', y=['rpm', 'torque_nm', 'cht_c', 'eta_pct'])
    per_call = _grid_domains(_draw(lambda nb: nb.plot(**four, ncols=1)))
    assert per_call != _grid_domains(_draw(lambda nb: nb.plot(**four)))

    def standing(nb):
        nb.ncols = 1
        nb.plot(**four)
    assert _grid_domains(_draw(standing)) == per_call

    def hidden(nb):
        nb.suppress_legends = True
        nb.plot(**four)
    assert {tr.visible for tr in _draw(hidden).data} == {'legendonly'}


def test_figsize_attribute():
    nb = _notebook()
    assert nb.figsize == (12, 8)
    nb.figsize = [10, 6]
    assert nb.figsize == (10, 6)             # stored as a tuple, like the method's
    for bad in ('big', (10,), (10, 6, 1), (10, -1), (True, 5)):
        _refuses(nb, 'figsize', bad)
    nb.set_default_format(figsize=(9, 5))
    assert nb.figsize == (9, 5)
    assert _session_copy(nb).figsize == (9, 5)
    nb.figsize = None
    assert nb.figsize == (12, 8)

    def standing(nb):
        nb.figsize = (10, 6)
        nb.plot(x='time_s', y='rpm')
    fig = _draw(standing)
    per_call = _draw(lambda nb: nb.plot(x='time_s', y='rpm', figsize=(10, 6)))
    size = (fig.layout.width, fig.layout.height)
    assert size == (per_call.layout.width, per_call.layout.height)
    assert size != (1200, 800)


def test_plot_style_attribute():
    """nb.plot_style = 'plotly' is set_plot_style('plotly'), minus the message:
    same figure, loaded sets restyled too."""
    def by_attr(nb):
        out = io.StringIO()
        with redirect_stdout(out):
            nb.plot_style = 'plotly'
        assert out.getvalue() == '', 'the attribute printed'
        nb.plot(x='time_s', y='rpm')

    def by_method(nb):
        nb.set_plot_style('plotly')
        nb.plot(x='time_s', y='rpm')
    assert _draw(by_attr).to_json() == _draw(by_method).to_json()

    nb = _notebook()
    assert nb.plot_style == 'matplotlib'
    nb.plot_style = 'plotly'
    assert nb.sets[0].color == '#636EFA'     # Plotly's palette, not tab10
    assert _session_copy(nb).plot_style == 'plotly'
    for bad in ('seaborn', 3, ['plotly']):
        _refuses(nb, 'plot_style', bad)
    nb.plot_style = 'mpl'
    assert nb.plot_style == 'matplotlib'
    nb.plot_style = 'plotly'
    nb.plot_style = None
    assert nb.plot_style == 'matplotlib'


def test_font_size_attributes():
    nb = _notebook()
    assert nb.legend_size is None
    nb.legend_size = 'large'
    other = _notebook()
    with redirect_stdout(io.StringIO()):
        other.set_font_sizes(legend='large')
    assert nb.legend_size == other.legend_size == 14.0
    assert nb.get_font_sizes()['legend'] == 14.0
    for bad in ('gigantic', 0, -3, True):
        _refuses(nb, 'legend_size', bad)

    nb.axes_tick_size = 11
    assert _session_copy(nb).axes_tick_size == 11.0
    nb.axes_tick_size = 'reset'
    assert nb.axes_tick_size is None
    with redirect_stdout(io.StringIO()):
        nb.reset_format('fonts')
    assert nb.legend_size is None

    def standing(nb):
        nb.legend_size = 'large'
        nb.plot(x='time_s', y='rpm')
    assert _draw(standing).layout.legend.font.size == 14.0

    # set_font_sizes checks once, not again through the attribute's setter.
    with warnings.catch_warnings(record=True) as caught, redirect_stdout(io.StringIO()):
        warnings.simplefilter('always')
        nb.set_font_sizes(legend=80)
    assert len([w for w in caught if 'unusually large' in str(w.message)]) == 1


def test_font_sizes_reach_hue_colorbars_and_group_titles():
    """colorbar_size reaches a numeric hue's colorbar, which lives on a layout
    coloraxis rather than a trace, and legend_size a grouped legend's titles."""
    def hue(nb):
        nb.set_font_sizes(colorbar=21, legend=17)
        nb.plot('time_s', 'cht_c', hue='rpm')
    fig = _draw(hue)
    used = {t.marker.coloraxis for t in fig.data if t.marker.coloraxis}
    assert used
    for ca in used:
        cb = fig.layout[ca].colorbar
        assert cb.tickfont.size == cb.title.font.size == 21

    def no_hue(nb):
        nb.set_font_sizes(colorbar=21)
        nb.plot('time_s', 'cht_c')
    assert not _draw(no_hue).layout.coloraxis.to_plotly_json()   # unused: left alone

    def grouped(nb):
        nb.set_font_sizes(legend=17)
        nb.plot_ymult('time_s', ['cht_c', 'egt_c'])
    legend = _draw(grouped).layout.legend
    assert legend.font.size == legend.grouptitlefont.size == 17


def test_plot_size_attribute():
    """nb.plot_size is set_plot_size's setting, in the same inches."""
    nb = _notebook()
    assert nb.plot_size is None
    nb.set_plot_size(4.6, 3.0)
    assert nb.plot_size == (4.6, 3.0)         # what was set, not ~460 px

    def by_attr(nb):
        nb.plot_size = (4.6, 3)
        nb.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2)

    def by_method(nb):
        nb.set_plot_size(4.6, 3)
        nb.plot(x='time_s', y=['rpm', 'cht_c'], ncols=2)
    a, b = _draw(by_attr), _draw(by_method)
    assert (a.layout.width, a.layout.height) == (b.layout.width, b.layout.height)
    assert a.layout.width > 900               # two 4.6in panels, not 4.6px ones

    for bad in ('big', (4.6,), (4.6, 3, 1), (0, 3), (-1, 3), ('4', 3), (True, 3)):
        _refuses(nb, 'plot_size', bad)
    nb.plot_size = [5, None]                  # width only; a list is fine
    assert nb.plot_size == (5, None)
    nb.plot_size = (None, None)
    assert nb.plot_size is None

    # Per-panel vs whole grid is its own attribute, which this leaves alone.
    nb.set_plot_size(10, 6, per_subplot=False)
    nb.plot_size = (8, 5)
    assert nb.plot_size_per_subplot is False
    with redirect_stdout(io.StringIO()):
        nb.reset_format('plot_size')
    assert nb.plot_size is None and nb.plot_size_per_subplot is True


def test_plot_size_in_sessions():
    """Saved in inches under plot_size_in, and in px under plot_size, the key
    older sessions hold and an older unichart reads. Both kinds load right."""
    nb = _notebook()
    nb.plot_size = (4.6, 3)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'session.json'
        with redirect_stdout(io.StringIO()):
            nb.save_session(path, data=True)
        saved = json.loads(path.read_text(encoding='utf-8'))
        state = saved['notebook']
        assert state['plot_size_in'] == [4.6, 3]
        assert state['plot_size'] == [4.6 * 100, 300]
        with redirect_stdout(io.StringIO()):
            fresh = UnichartNotebook()
            fresh.load_session(path)
        assert fresh.plot_size == (4.6, 3)

        del state['plot_size_in']             # as saved before the key existed
        state['plot_size'] = [460, None]
        path.write_text(json.dumps(saved), encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            older = UnichartNotebook()
            older.load_session(path)
        assert older.plot_size == (4.6, None)


TWO = dict(x='rpm', y=['torque_nm', 'power_kw'])


def _top(call):
    """``(top margin, legend y, height)`` of the figure ``call(nb)`` draws."""
    lay = _draw(call).layout
    return lay.margin.t, lay.legend.y, lay.height


def _band_growth(titles, setup=lambda nb: None, **kwargs):
    """How much the top margin grows when the panels get ``titles``."""
    def draw(subplot_titles):
        def call(nb):
            setup(nb)
            nb.plot(**TWO, subplot_titles=subplot_titles, **kwargs)
        return _top(call)[0]
    return draw(titles) - draw(None)


def test_top_band_makes_room_for_subplot_titles():
    """The top row's subplot titles hang above the panels, into the top
    margin: it grows by their height so they clear the legend (or, without
    one, the suptitle), and a taller title — bigger font, more lines — gets
    more."""
    line = 16.7 * 1.3                        # matplotlib style's 12 pt titles
    one = _band_growth(['Torque', 'Power'])
    assert one >= line
    assert _band_growth(['Torque<br>(N·m)', 'Power']) >= one + line - 0.5
    big = _band_growth(['Torque', 'Power'],
                       setup=lambda nb: nb.set_font_sizes(subplot_title=30))
    assert big >= one + (30 - 16.7) * 1.3 - 0.5
    # A side legend: the titles clear the suptitle instead.
    assert _band_growth(['Torque<br>(N·m)', 'Power'], legend='right') >= line
    # Pinned plot area: same room, and the pinned panel height holds.
    pinned = _band_growth(['Torque', 'Power'],
                          setup=lambda nb: nb.set_plot_size(4, 2.5))
    assert pinned >= line

    def pinned_titled(nb):
        nb.set_plot_size(4, 2.5)
        nb.plot(**TWO, subplot_titles=['Torque<br>(N·m)', 'Power'])
    fig = _draw(pinned_titled)
    yax = fig.layout.yaxis.domain
    m = fig.layout.margin
    paper_h = fig.layout.height - m.t - (80 if m.b is None else m.b)
    assert abs(paper_h * (yax[1] - yax[0]) - 250) < 1


def test_title_and_legend_gaps():
    """title_gap is the space under the suptitle (the legend moves down by
    it), legend_gap the space under the legend; each grows the top margin by
    exactly the change, and 0 still keeps the subplot titles off the legend."""
    def gaps(title_gap=None, legend_gap=None):
        def call(nb):
            nb.title_gap, nb.legend_gap = title_gap, legend_gap
            nb.plot(**TWO, subplot_titles=['Torque', 'Power'], suptitle='Dyno')
        return _top(call)
    t0, y0, h = gaps()
    t1, y1, _ = gaps(title_gap=40)
    assert abs((t1 - t0) - 28) < 1e-6 and abs((y0 - y1) * h - 28) < 1e-6
    t2, y2, _ = gaps(legend_gap=40)
    assert abs((t2 - t0) - 28) < 1e-6 and y2 == y0
    t3, _, _ = gaps(title_gap=0, legend_gap=0)
    assert t0 - t3 == 24
    assert _band_growth(['Torque', 'Power'], setup=lambda nb: setattr(
        nb, 'legend_gap', 0)) >= 16.7 * 1.3


def test_session_skips_a_bad_attribute_value():
    """A saved value an attribute's check refuses is skipped with a warning;
    the rest of the session still restores."""
    nb = _notebook()
    nb.legend_size = 'large'
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'session.json'
        with redirect_stdout(io.StringIO()):
            nb.save_session(path, data=True)
        session = json.loads(path.read_text(encoding='utf-8'))
        session['notebook']['figsize'] = 'big'
        path.write_text(json.dumps(session), encoding='utf-8')
        out = io.StringIO()
        with redirect_stdout(out):
            fresh = UnichartNotebook()
            fresh.load_session(path)
    assert 'session value for figsize ignored' in out.getvalue()
    assert fresh.figsize == (12, 8)
    assert fresh.legend_size == 14.0


# ---------------------------------------------------------------------------
# Method defaults: plot_defaults() and its siblings
# ---------------------------------------------------------------------------

DEFAULTED_METHODS = PLOT_METHODS + ['summary', 'save_png']


def _call(nb, method, *args, **kwargs):
    """Run ``nb.<method>(...)`` quietly; return the arguments it recorded."""
    with redirect_stdout(io.StringIO()):
        getattr(nb, method)(*args, **kwargs)
    return nb._last_plot_call['kwargs']


def _n_panels(fig):
    return sum(1 for key in fig.layout.to_plotly_json()
               if re.fullmatch(r'xaxis\d*', key))


def test_every_defaulted_method_has_a_sister():
    """<method>_defaults takes its method's arguments, plus reset, and help()
    shows them, listed under their own category."""
    nb = _notebook()
    for method in DEFAULTED_METHODS:
        own = inspect.signature(getattr(nb, method)).parameters
        sister = inspect.signature(getattr(nb, f'{method}_defaults')).parameters
        assert [p for p in sister if p != 'reset'] == list(own), method
        assert sister['reset'].kind is inspect.Parameter.KEYWORD_ONLY, method

    out = io.StringIO()
    with redirect_stdout(out):
        nb.help('plot_defaults')
    assert "plot_defaults(x=None, y=None, *, by='vars', " in out.getvalue()
    assert 'reset=False' in out.getvalue()

    out = io.StringIO()
    with redirect_stdout(out):
        nb.help()
    listed = out.getvalue().split('\nMethod defaults\n')[1].split('\nStyling')[0]
    for method in DEFAULTED_METHODS:
        assert f'  • {method}_defaults(' in listed, method


def test_method_defaults_fill_only_what_a_call_leaves_out():
    nb = _notebook()
    nb.plot_defaults(x='time_s', y=['rpm', 'cht_c'], legend='right')
    nb.plot_defaults(ncols=2)                      # calls add up
    assert nb.plot_defaults() == {'x': 'time_s', 'y': ['rpm', 'cht_c'],
                                  'legend': 'right', 'ncols': 2}
    call = _call(nb, 'plot')
    assert (call['x'], call['y'], call['legend'], call['ncols']) == (
        'time_s', ['rpm', 'cht_c'], 'right', 2)

    # Passed arguments win: positionally, by keyword, and as None.
    call = _call(nb, 'plot', 'rpm', 'torque_nm', legend='off', ncols=None)
    assert (call['x'], call['y'], call['legend']) == ('rpm', 'torque_nm', 'off')
    assert 'ncols' not in call

    # ncols/nrows resolve as a pair: a passed nrows skips the stored ncols.
    call = _call(nb, 'plot', nrows=1)
    assert call['nrows'] == 1 and 'ncols' not in call

    # The positional spelling stores the same thing.
    other = _notebook()
    other.plot_defaults('time_s', 'rpm')
    assert other.plot_defaults() == {'x': 'time_s', 'y': 'rpm'}


def test_method_defaults_outrank_the_notebook_wide_ones():
    per_call = _grid_domains(_draw(lambda nb: nb.plot(**GRID)))

    def stored(nb):
        nb.ncols = 1                               # every plot method
        nb.plot_defaults(ncols=2)                  # plot alone
        nb.plot(x=GRID['x'], y=GRID['y'])
    assert _grid_domains(_draw(stored)) == per_call


def test_only_the_called_method_fills_in():
    """plot(by='ymult') hands off to plot_ymult without plot_ymult's stored
    defaults, and a method that raised leaves defaults working."""
    nb = _notebook()
    nb.plot_ymult_defaults(legend_group_by='vars')
    call = _call(nb, 'plot', x='time_s', y=['rpm', 'cht_c'], by='ymult')
    assert nb._last_plot_call['method'] == 'plot_ymult'
    assert 'legend_group_by' not in call
    assert _call(nb, 'plot_ymult')['legend_group_by'] == 'vars'

    nb.bar_defaults(agg='max')
    try:
        with redirect_stdout(io.StringIO()):
            nb.bar(x='phase', y='no_such_column')
    except ValueError:
        pass
    else:
        raise AssertionError('bar drew a column no dataset has')
    assert _call(nb, 'bar', x='phase', y='fuel_kgh')['agg'] == 'max'


def test_method_defaults_clearing_and_checks():
    nb = _notebook()
    nb.plot_defaults(legend='right', ncols=2, by='sets')
    nb.plot_defaults(legend=None, by='vars')       # plot's own defaults
    nb.plot_defaults(ncols='reset')
    assert nb.plot_defaults() == {}
    nb.plot_defaults(x='time_s', suptitle='Run')
    nb.plot_defaults(reset=True, y='rpm')          # cleared first, then stored
    assert nb.plot_defaults() == {'y': 'rpm'}

    # Stored and returned values are copies.
    cols = ['rpm']
    nb.table_defaults(cols=cols)
    cols.append('eta_pct')
    nb.table_defaults()['cols'].append('cht_c')
    assert nb.table_defaults() == {'cols': ['rpm']}

    # sig_figs and decimals are alternatives.
    nb.table_defaults(sig_figs=3)
    nb.table_defaults(decimals=2)
    assert nb.table_defaults() == {'cols': ['rpm'], 'decimals': 2}
    try:
        nb.table_defaults(sig_figs=3, decimals=2)
    except ValueError:
        pass
    else:
        raise AssertionError('stored both sig_figs and decimals')
    with redirect_stdout(io.StringIO()):
        frame = nb.table(sig_figs=4, output='df')  # skips the stored decimals
    assert isinstance(frame, pd.DataFrame)

    # What the method wouldn't take is refused, and nothing is stored.
    for bad in (lambda: nb.bar_defaults(nbins=30),
                lambda: nb.summary_defaults(1, 2, 3, 4, 5, 6, 7)):
        try:
            bad()
        except TypeError as exc:
            assert '_defaults()' in str(exc)
        else:
            raise AssertionError('took an argument its method refuses')
    assert nb.bar_defaults() == nb.summary_defaults() == {}

    # Applied-format resets leave them; resetting the defaults clears them.
    nb.box_defaults(points='all')
    with redirect_stdout(io.StringIO()):
        nb.reset_format()
    assert nb.box_defaults() == {'points': 'all'}
    with redirect_stdout(io.StringIO()):
        nb.reset_format('defaults')
    assert nb.box_defaults() == nb.plot_defaults() == nb.table_defaults() == {}
    nb.box_defaults(points='all')
    with redirect_stdout(io.StringIO()):
        nb.set_default_format(reset=True)
    assert nb.box_defaults() == {}


def test_method_defaults_in_sessions():
    """Sessions keep them, minus values with no JSON form (with a warning), and
    replay the saved plot as it was called, not with the stored defaults."""
    nb = _notebook()
    nb.plot_defaults(by='sets')
    with redirect_stdout(io.StringIO()):
        nb.plot(x='time_s', y='rpm', by='vars')    # overrides the stored by
    assert _n_panels(nb.last_fig) == 1
    nb.table_defaults(cols=['rpm'], sig_figs=3)
    nb.bar_defaults(agg=max)                       # a function: no JSON form
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'session.json'
        out = io.StringIO()
        with redirect_stdout(out):
            nb.save_session(path, data=True)
        assert 'bar_defaults(agg=...) not saved' in out.getvalue()
        session = json.loads(path.read_text(encoding='utf-8'))
        state = session['notebook']
        assert state['method_defaults'] == {
            'plot': {'by': 'sets'}, 'table': {'cols': ['rpm'], 'sig_figs': 3}}
        assert state['plot_defaults']['ncols'] is None  # the older store, as before

        with redirect_stdout(io.StringIO()):
            fresh = UnichartNotebook()
            fresh.set_copy_buttons(False)
            fresh.load_session(path)
        assert fresh.plot_defaults() == {'by': 'sets'}
        assert fresh.table_defaults() == {'cols': ['rpm'], 'sig_figs': 3}
        assert fresh.bar_defaults() == {}
        assert _n_panels(fresh.last_fig) == 1      # by='vars', as called

        # From a newer unichart: what this one can't take is skipped, alone.
        state['method_defaults'] = {'bar': {'agg': 'sum', 'nbins': 30},
                                    'teleport': {'x': 1}}
        path.write_text(json.dumps(session), encoding='utf-8')
        out = io.StringIO()
        with redirect_stdout(out):
            newer = UnichartNotebook()
            newer.load_session(path, replay=False)
        assert 'bar_defaults(nbins=) ignored' in out.getvalue()
        assert "defaults for 'teleport' ignored" in out.getvalue()
        assert newer.bar_defaults() == {'agg': 'sum'}


def _set_means(nb, idx, col):
    """``col``'s per-phase mean and row count for set ``idx``, by phase."""
    g = nb.sets[idx].cols(['phase', col]).groupby('phase')[col]
    return g.mean().to_dict(), g.count().to_dict()


def test_bar_overlay_sets():
    """overlay_sets draws the chosen sets as one marker per category (the agg
    of their own rows) in their own style, never as bars, selected or not."""
    nb = _notebook()
    nb.select(0)
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y='fuel_kgh', overlay_sets=[1, 2])
    bars = [t for t in fig.data if t.type == 'bar']
    marks = [t for t in fig.data if t.type == 'scatter']
    assert [t.name for t in bars] == [nb.sets[0].title_format]
    assert [t.name for t in marks] == [nb.sets[1].title_format, nb.sets[2].title_format]
    for t, idx in zip(marks, (1, 2)):
        means, counts = _set_means(nb, idx, 'fuel_kgh')
        drawn = dict(zip(t.x, t.y))
        assert drawn.keys() == means.keys()
        assert all(abs(drawn[k] - means[k]) < 1e-9 for k in means)
        assert dict(zip(t.x, t.customdata)) == counts       # the set's own n
        assert t.marker.color == nb.sets[idx].color
        assert t.offsetgroup == 'overlay_sets' and t.showlegend
    assert marks[0].marker.symbol != marks[1].marker.symbol
    assert nb._last_plot_call['kwargs']['overlay_sets'] == [1, 2]

    # A selected overlay set is drawn as markers only, not as bars too.
    nb.select('all')
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y=['fuel_kgh', 'eta_pct'], overlay_sets='1:3')
    bar_names = {t.name for t in fig.data if t.type == 'bar'}
    assert bar_names == {nb.sets[0].title_format, nb.sets[3].title_format}
    marks = [t for t in fig.data if t.type == 'scatter']
    assert len(marks) == 4                                  # 2 sets x 2 panels
    assert sum(t.showlegend for t in marks) == 2            # one entry per set


def test_bar_overlay_sets_by_sets_and_errors():
    """by='sets' repeats each overlay set on every panel over the variable's
    bar; dataset_x ignores it with a warning; bad input says why."""
    nb = _notebook()
    nb.select([0, 3])
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y=['fuel_kgh', 'eta_pct'], by='sets', overlay_sets=1)
    marks = [t for t in fig.data if t.type == 'scatter']
    # 2 panels (sets 0 and 3; set 1 gets none) x 2 variables
    assert len(fig.layout.annotations) >= 2
    assert {a.text for a in fig.layout.annotations} >= {nb.sets[0].title_format,
                                                       nb.sets[3].title_format}
    assert nb.sets[1].title_format not in {a.text for a in fig.layout.annotations}
    assert len(marks) == 4
    assert {t.offsetgroup for t in marks} == {'var_fuel_kgh', 'var_eta_pct'}
    assert sum(t.showlegend for t in marks) == 1

    with warnings.catch_warnings(record=True) as caught, \
            redirect_stdout(io.StringIO()):
        warnings.simplefilter('always')
        nb.bar(y='fuel_kgh', by='dataset_x', overlay_sets=1)
    assert any('overlay_sets' in str(w.message) for w in caught)

    nb.select(1)
    out = io.StringIO()
    with redirect_stdout(out):
        assert nb.bar(x='phase', y='fuel_kgh', overlay_sets=1) is None
    assert 'every selected set is an overlay set' in out.getvalue()

    nb.select(0)
    nb.sets[0]['only_in_set_0'] = 1.0
    try:
        nb.bar(x='phase', y='only_in_set_0', overlay_sets=1)
    except ValueError as e:
        assert 'overlay set' in str(e)
    else:
        raise AssertionError('a y missing from every overlay set should raise')


def test_bar_overlay_sets_paired():
    """A dict pairs overlay sets with particular bar sets: their markers ride
    those sets' bars (by='vars') or panels (by='sets'); bad pairings raise;
    the pairing survives a session save (JSON turns the keys into strings)."""
    nb = _notebook()
    nb.select([0, 3])
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y=['fuel_kgh', 'eta_pct'], overlay_sets={0: 1, 3: [1, 2]})
    groups = sorted((t.name, t.offsetgroup) for t in fig.data if t.type == 'scatter')
    s1, s2 = nb.sets[1].title_format, nb.sets[2].title_format
    # per panel: set 1 over sets 0 and 3, set 2 over set 3 -> doubled for 2 panels
    assert groups == sorted([(s1, 'set_0'), (s1, 'set_3'), (s2, 'set_3')] * 2)
    marks = [t for t in fig.data if t.type == 'scatter']
    assert sum(t.showlegend for t in marks) == 2

    with redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y='fuel_kgh', by='sets', overlay_sets={0: 1, 3: 2})
    on_panel = {(t.name, t.xaxis) for t in fig.data if t.type == 'scatter'}
    assert on_panel == {(s1, 'x'), (s2, 'x2')}

    for spec, text in (({2: 1}, 'is not selected'),
                       ({0: 3, 3: 1}, 'is itself an overlay set'),
                       ({0: 99}, 'matches no dataset')):
        try:
            with redirect_stdout(io.StringIO()):
                nb.bar(x='phase', y='fuel_kgh', overlay_sets=spec)
        except ValueError as e:
            assert text in str(e), (spec, str(e))
        else:
            raise AssertionError(f'{spec} should raise')

    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y='fuel_kgh', overlay_sets={0: 1, 3: 2})
        path = Path(tmp) / 'session.json'
        nb.save_session(path, embed_data='all')
        fresh = UnichartNotebook()
        fresh.set_copy_buttons(False)
        fresh.load_session(path)
    replayed = [(t.name, t.offsetgroup) for t in fresh.last_fig.data if t.type == 'scatter']
    assert replayed == [(t.name, t.offsetgroup) for t in fig.data if t.type == 'scatter']


def test_bar_overlay_sets_follow_var_format_style():
    """An overlay set's glyph follows its y variable's var_format style (tick /
    whisker, stem linestyle and width) while keeping the set's own color; a
    whisker stems to the bar it sits on, or is a bare tick with none."""
    nb = _notebook()
    nb.select([0, 3])
    nb.var_format('fuel_kgh', style='whisker', linewidth=3)
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y='fuel_kgh', overlay_sets={0: 1, 3: 2})
    bars = {t.name: dict(zip(t.x, t.y)) for t in fig.data if t.type == 'bar'}
    for t in (t for t in fig.data if t.type == 'scatter'):
        idx = int(t.name.split(':')[0])
        anchor = nb.sets[{1: 0, 2: 3}[idx]].title_format
        assert t.marker.symbol == 'line-ew' and t.marker.color == nb.sets[idx].color
        assert t.error_y.thickness == 3
        # The stem spans value -> paired bar top (up when above, down when below).
        for xv, v, up, down in zip(t.x, t.y, t.error_y.array, t.error_y.arrayminus):
            assert abs((v + up - down) - bars[anchor][xv]) < 1e-9

    nb.var_format('fuel_kgh', linestyle='--')
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y='fuel_kgh', by='sets', overlay_sets={0: 1, 3: 2})
    stems = [t for t in fig.data if t.name.endswith('(stem)')]
    assert len(stems) == 2 and all(t.line.dash == 'dash' for t in stems)

    # Unpaired over two bar sets: no single bar to stem to, so a bare tick.
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y='fuel_kgh', overlay_sets=1)
    mark, = [t for t in fig.data if t.type == 'scatter']
    assert mark.marker.symbol == 'line-ew' and mark.error_y.array is None

    nb.var_format('fuel_kgh', style='reset', linestyle='reset', linewidth='reset')
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(x='phase', y='fuel_kgh', overlay_sets=1)
    mark, = [t for t in fig.data if t.type == 'scatter']
    assert mark.marker.symbol != 'line-ew'                  # back to the set's marker


def test_bar_stack_actually_stacks():
    """barmode='stack' leaves the bars without offsetgroups (which would put
    them side by side whatever the layout says); 'group' keeps them."""
    nb = _notebook()
    nb.select([0, 3])
    for by, y in (('vars', 'fuel_kgh'), ('sets', ['fuel_kgh', 'eta_pct'])):
        with redirect_stdout(io.StringIO()):
            fig = nb.bar(x='phase', y=y, by=by, barmode='stack')
        bars = [t for t in fig.data if t.type == 'bar']
        assert fig.layout.barmode == 'stack' and bars
        assert all(t.offsetgroup is None and t.alignmentgroup is None for t in bars), by
        with redirect_stdout(io.StringIO()):
            fig = nb.bar(x='phase', y=y, by=by, barmode='group')
        bars = [t for t in fig.data if t.type == 'bar']
        assert all(t.offsetgroup and t.alignmentgroup == 'bars' for t in bars), by


def test_bar_dataset_x_carries_set_formatting():
    """by='dataset_x' bars take their set's color, fill, alpha, edge and hover
    precision; variables are told apart by pattern, each with a legend
    swatch, and a set's legend entry toggles all of its bars."""
    nb = _notebook()
    nb.sets[1].alpha = 0.5
    nb.sets[2].fill = False
    nb.sets[3].sig_figs = 3
    nb.var_format('egt_c', color='crimson')
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(y=['fuel_kgh', 'egt_c'], by='dataset_x')
    bars = [t for t in fig.data if t.type == 'bar' and len(t.y) and t.y[0] != 0]
    by_set = {}
    for t in bars:
        by_set.setdefault(t.name, []).append(t)
    assert set(by_set) == {d.title_format for d in nb.sets}
    for ds in nb.sets:
        traces = by_set[ds.title_format]
        assert len(traces) == 2 and {t.legendgroup for t in traces} == {f'group_{ds.index}'}
        assert sum(bool(t.showlegend) for t in traces) == 1
        plain, hatched = traces
        assert plain.showlegend                # the entry is in the set's own color
        assert 'crimson' in (hatched.marker.color, hatched.marker.line.color)
        assert not plain.marker.pattern.shape and hatched.marker.pattern.shape == '/'
        if ds.fill:
            assert plain.marker.color == ds.color
        else:
            assert plain.marker.line.color == ds.color
    assert by_set[nb.sets[1].title_format][0].opacity == 0.5
    assert '.3g' in by_set[nb.sets[3].title_format][0].hovertemplate
    swatches = [t for t in fig.data if t.name in ('fuel_kgh', 'egt_c')]
    assert [t.showlegend for t in swatches] == [None, None]   # default: listed
    # A var_format color replaces the sets' on its bars, swatch and axis.
    assert swatches[1].marker.color == 'crimson'
    assert fig.layout.yaxis2.tickfont.color == 'crimson'
    assert fig.layout.yaxis.tickfont.color is None

    with redirect_stdout(io.StringIO()):
        fig = nb.bar(y='fuel_kgh', by='dataset_x')
    assert all(t.name != 'fuel_kgh' for t in fig.data)        # no swatch for one y


def test_bar_dataset_x_set_entry_skips_colored_variables():
    """A set's legend entry shows its own color even when the first variable
    has a var_format color; with every variable colored, it uses the first."""
    nb = _notebook()
    nb.var_format('fuel_kgh', color='crimson')
    call = lambda n: n.bar(y=['fuel_kgh', 'egt_c'], by='dataset_x')
    def entries():
        with redirect_stdout(io.StringIO()):
            fig = call(nb)
        return [t.marker.color for t in fig.data if t.showlegend and t.name[0].isdigit()]
    assert entries() == [d.color for d in nb.sets]
    nb.var_format('egt_c', color='navy')
    assert entries() == ['crimson'] * len(nb.sets)


def test_bar_dataset_x_overlays_sit_on_top():
    """An overlay column paired with any but the last variable goes on a
    hidden top axis that follows its variable's, limits included."""
    nb = _notebook()
    call = lambda n: n.bar(y=['cht_c', 'eta_pct'], markers=['egt_c', 'eta_pct'], by='dataset_x')
    with redirect_stdout(io.StringIO()):
        fig = call(nb)
        first, last = [t for t in fig.data if t.type == 'scatter']
        assert (first.yaxis, last.yaxis) == ('y3', 'y2')
        top = fig.layout.yaxis3
        assert (top.overlaying, top.matches, top.visible, top.range) == ('y', 'y', False, None)
        frozen = nb.freeze_scales(exact=False)
        assert set(frozen) == {'cht_c', 'eta_pct'}
        assert frozen['cht_c'][1] >= max(first.y)      # the overlay stays in frame
        nb.scale('cht_c', (0, 700))
        fig = call(nb)
        assert fig.layout.yaxis.range == fig.layout.yaxis3.range == (0, 700)
        fig = nb.bar(y='cht_c', markers='egt_c', by='dataset_x')
    assert 'yaxis2' not in fig.layout.to_plotly_json()


def test_bar_by_vars_honors_fill_and_changed_edges():
    nb = _notebook()
    nb.sets[1].fill = False
    nb.sets[2].edgewidth = 3
    nb.sets[3].edge_color = 'navy'
    with redirect_stdout(io.StringIO()):
        fig = nb.bar('phase', 'eta_pct')
        plain, hollow, wide, navy = [t.marker for t in fig.data]
        assert plain.color == nb.sets[0].color and plain.line.width is None
        assert hollow.color == 'rgba(0,0,0,0)' and hollow.line.color == nb.sets[1].color
        assert wide.line.width == 3 and navy.line.color == 'navy'
        fig = nb.bar('phase', 'eta_pct', color='teal')
    assert fig.data[1].marker.line.color == 'teal'


def test_dataset_x_honors_x_label():
    nb = _notebook()
    for method in ('bar', 'box'):
        for label, want in ((None, 'Dataset'), ('Engine run', 'Engine run')):
            nb.x_label = label
            with redirect_stdout(io.StringIO()):
                fig = getattr(nb, method)(y=['cht_c', 'eta_pct'], by='dataset_x')
            assert fig.layout.xaxis.title.text == want, method


def test_bar_subplot_queries_by_vars():
    """Each panel reduces only the rows its query matches; a single y gets a
    panel per query, titled by it, with its paired markers on each, and
    overlay sets are narrowed too."""
    nb = _notebook()
    raw = pd.read_csv(DATA_CSV)
    q = ['rpm < 2500', 'rpm >= 2500']
    with redirect_stdout(io.StringIO()):
        fig = nb.bar('phase', 'fuel_kgh', markers='eta_pct', subplot_queries=q,
                     overlay_sets=3)
    assert [a.text for a in fig.layout.annotations][:2] == q
    assert nb.last_y == 'fuel_kgh'                     # the caller's y, not [y]*2
    bars = [t for t in fig.data if t.type == 'bar']
    for ax, query in (('x', q[0]), ('x2', q[1])):
        sub = raw[raw.run_id == raw.run_id.unique()[0]].query(query)
        want = sub.groupby('phase', sort=False).fuel_kgh.mean()
        got = next(t for t in bars if t.xaxis == ax and t.legendgroup == 'group_0')
        assert dict(zip(got.x, got.y)) == pytest.approx(want.to_dict())
    marks = [t for t in fig.data if t.type == 'scatter' and 'eta_pct' in t.name]
    assert {t.xaxis for t in marks} == {'x', 'x2'}
    overlay = [t for t in fig.data if t.type == 'scatter'
               and t.legendgroup == 'group_3']
    assert {t.xaxis for t in overlay} == {'x', 'x2'}
    assert 'idle' not in next(t for t in overlay if t.xaxis == 'x2').x
    assert sum(t.showlegend for t in bars if t.legendgroup == 'group_0') == 1

    with redirect_stdout(io.StringIO()):
        nb.bar('phase', ['fuel_kgh', 'eta_pct'], subplot_queries=[None, 'rpm > 3000'])
    with pytest.raises(ValueError, match='no_such_col'):
        with redirect_stdout(io.StringIO()):
            nb.bar('phase', 'fuel_kgh', subplot_queries=['no_such_col > 1', None])
    with pytest.raises(ValueError, match='subplot_queries has 3 entries'):
        with redirect_stdout(io.StringIO()):
            nb.bar('phase', ['fuel_kgh', 'eta_pct'], subplot_queries=[None] * 3)


def test_bar_subplot_queries_by_sets_and_dataset_x():
    """by='sets' takes one query per bar set's panel (a lone set gets a panel
    per query); by='dataset_x' groups the datasets by query on a two-level
    category axis."""
    nb = _notebook()
    nb.select([0, 3])
    with redirect_stdout(io.StringIO()):
        fig = nb.bar('phase', 'fuel_kgh', by='sets',
                     subplot_queries=['phase == "idle"', None])
    titles = [a.text for a in fig.layout.annotations]
    assert titles[:2] == [f'{nb.sets[0].title_format} · phase == "idle"',
                          nb.sets[3].title_format]
    assert list(next(t for t in fig.data if t.xaxis == 'x').x) == ['idle']
    with pytest.raises(ValueError, match='one per bar set'):
        with redirect_stdout(io.StringIO()):
            nb.bar('phase', 'fuel_kgh', by='sets', subplot_queries=['rpm > 1'])

    nb.select(0)
    with redirect_stdout(io.StringIO()):
        fig = nb.bar('phase', 'fuel_kgh', by='sets', subplot_queries=['rpm < 2500', 'rpm >= 2500'])
    assert len({t.xaxis for t in fig.data}) == 2

    nb.select('all')
    with redirect_stdout(io.StringIO()):
        fig = nb.bar(y=['fuel_kgh', 'egt_c'], by='dataset_x',
                     subplot_queries=['phase == "climb"', None])
    bar0 = next(t for t in fig.data if t.name == nb.sets[0].title_format)
    assert list(bar0.x[0]) == ['phase == "climb"', 'all rows']
    assert list(bar0.x[1]) == [nb.sets[0].title_format] * 2
    raw = pd.read_csv(DATA_CSV)
    run0 = raw[raw.run_id == raw.run_id.unique()[0]]
    assert list(bar0.y) == pytest.approx([run0.query('phase == "climb"').fuel_kgh.mean(),
                                          run0.fuel_kgh.mean()])


def test_bar_subplot_queries_session():
    """A saved session replays a bar's subplot_queries, keeping the columns
    they name under a column whitelist."""
    nb = _notebook()
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        nb.bar('phase', 'fuel_kgh', subplot_queries=['rpm > 3000', None])
        path = Path(tmp) / 'session.json'
        nb.save_session(path, embed_data='all', parms=['phase', 'fuel_kgh'])

        fresh = UnichartNotebook()
        fresh.set_copy_buttons(False)
        fresh.load_session(path)
    assert 'rpm' in fresh.sets[0].columns
    assert [list(t.y) for t in fresh.last_fig.data] == [list(t.y) for t in nb.last_fig.data]


LOW_HIGH = ['rpm < 2500', 'rpm >= 2500']
QUERY_CALLS = {
    'box': dict(x='phase', y='eta_pct'),
    'histogram': dict(x='eta_pct'),
    'contour': dict(x='rpm', y='torque_nm', z='eta_pct'),
    'polar': dict(x='time_s', y='eta_pct'),
    'polar z': dict(x='time_s', y='rpm', z='eta_pct', interp_res=20),
    'plot_marginal': dict(x='time_s', y='eta_pct'),
}


def _query_draw(nb, name, **kw):
    out = io.StringIO()
    with redirect_stdout(out):
        fig = getattr(nb, name.split()[0])(**{**QUERY_CALLS[name], **kw})
    return fig, out.getvalue()


def _panel_of(tr):
    return getattr(tr, 'subplot', None) or tr.xaxis or 'x'


def test_subplot_queries_every_method_splits_one_variable():
    """One variable gets a panel per query, titled by it, with only its rows;
    a lone set does in by='sets'."""
    raw = pd.read_csv(DATA_CSV)
    run0 = raw[raw.run_id == raw.run_id.unique()[0]]
    for name in QUERY_CALLS:
        for by in ('vars', 'sets'):
            nb = _notebook()
            nb.select(0)
            fig, _ = _query_draw(nb, name, by=by, subplot_queries=LOW_HIGH)
            titles = [a.text for a in fig.layout.annotations]
            assert len(titles) == 2 and all(q in t for q, t in zip(LOW_HIGH, titles)), (name, by)
            assert nb.last_y in ('eta_pct', 'torque_nm', 'rpm', None), name
            if name in ('contour', 'polar z'):
                assert len({_panel_of(t) for t in fig.data}) == 2, (name, by)
                continue
            data = {'box': 'y', 'histogram': 'x', 'polar': 'r', 'plot_marginal': 'y'}[name]
            kind = {'box': 'box', 'histogram': 'histogram', 'polar': 'scatterpolar',
                    'plot_marginal': 'scatter'}[name]
            got = [sorted(getattr(t, data)) for t in fig.data if t.type == kind]
            assert got == [sorted(run0.query(q).eta_pct.dropna()) for q in LOW_HIGH], (name, by)
            assert sum(t.showlegend is not False for t in fig.data) == 1, (name, by)


def test_subplot_queries_title_distinct_variables_in_plot_and_bar():
    """Different y columns get titles too when queried, and none otherwise."""
    nb = _notebook()
    for method, x in (('plot', 'time_s'), ('bar', 'phase')):
        for queries, want in ((LOW_HIGH, LOW_HIGH), ([None, 'rpm > 3000'], ['eta_pct', 'rpm > 3000']),
                              ([None, None], []), (None, [])):
            for given in (None, ['A', 'B']):
                with redirect_stdout(io.StringIO()):
                    fig = getattr(nb, method)(x, ['eta_pct', 'cht_c'], subplot_queries=queries,
                                              subplot_titles=given)
                assert [a.text for a in fig.layout.annotations] == (given or want), (method, queries)


def test_subplot_queries_every_method_checks_its_input():
    for name in QUERY_CALLS:
        nb = _notebook()
        with pytest.raises(ValueError, match='no_such_col'):
            _query_draw(nb, name, subplot_queries=['no_such_col > 1', None])
        with pytest.raises(ValueError, match='one per selected set'):
            _query_draw(nb, name, by='sets', subplot_queries=LOW_HIGH)
        kept, _ = _query_draw(nb, name)
        with pytest.raises(TypeError):
            _query_draw(nb, name, subplot_queries='rpm > 1')
        assert nb.last_fig is kept, name
        # One per set, and a query that matches nothing leaves its panel empty.
        fig, _ = _query_draw(nb, name, by='sets', subplot_queries=[None, 'rpm < 0', None, None])
        assert len({_panel_of(t) for t in fig.data}) % 3 == 0, name
    nb = _notebook()
    for name, two in (('box', {'y': ['eta_pct', 'cht_c']}), ('histogram', {'x': ['eta_pct', 'cht_c']}),
                      ('contour', {'z': ['eta_pct', 'cht_c']}), ('polar', {'y': ['eta_pct', 'cht_c']}),
                      ('polar z', {'z': ['eta_pct', 'cht_c']}),
                      ('plot_marginal', {'y': ['eta_pct', 'cht_c']})):
        with pytest.raises(ValueError, match='subplot_queries has 3 entries for 2'):
            _query_draw(nb, name, subplot_queries=[None] * 3, **two)
        fig, _ = _query_draw(nb, name, subplot_queries=[None, 'rpm > 3000'], **two)
        assert 'rpm > 3000' in fig.layout.annotations[1].text, name


def test_subplot_queries_panels_compare():
    """Histogram panels share bins; contour panels share a color range, which
    scale() still sets."""
    nb = _notebook()
    fig, _ = _query_draw(nb, 'histogram', subplot_queries=LOW_HIGH)
    assert {t.bingroup for t in fig.data} == {'x_eta_pct'}
    fig, _ = _query_draw(nb, 'histogram')
    assert {t.bingroup for t in fig.data} == {None}
    fig, _ = _query_draw(nb, 'plot_marginal', subplot_queries=LOW_HIGH)
    assert {t.bingroup for t in fig.data if t.type == 'histogram'} == {'x_time_s', 'y_eta_pct'}
    nb.select(0)
    fig, _ = _query_draw(nb, 'contour', subplot_queries=LOW_HIGH)
    ranges = {(t.zmin, t.zmax) for t in fig.data}
    assert len(ranges) == 1 and None not in ranges.pop()
    with redirect_stdout(io.StringIO()):
        nb.scale('eta_pct', (0, 50))
    fig, _ = _query_draw(nb, 'contour', subplot_queries=LOW_HIGH)
    assert {(t.zmin, t.zmax) for t in fig.data} == {(0, 50)}


def test_subplot_queries_contour_overlays():
    """An overlay set is narrowed like the field, but one without the query's
    column is drawn whole on every panel."""
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        nb.load_df(pd.DataFrame({'rpm': [1000, 3000], 'torque_nm': [50, 300],
                                 'time_s': [0, 90]}), title='edge')
        nb.select(0)
    for name in ('contour', 'polar z'):
        fig, _ = _query_draw(nb, name, overlay_sets=[1, 4],
                             subplot_queries=['phase == "idle"', 'phase != "idle"'])
        over = {i: [t for t in fig.data if t.legendgroup == f'overlay_{i}'] for i in (1, 4)}
        size = lambda t: len(t.x if t.type.startswith('scattergl') or t.type == 'scatter' else t.r)
        assert [size(t) for t in over[4]] == [2, 2], name
        assert sum(size(t) for t in over[1]) == len(nb.sets[1].df), name
        for traces in over.values():
            assert [t.showlegend for t in traces] == [True, False], name


def test_subplot_queries_box_dataset_x_marginal_handoff_and_session():
    nb = _notebook()
    with redirect_stdout(io.StringIO()):
        fig = nb.box(y=['eta_pct', 'cht_c'], by='dataset_x', subplot_queries=[None, 'rpm > 3000'])
    assert set(fig.data[0].x[0]) == {'all rows', 'rpm > 3000'}
    assert len(fig.data[0].x[0]) == len(fig.data[0].x[1]) == len(fig.data[0].y)
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter('error')
        fig = nb.plot('time_s', 'eta_pct', by='marginal', subplot_queries=LOW_HIGH)
    assert [a.text for a in fig.layout.annotations] == LOW_HIGH
    for name, call in QUERY_CALLS.items():
        nb = _notebook()
        with tempfile.TemporaryDirectory() as tmp:
            _query_draw(nb, name, subplot_queries=['phase == "climb"', None])
            path = Path(tmp) / 's.json'
            with redirect_stdout(io.StringIO()):
                nb.save_session(path, embed_data='all', parms=['time_s'])
                fresh = UnichartNotebook()
                fresh.set_copy_buttons(False)
                fresh.load_session(path)
        assert len(fresh.last_fig.data) == len(nb.last_fig.data), name


def test_warnings_still_point_at_the_callers_line():
    """The defaults wrapper adds a frame, which the warnings aimed at the
    user's line step past. A DeprecationWarning only shows by default when it
    points at __main__."""
    nb = _notebook()
    nb.sets[0]['only_in_set_0'] = 1.0
    with warnings.catch_warnings(record=True) as caught, \
            redirect_stdout(io.StringIO()):
        warnings.simplefilter('always')
        nb.histogram(x='cht_c', opacity=0.5)
        nb.bar(x='phase', y='fuel_kgh', by='sets', color='red')
        nb.bar(x='phase', y='only_in_set_0')
    expected = ("'opacity' is deprecated", "bar(by='sets') colors bars",
                "'only_in_set_0' is missing")
    for text in expected:
        hits = [w for w in caught if text in str(w.message)]
        assert hits, f'no warning saying {text!r}'
        assert all(Path(w.filename).resolve() == Path(__file__).resolve()
                   for w in hits), (text, [w.filename for w in hits])


def test_board_controls_win_over_method_defaults():
    """A board panel passes its x / y / legend controls, so stored defaults
    fill only the rest."""
    nb = _notebook()
    nb.plot_defaults(x='rpm', legend='off', suptitle='Stored title')
    with redirect_stdout(io.StringIO()):
        render_panel(nb, 'plot', 'time_s', ['cht_c'], dataset_indices=[0, 1],
                     legend='right')
    call = nb._last_plot_call['kwargs']
    assert (call['x'], call['legend'], call['suptitle']) == (
        'time_s', 'right', 'Stored title')


BOARD_PANELS = [
    {'method': 'plot', 'x': 'time_s', 'y': ['rpm']},
    {'method': 'plot_ymult', 'x': 'time_s', 'y': ['rpm', 'cht_c']},
    {'method': 'plot_marginal', 'x': 'rpm', 'y': ['torque_nm']},
    {'method': 'bar', 'x': 'phase', 'y': ['fuel_kgh']},
    {'method': 'box', 'x': 'phase', 'y': ['eta_pct']},
    {'method': 'histogram', 'x': 'cht_c', 'y': []},
    {'method': 'contour', 'x': 'rpm', 'y': ['torque_nm'], 'z': 'eta_pct'},
    {'method': 'polar', 'x': 'time_s', 'y': ['rpm']},
    {'method': 'polar', 'x': 'time_s', 'y': ['rpm'], 'z': 'eta_pct'},
    {'method': 'table', 'x': None, 'y': ['rpm', 'eta_pct']},
]

# render_panel never raises: a failing panel comes back as an empty figure
# carrying this color's error annotation (dashboard._error_figure).
_ERROR_COLOR = '#c0392b'


def test_render_panel_every_method():
    """Each board panel type renders traces, not an error figure."""
    assert {p['method'] for p in BOARD_PANELS} == set(PLOT_METHODS)
    nb = _notebook()
    for spec in BOARD_PANELS:
        with redirect_stdout(io.StringIO()):
            fig = render_panel(nb, spec['method'], spec['x'], spec['y'],
                               dataset_indices=[0, 1], z=spec.get('z'))
        notes = [a.text for a in fig.layout.annotations
                 if a.font and a.font.color == _ERROR_COLOR]
        assert not notes, f"{spec['method']}: {notes}"
        assert len(fig.data) > 0, f"{spec['method']}: no traces"


def test_dashboard_to_html():
    """The static board export writes a page with every panel painted."""
    nb = _notebook()
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        path = Path(tmp) / 'board.html'
        nb.dashboard_to_html(BOARD_PANELS, str(path))
        page = path.read_text(encoding='utf-8')
    assert _ERROR_COLOR not in page
    assert page.count('Plotly.newPlot') >= len(BOARD_PANELS) - 1  # table may be HTML
    # A panel whose call went wrong quietly is a newPlot with no traces.
    assert not re.search(r'Plotly\.newPlot\(\s*"[^"]*",\s*\[\]', page)


# ---------------------------------------------------------------------------
# The plot methods answer the same input the same way
# ---------------------------------------------------------------------------

SAME_ARGS = {
    'plot': dict(x='time_s', y='rpm'),
    'plot_ymult': dict(x='time_s', y='rpm'),
    'plot_marginal': dict(x='time_s', y='rpm'),
    'bar': dict(x='phase', y='fuel_kgh'),
    'box': dict(x='phase', y='eta_pct'),
    'histogram': dict(x='cht_c'),
    'contour': dict(x='rpm', y='torque_nm', z='eta_pct'),
    'polar': dict(x='time_s', y='rpm'),
}
LAYOUTS = [(m, by) for m in SAME_ARGS for by in ('vars', 'sets') if m != 'plot_ymult']
LAYOUTS += [('plot_ymult', None), ('plot', 'ymult'), ('plot', 'marginal'),
            ('bar', 'dataset_x'), ('box', 'dataset_x')]


def _ask(nb, method, by=None, **kwargs):
    """``(figure, printed text, warnings)`` of one plot call."""
    args = {**SAME_ARGS[method], **({'by': by} if by else {}), **kwargs}
    if by == 'dataset_x':
        args.pop('x')
    out = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, redirect_stdout(out):
        warnings.simplefilter('always')
        fig = getattr(nb, method)(**args)
    return fig, out.getvalue(), caught


def _two_sets(*frames):
    with redirect_stdout(io.StringIO()):
        nb = UnichartNotebook()
        nb.set_copy_buttons(False)
        for i, frame in enumerate(frames):
            nb.load_df(pd.DataFrame(frame), title=f'S{i}')
    return nb


def test_plot_signatures_agree():
    """Only the columns are positional, and what the methods share comes in one
    order: by first, the layout arguments last."""
    tail = ['subplot_titles', 'suptitle', 'footer', 'figsize', 'ncols', 'nrows',
            'hspace', 'vspace', 'legend', 'suppress_legends']
    for method in SAME_ARGS:
        for name in (method, f'{method}_defaults'):
            params = inspect.signature(getattr(UnichartNotebook, name)).parameters
            positional = [p.name for p in params.values()
                          if p.kind is p.POSITIONAL_OR_KEYWORD]
            assert positional == ['self', 'x', 'y'] + ['z'] * ('z' in params), name
            keywords = [p.name for p in params.values() if p.kind is p.KEYWORD_ONLY
                        and p.name not in ('opacity', 'reset')]
            assert 'by' not in keywords or keywords[0] == 'by', name
            shared = [k for k in tail if k in keywords]
            assert keywords[-len(shared):] == shared, name
        with pytest.raises(TypeError, match='positional'):
            getattr(_notebook(), method)('time_s', 'rpm', 'cht_c', 'sets')


def test_bad_by_and_legend_raise_before_the_last_figure_is_cleared():
    nb = _notebook()
    kept, _, _ = _ask(nb, 'plot')
    for method in SAME_ARGS:
        for bad in ({'by': 'bogus'}, {'legend': 'bogus'}):
            if method == 'plot_ymult' and 'by' in bad:
                continue
            with pytest.raises(ValueError, match='must be'):
                _ask(nb, method, **bad)
            assert nb.last_fig is kept and kept.data, (method, bad)


def test_nothing_to_draw_says_so_and_returns_none():
    nothing = _notebook()
    with redirect_stdout(io.StringIO()):
        nothing.omit('all')
    for method, by in LAYOUTS:
        fig, out, _ = _ask(nothing, method, by)
        assert fig is None and 'No datasets selected.' in out, (method, by)
        blank = dict.fromkeys(SAME_ARGS[method])
        fig, out, _ = _ask(_notebook(), method, by, **blank)
        assert fig is None and 'none given' in out, (method, by)


def test_missing_column_raises_everywhere_or_warns_at_the_caller():
    for method, by in LAYOUTS:
        for name in SAME_ARGS[method]:
            if name == 'x' and by == 'dataset_x':
                continue
            with pytest.raises(ValueError, match="'nope' not found"):
                _ask(_notebook(), method, by, **{name: 'nope'})
        nb = _notebook()
        with redirect_stdout(io.StringIO()):
            nb.load_df(pd.DataFrame({'other': [1, 2]}), title='other')
        fig, _, caught = _ask(nb, method, by)
        ours = [w for w in caught if 'is missing from' in str(w.message)]
        assert fig.data and ours, (method, by)
        assert all(w.filename == __file__ for w in ours), (method, by)


def test_plot_x_still_matches_whatever_its_case():
    for by in ('vars', 'sets'):
        fig, _, caught = _ask(_notebook(), 'plot', by, x='TIME_S')
        assert fig.data and not caught


def test_single_column_arguments():
    """A one-item list is the column; a longer one says what is wrong."""
    for method, by, name in (('plot', 'sets', 'x'), ('plot_ymult', None, 'x'),
                             ('plot_marginal', 'sets', 'x'), ('plot_marginal', 'sets', 'y'),
                             ('bar', 'vars', 'x'), ('box', 'sets', 'x'),
                             ('contour', 'vars', 'x'), ('contour', 'sets', 'y'),
                             ('histogram', 'vars', 'y'), ('polar', 'sets', 'x')):
        col = SAME_ARGS[method].get(name, 'rpm')
        fig, _, _ = _ask(_notebook(), method, by, **{name: [col]})
        assert fig.data, (method, by)
        with pytest.raises(ValueError, match=f'single {name} column'):
            _ask(_notebook(), method, by, **{name: [col, 'torque_nm']})


def test_plot_layouts_take_or_refuse_keywords_aloud():
    nb = _notebook()
    for by in ('ymult', 'marginal', 'vars', 'sets'):
        fig, _, _ = _ask(nb, 'plot', by, footer='FOOT')
        assert 'FOOT' in [a.text for a in fig.layout.annotations], by
        with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
            _ask(nb, 'plot', by, bogus=1)
    for by, ignored in (('sets', {'color': 'red'}), ('sets', {'subplot_titles': ['a']}),
                        ('ymult', {'ncols': 2}), ('vars', {'nbins': 5}),
                        ('marginal', {'style_by': 'color'})):
        _, _, caught = _ask(nb, 'plot', by, **ignored)
        assert [w for w in caught if f'ignores {next(iter(ignored))}' in str(w.message)
                and w.filename == __file__], (by, ignored)
    fig, _, caught = _ask(nb, 'plot', 'ymult', y=['rpm', 'cht_c'], legend_group_by='vars')
    assert fig.data and not caught


def test_axis_labels_and_subplot_titles_reach_every_method():
    for method, by in LAYOUTS:
        if by == 'dataset_x' or method == 'polar':
            continue
        nb = _notebook()
        nb.x_label, nb.y_label = 'XL', 'YL'
        fig, _, _ = _ask(nb, method, by)
        assert 'XL' in [a.title.text for a in fig.select_xaxes()], (method, by)
        if 'ymult' not in (method + str(by)):     # its y axes name their variables
            assert 'YL' in [a.title.text for a in fig.select_yaxes()], (method, by)
    for method in SAME_ARGS:
        if method == 'plot_ymult':
            continue
        fig, _, _ = _ask(_notebook(), method, subplot_titles=['TT'])
        assert 'TT' in [a.text for a in fig.layout.annotations], method
        fig, _, caught = _ask(_notebook(), method, 'sets', subplot_titles=['TT'])
        assert 'TT' not in [a.text for a in fig.layout.annotations], method
        assert any('ignores subplot_titles' in str(w.message) for w in caught), method


def test_by_sets_colors_and_legends_follow_the_variables():
    """var_format colors the variables, and each keeps its legend entry when
    the first set lacks its column."""
    for method in ('plot', 'bar', 'box', 'histogram', 'polar'):
        nb = _notebook()
        var = SAME_ARGS[method]['x' if method == 'histogram' else 'y']
        with redirect_stdout(io.StringIO()):
            nb.var_format(var, color='lime')
        fig, _, _ = _ask(nb, method, 'sets')
        assert {t.marker.color for t in fig.data} == {'lime'}, method
    grid = {'a': [0, 0, 1, 1, 2, 2], 'b': [0, 1, 0, 1, 0, 1]}
    full = {**grid, 'v': [1, 2, 3, 4, 5, 7]}
    for method, args in (('plot', dict(x='a', y='v')), ('box', dict(x='a', y='v')),
                         ('histogram', dict(x='v')), ('bar', dict(x='a', y='v')),
                         ('contour', dict(x='a', y='b', z='v')),
                         ('polar', dict(x='a', y='v'))):
        fig, _, _ = _ask(_two_sets(grid, full, full), method, 'sets', **args)
        assert [t.showlegend for t in fig.data] == [True, False], method


def test_bar_by_sets_honors_spacing():
    gaps = []
    for hspace in (40, 160):
        fig, _, _ = _ask(_notebook(), 'bar', 'sets', ncols=2, hspace=hspace)
        gaps.append(fig.layout.xaxis2.domain[0] - fig.layout.xaxis.domain[1])
    assert gaps[1] > gaps[0] * 3


def test_histogram_axis_names_its_histfunc():
    for histfunc, title in (('sum', 'Sum of rpm'), ('avg', 'Average of rpm')):
        fig, _, _ = _ask(_notebook(), 'histogram', y='rpm', histfunc=histfunc)
        assert fig.layout.yaxis.title.text == title


def test_board_plot_type_switch_drops_the_other_methods_options():
    nb = _notebook()
    ids = [d.index for d in nb.sets]
    with redirect_stdout(io.StringIO()):
        for method in SAME_ARGS:
            args = {'y': None, **SAME_ARGS[method]}
            for extra in ({'by': 'dataset_x'}, {'by': 'ymult'},
                          {'nbins': 5, 'points': 'all', 'agg': 'sum'}):
                fig = render_panel(nb, method, args['x'], args['y'], ids, extra=extra,
                                   z=args.get('z'))
                assert fig.data, (method, extra)
        # A typo still shows.
        for extra in ({'by': 'bogus'}, {'bogus': 1}):
            assert not render_panel(nb, 'plot', 'time_s', 'rpm', ids, extra=extra).data


# ---------------------------------------------------------------------------
# add_equations
# ---------------------------------------------------------------------------

def _eq_nb():
    nb = UnichartNotebook()
    nb.load_df(pd.DataFrame({'A': [1., 2., 3.], 'B': [2., 2., 2.]}), title='one')
    nb.load_df(pd.DataFrame({'A': [10., 20.], 'C': [1., 1.]}), title='two')
    return nb


def test_add_equations_per_set_and_any_order():
    nb = _eq_nb()
    nb.query(0, 'A > 1')
    nb.add_equations({'PCT': lambda d: d['DBL'] / d['DBL'].max(),
                      'DBL': lambda d: d.A * 2,
                      'HIGH': lambda d: d['A'] > 2,
                      'NAME': lambda d: 'x',
                      'ARR': lambda d: np.arange(len(d))})
    nb.query(0, None)
    assert nb.sets[0]['PCT'].tolist() == pytest.approx([1 / 3, 2 / 3, 1])
    assert nb.sets[1]['PCT'].tolist() == [.5, 1]
    assert nb.df['HIGH'].dtype == bool
    assert nb.sets[1]['NAME'].tolist() == ['x', 'x']
    assert nb.sets[1]['ARR'].tolist() == [0, 1]


def test_add_equations_specific_sets():
    nb = _eq_nb()
    nb.add_equations({'D': lambda d: d['A'] * d['B']}, 0)
    assert 'D' in nb.sets[0].columns and 'D' not in nb.sets[1].columns
    # Another set's values survive a write to the same column.
    nb.add_equations({'D': lambda d: 'txt'}, [1])
    assert nb.sets[0]['D'].tolist() == [2, 4, 6]
    assert nb.sets[1]['D'].tolist() == ['txt', 'txt']


def test_add_equations_overwrite_uses_new_values():
    nb = _eq_nb()
    nb.add_equations({'N': lambda d: d['A'] + 1, 'A': lambda d: d['A'] * 10}, 0)
    assert nb.sets[0]['A'].tolist() == [10, 20, 30]
    assert nb.sets[0]['N'].tolist() == [11, 21, 31]
    assert nb.sets[1]['A'].tolist() == [10, 20]


def test_add_equations_errors_write_nothing():
    nb = _eq_nb()
    before = nb.df.copy()
    # B is only in set 0: set 1 fails, and set 0 must not be left half done.
    for eqs in ({'OK': lambda d: d['A'], 'D': lambda d: d['B']},
                {'X': lambda d: d['Y'], 'Y': lambda d: d['X']},
                {'X': lambda d: [1]},
                {'X': lambda d: d[['A']]}):
        with pytest.raises(ValueError, match='add_equations failed'):
            nb.add_equations(eqs, default=True)
    pd.testing.assert_frame_equal(nb.df, before)
    assert nb.default_equations == {}
    with pytest.raises(TypeError):
        nb.add_equations({'X': 3})
    with pytest.raises(TypeError):
        nb.add_equations([lambda d: d])
    with pytest.raises(ValueError):
        nb.add_equations({}, default='later')


def test_add_equations_default_for_future_loads():
    tmp_path = Path(tempfile.mkdtemp())
    nb = _eq_nb()
    nb.add_equations({'D': lambda d: d['A'] * 2}, 0, default=True)
    nb.add_equations({'E': lambda d: d['D'] + d['B']}, default='only')
    assert 'D' not in nb.sets[1].columns and 'E' not in nb.sets[0].columns

    csv = tmp_path / 'run.csv'
    pd.DataFrame({'A': [1, 2], 'B': [5, 5]}).to_csv(csv, index=False)
    nb.load(str(csv))
    assert nb.sets[2]['E'].tolist() == [7, 9]

    # A missing input costs that equation, not the load.
    out = io.StringIO()
    with redirect_stdout(out):
        nb.load_df(pd.DataFrame({'A': [4.]}), title='no B')
    assert "'E' skipped for set 3" in out.getvalue()
    assert nb.sets[3]['D'].tolist() == [8] and 'E' not in nb.sets[3].columns

    # The file alone can't reproduce the set, so a session embeds it.
    nb.save_session(tmp_path / 's.json', data=True)
    back = UnichartNotebook.from_session(tmp_path / 's.json')
    assert back.sets[2]['E'].tolist() == [7, 9]

    nb.clear_default_equations('E')
    assert list(nb.default_equations) == ['D']
    nb.clear_default_equations()
    nb.load(str(csv))
    assert 'D' not in nb.sets[4].columns


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

def _main():
    import traceback

    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith('test_') and callable(fn)]
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception:                                     # noqa: BLE001
            failed.append(name)
            print(f'FAIL  {name}')
            traceback.print_exc()
        else:
            print(f'PASS  {name}')
    print(f'\n{len(tests) - len(failed)}/{len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(_main())
