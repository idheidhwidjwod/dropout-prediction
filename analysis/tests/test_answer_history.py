"""Synthetic tests for scripts/answer_history.py (E14): no project data."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from answer_history import submissions_table, history_features, AH

T0 = np.datetime64('2026-01-01T10:00:00', 'ns')
s = lambda sec: T0 + np.timedelta64(int(sec * 1000), 'ms')


def _sitting(displays, exits, eng):
    n = len(displays)
    d = pd.DataFrame({'sitting': ['a'] * n, 'k': np.arange(1, n + 1)})
    V = submissions_table(np.array([f'r{i}' for i in range(n)]), np.array([s(x) for x in displays]),
                          np.array([s(x) for x in exits]), eng, d.index)
    return d, V, history_features(d, V)


def test_first_view_has_no_history():
    _, _, F = _sitting([0, 10], [10, 20], {'r0': [(s(5), 4)]})
    assert F.loc[0, 'ah_prev_submitted'] == 0 and F.loc[0, 'ah_n_typed'] == 0 and F.loc[0, 'ah_since_submit'] == 1


def test_previous_submission_is_used():
    _, _, F = _sitting([0, 10], [10, 20], {'r0': [(s(5), 4)]})
    assert F.loc[1, 'ah_prev_submitted'] == 1 and F.loc[1, 'ah_prev_typed'] == 1
    assert np.isclose(F.loc[1, 'ah_prev_log_chars'], np.log1p(4)) and np.isclose(F.loc[1, 'ah_prev_log_t_submit'], np.log1p(5))


def test_submission_after_next_display_is_not_used():
    # stamped 1 s after exit (inside the 2 s tolerance) but after view 2 was shown: unknown at display of view 2
    d, V, F = _sitting([0, 10], [10, 20], {'r0': [(s(11), 4)]})
    assert not np.isnat(V.first_submit.values[0])
    assert F.loc[1, 'ah_prev_submitted'] == 0 and F.loc[1, 'ah_n_typed'] == 0


def test_late_and_early_submissions_dropped():
    _, V, _ = _sitting([10, 20], [20, 30], {'r0': [(s(5), 3), (s(25), 3)]})
    assert np.isnat(V.first_submit.values[0]) and V.chars.values[0] == 0


def test_views_since_last_submission():
    _, _, F = _sitting([0, 10, 20, 30], [10, 20, 30, 40], {'r0': [(s(5), 2)]})
    assert list(F.ah_since_submit) == [1, 1, 2, 3]
    assert np.isclose(F.loc[3, 'ah_frac_submitted'], 1 / 3)


def test_columns():
    _, _, F = _sitting([0], [10], {})
    assert list(F.columns) == AH and (F.values == 0).sum() == len(AH) - 1
