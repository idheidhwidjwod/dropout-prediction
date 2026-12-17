"""Unit tests for analysis/scripts/momentum.py on a tiny synthetic table (no project data is read).

Run from the repository root:  analysis/.venv/Scripts/python -m pytest analysis/tests -q
Expected values are worked out by hand in the comments next to each assertion."""
import os, sys, json
import numpy as np, pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from momentum import static_features, foldfit_features, sitting_table, HALF_LIFE  # noqa: E402


@pytest.fixture
def data_dir(tmp_path):
    """Synthetic clean-layer stub: two generations of lesson L1 and its official structure (sections of 2 and 3)."""
    (tmp_path / 'prod').mkdir()
    pd.DataFrame({'generation': ['g1', 'g2'], 'section_order': [0, 1], 'subsection_order': [1, 2]}).to_csv(tmp_path / 'prod' / 'generations.csv', index=False)
    pd.DataFrame({'round': ['r1', 'r2', 'r3', 'r4'], 'generation': ['g1', 'g1', 'g2', 'g2']}).to_csv(tmp_path / 'prod' / 'rounds.csv', index=False)
    (tmp_path / 'content' / 'skills' / 'general').mkdir(parents=True)
    lesson = {'lesson_code': 'L1', 'curriculum': [{'subsections': ['a', 'b']}, {'subsections': ['c', 'd', 'e']}]}
    (tmp_path / 'content' / 'skills' / 'general' / 'L1.json').write_text(json.dumps(lesson), encoding='utf-8')
    return str(tmp_path)


def table():
    """Sitting S1 (learner A, lesson L1, 4 views), S2 (learner B, 2 views, no structure), S3 (learner A, later, 1 view)."""
    rows = [
        # sitting, k, task, dwell, round, correct, wrong, first_wrong, busy_s, elapsed_min, end
        ('S1', 1, 'text', 1.0, 'r1', 0, 0, 0, 0, 0.0, 0),
        ('S1', 2, 'text', 2.0, 'r2', 0, 1, 1, 9, 1.0, 0),   # graded, wrong, never corrected -> unresolved
        ('S1', 3, 'quiz', 3.0, 'r3', 1, 1, 1, 0, 2.0, 0),   # wrong then correct -> resolved
        ('S1', 4, 'text', 9.0, 'r4', 0, 0, 0, 3, 3.0, 1),
        ('S2', 1, 'multimedia', 2.0, None, 0, 0, 0, 0, 0.0, 0),
        ('S2', 2, 'diagram', 2.0, None, 0, 0, 0, 0, 1.0, 1),
        ('S3', 1, 'text', 1.0, None, 0, 0, 0, 0, 0.0, 1),
    ]
    d = pd.DataFrame(rows, columns=['sitting', 'k', 'task_c', 'log_dwell', 'round', 'n_correct', 'n_wrong', 'first_wrong',
                                    'busy_s', 'elapsed_min', 'end'])
    d['log_busy'] = np.log1p(d.busy_s)
    d['lesson'] = d.sitting.map({'S1': 'L1', 'S2': 'L2', 'S3': 'L1'})
    d['learner_id'] = d.sitting.map({'S1': 'A', 'S2': 'B', 'S3': 'A'})
    d['n_pending'] = 0; d['subsec_in_sit'] = 1; d['text_lix'] = -1.0; d['log_text_words'] = -1.0
    d['dwell_missing'] = 0.0; d['log_item_len'] = [5.0, 5.0, 3.0, 5.0, 4.0, 4.0, 5.0]
    start = {'S1': '2026-09-01T10:00:00Z', 'S2': '2026-09-01T10:00:00Z', 'S3': '2026-09-02T10:00:00Z'}
    base = pd.to_datetime(d.sitting.map(start), utc=True)
    d['display_ts'] = (base + pd.to_timedelta(d.elapsed_min, unit='min')).dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    d['ts'] = base + pd.to_timedelta(d.elapsed_min + 0.5, unit='min')
    return d.drop(columns='busy_s')


def col(f, d, name, sitting):
    return f.loc[d.sitting == sitting, name].tolist()


def test_monotony_runs_and_novelty(data_dir):
    d = table(); f = static_features(d, data_dir)
    assert col(f, d, 'mod_run', 'S1') == [1, 2, 1, 1]          # text, text, quiz, text
    assert col(f, d, 'passive_run', 'S1') == [1, 2, 0, 1]      # quiz breaks the passive run
    assert col(f, d, 'passive_run', 'S2') == [1, 2]            # multimedia and diagram are both passive; reset per sitting
    assert col(f, d, 'mod_first', 'S1') == [1, 0, 1, 0]


def test_error_state_uses_only_earlier_views(data_dir):
    d = table(); f = static_features(d, data_dir)
    assert col(f, d, 'err_unresolved', 'S1') == [0, 0, 1, 0]   # view 2 left an unresolved error, seen at view 3
    assert col(f, d, 'err_resolved', 'S1') == [0, 0, 0, 1]     # view 3 resolved it, seen at view 4
    assert col(f, d, 'exercise_after_unresolved', 'S1') == [0, 0, 1, 0]
    assert col(f, d, 'wrong_in_sub', 'S1') == [0, 0, 1, 2]     # wrong answers through view k-1
    a = 1 - 0.5 ** (1 / HALF_LIFE)
    np.testing.assert_allclose(col(f, d, 'recent_acc', 'S1'), [-1, -1, 0.0, a])   # 0 after the miss, then a after the hit
    assert col(f, d, 'err_unresolved', 'S2') == [0, 0]         # state resets in a new sitting


def test_waiting_is_lagged(data_dir):
    d = table(); f = static_features(d, data_dir)
    np.testing.assert_allclose(col(f, d, 'wait_total', 'S1'), np.log1p([0, 0, 9, 9]))
    np.testing.assert_allclose(col(f, d, 'wait_share', 'S1'), [0, 0, 9 / 120, 9 / 180])


def test_stopping_points_from_official_structure(data_dir):
    d = table(); f = static_features(d, data_dir)
    assert col(f, d, 'new_section', 'S1') == [0, 0, 1, 0]      # section 0 -> 1 between views 2 and 3
    np.testing.assert_allclose(col(f, d, 'progress', 'S1'), [0.2, 0.2, 0.8, 0.8])   # (0+0+1)/5 and (2+1+1)/5
    np.testing.assert_allclose(col(f, d, 'middleness', 'S1'), [0.2, 0.2, 0.2, 0.2])
    assert col(f, d, 'progress', 'S2') == [-1, -1] and col(f, d, 'sec_known', 'S2') == [0, 0]


def test_dwell_slope_over_earlier_views(data_dir):
    d = table(); f = static_features(d, data_dir)
    np.testing.assert_allclose(col(f, d, 'dwell_slope', 'S1'), [0, 0, 0, 1.0])   # slope of 1, 2, 3 at view 4


def test_static_features_ignore_later_views(data_dir):
    d = table(); f = static_features(d, data_dir)
    cut = d[~((d.sitting == 'S1') & (d.k > 2))]
    g = static_features(cut, data_dir)
    pd.testing.assert_frame_equal(f.loc[cut.index], g, check_dtype=False)


def test_foldfit_references_come_from_training_rows(data_dir):
    d = table(); S = sitting_table(d)
    tr = np.where(d.sitting == 'S1')[0]
    f1 = foldfit_features(d, S, tr)
    d2 = d.copy(); d2.loc[d2.sitting == 'S2', 'log_dwell'] = 50.0    # change only test rows
    f2 = foldfit_features(d2, S, tr)
    pd.testing.assert_series_equal(f1.effort_jump, f2.effort_jump)  # expected cost per cell learned on tr only


def test_fatigue_counts_only_sittings_that_ended_before(data_dir):
    d = table(); S = sitting_table(d)
    f = foldfit_features(d, S, np.arange(len(d)))
    assert col(f, d, 'prior_sittings_all', 'S1') == [0, 0, 0, 0]
    np.testing.assert_allclose(col(f, d, 'prior_sittings_all', 'S3'), [np.log1p(1)])   # S1 ended before S3 started
    assert col(f, d, 'prior_sittings_all', 'S2') == [0, 0]   # other learner


def test_missing_dwell_is_not_a_rapid_view(data_dir):
    d = table(); S = sitting_table(d)
    d.loc[(d.sitting == 'S1') & (d.k == 2), ['log_dwell', 'dwell_missing']] = [0.0, 1.0]   # dwell of view 2 not logged
    f = foldfit_features(d, S, np.arange(len(d)))
    assert col(f, d, 'prev_rapid', 'S1')[2] == 0.0          # view 3 follows a missing dwell, not a rapid view
    assert col(f, d, 'prev_dwell_resid', 'S1')[2] == 0.0
    assert col(f, d, 'rapid_count', 'S1')[3] == col(f, d, 'rapid_count', 'S1')[2]


def test_prior_sitting_must_end_more_than_one_gap_before(data_dir):
    d = table()
    d.loc[d.sitting == 'S3', 'display_ts'] = '2026-09-01T10:10:00Z'   # S3 starts 6.5 min after S1 stopped (< 30-min gap)
    S = sitting_table(d)
    f = foldfit_features(d, S, np.arange(len(d)))
    assert col(f, d, 'prior_sittings_all', 'S3') == [0]
