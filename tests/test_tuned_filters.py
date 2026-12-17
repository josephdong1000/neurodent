"""T, the tuned filters of the amendment of 2026-11-12, in ``scripts/labeling/select_detectors.py``.

T is F and L with their five thresholds (max_rms, min_rms, z_range, max_beta_prop, reject_lof_threshold) tuned
together on dev to maximize T's F1, by coordinate ascent from the config values over each threshold's config
value and the 1st to 99th percentiles of its per-cell score. A tie keeps the current value and otherwise goes
to the lower candidate; the nested runs tune without the held-out part. Labels are synthetic.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "labeling"))
import select_detectors as SD  # noqa: E402

pytestmark = pytest.mark.unit

CH = ["LMot", "RMot", "LBar", "RBar", "LHip", "RHip"]
FRAGMENT = {"logrms_range": {"z_range": 3}, "high_rms": {"max_rms": 500}, "low_rms": {"min_rms": 50},
            "high_beta": {"max_beta_prop": 0.4}}
SETTINGS = {"fragment_filters": FRAGMENT, "fragment_min_valid_channels": 3,
            "lof": {"reject_lof_threshold": 2.5, "min_valid_channels": 3}, "config_lists": {"min_valid_channels": 3},
            "canonical_channels": {"d0": CH, "d1": CH}}
NAMES = [name for name, _, _, _ in SD.TUNED_THRESHOLDS]


def _cells(n_recordings=4, n_windows=30, seed=0, artifact_rms=(800, 1200), clean_rms=(100, 600)):
    """Cells of several recordings in four cv_groups and two datasets, one artifact channel in some windows.

    Clean cells have rms in ``clean_rms`` and artifacts in ``artifact_rms``; the other scores stay below every
    config threshold, so only max_rms separates them. At most one channel per window is an artifact, so the
    window rule never fires.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_recordings):
        for w in range(n_windows):
            bad = rng.integers(len(CH)) if rng.random() < 0.3 else -1
            for c, channel in enumerate(CH):
                y = int(c == bad)
                rows.append({"recording": f"R{r}", "window": w, "channel": channel, "dataset": f"d{r % 2}",
                             "cv_group": f"g{r}", "animal": f"a{r}", "isday": bool(w % 2),
                             "genotype": "WT" if r % 2 else "KO",
                             "rms": rng.uniform(*(artifact_rms if y else clean_rms)),
                             "logrmsz_abs": rng.uniform(0, 1), "beta_wmax": rng.uniform(0, 0.2),
                             "lof": rng.uniform(1.0, 1.4), "config_list": "", "config_list_defined": False,
                             "y": y})
    return pd.DataFrame(rows)


def _recordings(df):
    return {r: {"standardized": list(CH), "channels": list(CH), "listed": [], "defined": False}
            for r in df["recording"].unique()}


def _prov(df):
    return {"recording_channels": {r: list(CH) for r in df["recording"].unique()},
            "config_list_by_recording": {r: {"defined": False, "channels": [], "absent": []}
                                         for r in df["recording"].unique()}}


def _f1(df, thresholds):
    return SD._f1(df["y"].to_numpy(int), SD.tuned_reject(df, SETTINGS, _recordings(df), thresholds))


def test_t_at_the_config_values_is_f_or_l():
    df = _cells()
    recordings = _recordings(df)
    f, _ = SD.fragment_reject(df, SETTINGS, recordings)
    l, _ = SD.lof_reject(df, SETTINGS, recordings)

    t = SD.tuned_reject(df, SETTINGS, recordings, SD.config_thresholds(SETTINGS))

    assert t.tolist() == (f.astype(bool) | l.astype(bool)).astype(int).tolist()
    assert SD.config_thresholds(SETTINGS) == {"high_rms": 500.0, "low_rms": 50.0, "logrms_range": 3.0,
                                              "high_beta": 0.4, "lof": 2.5}


def test_tuned_settings_change_only_the_five_thresholds():
    thresholds = {"high_rms": 900.0, "low_rms": 10.0, "logrms_range": 4.0, "high_beta": 0.5, "lof": 3.0}

    tuned = SD.tuned_settings(SETTINGS, thresholds)

    assert SD.config_thresholds(tuned) == thresholds
    assert SETTINGS["fragment_filters"]["high_rms"]["max_rms"] == 500, "the settings themselves are untouched"
    assert {k: v for k, v in tuned.items() if k not in ("fragment_filters", "lof")} == \
        {k: v for k, v in SETTINGS.items() if k not in ("fragment_filters", "lof")}


def test_candidates_are_the_config_value_and_the_percentiles():
    df = _cells()

    got = SD.threshold_candidates(df, "rms", 500)

    expected = sorted({500.0, *(float(v) for v in np.percentile(df["rms"], np.arange(1, 100)))})
    assert got == expected


def test_candidates_skip_missing_scores():
    df = _cells().assign(lof=np.nan)

    assert SD.threshold_candidates(df, "lof", 2.5) == [2.5]


def test_tuning_takes_the_best_candidate_of_the_one_filter_that_matters():
    """Only max_rms separates the cells; the ascent takes its best candidate and leaves the rest alone."""
    df = _cells()
    start = SD.config_thresholds(SETTINGS)
    f1s = {c: _f1(df, {**start, "high_rms": c}) for c in SD.threshold_candidates(df, "rms", 500)}
    best = max(f1s.values())
    assert best > _f1(df, start)

    thresholds, record = SD.tune_thresholds(df, SETTINGS, _recordings(df))

    assert thresholds["high_rms"] == min(c for c, f in f1s.items() if f == best)
    assert record["train_f1"] == best and record["converged"] and record["rounds"] == 2
    assert {n: thresholds[n] for n in NAMES if n != "high_rms"} == {n: start[n] for n in NAMES if n != "high_rms"}


def test_among_tied_best_candidates_the_lower_wins(monkeypatch):
    """650, 700 and 750 all fall between the clean cells (to 600) and the artifacts (from 800)."""
    df = _cells()
    monkeypatch.setattr(SD, "threshold_candidates",
                        lambda df, column, value: [float(value), 650.0, 700.0, 750.0, 1300.0] if value == 500
                        else [float(value)])

    thresholds, record = SD.tune_thresholds(df, SETTINGS, _recordings(df))

    assert thresholds["high_rms"] == 650.0 and record["train_f1"] == 1.0


def test_a_tie_with_the_current_value_keeps_it():
    """When the config values already separate the cells, nothing moves."""
    df = _cells(clean_rms=(100, 400))

    thresholds, record = SD.tune_thresholds(df, SETTINGS, _recordings(df))

    assert thresholds == SD.config_thresholds(SETTINGS)
    assert record["train_f1"] == 1.0 and record["rounds"] == 1 and record["converged"]


def test_tuning_stops_at_the_round_limit(monkeypatch):
    df = _cells()
    monkeypatch.setattr(SD, "TUNE_MAX_ROUNDS", 1)

    _, record = SD.tune_thresholds(df, SETTINGS, _recordings(df))

    assert record["rounds"] == 1 and not record["converged"]


def test_tuning_moves_two_filters_and_never_lowers_f1():
    """Flat artifacts below min_rms and loud ones above max_rms: both thresholds move, F1 only rises."""
    df = _cells(seed=3)
    rng = np.random.default_rng(1)
    low = df.index[(df["y"] == 0).to_numpy() & (rng.random(len(df)) < 0.04)]
    df.loc[low, "rms"] = rng.uniform(55, 70, len(low))
    df.loc[low, "y"] = 1
    start = SD.config_thresholds(SETTINGS)

    thresholds, record = SD.tune_thresholds(df, SETTINGS, _recordings(df))

    assert thresholds["low_rms"] > 55.0 and thresholds["high_rms"] != 500.0
    assert record["train_f1"] == _f1(df, thresholds) > _f1(df, start)
    for name in NAMES:  # no single threshold can still improve T
        best = max(_f1(df, {**thresholds, name: c})
                   for c in SD.threshold_candidates(df, dict((n, col) for n, _, _, col in SD.TUNED_THRESHOLDS)[name],
                                                    start[name]))
        assert best <= record["train_f1"], name


@pytest.mark.parametrize("outer", ["cv_group", "dataset"])
def test_nested_tuning_never_sees_the_held_out_part(outer):
    df = _cells(n_recordings=4, seed=5)
    recordings = _recordings(df)

    pred, folds = SD.nested_tuned(df, SETTINGS, recordings, outer)

    held = df[outer].astype(str).to_numpy()
    for fold in folds:
        train = df[held != fold["held_out"]]
        expected, _ = SD.tune_thresholds(train, SETTINGS, recordings)
        assert fold["thresholds"] == expected
        test = df[held == fold["held_out"]]
        assert pred[held == fold["held_out"]].tolist() == SD.tuned_reject(test, SETTINGS, recordings, expected).tolist()
    # Wrecking a held-out part's scores leaves its own fold's thresholds alone
    first = folds[0]["held_out"]
    wrecked = df.copy()
    wrecked.loc[held == first, "rms"] = 1e6
    _, again = SD.nested_tuned(wrecked, SETTINGS, recordings, outer)
    assert again[0]["thresholds"] == folds[0]["thresholds"]


def test_member_masks_add_t():
    df = _cells()
    prov = _prov(df)
    thresholds, _ = SD.tune_thresholds(df, SETTINGS, _recordings(df))

    default, audits = SD.member_masks(df, SETTINGS, prov)
    tuned, tuned_audits = SD.member_masks(df, SETTINGS, prov, tuned=thresholds)

    assert default["T"].tolist() == (default["F"].astype(bool) | default["L"].astype(bool)).astype(int).tolist()
    assert audits["T"]["thresholds"] is None
    assert tuned["T"].tolist() == SD.tuned_reject(df, SETTINGS, _recordings(df), thresholds).tolist()
    assert tuned_audits["T"]["thresholds"] == thresholds
    assert tuned_audits["T"]["n_rejected"] == int(tuned["T"].sum())
    for member in ("F", "L", "M"):
        assert tuned[member].tolist() == default[member].tolist(), "only T depends on the thresholds"


def test_t_is_scored_with_its_paired_difference_from_today():
    df = _cells()
    members, _ = SD.member_masks(df, SETTINGS, _prov(df), tuned=SD.tune_thresholds(df, SETTINGS, _recordings(df))[0])

    combos = SD.score_combinations(df, SD.combination_preds(members, np.zeros(len(df), int)), boot=200)

    assert combos["tuned_filters"]["definition"] == "T" and combos["tuned_filters"]["cells"] == "all"
    t_f1 = combos["tuned_filters"]["pooled"]["f1"]
    assert t_f1 >= combos["lof_branch"]["pooled"]["f1"], "T starts at lof_branch and only climbs on these cells"
    d = combos["tuned_filters"]["minus_today"]
    assert d["f1_difference"] == pytest.approx(t_f1 - combos["today"]["pooled"]["f1"])
    assert set(combos["tuned_filters"]) >= set(SD.BREAKDOWNS)


@pytest.mark.parametrize("tuned", [None, {}, {"high_rms": 900.0}, {n: 1.0 for n in NAMES} | {"lof": float("nan")},
                                   {n: 1.0 for n in NAMES} | {"extra": 1.0}, {n: "1" for n in NAMES}])
def test_selection_thresholds_refuse_what_is_not_t(tuned):
    selection = {} if tuned is None else {"tuned_filters": {"thresholds": tuned}}

    with pytest.raises(SystemExit, match="tuned_filters.thresholds"):
        SD.selection_thresholds(selection, "sel.json")


def test_selection_thresholds_return_the_five():
    thresholds = {"high_rms": 900, "low_rms": 10.5, "logrms_range": 4.0, "high_beta": 0.5, "lof": 3.0}

    assert SD.selection_thresholds({"tuned_filters": {"thresholds": thresholds}}) == \
        {k: float(v) for k, v in thresholds.items()}


def test_settings_without_a_tuned_filter_are_refused():
    partial = {**SETTINGS, "fragment_filters": {k: v for k, v in FRAGMENT.items() if k != "high_beta"}}

    with pytest.raises(SystemExit, match="high_beta max_beta_prop"):
        SD.config_thresholds(partial)
