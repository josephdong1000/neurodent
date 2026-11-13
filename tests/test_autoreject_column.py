"""The autoreject column of a WAR.

``compute_windowed_analysis(autoreject=...)`` adds one column of per-window flags, a dict from
configuration name to a list of bool per channel, in both analysis modes, with each row holding its
own window's flags.
"""

import datetime
import logging

import numpy as np
import pytest

si = pytest.importorskip("spikeinterface.core")

from neurodent import constants  # noqa: E402
from neurodent.analysis import AnimalAnalyzer  # noqa: E402
from neurodent.analysis import autoreject_flags as arf  # noqa: E402
from neurodent.loading import AnimalOrganizer, LongRecordingOrganizer  # noqa: E402
from neurodent.results import autoreject_detector as adr  # noqa: E402
from neurodent.results.autoreject_column import flag_cells  # noqa: E402

FS = 1000
WINDOW_S = 5
WINDOW = WINDOW_S * FS
CHANNELS = ["LMot", "RMot", "LBar", "RBar"]
START = datetime.datetime(2024, 3, 1, 9, 0, 0)
CONFIGS = ["autoreject/self", "welch/v2/self+CMR@nf40_na100", "welch/v3/self@nf20_na50"]
COLUMN = constants.AUTOREJECT_COLUMN


def _lro(n_samples, start, n_channels=3, seed=0, bursts=(), nan_at=()):
    """An in-memory recording of noise and a 7 Hz rhythm, in uV, with ``(window, channel, amplitude)`` bursts.

    ``nan_at`` holds ``(window, channel)`` cells given one NaN sample.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / FS
    data = rng.standard_normal((n_samples, n_channels)) * 30
    data += 20 * np.sin(2 * np.pi * 7 * t)[:, None] * np.linspace(0.5, 1.5, n_channels)
    for window, channel, amplitude in bursts:
        first = window * WINDOW + FS
        data[first:first + 200, channel] += amplitude
    for window, channel in nan_at:
        data[window * WINDOW + 2500, channel] = np.nan
    rec = si.NumpyRecording(data.astype(np.float32), sampling_frequency=float(FS))
    rec = rec.rename_channels(new_channel_ids=CHANNELS[:n_channels])
    lro = LongRecordingOrganizer(item=None, recording=rec)
    lro.manual_datetimes = start
    lro.datetimes_are_start = True
    lro.finalize_file_timestamps()
    return lro


def _organizer(specs):
    """One animal with one recording per ``(n_samples, day offset, bursts)``, and the recordings in that order.

    The organizer orders its recordings by time, so the second list says which recording is which spec.
    """
    lros = [
        _lro(n, START + datetime.timedelta(days=day), seed=i, bursts=bursts)
        for i, (n, day, bursts) in enumerate(specs)
    ]
    return AnimalOrganizer.from_lros(lros, animal_id="T", genotype="WT"), lros


def _windowed(ao, mode, autoreject, features=("rms",)):
    return AnimalAnalyzer(ao).compute_windowed_analysis(
        list(features), window_s=WINDOW_S, multiprocess_mode=mode, chunk_duration_s=2 * WINDOW_S,
        autoreject=autoreject,
    )


@pytest.fixture
def tmpdir_env(tmp_path, monkeypatch):
    """The Dask path writes its window cache under TMPDIR."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    return tmp_path


SPECS = [
    (9 * WINDOW + 1500, 1, [(3, 0, 2500.0), (7, 2, -2000.0)]),
    (12 * WINDOW, 0, [(10, 1, 3000.0)]),
]


def _recording_rows(war, lro):
    return war.result[war.result["animalday"] == lro.animalday].reset_index(drop=True)


@pytest.mark.parametrize("mode", ["serial", "dask"])
def test_each_row_holds_its_own_windows_flags(tmpdir_env, mode):
    """The second recording is first in time, so the WAR sorts its rows ahead of the first's."""
    ao, lros = _organizer(SPECS)
    war = _windowed(ao, mode, {"configurations": CONFIGS, "max_fit_fragments": 6, "fit_seed": 3})

    assert COLUMN in war.result.columns
    assert war.result["timestamp"].is_monotonic_increasing
    assert war.result["animalday"].iloc[0] == lros[1].animalday, "the second recording's rows come first"
    for lro, (_, _, bursts) in zip(lros, SPECS):
        rows = _recording_rows(war, lro)
        expected = arf.compute_autoreject_flags(
            lro, CONFIGS, window_s=WINDOW_S, max_fit_fragments=6, fit_seed=3
        )
        assert rows[COLUMN].tolist() == flag_cells(expected.flags, CONFIGS)
        rms = np.array(rows["rms"].tolist())
        for window, channel, _ in bursts:
            assert int(np.argmax(rms[:, channel])) == window
            assert rows[COLUMN].iloc[window]["autoreject/self"][channel], (window, channel)


def test_serial_and_dask_give_the_same_column(tmpdir_env):
    from distributed import Client, LocalCluster

    ao, _ = _organizer(SPECS)
    serial = _windowed(ao, "serial", {"configurations": CONFIGS}).result
    with (
        LocalCluster(n_workers=2, threads_per_worker=1, processes=False, dashboard_address=None) as cluster,
        Client(cluster),
    ):
        dask = _windowed(ao, "dask", {"configurations": CONFIGS}).result
    assert serial[COLUMN].tolist() == dask[COLUMN].tolist()
    assert serial["timestamp"].tolist() == dask["timestamp"].tolist()


def test_true_stores_every_grid_configuration(tmpdir_env):
    ao, _ = _organizer([(6 * WINDOW, 0, [(2, 1, 2500.0)])])
    war = _windowed(ao, "serial", True)
    cells = war.result[COLUMN].tolist()
    assert len(cells) == 6
    for cell in cells:
        assert list(cell) == adr.grid_config_names()
        assert all(len(v) == 3 and all(isinstance(x, bool) for x in v) for v in cell.values())


def test_a_recording_too_short_to_fit_gets_none(tmpdir_env, caplog):
    """Even for a configuration without the common-mode comparison, which scan_recording fits on 2 windows."""
    ao, lros = _organizer([(8 * WINDOW, 0, []), (2 * WINDOW + 10, 1, [])])
    with caplog.at_level(logging.WARNING):
        war = _windowed(ao, "serial", {"configurations": CONFIGS[:1]})
    assert _recording_rows(war, lros[1])[COLUMN].tolist() == [None, None]
    assert all(isinstance(c, dict) for c in _recording_rows(war, lros[0])[COLUMN])
    assert "fewer than the 3 the autoreject cutoff search needs" in caplog.text


def test_a_recording_with_a_nan_sample_gets_none_and_the_others_keep_their_flags(tmpdir_env, caplog):
    """The detector has no rule for missing samples. Such a recording used to raise, and the animal got no WAR."""
    lros = [_lro(10 * WINDOW, START, seed=0, bursts=[(4, 1, 3000.0)]),
            _lro(12 * WINDOW + 700, START + datetime.timedelta(days=1), seed=1, nan_at=[(7, 2)])]
    ao = AnimalOrganizer.from_lros(lros, animal_id="T", genotype="WT")
    with caplog.at_level(logging.WARNING):
        war = _windowed(ao, "serial", {"configurations": CONFIGS[:2]})
    assert _recording_rows(war, lros[1])[COLUMN].tolist() == [None] * 12
    expected = arf.compute_autoreject_flags(lros[0], CONFIGS[:2], window_s=WINDOW_S)
    assert _recording_rows(war, lros[0])[COLUMN].tolist() == flag_cells(expected.flags, CONFIGS[:2])
    assert "window 7 holds NaN or inf samples" in caplog.text and "get no autoreject flags (None)" in caplog.text


def test_without_the_option_there_is_no_column(tmpdir_env):
    war = _windowed(_organizer(SPECS[:1])[0], "serial", None)
    assert COLUMN not in war.result.columns


@pytest.mark.parametrize(
    "autoreject, error, match",
    [
        ({"configurations": ["v2/self"]}, ValueError, "unknown autoreject configuration"),
        ({"configuration": "autoreject/self"}, ValueError, "unknown autoreject setting"),
        ("autoreject/self", TypeError, "must be a dict"),
    ],
)
def test_bad_settings_raise_before_any_window_is_analysed(tmpdir_env, monkeypatch, autoreject, error, match):
    analysed = []
    monkeypatch.setattr(AnimalAnalyzer, "_process_fragment_serial", lambda *a, **k: analysed.append(1))
    with pytest.raises(error, match=match):
        _windowed(_organizer(SPECS[:1])[0], "serial", autoreject)
    assert not analysed


def test_flag_cells_shape_is_checked():
    flags = np.zeros((4, 2, 3), dtype=bool)
    flags[1, 0, 2] = True
    cells = flag_cells(flags, ["a", "b"])
    assert cells[1] == {"a": [False, False, True], "b": [False, False, False]}
    with pytest.raises(ValueError, match="expected"):
        flag_cells(flags, ["a"])


# The column through save, load, the streaming engine and every consumer of feature columns

import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from neurodent.plotting import ExperimentPlotter  # noqa: E402
from neurodent.results import WindowAnalysisResult  # noqa: E402
from neurodent.results.zeitgeber import _extract_zeitgeber_frame  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FLAG_CONFIGS = ["autoreject/self", "welch/v2/self+CMR@nf20_na50", "welch/v3/self@nf80_na200"]
ANIMALS = [
    ("a1", "A1", "WT", "Male", {"days": 2}),
    ("a2", "A2", "KO", "Female", {"channels": ["LMot", "RMot", "LBar", "RBar"], "windows": 30}),
]


def _with_flags(war, seed):
    """``war`` with random flags in the autoreject column, and None in row 3."""
    flags = np.random.default_rng(seed).random((len(war.result), len(FLAG_CONFIGS), len(war.channel_names))) < 0.3
    cells = flag_cells(flags, FLAG_CONFIGS)
    cells[3] = None
    war.result[COLUMN] = cells
    return war


@pytest.fixture
def war_pairs(create_war_files, tmp_path):
    """Each animal's WAR folder without the column, and a copy with it, as ``(plain, flagged)`` pairs."""
    pairs = []
    for seed, (parquet_path, _) in enumerate(create_war_files(ANIMALS)):
        war = _with_flags(WindowAnalysisResult.load_parquet_and_json(parquet_path.parent), seed)
        flagged = tmp_path / "flagged" / parquet_path.parent.name
        war.save_parquet_and_json(flagged)
        pairs.append((parquet_path.parent, flagged))
    return pairs


def _load(folder):
    return WindowAnalysisResult.load_parquet_and_json(folder, filename="war")


def _expected_cells(folder, seed):
    return _with_flags(_load(folder), seed).result[COLUMN].tolist()


def test_parquet_round_trip_keeps_the_column(war_pairs):
    for seed, (plain, flagged) in enumerate(war_pairs):
        loaded = _load(flagged).result[COLUMN].tolist()
        assert loaded == _expected_cells(plain, seed)
        assert loaded[3] is None
        assert all(type(x) is bool for x in loaded[0][FLAG_CONFIGS[0]])
        meta = json.loads(pq.ParquetFile(flagged / "war.parquet").schema_arrow.metadata[b"neurodent"])
        assert COLUMN in meta["encoded_columns"]


def test_streaming_scan_and_save_keep_the_column(war_pairs, tmp_path):
    for seed, (plain, flagged) in enumerate(war_pairs):
        out = tmp_path / "streamed" / flagged.name
        WindowAnalysisResult.scan_parquet_and_json(flagged).add_unique_hash(2).save_parquet_and_json(out, batch_size=7)
        assert _load(out).result[COLUMN].tolist() == _expected_cells(plain, seed)


def _moved(cells, source, target):
    """What reordering does to the cells: each flag goes with its channel, a padded channel is False."""
    out = []
    for cell in cells:
        if cell is None:
            out.append(None)
            continue
        out.append({
            name: [bool(flags[source.index(ch)]) if ch in source else False for ch in target]
            for name, flags in cell.items()
        })
    return out


def test_reordering_channels_moves_the_flags_eager_and_streaming(war_pairs, tmp_path):
    plain, flagged = war_pairs[1]
    target = ["RBar", "LAud", "LMot", "RMot"]  # drops LBar, pads LAud
    war = _load(flagged)
    source = list(war.channel_abbrevs)
    before = war.result[COLUMN].tolist()

    copy = war.reorder_and_pad_channels(target, use_abbrevs=True, inplace=False)
    assert war.result[COLUMN].tolist() == before, "inplace=False leaves the WAR alone"
    assert copy[COLUMN].tolist() == _moved(before, source, target)

    war.reorder_and_pad_channels(target, use_abbrevs=True)
    out = tmp_path / "standardized"
    WindowAnalysisResult.scan_parquet_and_json(flagged).reorder_and_pad_channels(target).save_parquet_and_json(
        out, batch_size=4
    )
    streamed = _load(out)
    assert streamed.result[COLUMN].tolist() == war.result[COLUMN].tolist() == _moved(before, source, target)
    assert streamed.channel_names == target


def test_other_filters_leave_the_column_alone(war_pairs, tmp_path):
    plain, flagged = war_pairs[0]
    expected = _expected_cells(plain, 0)
    config = {"high_rms": {"max_rms": 1.2}, "reject_channels": {"bad_channels": ["RMot"]}}

    eager = _load(flagged).apply_filters(config, min_valid_channels=2)
    out = tmp_path / "filtered"
    WindowAnalysisResult.scan_parquet_and_json(flagged).apply_filters(config, min_valid_channels=2).save_parquet_and_json(out)
    assert eager.result[COLUMN].tolist() == expected
    assert _load(out).result[COLUMN].tolist() == expected
    assert np.isnan(np.array(eager.result["rms"].tolist())).any(), "the filters masked feature cells"


def test_aggregating_windows_leaves_the_column_out(war_pairs, tmp_path):
    for plain, flagged in war_pairs:
        expected = _load(plain)
        expected.aggregate_time_windows(["animalday", "isday"])
        eager = _load(flagged)
        eager.aggregate_time_windows(["animalday", "isday"])
        assert COLUMN not in eager.result.columns
        pd.testing.assert_frame_equal(eager.result, expected.result)

        outs = {}
        for name, folder in (("plain", plain), ("flagged", flagged)):
            outs[name] = tmp_path / "flattened" / name / folder.name
            WindowAnalysisResult.scan_parquet_and_json(folder).aggregate_time_windows(
                ["animalday", "isday"]
            ).save_parquet_and_json(outs[name], batch_size=9)
        streamed = _load(outs["flagged"]).result
        assert COLUMN not in streamed.columns
        pd.testing.assert_frame_equal(streamed, _load(outs["plain"]).result)


def test_feature_accessors_leave_the_column_out(war_pairs):
    for plain, flagged in war_pairs:
        with_column, without = _load(flagged), _load(plain)
        assert COLUMN not in with_column._nonfeature_columns + with_column._feature_columns
        for method, args in (
            ("get_result", (["rms", "psdband"],)),
            ("get_channel_averaged_result", (["rms", "psdband", "zcohere", "psdslope"],)),
            ("get_groupavg_result", (["rms", "psdfrac"],)),
            ("get_grouprows_result", (["rms"],)),
        ):
            got = getattr(with_column, method)(*args)
            assert COLUMN not in got.columns, method
            pd.testing.assert_frame_equal(got, getattr(without, method)(*args), obj=method)


def test_zeitgeber_and_relfreq_extraction_ignore_the_column(war_pairs, monkeypatch):
    import logging as _logging

    import yaml

    spec = importlib.util.spec_from_file_location(
        "generate_relfreq_plots_for_autoreject", REPO / "workflow" / "scripts" / "generate_relfreq_plots.py"
    )
    relfreq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relfreq)
    monkeypatch.setattr(relfreq, "setup_snakemake_logging", lambda _: _logging.getLogger(__name__))
    with open(REPO / "config" / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)["analysis"]
    zeitgeber = {k: v for k, v in config["zeitgeber"].items() if k != "features"}
    zeitgeber_features = ["logrms", "logpsdband", "zcohere", "psdslope"]

    for plain, flagged in war_pairs:
        with_column, without = _load(flagged), _load(plain)
        pd.testing.assert_frame_equal(
            _extract_zeitgeber_frame(with_column, "x", zeitgeber_features, zeitgeber),
            _extract_zeitgeber_frame(without, "x", zeitgeber_features, zeitgeber),
        )
        got = relfreq.extract_features_from_war(with_column, ["lognspike", "zcohere", "logpsdfrac"])
        expected = relfreq.extract_features_from_war(without, ["lognspike", "zcohere", "logpsdfrac"])
        for feature, frame in got.items():
            assert COLUMN not in frame.columns, feature
            pd.testing.assert_frame_equal(frame, expected[feature], obj=feature)


def test_experiment_plotter_does_not_take_the_column(war_pairs):
    plotter = ExperimentPlotter([_load(flagged) for _, flagged in war_pairs], features=["rms", "psdband"])
    assert all(COLUMN not in df.columns for df in plotter.df_wars)
    assert COLUMN not in plotter.concat_df_wars.columns
