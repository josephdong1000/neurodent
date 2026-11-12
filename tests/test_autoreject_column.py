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


def _lro(n_samples, start, n_channels=3, seed=0, bursts=()):
    """An in-memory recording of noise and a 7 Hz rhythm, in uV, with ``(window, channel, amplitude)`` bursts."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / FS
    data = rng.standard_normal((n_samples, n_channels)) * 30
    data += 20 * np.sin(2 * np.pi * 7 * t)[:, None] * np.linspace(0.5, 1.5, n_channels)
    for window, channel, amplitude in bursts:
        first = window * WINDOW + FS
        data[first:first + 200, channel] += amplitude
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
    ao, lros = _organizer([(8 * WINDOW, 0, []), (2 * WINDOW + 10, 1, [])])
    with caplog.at_level(logging.WARNING):
        war = _windowed(ao, "serial", {"configurations": CONFIGS[:1]})
    assert _recording_rows(war, lros[1])[COLUMN].tolist() == [None, None]
    assert all(isinstance(c, dict) for c in _recording_rows(war, lros[0])[COLUMN])
    assert "fewer than the 3 the autoreject cutoff search needs" in caplog.text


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
