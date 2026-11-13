"""The autoreject flags of a recording's complete windows, as the WAR stores them.

``compute_autoreject_flags`` must give the flags and cutoffs of ``scan_recording`` in
``scripts/labeling/rejection_rates.py``, the procedure the evaluation applies to unlabeled recordings,
on recordings of several lengths: one with a ragged tail, one shorter than the fit pool and one longer.
Its windows are the rows ``compute_windowed_analysis`` gives the same recording, in the same order.

The copy of ``rejection_rates.py`` here shares this tree's ``build_fit_epochs``, so the fit pools are
also checked against the pools the evaluation's own tree (e1bc1da7) draws, recorded below. A pool depends
only on the recording's length, the cap and the seed.
"""

import datetime
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pytest

si = pytest.importorskip("spikeinterface.core")

from neurodent.analysis import AnimalAnalyzer  # noqa: E402
from neurodent.analysis import autoreject_flags as arf  # noqa: E402
from neurodent.loading import AnimalOrganizer, LongRecordingOrganizer  # noqa: E402
from neurodent.results import autoreject_detector as adr  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FS = 1000
WINDOW_S = 5
WINDOW = WINDOW_S * FS
CHANNELS = ["LMot", "RMot", "LBar", "RBar"]
START = datetime.datetime(2024, 1, 1, 17, 59, 0)
# Peak-to-peak and spectral, with and without the common-mode comparison, at two spectral settings
CONFIGS = [
    "autoreject/self",
    "autoreject/self+CMR",
    "welch/v2/self@nf40_na100",
    "welch/v3/self+CMR@nf40_na100",
    "welch/v2/self+CMR@nf20_na50",
]


def _rejection_rates():
    """Import scripts/labeling/rejection_rates.py by its path, with its sibling modules importable."""
    path = REPO / "scripts" / "labeling" / "rejection_rates.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("rejection_rates_by_path", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RR = _rejection_rates()


def _lro(n_samples, n_channels=3, seed=0, bursts=(), start=START, nan_at=()):
    """An in-memory recording of noise and a 7 Hz rhythm, in uV, dated from ``start``.

    ``bursts`` holds ``(window, channel, amplitude)``: 200 samples of ``amplitude`` are added 1 s into
    that window on that channel, so some windows are flagged. ``nan_at`` holds ``(window, channel)``
    cells given one NaN sample.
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


BURSTS = [(2, 0, 900.0), (5, 1, 1500.0), (6, 2, -1200.0), (11, 0, 700.0)]
# (n_samples, max_fit_fragments, fit_seed, the pool the evaluation's tree draws): longer than the pool
# with a ragged tail, which the draw picks and the pool leaves out, shorter than the pool with no tail,
# and longer than the pool with another subsample
RECORDINGS = [
    pytest.param(23 * WINDOW + 1234, 12, 0, [1, 6, 8, 10, 11, 13, 14, 16, 17, 20, 22],
                 id="23-windows-ragged-tail-pool-12"),
    pytest.param(8 * WINDOW, 12, 0, list(range(8)), id="8-windows-shorter-than-pool"),
    pytest.param(17 * WINDOW + WINDOW - 1, 9, 7, [0, 1, 2, 5, 8, 10, 12, 14, 16],
                 id="17-windows-ragged-tail-pool-9-seed-7"),
]
# Further pools of the evaluation's tree: exactly as many complete windows as the cap plus a ragged
# tail, which the draw picks; a recording an exact multiple of the window; and a tail of 5 samples,
# which is never read and leaves the pool of the first recording above
EVALUATION_POOLS = [
    pytest.param(12 * WINDOW + 500, 12, 3, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11], id="12-windows-tail-pool-12"),
    pytest.param(20 * WINDOW, 12, 0, [1, 2, 4, 5, 6, 8, 10, 13, 14, 17, 18, 19], id="20-windows-exact-pool-12"),
    pytest.param(23 * WINDOW + 5, 12, 0, [1, 6, 8, 10, 11, 13, 14, 16, 17, 20, 22], id="23-windows-5-sample-tail"),
]


def _assert_same_as_scan(got, scan, configs, n_windows):
    assert np.array_equal(scan.indices, np.arange(n_windows)), "the scan reads every complete window"
    assert got.configurations == list(configs)
    assert got.channels == scan.channels
    assert got.n_fit_windows == scan.n_fit_fragments
    assert got.flags.shape == (n_windows, len(configs), len(scan.channels))
    flags = scan.flags()
    for k, name in enumerate(configs):
        assert np.array_equal(got.thresholds[k], scan.fits[name].thresholds), name
        assert np.array_equal(got.flags[:, k, :], flags[name]), name


@pytest.mark.parametrize("n_samples, max_fit, fit_seed, pool", RECORDINGS)
def test_flags_and_cutoffs_equal_scan_recording(n_samples, max_fit, fit_seed, pool):
    lro = _lro(n_samples, bursts=BURSTS)
    n_windows = n_samples // WINDOW

    got = arf.compute_autoreject_flags(
        lro, CONFIGS, window_s=WINDOW_S, max_fit_fragments=max_fit, fit_seed=fit_seed, chunk_windows=7
    )
    scan = RR.scan_recording(
        lro, CONFIGS, fragment_len_s=WINDOW_S, max_fit_fragments=max_fit, fit_seed=fit_seed, chunk_fragments=7
    )

    _assert_same_as_scan(got, scan, CONFIGS, n_windows)
    assert got.n_fit_windows == len(pool)
    assert got.flags.any() and not got.flags.all(), "some windows are flagged and some are not"


@pytest.mark.parametrize("n_samples, max_fit, fit_seed, pool", RECORDINGS + EVALUATION_POOLS)
def test_the_fit_pool_is_the_one_the_evaluation_tree_draws(n_samples, max_fit, fit_seed, pool):
    """The draw counts a ragged final window, as the evaluation's tree does, and leaves it out when drawn.

    Drawn from the complete windows only, the first recording's pool used to hold 12 windows, 21 among
    them, and the cutoffs and flags differed from the evaluation's.
    """
    lro = _lro(n_samples)
    fit = adr.build_fit_epochs(lro, None, fragment_len_s=WINDOW_S, max_fit_fragments=max_fit, seed=fit_seed)
    assert np.rint(fit.grid_times / WINDOW_S).astype(int).tolist() == pool
    assert fit.X.shape == (len(pool), 3, WINDOW)
    got = arf.compute_autoreject_flags(
        lro, ["autoreject/self"], window_s=WINDOW_S, max_fit_fragments=max_fit, fit_seed=fit_seed
    )
    assert got.n_fit_windows == len(pool) and got.flags.shape[0] == n_samples // WINDOW


def test_every_grid_configuration_equals_scan_recording():
    lro = _lro(9 * WINDOW + 777, bursts=BURSTS[:3], seed=3)
    names = adr.grid_config_names()

    got = arf.compute_autoreject_flags(lro, window_s=WINDOW_S)
    scan = RR.scan_recording(lro, names, fragment_len_s=WINDOW_S, max_fit_fragments=adr.MAX_FIT_FRAGMENTS)

    assert len(names) == 38
    _assert_same_as_scan(got, scan, names, 9)


def test_windows_align_with_the_rows_of_compute_windowed_analysis():
    """Window i is row i of its recording: same count, same start time, and the burst on the same row."""
    lros = [_lro(14 * WINDOW + 2500, bursts=[(9, 1, 3000.0)], seed=1),
            _lro(6 * WINDOW, bursts=[(4, 0, 3000.0)], seed=2, start=START + datetime.timedelta(days=1))]
    ao = AnimalOrganizer.from_lros(lros, animal_id="T", genotype="WT")
    war = AnimalAnalyzer(ao).compute_windowed_analysis(["rms"], window_s=WINDOW_S, multiprocess_mode="serial")

    for lro, (window, channel) in zip(ao.long_recordings, [(9, 1), (4, 0)]):
        rows = war.result[war.result["animalday"] == lro.animalday].reset_index(drop=True)
        got = arf.compute_autoreject_flags(lro, ["autoreject/self"], window_s=WINDOW_S)
        assert got.flags.shape[0] == len(rows)
        expected_times = [lro.get_datetime_fragment(WINDOW_S, i) for i in range(len(rows))]
        assert rows["timestamp"].tolist() == expected_times
        rms = np.array(rows["rms"].tolist())
        assert int(np.argmax(rms[:, channel])) == window
        assert got.flags[window, 0, channel], "the burst window is flagged on the burst channel"


def test_chunk_size_does_not_change_the_flags():
    lro = _lro(13 * WINDOW + 10, bursts=BURSTS)
    reference = arf.compute_autoreject_flags(lro, CONFIGS, window_s=WINDOW_S, chunk_windows=300)
    for size in (1, 4):
        got = arf.compute_autoreject_flags(lro, CONFIGS, window_s=WINDOW_S, chunk_windows=size)
        assert np.array_equal(got.flags, reference.flags), size
        assert np.array_equal(got.thresholds, reference.thresholds), size


def test_a_dask_client_scores_chunks_to_the_same_flags():
    from distributed import Client, LocalCluster

    lro = _lro(16 * WINDOW + 99, bursts=BURSTS)
    serial = arf.compute_autoreject_flags(lro, CONFIGS, window_s=WINDOW_S, chunk_windows=3)
    with (
        LocalCluster(n_workers=2, threads_per_worker=1, processes=False, dashboard_address=None) as cluster,
        Client(cluster) as client,
    ):
        on_client = arf.compute_autoreject_flags(lro, CONFIGS, window_s=WINDOW_S, chunk_windows=3, parallel=True)
        deadline = time.monotonic() + 10
        while any(client.has_what().values()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not any(client.has_what().values()), "every chunk and its scores are released"
    assert np.array_equal(on_client.flags, serial.flags)
    assert np.array_equal(on_client.thresholds, serial.thresholds)


def test_rescored_pool_windows_must_match_the_fit(monkeypatch):
    """A pool that is not what the scan reads stops the computation."""
    lro = _lro(10 * WINDOW, bursts=BURSTS)
    real = adr.build_fit_epochs

    def altered(*args, **kwargs):
        pool = real(*args, **kwargs)
        X = pool.X.copy()
        X[3] *= 1.5
        return pool._replace(X=X)

    monkeypatch.setattr(adr, "build_fit_epochs", altered)
    with pytest.raises(RuntimeError, match="differ from the scores the cutoffs were fit on"):
        arf.compute_autoreject_flags(lro, CONFIGS[:3], window_s=WINDOW_S)


@pytest.mark.parametrize("window", [13, 2], ids=["in-the-pool", "outside-the-pool"])
def test_a_nan_sample_raises_naming_its_window_in_the_recording(window):
    """Window 13 is row 5 of the subsampled pool, and the error names window 13; window 2 is found by the scan.

    A pool window used to be named by its row in the pool.
    """
    lro = _lro(23 * WINDOW + 1234, nan_at=[(window, 2)])
    assert issubclass(arf.NonFiniteSamplesError, ValueError)
    with pytest.raises(arf.NonFiniteSamplesError, match=f"window {window} holds NaN or inf samples on channel"):
        arf.compute_autoreject_flags(lro, CONFIGS[:2], window_s=WINDOW_S, max_fit_fragments=12)


def test_a_nan_sample_scored_on_a_dask_client_raises_the_same_error():
    """Window 11 is outside the pool of windows 1, 6, 8 and 9, so a chunk scored on the client finds it."""
    from distributed import Client, LocalCluster

    lro = _lro(16 * WINDOW + 99, nan_at=[(11, 1)])
    with (
        LocalCluster(n_workers=2, threads_per_worker=1, processes=False, dashboard_address=None) as cluster,
        Client(cluster),
    ):
        with pytest.raises(arf.NonFiniteSamplesError, match="window 11 holds NaN or inf samples on channel 1"):
            arf.compute_autoreject_flags(
                lro, CONFIGS[:1], window_s=WINDOW_S, max_fit_fragments=4, chunk_windows=3, parallel=True
            )


def test_a_recording_with_fewer_windows_than_the_fit_needs_raises():
    lro = _lro(2 * WINDOW + 4000)
    with pytest.raises(ValueError, match="needs at least 3"):
        arf.compute_autoreject_flags(lro, CONFIGS, window_s=WINDOW_S)


def test_configuration_names_are_checked_against_the_grid():
    grid = adr.grid_config_names()
    assert arf.resolve_configurations(None) == grid
    assert arf.resolve_configurations("all") == grid
    assert arf.resolve_configurations(CONFIGS + CONFIGS[:2]) == CONFIGS
    assert arf.resolve_configurations("autoreject/self") == ["autoreject/self"]
    with pytest.raises(ValueError, match="unknown autoreject configuration"):
        arf.resolve_configurations(["v2/self"])  # a base name, not a grid name
    with pytest.raises(ValueError, match="no autoreject configuration"):
        arf.resolve_configurations([])
    for name in grid:
        assert arf.parse_configuration(name) == RR.parse_config_name(name), name
