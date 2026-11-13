"""Autoreject flags of every complete window of one recording.

:func:`compute_autoreject_flags` applies the adapted autoreject detector
(:mod:`neurodent.results.autoreject_detector`) to one recording with the procedure the evaluation
applies to unlabeled recordings, ``scan_recording`` in ``scripts/labeling/rejection_rates.py``:

1. The cutoffs of the requested configurations are fit on the recording's pool of up to
   ``max_fit_fragments`` windows, read by ``build_fit_epochs``. ``fit_seed`` seeds the subsample of a
   longer recording and nothing else; the cutoff search keeps the detector's default split seed.
   The subsample is drawn as in the evaluation's tree, from a count that includes a ragged final
   window, which is left out when drawn, so the pool can hold one window fewer than the cap.
   Configurations that share spectral settings are fit by one ``fit_configs`` call.
2. Every complete window is read again through
   :class:`~neurodent.analysis.long_recording_analyzer.LongRecordingAnalyzer`, notched at the line
   frequency on its own and converted from uV to volts, a chunk of windows at a time so memory stays
   bounded. Each window is scored with the stored parameters and flagged on a channel where its score
   exceeds that channel's cutoff.
3. Rescoring the pool windows must reproduce the scores the cutoffs were fit on, or the computation
   stops: equal scores show the second read gave the samples the cutoffs were fit on.

The windows are those of ``LongRecordingOrganizer.get_num_fragments``: the complete windows of the
recording, in order. ``AnimalAnalyzer.compute_windowed_analysis`` gives the recording one row per
window, in the same order, so window ``i`` here is row ``i`` of the recording there.

Two things differ from ``scan_recording`` and change no value. A window's spectrum is computed once
per spectral setting and shared by the configurations that use it, where ``score_fragments``
computes the same spectrum again for each configuration, which takes four times as long. And with
``parallel`` set and a ``dask.distributed`` client active, chunks are scored as tasks on the client,
while this process reads the next chunks. The scores of a window depend on its own samples only, so
neither the chunk size nor where a chunk is scored changes them.

The fit pool holds up to ``max_fit_fragments`` windows in memory twice (as read, in float32, and in
float64 for the fit), and the common-mode medians of the peak-to-peak configurations copy it twice
more for a moment: about 7 GB at the peak for a pool of 5000 windows of 10 channels at 1000 Hz.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import logging
import re
import time
from typing import NamedTuple, Optional

import numpy as np

from neurodent.core.utils import BatchTimeoutError, resolve_channels
from neurodent.core.utils.dask_batches import FIRST_TIMEOUT_S, batch_timeout
from neurodent.results import autoreject_detector as adr
from .long_recording_analyzer import LongRecordingAnalyzer

CHUNK_WINDOWS = 300
"""Windows read and scored at a time, as ``CHUNK_FRAGMENTS`` in ``rejection_rates.py``. The flags do
not depend on it."""

MIN_FIT_WINDOWS = 3
"""The fewest windows the cutoff search of every configuration can be fit on.

The splits of the common-mode (+CMR) configurations stratify real against reconstructed rows, and
with fewer than 3 windows a split leaves one of the two classes out of its training or held-out part,
which scikit-learn refuses. The other configurations need 2, and ``scan_recording`` fits them on a
recording of 2 windows (10 to 15 s); the pipeline applies this one minimum to every configuration
and gives such a recording no flags, a deliberate departure for a recording that short."""

# A spectral grid name, as adr.grid_config_names spells it: {representation}/{config}@nf{n}_na{m}.
_SPECTRAL_NAME = re.compile(r"(?P<rep>[^/@]+)/(?P<base>[^@]+)@nf(?P<nf>\d+)_na(?P<na>\d+)")

# Rescored pool windows must match the fit's scores to this relative tolerance, as in rejection_rates.
_POOL_RTOL = 1e-9

logger = logging.getLogger(__name__)


class NonFiniteSamplesError(ValueError):
    """A window of the recording holds NaN or inf samples, which the autoreject detector has no rule for."""


def resolve_configurations(configurations=None) -> list[str]:
    """Return the requested configuration names in order without repeats, checked against the grid.

    Args:
        configurations: Names from ``autoreject_detector.grid_config_names()``, one name, or None or
            ``"all"`` for the whole grid.

    Returns:
        list[str]: The names.

    Raises:
        ValueError: If a name is not in the grid, or the list is empty.
    """
    grid = adr.grid_config_names()
    if configurations is None or configurations == "all":
        return list(grid)
    if isinstance(configurations, str):
        configurations = [configurations]
    unknown = [name for name in configurations if name not in grid]
    if unknown:
        raise ValueError(
            f"unknown autoreject configuration(s) {unknown}; choose from autoreject_detector.grid_config_names()"
        )
    names = list(dict.fromkeys(configurations))
    if not names:
        raise ValueError("no autoreject configuration requested")
    return names


def parse_configuration(name: str):
    """Split a grid configuration name into its base configuration and spectral settings.

    Args:
        name (str): A name from ``autoreject_detector.grid_config_names()``.

    Returns:
        tuple: ``(base, spectral)``. ``base`` names an entry of ``autoreject_detector.CONFIG_NAMES``;
        ``spectral`` holds ``representation``, ``n_frequencies`` and ``n_averages`` for a spectral
        name, or is None for a peak-to-peak one.
    """
    m = _SPECTRAL_NAME.fullmatch(name)
    if m is None:
        return name, None
    return m["base"], {"representation": m["rep"], "n_frequencies": int(m["nf"]), "n_averages": int(m["na"])}


def fit_configurations(X, fs, configurations=None, *, parallel=False) -> dict:
    """Fit the named grid configurations on one pool, as ``fit_requested`` in ``rejection_rates.py``.

    Names that share spectral settings are fit by one ``autoreject_detector.fit_configs`` call, which
    computes their spectra once, and each fit is renamed to its grid name. ``fit_grid`` does the same
    per setting, so a configuration gets the same cutoffs, baselines and scores either way. The cutoff
    search keeps the detector's default split seed.

    Args:
        X: ``(F, C, T)`` windows in volts.
        fs: Sampling rate in Hz.
        configurations: See :func:`resolve_configurations`.
        parallel (bool): Fan the spectral work out over dask, as ``fit_configs`` does.

    Returns:
        dict: ``{name: DetectorFit}`` in the order of the names.
    """
    names = resolve_configurations(configurations)
    X = np.asarray(X, dtype=float)  # converted once rather than in every fit_configs call
    groups = {}
    for name in names:
        base, spectral = parse_configuration(name)
        key = None if spectral is None else tuple(sorted(spectral.items()))
        groups.setdefault(key, []).append((name, base))
    fits = {}
    for key, members in groups.items():
        settings = {} if key is None else dict(key)
        got = adr.fit_configs(X, fs, configs=[base for _, base in members], parallel=parallel, **settings)
        for name, base in members:
            fits[name] = dataclasses.replace(got[base], config=name)
    return {name: fits[name] for name in names}


class AutorejectFlags(NamedTuple):
    """The autoreject flags of one recording's complete windows (the return of :func:`compute_autoreject_flags`).

    Attributes:
        configurations (list[str]): Configuration names, in the order of the flags' second axis.
        channels (list[str]): Canonical channel names, in the recording's channel order.
        flags (np.ndarray): ``(n_windows, n_configurations, n_channels)`` bool, True where the
            configuration flags the window on the channel.
        thresholds (np.ndarray): ``(n_configurations, n_channels)`` fitted cutoffs.
        n_fit_windows (int): Windows in the pool the cutoffs were fit on.
    """

    configurations: list
    channels: list
    flags: np.ndarray
    thresholds: np.ndarray
    n_fit_windows: int


class _ScoringGroup(NamedTuple):
    """Configurations that score windows with the same spectrum, or with the peak-to-peak amplitude."""

    kind: str
    fs: float
    spectral: Optional[dict]
    freqs: Optional[np.ndarray]
    members: list  # [(index on the configuration axis, (C, P) baselines or None)]


def _scoring_groups(fits: dict) -> list:
    """Group fitted configurations by the spectrum they score windows with."""
    groups = {}
    for k, fit in enumerate(fits.values()):
        if fit.kind == "amp":
            key = ("amp",)
        else:
            key = ("spec", float(fit.fs), tuple(sorted(fit.spectral.items())))
        if key not in groups:
            groups[key] = _ScoringGroup(fit.kind, fit.fs, fit.spectral, fit.freqs, [])
        groups[key].members.append((k, fit.baselines))
    return list(groups.values())


def _score_chunk(X, groups, n_configurations, n_samples, first_window=0):
    """Return the scores of a chunk of windows under every configuration.

    Computes what ``autoreject_detector.score_fragments`` computes for each configuration: the
    peak-to-peak amplitude, or the RMS deviation of each window's dB spectrum from the channel's stored
    baseline, with the spectrum computed once per spectral setting.

    Args:
        X: ``(n, C, T)`` windows in volts.
        groups (list): :func:`_scoring_groups` of the fits.
        n_configurations (int): Configurations in the fits.
        n_samples (int): Samples per window the fits used.
        first_window (int): Index of the chunk's first window, for error messages.

    Returns:
        np.ndarray: ``(n, n_configurations, C)`` scores.

    Raises:
        NonFiniteSamplesError: If a window holds NaN or inf.
        ValueError: If a window has another length or other spectral bins than the fits.
    """
    X = np.asarray(X, dtype=float)  # converted once rather than for every configuration
    if X.ndim != 3 or X.shape[2] != n_samples:
        raise ValueError(f"windows are {X.shape}, expected (windows, channels, {n_samples})")
    finite = np.isfinite(X).all(axis=2)
    if not finite.all():
        w, c = (int(i) for i in np.argwhere(~finite)[0])
        raise NonFiniteSamplesError(
            f"window {first_window + w} holds NaN or inf samples on channel {c}; the autoreject detector "
            "has no rule for missing samples"
        )
    n, n_channels, _ = X.shape
    scores = np.empty((n, n_configurations, n_channels))
    for group in groups:
        if group.kind == "amp":
            amplitude = X.max(axis=2) - X.min(axis=2)
            for k, _ in group.members:
                scores[:, k, :] = amplitude
            continue
        freqs, S = adr.log_spectra(X, group.fs, parallel=False, **group.spectral)
        if not np.array_equal(freqs, group.freqs):
            raise ValueError("spectral bins differ from those the cutoffs were fit on")
        for k, baselines in group.members:
            for c in range(n_channels):
                scores[:, k, c] = adr.spec_feat(S[:, c, :], baselines[c])
    return scores


def _active_client():
    """Return the active ``dask.distributed`` client, or None."""
    try:
        from distributed import get_client

        return get_client()
    except (ImportError, ValueError):
        return None


def _score_on_client(client, bounds, read, take, groups, n_configurations, n_samples, first_timeout_s):
    """Score chunks as tasks on ``client``, reading each chunk here, and hand each result to ``take`` in order.

    Up to two chunks per worker are on the cluster at once, so memory holds that many chunks. A chunk's
    samples go to a worker by ``scatter``, not inside the task. The first chunk may take
    ``first_timeout_s``; later ones get :func:`neurodent.core.utils.dask_batches.batch_timeout` seconds
    from the result before them, at the slowest rate per window seen so far.
    """
    n_workers = max(1, len(client.scheduler_info().get("workers", {})))
    in_flight = collections.deque()
    slowest, started = None, time.monotonic()
    next_chunk = 0
    try:
        while next_chunk < len(bounds) or in_flight:
            while next_chunk < len(bounds) and len(in_flight) < 2 * n_workers:
                start, stop = bounds[next_chunk]
                data = client.scatter(read(start, stop))
                future = client.submit(
                    _score_chunk, data, groups, n_configurations, n_samples, start, pure=False
                )
                in_flight.append((start, stop, data, future))
                next_chunk += 1
            start, stop, data, future = in_flight.popleft()
            timeout = (
                None if first_timeout_s is None
                else batch_timeout(stop - start, slowest, first_timeout_s)
            )
            try:
                scores = future.result(timeout=timeout)
            # On Python 3.10 a Future's timeout is asyncio's TimeoutError, not the builtin
            except (TimeoutError, asyncio.TimeoutError) as e:
                raise BatchTimeoutError(
                    f"Autoreject scoring of windows {start} to {stop - 1} did not finish within {timeout:.0f} s. "
                    "The chunks still running were cancelled."
                ) from e
            del data, future
            finished = time.monotonic()
            per_window = (finished - started) / (stop - start)
            slowest = per_window if slowest is None else max(slowest, per_window)
            started = finished
            take(start, stop, scores)
    finally:
        if in_flight:
            client.cancel([f for _, _, _, f in in_flight] + [d for _, _, d, _ in in_flight])


def compute_autoreject_flags(
    lro,
    configurations=None,
    *,
    window_s: float = 5.0,
    max_fit_fragments: Optional[int] = adr.MAX_FIT_FRAGMENTS,
    fit_seed: int = 0,
    chunk_windows: int = CHUNK_WINDOWS,
    parallel: bool = False,
    first_timeout_s: Optional[float] = FIRST_TIMEOUT_S,
) -> AutorejectFlags:
    """Return the autoreject flags of every complete window of one recording, and the fitted cutoffs.

    Follows ``scan_recording`` in ``scripts/labeling/rejection_rates.py``, as the module docstring
    describes, and gives the same flags and cutoffs as it gives in the evaluation's tree (e1bc1da7).
    Until ``build_fit_epochs`` drew the pool from the evaluation's count, a recording with a ragged tail
    and more windows than ``max_fit_fragments`` got another pool, so other cutoffs and flags. The cutoff
    search runs in this process.

    Args:
        lro (LongRecordingOrganizer): The recording.
        configurations: Names from ``autoreject_detector.grid_config_names()``, or None or ``"all"``
            for the whole grid (38 configurations).
        window_s (float): Window length in seconds, as in ``compute_windowed_analysis``.
        max_fit_fragments (int, optional): Pool cap; None or 0 fits on every window. Defaults to
            ``autoreject_detector.MAX_FIT_FRAGMENTS``.
        fit_seed (int): Seed of the pool subsample of a recording longer than the cap, and nothing else.
        chunk_windows (int): Windows read and scored at a time. The flags do not depend on it.
        parallel (bool): Score chunks as tasks on the active ``dask.distributed`` client, when there is
            one. Without one the chunks are scored here.
        first_timeout_s (float, optional): Seconds the first chunk scored on a client may take, see
            :func:`neurodent.core.utils.dask_batches.batch_timeout`. None sets no deadline.

    Returns:
        AutorejectFlags: The flags, ``(n_windows, n_configurations, n_channels)`` bool, the cutoffs,
        ``(n_configurations, n_channels)``, and what they belong to.

    Raises:
        NonFiniteSamplesError: If a window holds NaN or inf samples, a ``ValueError``: a pool window
            before the fit, named by its window index in the recording, or a window of the scan. A
            pool window used to be named by its row in the pool, in the detector's own error.
        ValueError: On an unknown configuration, a recording with fewer than :data:`MIN_FIT_WINDOWS`
            complete windows (whatever the configurations, where ``scan_recording`` fits those
            without the common-mode comparison on 2), or a common-mode configuration with fewer than
            2 channels.
        RuntimeError: If the second read gives other channels, window lengths or samples than the pool.
        BatchTimeoutError: If a chunk scored on a client passes its deadline.
    """
    names = resolve_configurations(configurations)
    if chunk_windows < 1:
        raise ValueError(f"chunk_windows must be at least 1, got {chunk_windows}")
    lan = LongRecordingAnalyzer(lro, fragment_len_s=window_s, apply_notch_filter=True)
    n_windows = lan.n_fragments
    if n_windows < MIN_FIT_WINDOWS:
        raise ValueError(
            f"{lro.display_name} has {n_windows} complete windows of {window_s} s; the autoreject cutoff "
            f"search needs at least {MIN_FIT_WINDOWS}"
        )

    t0 = time.monotonic()
    pool = adr.build_fit_epochs(
        lro, None, fragment_len_s=window_s, max_fit_fragments=max_fit_fragments, seed=fit_seed
    )
    pool_indices = np.rint(pool.grid_times / window_s).astype(int)
    finite = np.isfinite(pool.X).all(axis=2)
    if not finite.all():
        row, c = (int(i) for i in np.argwhere(~finite)[0])
        raise NonFiniteSamplesError(
            f"{lro.display_name}: window {int(pool_indices[row])} holds NaN or inf samples on channel "
            f"{pool.channels[c]}; the autoreject detector has no rule for missing samples"
        )
    fits = fit_configurations(pool.X, pool.fs, names)
    pool_channels, pool_fs, n_pool = list(pool.channels), pool.fs, int(pool.X.shape[0])
    del pool  # release the pool's samples before the scan
    t_fit = time.monotonic() - t0

    channels = resolve_channels(list(lan.channel_names))
    fs = int(lan.f_s)
    if channels != pool_channels or fs != pool_fs:
        raise RuntimeError(f"scan reads channels {channels} at {fs} Hz, pool has {pool_channels} at {pool_fs} Hz")
    win = int(round(window_s * lan.f_s))
    thresholds = np.stack([fit.thresholds for fit in fits.values()])  # (K, C)
    pool_scores = np.stack([fit.scores for fit in fits.values()], axis=1)  # (n_pool, K, C)
    groups = _scoring_groups(fits)
    n_configurations, n_channels = thresholds.shape
    flags = np.empty((n_windows, n_configurations, n_channels), dtype=bool)
    n_checked = 0

    def read(start, stop):
        frags = []
        for i in range(start, stop):
            f = lan.get_fragment_np(i)  # (n_samples, C) in uV
            if f.shape[0] != win:
                raise RuntimeError(f"window {i} has {f.shape[0]} samples, expected {win}")
            frags.append(f.T * 1e-6)  # (C, T) in volts
        return np.stack(frags, axis=0)

    def take(start, stop, scores):
        nonlocal n_checked
        in_chunk = (pool_indices >= start) & (pool_indices < stop)
        if in_chunk.any():
            close = np.isclose(scores[pool_indices[in_chunk] - start], pool_scores[in_chunk], rtol=_POOL_RTOL, atol=0.0)
            if not close.all():
                k = int(np.argwhere(~close)[0][1])
                raise RuntimeError(f"{names[k]}: rescored pool windows differ from the scores the cutoffs were fit on")
            n_checked += int(in_chunk.sum())
        flags[start:stop] = scores > thresholds

    bounds = [(start, min(start + chunk_windows, n_windows)) for start in range(0, n_windows, chunk_windows)]
    client = _active_client() if parallel else None
    t0 = time.monotonic()
    if client is None:
        for start, stop in bounds:
            take(start, stop, _score_chunk(read(start, stop), groups, n_configurations, win, start))
    else:
        _score_on_client(client, bounds, read, take, groups, n_configurations, win, first_timeout_s)
    if n_checked != n_pool:
        raise RuntimeError(f"{n_pool - n_checked} fit-pool window(s) missing from the scan")
    logger.info(
        f"{lro.display_name}: autoreject cutoffs of {n_configurations} configurations fit on {n_pool} windows in "
        f"{t_fit:.0f} s; {n_windows} windows x {n_channels} channels scored in {time.monotonic() - t0:.0f} s"
        f"{' on the dask client' if client is not None else ''}"
    )
    return AutorejectFlags(names, channels, flags, thresholds, n_pool)
