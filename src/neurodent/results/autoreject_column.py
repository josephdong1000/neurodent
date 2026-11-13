"""The autoreject column of a WAR: the adapted autoreject detector's flags of every window.

``AnimalAnalyzer.compute_windowed_analysis(autoreject=...)`` adds the column
:data:`neurodent.constants.AUTOREJECT_COLUMN` from
:func:`neurodent.analysis.autoreject_flags.compute_autoreject_flags`. Each row's cell is a dict from
configuration name (``autoreject_detector.grid_config_names()``) to a list of bool, one per channel in
the WAR's channel order, True where that configuration flags the window on that channel. The rows of
a recording the detector could not be fit on, one with fewer complete windows than the cutoff search
needs or with NaN or inf samples, hold None, which flags nothing.

One dict per row keeps every configuration's flags with its window through every row operation (the
sort by timestamp, the row batches of the streaming engine) and names the configurations in the data
itself, so a filter can refuse a configuration the WAR does not hold. The flags are not a feature: the
column is never averaged, plotted or masked by a filter. Reordering and padding the channels moves the
flags with their channels, and a padded channel is never flagged. Aggregating windows leaves the column
out, since the flags of single windows have no value for a group of them. The parquet files store the
column as a struct of lists of bool, and a parquet round trip gives each dict its keys in sorted order.
"""

from __future__ import annotations

import numpy as np

from neurodent import constants


def flag_cells(flags: np.ndarray, configurations: list) -> list:
    """Return the column's cells for a recording's flags.

    Args:
        flags (np.ndarray): ``(n_windows, n_configurations, n_channels)`` bool.
        configurations (list[str]): Configuration names, in the order of the flags' second axis.

    Returns:
        list[dict]: One cell per window, ``{configuration: [bool per channel]}``.

    Raises:
        ValueError: If the flags are not 3-D or the names do not match their second axis.
    """
    flags = np.asarray(flags, dtype=bool)
    if flags.ndim != 3 or flags.shape[1] != len(configurations):
        raise ValueError(
            f"flags are {flags.shape}, expected (windows, {len(configurations)} configurations, channels)"
        )
    names = list(configurations)
    return [{name: window[k].tolist() for k, name in enumerate(names)} for window in flags]


def reorder_pad_cells(cells, channel_map: dict, source_channels: list, n_target: int) -> list:
    """Return the cells with each configuration's flags in a new channel order.

    Mirrors the features' ``reorder_pad`` (:mod:`neurodent.results.feature_handlers`): a source channel
    the target lacks is dropped, and a target channel the source lacks is never flagged (False), where
    a feature is padded with NaN. New dicts and lists are built, so cells shared with another frame are
    left alone.

    Args:
        cells: The column's cells, dicts or None.
        channel_map (dict[str, int]): Target position of each target channel.
        source_channels (list[str]): The cells' current channel order.
        n_target (int): Number of target channels.

    Returns:
        list: The reordered cells; None stays None.
    """
    moves = [(i, channel_map[ch]) for i, ch in enumerate(source_channels) if ch in channel_map]
    out = []
    for cell in cells:
        if not isinstance(cell, dict):
            out.append(None)
            continue
        new = {}
        for name, flags in cell.items():
            row = [False] * n_target
            for src, dst in moves:
                row[dst] = bool(flags[src])
            new[name] = row
        out.append(new)
    return out


def flag_mask(cells, configuration: str, n_channels: int) -> np.ndarray:
    """Return one configuration's flags as a ``(W, C)`` bool array, True where the window is flagged.

    A None cell, a recording the detector could not be fit on, flags nothing.

    Args:
        cells: The column's cells, dicts or None.
        configuration (str): The configuration whose flags to take.
        n_channels (int): Channels of the WAR.

    Returns:
        np.ndarray: ``(len(cells), n_channels)`` bool.

    Raises:
        ValueError: If a cell lacks the configuration, naming the configurations the column holds, or
            its flags are not one per channel.
    """
    cells = list(cells)
    out = np.zeros((len(cells), n_channels), dtype=bool)
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            continue
        if configuration not in cell:
            raise ValueError(
                f"the {constants.AUTOREJECT_COLUMN!r} column holds no configuration {configuration!r}; it holds "
                f"{sorted(cell)}"
            )
        flags = cell[configuration]
        if len(flags) != n_channels:
            raise ValueError(
                f"row {i} of the {constants.AUTOREJECT_COLUMN!r} column has {len(flags)} flags for "
                f"{configuration!r}, the WAR has {n_channels} channels"
            )
        out[i] = flags
    return out
