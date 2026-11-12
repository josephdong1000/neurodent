"""The autoreject column of a WAR: the adapted autoreject detector's flags of every window.

``AnimalAnalyzer.compute_windowed_analysis(autoreject=...)`` adds the column
:data:`neurodent.constants.AUTOREJECT_COLUMN` from
:func:`neurodent.analysis.autoreject_flags.compute_autoreject_flags`. Each row's cell is a dict from
configuration name (``autoreject_detector.grid_config_names()``) to a list of bool, one per channel in
the WAR's channel order, True where that configuration flags the window on that channel. The rows of
a recording the detector could not be fit on, one with fewer complete windows than the cutoff search
needs, hold None, which flags nothing.

One dict per row keeps every configuration's flags with its window through every row operation (the
sort by timestamp, the row batches of the streaming engine) and names the configurations in the data
itself, so a filter can refuse a configuration the WAR does not hold. The flags are not a feature: the
column is never averaged, plotted or masked by a filter.
"""

from __future__ import annotations

import numpy as np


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
