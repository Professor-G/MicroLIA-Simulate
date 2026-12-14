#!/usr/bin/env python3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .rubin import BANDS, CLASSES

_COLORS = dict(zip(BANDS, ("#5b46ab", "#18844b", "#c53d36", "#85451e", "#97549d", "#247e92")))
_AB_ZERO_NJY = 31.4


def _bands(bands):
    bands = tuple(bands)
    if not bands or any(b not in BANDS for b in bands):
        raise ValueError("Select one or more bands from ugrizy.")
    return bands


def _axes(ax, y_axis):
    if y_axis not in ("flux", "mag"):
        raise ValueError("y_axis must be 'flux' or 'mag'.")
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.set_ylabel("Flux density (nJy)" if y_axis == "flux" else "AB magnitude")
    ax.yaxis.set_inverted(y_axis == "mag")
    return ax


def _magnitudes(flux):
    mag = np.full(np.shape(flux), np.nan)
    positive = flux > 0
    mag[positive] = _AB_ZERO_NJY - 2.5 * np.log10(flux[positive])
    return mag


def plot_template(path, *, bands=BANDS, y_axis="mag", ax=None):
    """Plot a parsed SNANA template (x-axis in days).
    Select Rubin bands and either AB magnitude ('mag') or nJy ('flux').
    Returns the Matplotlib Axes.
    """
    from ._rubin_models import get_cached_template

    path = Path(path).expanduser()
    template = get_cached_template(path)
    available = [b for b in _bands(bands) if b in template]
    if not available:
        raise ValueError(f"No requested bands in {path.name}")
    ax = _axes(ax, y_axis)
    for b in available:
        mag = template[b]
        y = mag if y_axis == "mag" else 10 ** (-0.4 * (mag - _AB_ZERO_NJY))
        ax.plot(template["time"], y, color=_COLORS[b], label=b)
    ax.set(xlabel="Template time (days)", title=path.name)
    ax.legend()
    return ax


def _burst_grid(params, template_dir, start, end):
    """Include native samples of each burst, even when it falls between visits."""
    from ._rubin_models import burst_times, get_cached_template

    if template_dir is None:
        raise ValueError("Provide template_dir to draw the saved burst template.")
    template = get_cached_template(Path(template_dir).expanduser() / params["tbl.template_name"])
    duration = template["duration"]
    grid = []
    for t in burst_times(params["tbl.t0"], params["tbl.mean_period"], duration, params["tbl.event_id"]):
        if t <= end and t + duration >= start:
            grid.extend(t + template["time"])
            grid.extend((np.nextafter(t, -np.inf), t, t + duration, np.nextafter(t + duration, np.inf)))
    grid = np.asarray(grid)
    return grid[(grid >= start) & (grid <= end)]


def plot_lightcurve(data, row=0, *, view="observed", bands=BANDS, y_axis="flux",
                    mjd_window=None, phase=None, template_dir=None, n_points=1600, ax=None):
    """Plot one saved Rubin event. 

    Parameters
    ----------
    data : path, pandas.DataFrame or pandas.Series
        Simulation Parquet, loaded simulation table, or an individual event row.
    row : int
        Zero-based row position in a file or table. Ignored for a Series.
    view : {'observed', 'model', 'both'}
        Wheteher to plot the noisy measurements with uncertainties ('observed'), 
        the event's noiseless model ('model'), or their overlay ('both'). 
        The model uses the parameters saved during simulation.
    bands : str or sequence
        The passband(s) to plot, must be input as a subset of ugrizy, e.g. 'ri' to plot two filters only.
    y_axis : {'flux', 'mag'}
        Whether to plot the flux in nJy ('flux', retains negative measurements), or in AB magnitude
        which shows measurements with positive fluxes only.
    mjd_window : pair of floats, optional
        Start and end MJD to show.
    phase : bool, optional
        Whether to fold a periodic variable using its saved period and epoch. Defaults to
        phase for periodic models without an MJD window, otherwise plots in MJD.
    template_dir : path, optional
        Directory containing the original parsed template for a variable-star
        model. Lenses, constants, and observations alone need no template files.
    n_points : int
        Size of the gride used to uniformly sample the underlying model. 
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    """
    bands = _bands(bands)
    if view not in ("observed", "model", "both"):
        raise ValueError("The view argument must be 'observed', 'model', or 'both'.")
    if isinstance(data, (str, Path)):
        data = pd.read_parquet(data)
    event = data if isinstance(data, pd.Series) else data.iloc[row]
    visits = pd.DataFrame(event["lightcurve"])
    name = event["class_name"]
    if mjd_window is not None:
        start, end = mjd_window
        if not np.isfinite([start, end]).all() or start >= end:
            raise ValueError("The mjd_window argument must contain increasing, finite MJDs.")
        visits = visits.loc[visits.mjd.between(start, end)] if len(visits) else visits
    elif len(visits):
        start, end = visits.mjd.min(), visits.mjd.max()
    else:
        raise ValueError("This event has no visits. Supply mjd_window to plot its model.")

    params = event.get("params")
    periodic = isinstance(params, dict) and (params.get("tbl.period") or 0) > 0
    if phase is None:
        phase = periodic and view != "observed" and mjd_window is None
    if phase:
        if not periodic:
            raise ValueError("Phase requires a saved periodic variable with a positive period.")
        period, epoch = params["tbl.period"], params["tbl.t0"]

    ax = _axes(ax, y_axis)
    if view in ("model", "both"):
        from astropy.utils import iers
        from ._rubin_models import model_from_table

        if name not in CLASSES or not isinstance(params, dict):
            raise ValueError("Model plotting requires a Rubin class and its saved params.")
        table = {k[4:]: np.array([v]) for k, v in params.items() if k.startswith("tbl.") and v is not None}
        if not table:
            raise ValueError("No sampled tbl.* parameters found in this event.")
        if n_points < 2:
            raise ValueError("Use at least two model points.")
        if phase:
            x = np.linspace(0, 1, n_points)
            times = epoch + period * x
        else:
            times = np.linspace(start, end, n_points)
            if params.get("tbl.mean_period") is not None:
                times = np.union1d(times, _burst_grid(params, template_dir, start, end))
            if len(visits):
                times = np.unique(np.concatenate((times, visits.mjd.to_numpy())))
            if "tbl.t0" in params and start <= params["tbl.t0"] <= end:
                times = np.unique(np.append(times, params["tbl.t0"]))
            x = times
        with (iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None),
              iers.conf.set_temp("iers_degraded_accuracy", "warn")):
            model = model_from_table(table, name, template_dir)
            state = model.sample_parameters(num_samples=1)
            for b in bands:
                flux = np.asarray(model.compute_bandflux(times, b, state), dtype=float)
                y = flux if y_axis == "flux" else _magnitudes(flux)
                ax.plot(x, y, color=_COLORS[b], label=f"{b} model")

    if view in ("observed", "both") and len(visits):
        filters = visits["filter"].to_numpy().astype(str)
        for b in bands:
            band = visits.loc[filters == b]
            if y_axis == "mag":
                band = band.loc[band.flux > 0]
            if band.empty:
                continue
            x = band.mjd.to_numpy()
            y, err = band.flux.to_numpy(), band.fluxerr.to_numpy()
            if phase:
                x = ((x - epoch) / period) % 1.0
            if y_axis == "mag":
                err = (2.5 / np.log(10)) * err / y
                y = _magnitudes(y)
            ax.errorbar(x, y, yerr=err, fmt=".", ms=5, elinewidth=0.7,
                        color=_COLORS[b], label=f"{b} observed")
    ax.set(xlabel="Phase (cycles)" if phase else "MJD", title=f"{name} event {event['event_id']}")
    if phase:
        ax.set_xlim(0, 1)
    elif mjd_window is not None:
        ax.set_xlim(start, end)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(ncol=2 if view == "both" else 1)
    return ax
