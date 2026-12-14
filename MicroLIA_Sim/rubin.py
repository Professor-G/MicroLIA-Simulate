#!/usr/bin/env python3
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd

LENSES = ("PSPL", "USBL_PLANETARY", "USBL_STELLAR", "FFP", "BS", "NFW")
VARIABLES = ("DELTA_SCUTI", "RRAB", "RRC", "CEPHEID", "ECLIPSING_BINARIES",
             "MIRA", "DWARF_NOVA", "MDWARF_FLARE")
CLASSES = (*LENSES, "CONSTANT", *VARIABLES)
BANDS = "ugrizy"


def _lens_priors(pg, name, overrides):
    """
    Function to build the generation configuration and priors for one lens class.

    Parameters
    ----------
    pg : module
        The param_generation module.
    name : str
        The lens class (from the LENSES list above).
    overrides : dict
        User priors.

    Returns
    -------
    tuple of (GenerationConfig, dict)
        Configuration and priors for the TRILEGAL event generator.
    """
    model = {"FFP": "FSPL", "USBL_PLANETARY": "USBL", "USBL_STELLAR": "USBL"}.get(name, name)
    config = pg.GenerationConfig(model_type=model, custom_blending=False, enable_parallax=True,
                                 use_trilegal_mass=False, physical_vectors=False,
                                 sample_tE_directly=name != "FFP")
    priors = dict(u0=pg.Uniform(0., 1.5), traj_angle_rad=pg.Uniform(0., 2*np.pi),
                  blend_scale=pg.Uniform(0., 1.))
    if name == "FFP":
        priors["lens_mass_solar"] = pg.LogUniform(3e-7, 0.02)
    else:
        priors["tE"] = pg.LogUniform(1., 300.)
    if model == "USBL":
        priors["q"] = pg.LogUniform(1e-5, 0.05) if name == "USBL_PLANETARY" else pg.Uniform(0.05, 1.)
        priors.update(alpha=pg.Uniform(0., 2*np.pi), semi_major_axis_au=pg.LogUniform(0.1, 30.),
                      origin=pg.Fixed("center_of_mass"))
    if name in ("BS", "NFW"):
        priors["t_m"] = pg.LogUniform(0.05, 5.)
    unknown = set(overrides) - (priors.keys() | {"t0"})
    if unknown:
        raise ValueError(f"Unsupported {name} priors: {sorted(unknown)}")
    if "origin" in overrides:
        raise ValueError("The binary lens simulator uses center_of_mass as its origin.")
    return config, priors | overrides


def generate_parameters(class_name, ra, dec, n_events=1, *, min_mjd=None, max_mjd=None, opsim=None,
                        priors=None, radius_deg=0.2, query_limit=50_000, ds_max_pc=10_000.,
                        seed=None, max_attempts=5):
    """
    Generate the event parameters for one class. To do this we need to query
    the Astro Data Lab TRILEGAL catalog.

    Parameters
    ----------
    class_name : str
        The class (from CLASSES list at beginning of this script, e.g., "RRAB").
    ra, dec : float or array-like
        Paired right ascensions and declinations in degrees.
    n_events : int or array-like of int, optional
        Events per unique position. Default is 1 (i.e., one count per input pair).
    min_mjd, max_mjd : float or array-like, optional
        First and last visit MJD for lens generation, shared or per position.
        By default, peak times are drawn over this window extended by 150 days
        on each side and accepted within half an event timescale of the window.
    opsim : str, Path or OpSim, optional
        Database path or loaded survey used to look up omitted lens visit dates.
    priors : dict, optional
        Lens prior overrides, e.g., {"tE": pg.Fixed(30)}. By default one
        uniform ``blend_scale`` in [0, 1] scales foreground flux in all six bands.
    radius_deg : float, optional
        TRILEGAL query radius in degrees. Default is 0.2.
    query_limit : int, optional
        Maximum catalog rows per lens query. Default is 50,000.
    ds_max_pc : float, optional
        Maximum source distance for lens queries in parsecs. Default is 10,000.
    seed : int, optional
        Seed for local draws. Random catalog selection runs on the server.
    max_attempts : int, optional
        Maximum consecutive failed attempts at one position. Default is 5.

    Returns
    -------
    pandas.DataFrame
        One row per event with coordinates, class name, event ID and the
        class-specific parameters which can be passed to ``simulate_events``.
    """
    from . import param_generation as pg

    name = class_name.upper()
    if name not in CLASSES:
        raise ValueError(f"Choose a class from {CLASSES}.")
    if max_attempts < 1 or radius_deg <= 0 or not np.isfinite(radius_deg):
        raise ValueError("Use a positive max_attempts and cone radius.")
    x, y = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (ra, dec))
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError("Provide one RA and Dec per position.")
    if not (np.all((0 <= x) & (x < 360)) and np.all(abs(y) <= 90)):
        raise ValueError("RA must be in [0, 360) and Dec in [-90, 90].")
    counts = np.broadcast_to(n_events, x.shape)
    if not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 1):
        raise ValueError("n_events must be a positive integer per position.")
    fields = pd.DataFrame(dict(ra=x, dec=y, n=counts))
    if name in LENSES:
        if min_mjd is None and max_mjd is None and opsim is not None:
            obs = load_opsim(opsim) if isinstance(opsim, (str, Path)) else opsim
            min_mjd, max_mjd = [], []
            for a, d in zip(x, y):
                times = obs.get_observations(a, d, cols=["time"])["time"]
                if len(times) == 0:
                    raise ValueError(f"No OpSim visits at ({a}, {d}).")
                min_mjd.append(np.min(times))
                max_mjd.append(np.max(times))
        if min_mjd is None or max_mjd is None:
            raise ValueError("Supply min_mjd and max_mjd, or opsim to look them up.")
        fields["start"] = np.broadcast_to(min_mjd, x.shape).astype(float)
        fields["end"] = np.broadcast_to(max_mjd, x.shape).astype(float)
        if not np.isfinite(fields[["start", "end"]]).all().all() or (fields.start > fields.end).any():
            raise ValueError("Supply finite, ordered observing dates in MJD.")
        config, base = _lens_priors(pg, name, dict(priors or {}))
    elif priors:
        raise ValueError("Only lens classes use lens priors.")
    fields = fields.drop_duplicates()
    if fields.duplicated(["ra", "dec"]).any():
        raise ValueError("Repeated coordinates have different counts or dates.")

    rng = np.random.default_rng(seed)
    results = []
    for field in fields.itertuples(index=False):
        if name in LENSES:
            draws = {"t0": pg.Uniform(field.start - 150., field.end + 150.), **base}
            pg.validate_priors(config, draws)
        remaining = field.n
        failures = 0
        while remaining:
            try:
                if name in LENSES:
                    batch = pg.generate_trilegal_event_table(
                        ra=field.ra, dec=field.dec, n_events=int(1.2*remaining) + 50,
                        cfg=config, priors=draws, radius_deg=radius_deg, query_limit=query_limit,
                        ds_max_pc=ds_max_pc, random_selection=failures > 0,
                        random_seed=int(rng.integers(2**63)))
                    if len(batch):
                        batch = batch.loc[batch.t0.between(field.start - 0.5*batch.tE,
                                                          field.end + 0.5*batch.tE)]
                else:
                    cols = ("ra,dec,mu0,pmracosd,pmdec,umag,gmag,rmag,imag,zmag,ymag,logl,logte,mass"
                            if name == "CONSTANT" else "ra,dec,gmag,rmag,imag")
                    sql = (f"SELECT {cols} FROM lsst_sim.simdr2 WHERE "
                           f"q3c_radial_query(ra,dec,{field.ra},{field.dec},{float(radius_deg)}) "
                           f"ORDER BY random() LIMIT {remaining}")
                    reply = pg.qc.query(sql=sql, fmt="csv", timeout=300)
                    if isinstance(reply, bytes):
                        reply = reply.decode()
                    batch = pd.read_csv(StringIO(reply)).loc[:, cols.split(",")].dropna()
                if batch.empty:
                    raise ValueError("No usable catalogue rows or accepted events.")
            except Exception as error:
                failures += 1
                if failures >= max_attempts:
                    raise RuntimeError(f"{name} at ({field.ra}, {field.dec}) still needs "
                                       f"{remaining} events: {error}") from error
                continue
            batch = batch.iloc[:remaining].copy()
            if name in LENSES:
                if not batch.blend_scale.between(0., 1.).all():
                    raise ValueError("The installed generator must return blend_scale in [0, 1].")
                batch["obs_start_mjd"], batch["obs_end_mjd"] = field.start, field.end
            elif name == "CONSTANT":
                batch["distance_pc"] = 10 ** ((batch.mu0 + 5) / 5)
            else:
                batch["reference_band"], batch["reference_mag"] = "i", batch.imag
                batch["bailey"] = VARIABLES.index(name)
            batch["ra"], batch["dec"] = field.ra, field.dec
            results.append(batch)
            remaining -= len(batch)
            failures = 0
    events = pd.concat(results, ignore_index=True)
    events["class_name"], events["event_id"] = name, np.arange(len(events))
    return events


def load_opsim(path):
    """
    Load Rubin visits and observing conditions from an OpSim database.

    Parameters
    ----------
    path : str or Path
        Path to a Rubin baseline v5.3 SQLite database (Note that versions before 5.3 are quite different!)

    Returns
    -------
    OpSim
        Visit table that can be reused across simulation calls.
    """
    from lightcurvelynx.obstable.opsim import OpSim

    return OpSim.from_db(str(path), sql_query="""
        SELECT observationId, fieldRA, fieldDec, observationStartMJD, band AS filter,
               visitExposureTime, numExposures, airmass, fiveSigmaDepth, seeingFwhmEff,
               skyBrightness, rotSkyPos FROM observations
    """)


def simulate_events(parameters, opsim, *, passband_dir=None, template_dir=None, seed=None):
    """
    Simulate multiband lightcurves at the Rubin visits for each event.

    Parameters
    ----------
    parameters : pandas.DataFrame
        Output of ``generate_parameters`` for one class, with unique event IDs.
    opsim : str, Path or OpSim
        Baseline v5.3 database path or visit table returned by ``load_opsim``.
    passband_dir : str or Path, optional
        Parent of the LSST passband files (e.g. ``LSST/u.dat``). Defaults to ``~/lclx_data/passbands``.
    template_dir : str or Path, optional
        Directory of parsed SNANA text templates, required for variable classes.
        Stochastic templates draw burst start times within MJD 59000–65000.
    seed : int, optional
        Random seed for template draws and simulated measurement noise.

    Returns
    -------
    nested_pandas.NestedFrame
        One row per event. Each nested lightcurve includes the visit MJD,
        filter, flux and uncertainty in nJy, saturation flag and five-sigma
        limiting magnitude (``maglim``). For large runs, pass one position at a time.
    """
    from astropy.utils import iers
    from lightcurvelynx.astro_utils.passbands import PassbandGroup
    from lightcurvelynx.simulate import simulate_lightcurves
    from lightcurvelynx.survey_info import SurveyInfo
    from ._rubin_models import build_model

    names = parameters.class_name.unique()
    if len(names) != 1 or names[0] not in CLASSES or not parameters.event_id.is_unique:
        raise ValueError("Supply parameters for one class with a unique event_id per row.")
    obs = load_opsim(opsim) if isinstance(opsim, (str, Path)) else opsim
    directory = Path(passband_dir).expanduser() if passband_dir else Path.home() / "lclx_data/passbands"
    bands = PassbandGroup.from_preset("LSST", filters=list(BANDS), table_dir=directory)
    rng = np.random.default_rng(seed)
    model = build_model(parameters, names[0], template_dir, rng)
    with (iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None),
          iers.conf.set_temp("iers_degraded_accuracy", "warn")):
        curves = simulate_lightcurves(model, len(parameters), SurveyInfo(obstable=obs, passbands=bands),
                                      rng=rng, num_jobs=1, batch_size=len(parameters),
                                      obstable_save_cols=["maglim"], obs_time_window_offset=None,
                                      drop_empty_rows=False)
    for col in ("event_id", "class_name", "ra", "dec", "point_id", "regime"):
        if col in parameters:
            curves[col] = parameters[col].to_numpy()
    return curves
