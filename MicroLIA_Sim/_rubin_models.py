#!/usr/bin/env python3
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.mag_flux import Mag2FluxNode
from lightcurvelynx.math_nodes.given_sampler import TableSampler
from lightcurvelynx.models.physical_model import BandfluxModel
from lightcurvelynx.models.pylima_models import PyLIMAWrapperModel

from .rubin import BANDS, VARIABLES
from .variable_stars import calc_intensity_mean_mag

MAG_AB_ZP_NJY = 31.4

@lru_cache(maxsize=256)
def get_cached_template(path):
    """
    Read a parsed SNANA template and cache it by path.

    Parameters
    ----------
    path : str or Path
        Text file with header metadata and a CSV of times and band magnitudes.

    Returns
    -------
    dict
        Template metadata, times and per-band magnitude arrays. Periodic templates also include phase in cycles.
    """
    template = {}

    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'):
                key, val = line.strip('# \n').split(':', 1)
                key, val = key.strip(), val.strip()
                if val == 'True':
                    template[key] = True
                elif val == 'False':
                    template[key] = False
                elif val != 'None':
                    template[key] = float(val)
            else:
                break

    df = pd.read_csv(path, comment='#')
    template['time'] = df['Time'].to_numpy(dtype=np.float64)

    if template.get('is_periodic'):
        template['phase'] = template['time'] / template['native_period']

    for band in BANDS:
        if band in df.columns:
            template[band] = df[band].to_numpy(dtype=np.float64)

    return template

def _interp_periodic(phase_templ: np.ndarray, mag_templ: np.ndarray, phase_query: np.ndarray) -> np.ndarray:
    """
    Interpolate template magnitudes at phases folded into one cycle.

    Parameters
    ----------
    phase_templ, mag_templ : numpy.ndarray
        Template phases in cycles and corresponding band magnitudes.
    phase_query : numpy.ndarray
        Phases at which to evaluate the template, in cycles.

    Returns
    -------
    numpy.ndarray
        Interpolated magnitudes in query order.
    """
    phase_query = np.asarray(phase_query, dtype=np.float64) % 1.0
    order = np.argsort(phase_templ)
    return np.interp(phase_query, phase_templ[order], mag_templ[order])

class SNANAPeriodicModel(BandfluxModel):
    def __init__(self, tbl: TableSampler, template_dir: Path, node_label="snana_periodic"):
        """Register the event table's period, phase origin, template and photometry."""
        super().__init__(ra=tbl.ra, dec=tbl.dec, t0=tbl.t0, node_label=node_label)
        self.template_dir = template_dir
        self.filters = list(BANDS)

        self.add_parameter("period", tbl.period)
        self.add_parameter("template_name", tbl.template_name)
        self.add_parameter("amp_scale", tbl.amp_scale)
        self.add_parameter("reference_band", tbl.reference_band)
        self.add_parameter("reference_mag", tbl.reference_mag)

    def compute_bandflux(self, times: np.ndarray, filter: str, state) -> np.ndarray:
        """
        Evaluate the phase-folded template in one band.

        Parameters
        ----------
        times : numpy.ndarray
            Visit times in MJD.
        filter : str
            Rubin band label.
        state : GraphState
            Sampled model parameters for the event.

        Returns
        -------
        numpy.ndarray
            Flux density in nJy at each visit.
        """
        times = np.asarray(times, dtype=np.float64)

        params = self.get_local_params(state)

        t0 = float(params["t0"])
        period = float(params["period"])
        template_name = str(params["template_name"])
        amp_scale = float(params["amp_scale"])
        ref_band = str(params["reference_band"])
        target_mag = float(params["reference_mag"])

        template_path = self.template_dir / template_name
        template = get_cached_template(template_path)

        if filter not in template:
            return np.zeros(len(times), dtype=np.float64)

        if ref_band not in template:
            raise ValueError(f"Reference band {ref_band} missing from template {template_name}")

        ref_mag_template = template[ref_band]
        mean_ref_templ_mag = calc_intensity_mean_mag(ref_mag_template)
        delta_mag = target_mag - mean_ref_templ_mag

        phase_query = ((times - t0) / period) % 1.0
        band_phase_templ = template["phase"]
        band_mag_templ = template[filter]

        mag_interp = _interp_periodic(band_phase_templ, band_mag_templ, phase_query)

        if amp_scale != 1.0:
            band_mean_mag = calc_intensity_mean_mag(band_mag_templ)
            mag_interp = band_mean_mag + amp_scale * (mag_interp - band_mean_mag)

        mag_out = mag_interp + delta_mag
        flux_out = 10.0 ** (-0.4 * (mag_out - MAG_AB_ZP_NJY))
        return np.asarray(flux_out, dtype=np.float64)

def burst_times(t0, mean_period, duration, event_id):
    """Yield the burst epochs for one saved stochastic event."""
    rng = np.random.default_rng(seed=event_id)
    t = 59000.0 + t0
    while t < 65000.0:
        yield t
        delta_t = rng.normal(mean_period, 0.25 * mean_period)
        t += max(delta_t, duration + 0.1)


class SNANAStochasticModel(BandfluxModel):
    def __init__(self, tbl: TableSampler, template_dir: Path, node_label="snana_stochastic"):
        """Register the event table's burst timing, template and photometry."""
        super().__init__(ra=tbl.ra, dec=tbl.dec, t0=tbl.t0, node_label=node_label)
        self.template_dir = template_dir
        self.filters = list(BANDS)

        self.add_parameter("event_id", tbl.event_id)
        self.add_parameter("mean_period", tbl.mean_period)
        self.add_parameter("template_name", tbl.template_name)
        self.add_parameter("amp_scale", tbl.amp_scale)
        self.add_parameter("reference_band", tbl.reference_band)
        self.add_parameter("reference_mag", tbl.reference_mag)

    def compute_bandflux(self, times: np.ndarray, filter: str, state) -> np.ndarray:
        """
        Evaluate the burst template using the event ID to reproduce burst times across bands.

        Parameters
        ----------
        times : numpy.ndarray
            Visit times in MJD.
        filter : str
            Rubin band label.
        state : GraphState
            Sampled model parameters for the event.

        Returns
        -------
        numpy.ndarray
            Flux density in nJy at each visit.
        """
        times = np.asarray(times, dtype=np.float64)

        params = self.get_local_params(state)

        t0 = float(params["t0"])
        mean_period = float(params["mean_period"])
        event_id = int(params["event_id"])
        template_name = str(params["template_name"])
        amp_scale = float(params["amp_scale"])
        ref_band = str(params["reference_band"])
        target_mag = float(params["reference_mag"])

        template_path = self.template_dir / template_name
        template = get_cached_template(template_path)

        if filter not in template:
            return np.zeros(len(times), dtype=np.float64)

        if ref_band not in template:
            raise ValueError(f"Reference band {ref_band} missing from template {template_name}")

        duration = template["duration"]

        mean_ref_templ_mag = calc_intensity_mean_mag(template[ref_band])
        delta_mag = target_mag - mean_ref_templ_mag

        baseline_mag_templ = template[filter][0]
        baseline_mag = baseline_mag_templ + delta_mag

        flux_out = np.full(len(times), 10.0 ** (-0.4 * (baseline_mag - MAG_AB_ZP_NJY)), dtype=np.float64)

        for t_b in burst_times(t0, mean_period, duration, event_id):
            delta_t_obs = times - t_b
            active_mask = (delta_t_obs >= 0) & (delta_t_obs <= duration)

            if np.any(active_mask):
                mag_interp = np.interp(
                    delta_t_obs[active_mask],
                    template["time"],
                    template[filter]
                )

                if amp_scale != 1.0:
                    band_mean_mag = calc_intensity_mean_mag(template[filter])
                    mag_interp = band_mean_mag + amp_scale * (mag_interp - band_mean_mag)

                mag_out = mag_interp + delta_mag
                flux_out[active_mask] = 10.0 ** (-0.4 * (mag_out - MAG_AB_ZP_NJY))

        return np.asarray(flux_out, dtype=np.float64)


class ConstantStar(BandfluxModel):
    def __init__(self, table):
        """Convert the table's six band magnitudes into constant flux parameters."""
        super().__init__(ra=table.ra, dec=table.dec, node_label="source")
        for band in BANDS:
            self.add_parameter(f"flux_{band}", Mag2FluxNode(getattr(table, band + "mag")))

    def compute_bandflux(self, times, filter, state):
        """
        Evaluate the star's constant flux in one band.

        Parameters
        ----------
        times : numpy.ndarray
            Visit times in MJD.
        filter : str
            Rubin band label.
        state : GraphState
            Sampled model parameters for the event.

        Returns
        -------
        numpy.ndarray
            Flux density in nJy at each visit.
        """
        return np.full(len(times), self.get_local_params(state)[f"flux_{filter}"])


def build_model(frame, name, template_dir, rng):
    """
    Build a LightCurveLynx model that samples events in input row order.

    Parameters
    ----------
    frame : pandas.DataFrame
        Generated parameters for a single class.
    name : str
        Class name recorded in the parameter table.
    template_dir : str or Path or None
        Class-specific template directory for variable stars.
    rng : numpy.random.Generator
        Generator for template selection, amplitude and timing draws.

    Returns
    -------
    BandfluxModel
        Model ready to evaluate at the survey visits.
    """
    data = {key: frame[key].to_numpy() for key in ("ra", "dec", "event_id")}
    if name in VARIABLES:
        if template_dir is None:
            raise ValueError(f"Provide the directory of parsed {name} templates.")
        folder = Path(template_dir).expanduser()
        files = sorted(f.name for f in folder.glob("*.txt") if not f.name.startswith("."))
        if not files:
            raise ValueError(f"No .txt templates in {folder}")
        n = len(frame)
        data.update(reference_band=frame.reference_band.to_numpy(),
                    reference_mag=frame.reference_mag.to_numpy())
        if name in ("DWARF_NOVA", "MDWARF_FLARE"):
            data["mean_period"] = rng.lognormal(np.log(60.), 1., n)
            data["t0"] = rng.uniform(0., 365., n)
            data["amp_scale"] = rng.uniform(0.85, 1.15, n)
            data["template_name"] = rng.choice(files, n)
        else:
            data["amp_scale"] = rng.uniform(0.85, 1.15, n)
            data["template_name"] = rng.choice(files, n)
            periods, epochs = [], []
            for filename in data["template_name"]:
                native = get_cached_template(folder / filename)["native_period"]
                period = rng.normal(native, native * (0.15 if name == "MIRA" else 0.001))
                periods.append(period)
                epochs.append(rng.uniform(0., period))
            data.update(period=np.asarray(periods), t0=np.asarray(epochs))
        return model_from_table(data, name, folder)

    if name == "CONSTANT":
        data.update({b + "mag": frame[b + "mag"].to_numpy() for b in BANDS})
        return model_from_table(data, name)

    # Store baseline magnitude and Fblend/Fsource.
    for b in BANDS:
        baseline = frame.source_mags.str[b].to_numpy(float)
        g = frame.blend_g.str[b].to_numpy(float)
        if not (np.isfinite(baseline).all() and np.isfinite(g).all() and (g >= 0).all()):
            raise ValueError(f"Invalid baseline magnitude or blend ratio in {b}.")
        src = baseline + 2.5 * np.log10(1. + g)
        with np.errstate(divide="ignore"):
            data["blend_" + b] = np.where(g > 0, src - 2.5 * np.log10(g), 99.)
        data["src_" + b] = src
    for col in ("t0", *_lens_parameters(name).values()):
        data[col] = frame[col].to_numpy(float)
    return model_from_table(data, name)


def _lens_parameters(name):
    params = {col: col for col in ("u0", "tE", "piEN", "piEE")}
    if name.startswith("USBL_"):
        params.update(mass_ratio="q", separation="s", alpha="alpha", rho="rho")
    elif name == "FFP":
        params["rho"] = "rho"
    elif name in ("NFW", "BS"):
        params["t_m"] = "t_m"
    return params


def model_from_table(data, name, template_dir=None):
    """Construct a Rubin model from its sampled table columns, without new event draws."""
    table = TableSampler(data, in_order=True, node_label="tbl")
    if name in VARIABLES:
        if template_dir is None:
            raise ValueError(f"Provide the directory containing the saved {name} template.")
        cls = SNANAStochasticModel if name in ("DWARF_NOVA", "MDWARF_FLARE") else SNANAPeriodicModel
        return cls(table, Path(template_dir).expanduser(), node_label="source")
    if name == "CONSTANT":
        return ConstantStar(table)

    model = name
    if name.startswith("USBL_"):
        model = "USBL"
    elif name == "FFP":
        model = "FSPLarge"
    elif name in ("NFW", "BS"):
        from . import microlensing as ml
        ml.load_custom_extended_lens_tables()
        if not (ml.BS_LOADED if name == "BS" else ml.NFW_LOADED):
            raise RuntimeError(f"Could not load the packaged {name} mass table.")
        model = ml.BSmodel if name == "BS" else ml.NFWmodel
    return PyLIMAWrapperModel(model, ra=table.ra, dec=table.dec, t0=table.t0,
                              source_mags={b: getattr(table, "src_" + b) for b in BANDS},
                              blend_mags={b: getattr(table, "blend_" + b) for b in BANDS},
                              pylima_params={key: getattr(table, col) for key, col in _lens_parameters(name).items()},
                              parallax_model="Full", blend_flux_parameter="fblend", node_label="source")
