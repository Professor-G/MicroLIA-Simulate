.. _TVS_Microlensing_Simulations:

TVS Microlensing Group Simulations
==========================

Overview
--------

In this page we outline how MicroLIA-Simulate can be used to simulate Rubin-like lightcurves across the entire LSST footprint. 

The ``MicroLIA_Sim.rubin`` module can be used to simulate individual classes at a given set of sky positions. The ``generate_parameters`` function is used to generate the event parameters and returns one row per event. The ``simulate_events`` function is then what takes that table and queries the OpSim using LightCurveLynx to simulate the observed lightcurves.

Example 1
----------

This example simulates one PSPL event. When ``priors`` are not input the code defaults to the parameters used to simulate v01 of our training sets. To change a distribution, see :ref:`rubin-lens-priors`. Note that to generate event parameters users need access to the Astro Data Lab to query the TRILEGAL catalog. For the
actual lightcurve simulations, we just need to install LightCurveLynx and set the two paths below to the local
OpSim database and passband directory (you must download these, they are part of the OpSim download!). The passband directory contains ``LSST/u.dat`` through ``LSST/y.dat``.

.. code-block:: python

   from pathlib import Path
   from MicroLIA_Sim.rubin import generate_parameters, load_opsim, simulate_events

   opsim = load_opsim("/path/to/baseline_v5.3.7_10yrs.db")
   passbands = Path.home() / "lclx_data" / "passbands"
   ra, dec = 102.9880504750495, -0.4570537375693779  # the sky position we will query

   events = generate_parameters(
       class_name="PSPL", ra=ra, dec=dec, n_events=1,
       opsim=opsim,
       seed=1909,
   )
   curves = simulate_events(events, opsim=opsim, passband_dir=passbands, seed=1909)

   visits = curves.lightcurve.iloc[0]
   print(visits[["mjd", "filter", "flux", "fluxerr", "maglim"]].head())
   curves.to_parquet("pspl_lightcurves.parquet")

Each row of ``visits`` is one measurement. Flux and flux uncertainty are in
nJy. ``maglim`` is the corresponding five-sigma limiting magnitude which is particularly helpful for live-alert analysis as this allows us to alertify the lightcurves.

Example 2
----------------------------

To simulate at multiple sky positions at once we can pass paired arrays of RA and Dec to generate a batch. If ``n_events`` is set to 100 for example, then 100 events will be simulated **at each unique position**. A sequence such as ``n_events=[100, 20]`` assigns different counts to two input positions.

If you already know the first and last visit MJD at each position, pass them directly. Otherwise you can pass the opsim argument as shown in Example 1, which will automatically calculate these dates. 

This following example generates planetary binary lenses with an explicit mass-ratio prior.

.. code-block:: python

   from MicroLIA_Sim import param_generation as pg
   from MicroLIA_Sim.rubin import generate_parameters

   binaries = generate_parameters(
       class_name="USBL_PLANETARY",
       ra=[102.9880504750495, 43.59564761488646],
       dec=[-0.4570537375693779, 8.382516219975406],
       min_mjd=[61267.4214873356, 61301.34237880754],
       max_mjd=[64777.04638600853, 64859.44339153755],
       n_events=[3, 2],
       priors={"q": pg.LogUniform(1e-5, 1e-2)},
       seed=1909,
   )

   binaries.to_parquet("planetary_parameters.parquet", index=False)

To then simulate the lightcurves, load this saved file an set the ``opsim``/``passbands`` shown in Example 1. The saved table carries the class name and event IDs.

.. code-block:: python

   import pandas as pd
   from MicroLIA_Sim.rubin import simulate_events

   binaries = pd.read_parquet("planetary_parameters.parquet")
   curves = simulate_events(binaries, opsim=opsim, passband_dir=passbands, seed=1909)
   curves.to_parquet("planetary_lightcurves.parquet")

.. _rubin-lens-priors:

Choosing lens priors
--------------------

To reproduce our v01 Rubin simulations, choose a ``class_name`` and let
``generate_parameters`` supply its default priors. Otherise simply pass a dictionary containing only the draws you want to change. For example, to compare PSPL events at the same Einstein timescale,
pass ``priors={"tE": pg.Fixed(30.0)}`` to fix every timescale at 30 days.

For information on how priors are handled and the available distributions, see the `Parameter Generation <https://microlia-simulate.readthedocs.io/en/latest/source/Parameter%20Generation.html>`_ page.

All lens classes accept four common parameters:

- ``t0`` is the peak time (MJD). Its default uniform draw spans the visit
  window plus 150 days on either side. The generator retains peaks inside
  the window or within half an event timescale of its endpoints, including
  when you supply your own ``t0`` prior.
- ``u0`` is the impact parameter in Einstein-radius units, uniform from 0 to 1.5.
- ``traj_angle_rad`` is the trajectory angle, uniform from 0 to :math:`2\pi` radians.
- ``blend_scale`` is the fraction of foreground-star flux included in the
  baseline, uniform from 0 to 1. A single draw applies to all six bands,
  preserving the foreground star's colors. The wrapper sets
  ``custom_blending=False`` internally. Use ``pg.Fixed(1.0)`` for full foreground flux.

For class-specific overrides, use the parameter names in this table.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``class_name``
     - Class-specific draws
   * - ``PSPL``
     - ``tE`` is log-uniform from 1 to 300 days.
   * - ``USBL_PLANETARY``, ``USBL_STELLAR``
     - Both accept ``tE`` with the PSPL default. The binary mass ratio ``q`` is log-uniform from
       0.00001 to 0.05 for planetary binaries and uniform from 0.05 to 1 for stellar binaries.
       ``semi_major_axis_au`` is log-uniform from 0.1 to 30 AU and ``alpha``
       is uniform from 0 to :math:`2\pi` radians. Both use the center-of-mass origin.
   * - ``FFP``
     - ``lens_mass_solar`` is log-uniform from :math:`3\times10^{-7}` to 0.02
       solar masses. The lens mass, geometry and motion determine ``tE``.
   * - ``BS``, ``NFW``
     - Both accept ``tE`` with the PSPL default and draw ``t_m`` log-uniformly from
       0.05 to 5. Each uses its packaged mass profile.

For example, to hold an FFP lens mass at 0.001 solar masses, pass
``priors={"lens_mass_solar": pg.Fixed(0.001)}`` and let the generator
derive the timescale. For constant and template classes, omit ``priors``.

See :doc:`Parameter Generation` for how TRILEGAL pairs and prior objects
produce event parameters, and :doc:`Microlensing Simulations` for the model
inputs used to evaluate a noise-free light curve.


Constant stars and variable stars
---------------------------------

For these classes, parameter generation needs only the class name, coordinates
and desired count. A constant star takes its six magnitudes from TRILEGAL.
For a variable star, the TRILEGAL *i*-band magnitude sets the template's
reference brightness. 

.. code-block:: python

   stars = generate_parameters(class_name="CONSTANT", ra=ra, dec=dec, n_events=2)
   constant_curves = simulate_events(stars, opsim=opsim, passband_dir=passbands)

   rrab = generate_parameters(class_name="RRAB", ra=ra, dec=dec, n_events=2)
   rrab_curves = simulate_events(
       rrab, opsim=opsim, passband_dir=passbands,
       template_dir="/path/to/lsst_templates_txt/rrlyrae/RRab", seed=1909,
   )

Point ``template_dir`` at the class folder containing the template files. These are parsed SNANA
``.txt`` files, currently 8GB total and should be available for download.... 

Periodic classes are ``DELTA_SCUTI``, ``RRAB``, ``RRC``,
``CEPHEID``, ``ECLIPSING_BINARIES`` and ``MIRA``. Repeating burst classes are
``DWARF_NOVA`` and ``MDWARF_FLARE``. For either class, template selection
takes place in ``simulate_events``.


Plotting saved lightcurves and templates
----------------------------------------

Microlensing lightcurve from a saved Parquet file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each row in a saved simulation Parquet file contains one event. Pass the file directly to ``plot_lightcurve`` and select the event by its zero-based row position. The points show simulated Rubin measurements with their uncertainties, while the lines show the noiseless PSPL model evaluated from the saved event parameters, including parallax and blending.

.. code-block:: python

   import matplotlib.pyplot as plt
   from MicroLIA_Sim.plotting import plot_lightcurve

   plot_lightcurve(
       "simulated_lightcurves.parquet", row=1909, view="both", bands="gri",
       mjd_window=(62430, 62680), y_axis="flux",
   )
   plt.show()

Use ``view="observed"`` for the measurements alone or ``view="model"`` for the
model alone. Omit ``mjd_window`` to show the full observing span in MJD.

RR Lyrae with its template overlaid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When plotting variable star contaminants or other template-based events, we need to provide the path to where the templates are stored as this is needed to re-construct the model. In these cases set ``template_dir`` to the directory containing the parsed templates used for that class. This example below plots an RRab lightcurve. Once the simulated lightcurve file and path to the templates are provided, the ``plot_lightcurve`` function will automatically extract the necessary information, including the template filename, period, epoch, amplitude scale, and reference magnitude saved for the event. Setting ``phase=True`` folds the measurements and model onto one cycle.

.. code-block:: python

   from pathlib import Path

   import matplotlib.pyplot as plt
   import pandas as pd
   from MicroLIA_Sim.plotting import plot_lightcurve

   template_dir = Path("lsst_templates_txt/rrlyrae/RRab")
   events = pd.read_parquet("lightcurves/RRAB/simulated_lightcurve.parquet")
   event = events.iloc[0]

   plot_lightcurve(
       event, view="both", template_dir=template_dir,
       bands="gri", y_axis="mag", phase=True,
   )
   plt.show()

The original template by itself
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To inspect the exact template used above, read its filename from the event's
saved parameters. ``plot_template`` displays the file's original band magnitudes
against template time in days, before the event's amplitude and magnitude
adjustments. If you already know the template path, pass it directly.

.. code-block:: python

   from MicroLIA_Sim.plotting import plot_template

   template_path = template_dir / event["params"]["tbl.template_name"]
   plot_template(template_path, bands="ri", y_axis="mag")
   plt.show()
