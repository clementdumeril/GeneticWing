# Third-party code, data and models

What in this repository comes from elsewhere, and from where. The rest is under the [MIT license](LICENSE).

## Code

| In this repository | Source | Changes |
| --- | --- | --- |
| `src/geneticwing/gzplane.py` | [WingJEPA](https://github.com/clementdumeril/WingJEPA), `wingjepa/sim/advanced_plane.py` and `configs/advanced_plane.yaml`, commit e0357c6, by the author of this repository; itself a port of the C++ model of [Fixed-Wing](https://github.com/clementdumeril/Fixed-Wing) | per-flight randomization and dataset channels left out; `derivatives` also returns the inertial acceleration and accepts precomputed forces; `throttle_for_thrust` added |
| `src/geneticwing/sixdof.py`, aerodynamics | line-by-line Python port of gz-sim's `AdvancedLiftDrag` system (gz-sim8, `src/systems/advanced_lift_drag/AdvancedLiftDrag.cc`) | derivatives per radian, one input per pair of surfaces, quadratic control drag added, stall blending sharpness as a parameter |

`gzplane.py` computes the forces of the same `AdvancedLiftDrag` system, and the propeller of Gazebo's
`MulticopterMotorModel`.

## Airframe parameters

| Airframe | Source | Estimated here |
| --- | --- | --- |
| PX4 Advanced Plane (`sixdof.advanced_plane`, `gzplane.ADVANCED_PLANE`) | `models/advanced_plane/model.sdf` of PX4-gazebo-models: mass, inertia, aerodynamic coefficients, motor | thrust limit of 15 N in `sixdof.advanced_plane` |
| SB-XC sailplane (`aircraft.SBXC_APPROX`, `strip.sbxc_wing`, `sixdof.sbxc_estimated`) | mass, wing area and aspect ratio from the *Model Aviation* review, September 1992 | drag polar, maximum lift, taper, ailerons, tail, inertia, 15 N motor |
| Strix Stratosurfer (`aircraft.STRATOSURFER_APPROX`) | best-glide point reported by Morando et al., [arXiv:2605.15619](https://arxiv.org/abs/2605.15619) | mass, wing area, maximum lift and thrust are placeholders |

## Data

| Data | Source | License |
| --- | --- | --- |
| `data/weather/issoudun_*.npz`, and the figures, animations and pages made from them, such as `docs/figures/weather_issoudun.png` and `docs/viewer/weather_issoudun.html` | [Open-Meteo](https://open-meteo.com) historical forecast API: ICON-D2 from Deutscher Wetterdienst, GFS from NOAA | CC BY 4.0 |

The weather files are extracts: one day each, 08:00 to 19:00, sampled on a 40 km x 30 km grid around Issoudun. Details
in [`data/weather/README.md`](data/weather/README.md).

`ARPL_REFERENCE` in `scenarios/s0_glide.py` holds the values that Morando et al.
([arXiv:2605.15619](https://arxiv.org/abs/2605.15619)) report for their real glide.

## Published models

Implemented here from these publications:

- thermal updraft: M. J. Allen, NASA/TM-2006-214382 / AIAA 2006-1510. In `src/geneticwing/wind/thermal.py` the shape
  constants are those of its Table 3, with k4 as in the MATLAB code of its Appendix B; the updraft profile and the sink
  between thermals follow that code;
- flatness-based planning, energy and netto definitions: Morando et al.,
  [arXiv:2502.00581](https://arxiv.org/abs/2502.00581) and [arXiv:2605.15619](https://arxiv.org/abs/2605.15619);
- low-altitude Dryden turbulence: MIL-F-8785C;
- baseline genetic algorithm: our reading of the scheme taught in T. Zohdi's course;
- rigid-body equations: R. Beard and T. McLain, *Small Unmanned Aircraft*.

References are in [`CITATION.cff`](CITATION.cff) and in the bibliography of the
[report](docs/report/geneticwing_report.pdf).

## Loaded by the web pages, not stored here

The 3D viewers in `docs/viewer/` load three.js 0.128.0 and its `OrbitControls` from jsDelivr. They, `docs/index.html`
and `docs/presentation/geneticwing_live.html` load the Barlow Semi Condensed, IBM Plex Mono and IBM Plex Sans fonts
from Google Fonts.
