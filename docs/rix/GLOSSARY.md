---
type: Glossary
id: "G-000"
title: "Glossary: T-RIX assessment"
status: active
date: 2026-12-22
revision: 2
---

# Glossary

One definition per term. `[PROPOSED]` marks a term whose meaning depends on a decision that is not yet recorded as an ADR.

## 1. Method

| Term | Definition | Lives in |
| :--- | :--- | :--- |
| **TR6** | Technische Richtlinie 6 of FGW e.V., "Bestimmung von Windpotenzial und Energieerträgen". Revision 12 was adopted on 2023-11-28. | Document |
| **RIX** | Ruggedness index: the fraction of the terrain around a location that is steeper than the critical slope, between 0 and 1. Computed as the mean of the ruggedness of all rays. Not the TRI. | `results` |
| **TRI** | Terrain ruggedness index of Riley et al. (1999): elevation differences between a grid cell and its neighbours. A different measure, not used here. | Not present |
| **Ruggedness** | The same fraction for a single ray: length of steep segments divided by the length of the ray. | `evaluate` |
| **T-RIX** | Representativity measure of a pair of locations: `0.9 * (RIX_site + RIX_reference) / 2 + 0.1 * abs(dz)`, with RIX in percent and the elevation difference `dz` in metres. Written `trix` in code. | `trix` |
| **Critical slope** | Slope above which a segment is steep: 0.033 m/m in TR6. WAsP uses 0.3 by default, so the values of the two are not comparable. | Parameter `slope_critical` |
| **A** | Distance [km] that should not be exceeded: `max(8.5 - 0.087 * T-RIX, 1.5)`. | `trix` |
| **B** | Distance [km] that must be kept: `max(15.0 - 0.14 * T-RIX, 3.0)`. A distance equal to B is still allowed (class 1). | `trix` |
| **Transferability** | Class of a pair by its distance: 2 up to A, 1 up to B (additional uncertainty applies), 0 beyond. It covers the distance criterion only, not representativity according to TR6 as a whole. | `trix` |
| **Locked parameter** | A parameter whose default is prescribed by TR6 (`n_angles`, `R_km`, `slope_critical`). `locked` is a statement in the definition; a config can still override the value. | `schema` |

## 2. Geometry and profile

| Term | Definition | Lives in |
| :--- | :--- | :--- |
| **DEM** | Digital elevation model: a raster of terrain heights with the coordinates `x` and `y`. | Caller |
| **Site** | A location to be assessed. | Caller |
| **Reference** | A location of the wind data base, e.g. a met mast, whose data is to be transferred to a site. | Caller |
| **Ray** | A straight line of length R from a location in direction theta, with its supporting points. | `RayGeometry` |
| **Theta** | Direction of a ray [°]: 0° is North, clockwise. | `RayGeometry` |
| **Supporting point** | A point on the ray at which the profile has an elevation; given by its distance `r_m` [m] from the origin. | `RayGeometry`, `RayProfile` |
| **Profile** | Elevations `z` over distances `r_m` along one ray. Everything downstream knows the terrain only through it. | `RayProfile` |
| **Segment** | The piece of a profile between two neighbouring supporting points. It has one slope. | `evaluate` |
| **Steep segment** | A segment whose absolute slope exceeds the critical slope. In the output, adjacent ones are joined into one line. | `evaluate` |
| **Regular profile** | Profile with equidistant supporting points (`dr_km`). The default, and the only kind the analyzer uses. | `RayProfile.create_regular` |
| **Level-crossing profile** | Profile with supporting points where the terrain crosses given levels, plus the start and end of the ray. Derived from the raster; it imitates contour lines without creating them. | `RayProfile.create_levelcrossing` |
| **Contour profile** | Profile from the intersections of a ray with contour lines given as vector data. Not implemented; see `plan/contour-profiles.md`. | Not present |
| **Contour interval** | Vertical distance between neighbouring levels or contour lines [m]. | Argument `levels` |

## 3. Sampling

| Term | Definition | Lives in |
| :--- | :--- | :--- |
| **Field sampler** | The interface that answers "elevation at (x, y)". Its implementation interpolates on a regular grid (`linear` or `nearest`). | `fieldsampler` |
| **NaN policy** | What happens to missing elevations in a profile: `mask` keeps them (default), `truncate` cuts the profile at the first one, `error` raises. With `mask`, missing segments count as not steep and stay in the ray length; see `plan/missing-data.md`. | `profiles` |
| **Alignment** | Transforming the coordinates of a ray to the CRS of the DEM for sampling. `r_m` does not change. | `RayGeometry.to_crs` |

## 4. Output

| Term | Definition | Lives in |
| :--- | :--- | :--- |
| **Product definition** | `PRODUCT_DEFINITION_TRIX`: version, references, parameters, inputs, artifacts and output schema in one structure. | `schema` |
| **Keys** | The strings that name columns, files, layers and manifest entries, partly derived from the product definition. | `interface` |
| **Result summary** | The immutable result of a run: tables, geometries and metadata. | `ResultSummary` |
| **RIX table** | One row per site with RIX statistics and elevation. | `rix_table.csv` |
| **T-RIX table** | One row per pair of site and reference. | `trix.csv` |
| **Manifest** | YAML file that states how a result was made and which files belong to it. | `summary.yaml` |
| **Writer profile** | The choice of files to write: `summary` or `full`. Unrelated to the elevation profile. | `WriterProfile` |

## 5. Accepted acronyms in code

`dem`, `crs`, `rix`, `trix`; `da`, `df` and `gdf` as local variables; `A` and `B` as in TR6.

## 6. Sources

- FGW e.V. (2023): *T-RIX A new criteria to classify orographic complexity for wind energy yield assessment*. <https://zenodo.org/records/10374002>
- Mortensen et al. (2006): *Improving WAsP predictions in (too) complex terrain*; RIX definition and WAsP defaults. <https://www.wasp.dk/-/media/sites/wasp/wasp-support/literature/improving-wasp-predictions-paper-2006-ewec.pdf>
- Riley, DeGloria, Elliot (1999): *A Terrain Ruggedness Index That Quantifies Topographic Heterogeneity*; TRI. <https://arc.lib.montana.edu/ojs/index.php/IJS/article/view/1794>
- FGW press release on Revision 12. <https://www.windbranche.de/news/presse/pm-7997-fgw-e-v-verabschiedet-revision-12-der-tr-6-bestimmung-von-windpotenzial-und-energieertraegen>