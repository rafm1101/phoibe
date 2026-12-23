---
type: Glossary
id: "G-000"
title: "Glossary: T-RIX assessment"
status: active
date: 2026-12-23
revision: 3
---

# Glossary

One definition per term. `[PROPOSED]` marks a term whose meaning depends on a decision that is not yet recorded as an ADR.

## 1. Method

| Term | Definition | Lives in |
| :--- | :--- | :--- |
| **TR6** | Technische Richtlinie 6 of FGW e.V., "Bestimmung von Windpotenzial und Energieerträgen". Revision 12 was adopted on 2023-11-28. | Document |
| **RIX** | Ruggedness index: the fraction of the terrain around a location that is steeper than the critical slope, between 0 and 1. Computed as the mean of the ruggedness of all rays. Not the TRI. | `computations.results` |
| **TRI** | Terrain ruggedness index of Riley et al. (1999): elevation differences between a grid cell and its neighbours. A different measure, not used here. | Not present |
| **Ruggedness** | The same fraction for a single ray: length of steep segments divided by the length of the ray. | `computations.evaluate` |
| **T-RIX** | Representativity measure of a pair of locations: `0.9 * (RIX_site + RIX_reference) / 2 + 0.1 * abs(dz)`, with RIX in percent and the elevation difference `dz` in metres. In code: `0.9 * 0.5 * 100 * (rix_site + rix_reference) + 0.1 * abs(dz)`. Dimensionless; written `trix` in code. | `computations.trix` |
| **Critical slope** | Slope above which a segment is steep: 0.033 m/m in TR6. WAsP uses 0.3 by default, so the values of the two are not comparable. | Parameter `slope_critical` |
| **A** | Distance [km] that should not be exceeded: `max(8.5 - 0.087 * T-RIX, 1.5)`. Rounded to `trix.decimals` before the comparison. | `computations.trix` |
| **B** | Distance [km] that must be kept: `max(15.0 - 0.14 * T-RIX, 3.0)`. A distance equal to B is still allowed (class 1). Rounded like A. | `computations.trix` |
| **Transferability** | Class of a pair by its distance: 2 up to A, 1 up to B (additional uncertainty applies), 0 beyond, and 0 if the distance or a limit is NaN. It covers the distance criterion only, not representativity according to TR6 as a whole. | `computations.trix` |
| **Locked parameter** | A parameter prescribed by TR6 or fixed by the implementation, marked `locked` in the definition. Of these, `n_angles`, `R_km` and `slope_critical` can be set by the user; a different value is reported by the finding `locked_parameter_changed`. `trix.decimals` and `sampler.nan_policy` cannot be set at all. | `pipelines.product` |

## 2. Geometry and profile

| Term | Definition | Lives in |
| :--- | :--- | :--- |
| **DEM** | Digital elevation model: a raster of terrain heights with the coordinates `x` and `y`. | Caller |
| **Site** | A location to be assessed. Identifier `site_id`. | Caller |
| **Reference** | A location of the wind data base, e.g. a met mast, whose data is to be transferred to a site. Identifier `reference_id`. | Caller |
| **Ray** | A straight line of length R from a location in direction theta, with its supporting points. | `RayGeometry` |
| **Theta** | Direction of a ray [°]: 0° is North, clockwise. | `RayGeometry` |
| **Supporting point** | A point on the ray at which the profile has an elevation; given by its distance `r_m` [m] from the origin. | `RayGeometry`, `RayProfile` |
| **Profile** | Elevations `z` over distances `r_m` along one ray. Everything downstream knows the terrain only through it. | `RayProfile` |
| **Segment** | The piece of a profile between two neighbouring supporting points. It has one slope. | `computations.evaluate` |
| **Steep segment** | A segment whose absolute slope exceeds the critical slope. In the output, adjacent ones are joined into one line. | `computations.evaluate` |
| **Regular profile** | Profile with equidistant supporting points (`dr_km`). The default, and the only kind the analyzer uses. | `RayProfile.create_regular` |
| **Level-crossing profile** | Profile with supporting points where the terrain crosses given levels, plus the start and end of the ray. Derived from the raster; it imitates contour lines without creating them. Not used by the product. | `RayProfile.create_levelcrossing` |
| **Contour profile** | Profile from the intersections of a ray with contour lines given as vector data. Not implemented; see `plan/contour-profiles.md`. | Not present |
| **Contour interval** | Vertical distance between neighbouring levels or contour lines [m]. | Argument `levels` |

## 3. Sampling

| Term | Definition | Lives in |
| :--- | :--- | :--- |
| **Field** | A DEM wrapped for sampling, with its CRS and metadata. | `computations.fieldsampler` |
| **Field sampler** | The protocol that answers "elevation at (x, y)". Its implementation interpolates on a regular grid (`linear` or `nearest`). | `computations.fieldsampler` |
| **NaN policy** | What happens to missing elevations in a profile: `mask` keeps them, `truncate` cuts the profile at the first one, `error` raises. The product fixes it to `mask`; the other two exist in the domain only. With `mask`, missing segments count as not steep and stay in the ray length (ADR 0010). | `computations.profiles` |
| **Alignment** | Transforming the coordinates of a ray to the CRS of the DEM for sampling. `r_m` does not change. | `RayGeometry.to_crs` |

## 4. Product and checks

| Term | Definition | Lives in |
| :--- | :--- | :--- |
| **Product definition** | `PRODUCT_DEFINITION_TRIX`: version, references, parameters, inputs, checks, artifacts, manifest and tables in one dictionary. | `pipelines.product.schema` |
| **Product specification** | `ProductSpecification` (`PRODUCT_SPECIFICATION`): the definition parsed into frozen dataclasses, with its cross-references validated. The single source of names, severities and fixed parameters. | `pipelines.product.specification` |
| **Check** | A named test on inputs or results, defined in the specification with a severity and optional parameters. | `pipelines.checks` |
| **Finding** | The outcome of a check that has found something, with the location it concerns. | `pipelines.checks.findings` |
| **Severity** | `warn` (the run continues, the finding is reported) or `abort` (the run stops with `CheckAborted`). Set per check in the definition. | `pipelines.product` |
| **Contract** | The specification rendered as a document of what a run of this version writes: files, columns, layers, manifest keys. The snapshot of a version is kept in the tests. | `pipelines.publishing.contract` |
| **Written artifacts** | What a writer has written, read back from its own output (files, columns, layers, record counts). Compared with the specification before the manifest is written. | `pipelines.ports` |
| **Contract check** | The comparison of written artifacts with the specification. A mismatch raises `ContractViolation`. | `pipelines.publishing.contract_check` |

## 5. Architecture and output

| Term | Definition | Lives in |
| :--- | :--- | :--- |
| **Port** | An interface the application needs from the outside, formulated from its point of view. Here `FieldSampler` and `ResultWriter`. | `computations`, `pipelines.ports` |
| **Adapter** | An implementation of a port or a reader of external data, e.g. `FileResultWriter`. | `adapters` |
| **Result summary** | The immutable result of a run: tables, geometries and the run record. | `ResultSummary` |
| **RIX table** | One row per site with RIX statistics and elevation. | `rix_table.csv` |
| **T-RIX table** | One row per pair of site and reference. Absent without references. | `trix.csv` |
| **Manifest** | YAML file that states how a result was made and which files belong to it. Written last; it marks the output as complete. | `summary.yaml` |
| **Output profile** | The choice of artifacts to write: `summary` (manifest and tables) or `full` (additionally a GeoPackage). Unrelated to the elevation profile. Defined in `artifacts.profiles`. | `pipelines.product` |

## 6. Accepted acronyms in code

`dem`, `crs`, `rix`, `trix`; `da`, `df` and `gdf` as local variables; `A` and `B` as in TR6.

## 7. Sources

- FGW e.V. (2023): *T-RIX A new criteria to classify orographic complexity for wind energy yield assessment*. <https://zenodo.org/records/10374002>
- Mortensen et al. (2006): *Improving WAsP predictions in (too) complex terrain*; RIX definition and WAsP defaults. <https://www.wasp.dk/-/media/sites/wasp/wasp-support/literature/improving-wasp-predictions-paper-2006-ewec.pdf>
- Riley, DeGloria, Elliot (1999): *A Terrain Ruggedness Index That Quantifies Topographic Heterogeneity*; TRI. <https://arc.lib.montana.edu/ojs/index.php/IJS/article/view/1794>
- FGW press release on Revision 12. <https://www.windbranche.de/news/presse/pm-7997-fgw-e-v-verabschiedet-revision-12-der-tr-6-bestimmung-von-windpotenzial-und-energieertraegen>
