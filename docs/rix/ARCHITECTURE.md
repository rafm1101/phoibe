---
type: Architecture
title: "Architecture: T-RIX assessment"
status: draft
date: 2026-12-22
revision: 2
---

# Architecture: T-RIX assessment

The subpackage `phoibe.geography.complexity.rix` computes the ruggedness index (RIX) of locations from a digital elevation model (DEM) and the representativity measure T-RIX between sites and reference locations, following TR6 Rev. 12. This document is the _North Star_ for decisions in the subpackage. Section 2.3 lists where the code differs from it today. Terms are defined in `GLOSSARY.md`.

## 1. Design philosophy

- **One definition of the product.** Parameters, columns, filenames and layers are defined in one structure. Code derives from it and does not repeat it.
- **Compute and write are separate.** The analysis runs in memory and returns an immutable result. Only the writer touches the disk.
- **The profile is the seam.** Above it, code knows rasters, CRS and sampling. Below it, code knows distances and elevations only. A new terrain source ends at the profile.
- **Honest results.** Missing elevations, transformations and deviations from TR6 are reported. A number that rests on missing data must not look like any other number.
- **Validity is not conformity.** The configuration check asks whether the method can run with the values, not whether they are those of TR6.
- **Minimalism (YAGNI).** No factory, no builder, no provenance hash. An abstraction needs a second user. The field sampler is the only interface.

## 2. System model

### 2.1 Layers

```mermaid
flowchart TB
  writer["writer: RIXWriter"] --> analyzer["analyzer: TRIXAnalyzer, compute_regular_rix"]
  analyzer --> results["results: RayRuggedness, RadialRuggedness"]
  analyzer --> trix["trix: T-RIX, A, B, transferability"]
  results --> evaluate["evaluate: slopes, steep segments, ruggedness"]
  evaluate --> profiles["profiles: RayProfile"]
  profiles --> geometry["geometry: RayGeometry"]
  profiles --> fieldsampler["fieldsampler: FieldSampler, RegularGridXYSampler"]
  fieldsampler --> definition["config, interface, schema"]
```

Imports point downwards only. `trix` and `geometry` import nothing from the subpackage. `config` and `interface` depend on `schema` and are used by most modules; these arrows are left out. `analyzer` also uses `profiles`, `geometry` and `fieldsampler` directly.

| Layer | Modules | Character |
| :--- | :--- | :--- |
| Output | `writer` | The only side effects |
| Application | `analyzer` | Orchestrates; the only place that combines results and T-RIX |
| Results | `results` | Immutable; read their metrics from `evaluate` |
| Metrics | `evaluate`, `trix` | Pure functions on profiles and arrays |
| Terrain | `profiles`, `geometry`, `fieldsampler` | Immutable values and one interface |
| Definition | `schema`, `interface`, `config` | Data only |

### 2.2 Data flow

```mermaid
flowchart LR
  loc[(sites, references)] --> ray[rays]
  dem[(DEM)] -->|sample| profile[profiles]
  ray --> profile
  profile -->|slopes| rix[RIX and elevation per location]
  rix -->|pairs| trix[T-RIX, A, B]
  loc -->|distances| transfer[transferability]
  trix --> transfer
  rix --> summary[ResultSummary]
  transfer --> summary
  summary --> files[manifest, tables, GeoPackage]
```

Distances between locations are Euclidean in the CRS of the sites. They are correct only if this CRS is projected and metric.

### 2.3 Today and target

Based on the code as reviewed in December 2026. Items already fixed locally can be removed.

| Aspect | Today | Target | Requirement |
| :--- | :--- | :--- | :--- |
| Location outside the DEM | RIX is 0, elevation and T-RIX are NaN, and the pair gets class 2 at any distance, because comparisons with NaN are false | No class without a valid T-RIX (`plan/missing-data.md`) | FR-11 |
| Ray partly outside the DEM | Missing segments count as not steep, so RIX is too low; the run only counts the NaNs | Policy decided in an ADR; options in `plan/missing-data.md` | FR-11 |
| Duplicate identifiers | Uniqueness is checked before `site_id` becomes the index; a duplicate in the column overwrites the earlier site | Check after the index is set (`plan/missing-data.md`) | FR-10 |
| Identifier with a custom index | `rix_table.csv` keeps the name of the caller's index, `trix.csv` uses `site_id` | One rule for all artifacts | FR-10, NFR-3 |
| CRS of the sites | A geographic CRS is accepted; distances in km are then meaningless | Warning or error | G2 |
| Deviation from TR6 | Values are in the manifest, a deviation is not marked | Marked | FR-5 |
| Terrain source for TR6 | Regular profile on the raster | See `plan/contour-profiles.md` | G1, NFR-9 |
| DEM resolution | Not checked; the definition asks for 30 m, windPRO states 50 m or finer for TR6 | One stated limit, reported per run | G2 |
| References in the definition | `riley99` carries the title of the FGW paper and describes another index; TR6 is dated 2021 | Source for RIX replaced, TR6 Rev. 12 dated 2023 | G4 |
| Single definition | `Keys` and `WRITER_DEFAULTS` are partly hard-coded | Derived where the definition has the entry | NFR-3 |
| Validation | Unit, contract and integration tests on synthetic terrain | Additionally NFR-8 as a notebook and NFR-9 | G5 |

## 3. Decisions taken

| Decision | Reason |
| :--- | :--- |
| `compute_regular_rix` lives in `analyzer`, not in `evaluate` | It orchestrates. In `evaluate` it caused a circular import with `results`. |
| Results read their metrics from `evaluate` instead of receiving them | Keeps the constructor small and geometry lazy. Passing values in would decouple the two, without a need today. |
| `RIXWriter` takes locations from the result | A second source could differ from what was computed. |
| Identifiers have one name per role: `site_id`, `reference_id` | Tables can be joined without a lookup. |
| Tests are grouped by type, not by module | Each type can be run alone; regrouping costs more than it gives. |
| No contour lines as vector input | `plan/contour-profiles.md` |

## 4. The decision hierarchy

| Level | Component | Purpose | Persistence |
| :--- | :--- | :--- | :--- |
| 1 | `docs/ARCHITECTURE.md` | Principles and the North Star | Permanent |
| 2 | `docs/adr/` | Specific, versioned decisions | Permanent (historical) |
| 3 | `docs/GLOSSARY.md`, `docs/REQUIREMENTS.md` | What words mean, what is required | Persistent, revised |
| 4 | `docs/plan/` | One document per initiative | Per initiative |

A higher level wins over a lower one. Changes to the output or the parameters also go into the changelog with a version bump.