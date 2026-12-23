---
type: Requirements
id: "REQ-000"
title: "Requirements: T-RIX assessment"
status: draft
date: 2026-12-22
revision: 1
---

# Requirements

Numbered so that ADRs, tests and plan tasks can cite them. Scope: `phoibe.geography.complexity.rix`. Which requirements the code does not meet yet is listed in `ARCHITECTURE.md`, section 2.3. `[PROPOSED]` marks a requirement that is not yet decided.

## 1. Goals

| ID | Goal |
| :--- | :--- |
| G1 | Compute RIX per location and T-RIX per pair of locations following TR6 Rev. 12. |
| G2 | A result is never silently wrong: missing data and deviations from TR6 are visible. |
| G3 | A result can be inspected down to the single ray and in a GIS. |
| G4 | The output has one stable, versioned definition. |
| G5 | The method is validated, not only the code. |
| G6 | The package stays small enough for one or two maintainers. |

## 2. Functional

| ID | Requirement | Goal |
| :--- | :--- | :--- |
| FR-1 | `TRIXAnalyzer.run` returns RIX statistics, site elevation and steep segments for every assessed site from a DEM. | G1, G3 |
| FR-2 | Reference locations are optional. Without them the run succeeds and the T-RIX table is `None`. | G1 |
| FR-3 | With reference locations, the T-RIX table holds distance, T-RIX, A, B and the transferability class for every pair of site and reference. | G1 |
| FR-4 | Defaults are the TR6 values: 72 rays, 3.5 km radius, critical slope 0.033. | G1 |
| FR-5 | A deviation from a TR6 value is allowed and is marked as a deviation in the manifest [PROPOSED]. | G2 |
| FR-6 | An unknown parameter in `config.yaml` is an error; a missing one is filled from the defaults. | G2 |
| FR-7 | Sites and DEM may have different CRS. Rays are built in the CRS of the sites and transformed for sampling only. | G1 |
| FR-8 | Sites and references in different CRS are an error. | G2 |
| FR-9 | A DEM without CRS information is accepted. The missing metadata is empty in the manifest and does not stop the run. | G1 |
| FR-10 | The identifier of a location is the column `site_id` or, if absent, the index. Duplicates are an error in both cases. | G2 |
| FR-11 | A ray that leaves the DEM or crosses a data gap is reported. It neither lowers RIX unnoticed nor leads to a transferability class [PROPOSED]. | G2 |
| FR-12 | `RIXWriter` writes a result under a profile: `summary` (manifest, `rix_table.csv`, `trix.csv`) or `full` (additionally a GeoPackage). It needs no input besides the result. | G3, G4 |
| FR-13 | The manifest states project name, product version, parameters, data sources, CRS, what was computed, diagnostics and the files written. | G2, G4 |

## 3. Non-functional

| ID | Requirement | Goal |
| :--- | :--- | :--- |
| NFR-1 | Computing has no side effects on disk. Only the writer writes. | G6 |
| NFR-2 | Rays, profiles and results are immutable. | G2 |
| NFR-3 | Column names, filenames, layers and defaults come from `PRODUCT_DEFINITION_TRIX`. | G4 |
| NFR-4 | A change to the artifact schema or the parameter interface bumps the product version and is recorded in the changelog. A snapshot test on `Keys` makes such a change visible. | G4 |
| NFR-5 | A change to the public Python API (import paths, signatures) is recorded in the changelog [PROPOSED]. | G4 |
| NFR-6 | There are no circular imports, and no imports inside methods to hide one. Optional dependencies are the exception. | G6 |
| NFR-7 | Tests are separated into unit, contract and integration. Tests that need `rioxarray` carry the mark `rio` and run in a separate process. | G6 |
| NFR-8 | On a planar DEM, RIX equals the analytical value. | G5 |
| NFR-9 | RIX and T-RIX are compared with a reference implementation (windPRO) for at least one real site, and differences are explained. | G5 |
| NFR-10 | Python 3.13 or later. | Constraint |

## 4. Out of scope

- The other representativity criteria of TR6: terrain height difference, ratio of hub and measurement height, orographic exposure, land use, thermal effects.
- The uncertainty surcharges between A and B.
- Downloading or preparing DEM data.