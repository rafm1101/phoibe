---
type: Architecture
title: "Architecture: T-RIX assessment"
status: draft
date: 2026-12-23
revision: 3
---

# Architecture: T-RIX assessment

The subpackage `phoibe.geography.complexity.rix` computes the ruggedness index (RIX) of locations from a digital elevation model (DEM) and the representativity measure T-RIX between sites and reference locations, following TR6 Rev. 12. This document is the _North Star_ for decisions in the subpackage. Section 2.3 lists where the code differs from it today. Terms are defined in `GLOSSARY.md`, requirements in `REQUIREMENTS.md`, coding conventions in `CODING_CONVENTIONS.md`, individual decisions in `docs/adr/`.

## 1. Design philosophy

- **One definition of the product.** Parameters, inputs, checks, tables, artifacts and the manifest are defined once in `PRODUCT_DEFINITION_TRIX` and parsed into `PRODUCT_SPECIFICATION`. Code derives from it and does not repeat it (ADR 0003, 0009).
- **Compute and write are separate.** The analysis runs in memory and returns an immutable result. Only an adapter touches the disk.
- **Hexagonal layout.** The domain knows nothing about files, CLI or formats. The application defines the ports it needs; adapters implement them (ADR 0001).
- **The profile is the seam.** Above it, code knows rasters, CRS and sampling. Below it, code knows distances and elevations only. A new terrain source ends at the profile.
- **Honest results.** Missing elevations, transformations and deviations from TR6 are reported as findings with a severity. A number that rests on missing data must not look like any other number (ADR 0005, 0010).
- **Written means verified.** What was written is read back and compared with the specification before the manifest is published (ADR 0006, 0008).
- **Validity is not conformity.** The configuration check asks whether the method can run with the values, not whether they are those of TR6. A deviation from a locked value is a finding, not an error.
- **Minimalism (YAGNI).** No factory, no builder, no provenance hash. An abstraction needs a second user. `FieldSampler` and `ResultWriter` are the only protocols.

## 2. System model

### 2.1 Layers

```mermaid
flowchart TB
  main["main, entrypoints: cli, config_file, notebook"] --> analyzer
  main --> adapters["adapters: FileResultWriter, readers"]
  adapters --> ports
  subgraph pipelines
    analyzer["analyzer: TRIXAnalyzer"] --> publishing["publishing: contract, contract_check, manifest"]
    publishing --> ports["ports: ResultWriter, WrittenArtifacts"]
    ports --> results["results: tables, records, ResultSummary"]
    results --> checks["checks: inputs, findings"]
    checks --> product["product: specification, parameters, schema"]
  end
  analyzer --> computations
  subgraph computations
    rix["rix: compute_regular_rix"] --> res["results: RayRuggedness, RadialRuggedness"]
    res --> evaluate["evaluate, trix"]
    evaluate --> profiles["profiles, geometry, fieldsampler"]
  end
```

`import-linter` enforces the direction. Inside `pipelines` the order is `analyzer` → `publishing` → `ports` → `results` → `checks` → `product`; `errors` and `requirements` may be used from any of them. `computations` imports nothing from the other layers. `trix` and `geometry` import nothing from the subpackage.

| Layer | Modules | Character |
| :--- | :--- | :--- |
| Entry | `main`, `entrypoints` (`cli`, `config_file`, `notebook`) | Translate arguments and errors; build the analyzer |
| Adapters | `adapters` (`FileResultWriter`, DEM and location readers) | The only side effects; implement the ports |
| Application | `pipelines.analyzer` | Orchestrates: checks, computation, T-RIX, publishing |
| Publishing | `pipelines.publishing`, `pipelines.ports` | Contract, manifest, read-back check; `ResultWriter` |
| Results and checks | `pipelines.results`, `pipelines.checks` | Immutable tables, run record; input checks and findings |
| Product | `pipelines.product` | Specification, parameters, definition; data only |
| Domain | `computations` | Pure functions and immutable values: profiles, ruggedness, T-RIX |

### 2.2 Data flow

```mermaid
flowchart LR
  loc[(sites, references)] --> norm[normalise, input checks]
  norm --> ray[rays]
  dem[(DEM)] -->|FieldSampler| profile[profiles]
  ray --> profile
  profile -->|slopes| rix[RIX and elevation per location]
  rix -->|pairs| trix[T-RIX, A, B]
  norm -->|distances| transfer[transferability]
  trix --> transfer
  rix --> summary[ResultSummary and run record]
  transfer --> summary
  summary -->|write_artifacts| files[tables, GeoPackage]
  files -->|read back, contract check| manifest[manifest]
```

Distances between locations are Euclidean in the x/y plane of the CRS of the sites; elevation does not enter. They are correct only if this CRS is projected and metric (check `crs_vs_config`).

### 2.3 Today and target

Based on the code as of December 2026.

| Aspect | Today | Target | Requirement |
| :--- | :--- | :--- | :--- |
| Ray partly outside the DEM | `mask`: missing segments count as not steep and stay in the ray length, so RIX is a lower bound; reported by `nan_count` (ADR 0010) | Decide whether this stays or becomes an option (`plan/missing-data.md`) | FR-11 |
| Location outside the DEM | RIX is NaN or too low and flagged; transferability is 0 if distance or a limit is NaN (changelog 2.0.0) | Confirmed by a test of the whole path | FR-11 |
| DEM provenance in the manifest | `RunRecord` accepts any mapping; its structure is not fixed | Defined with DEM loading | FR-13 |
| Terrain source for TR6 | Regular profile on the raster | See `plan/contour-profiles.md` | G1, NFR-9 |
| DEM resolution | Not checked; the definition asks for 30 m, windPRO states 50 m or finer for TR6 | One stated limit, reported per run | G2 |
| Output path | An unwritable target fails after the computation (exit code 3) | Early check | G2 |
| Geometry of locations | Only points are expected; other geometries are not checked | A check if the notebook path needs it | G2 |
| Validation | Unit, integration, contract, e2e and regression tests on synthetic terrain | Additionally NFR-8 as a notebook and NFR-9 | G5 |

## 3. Decisions taken

The decisions are recorded in `docs/adr/`. In short:

| ADR | Decision |
| :--- | :--- |
| 0001 | Layers `computations`, `pipelines`, `adapters`, `entrypoints`; dependency direction enforced by import-linter |
| 0002 | Input data: DEM, site and reference locations, identifiers `site_id` and `reference_id` |
| 0003 | `ProductSpecification` is parsed from the definition and validates itself on construction |
| 0004 | Parameters: locked values from TR6, `nan_policy` fixed to `mask`, limits A and B rounded before comparison |
| 0005 | Findings, severities and the checks; `abort` stops the run |
| 0006 | Publishing in two steps: artifacts, read-back check, then manifest |
| 0007 | CRS handling and reprojection; `crs_site_vs_reference` is a warning |
| 0008 | Manifest and versioning; contract snapshot per version |
| 0009 | Product definition structure |
| 0010 | NaN in ray profiles |

Two further decisions have no ADR of their own: results read their metrics from `evaluate` instead of receiving them (keeps constructors small and geometry lazy), and no contour lines are accepted as vector input (`plan/contour-profiles.md`).

## 4. Errors and exit codes

All deliberate errors derive from `PipelineError`. Entry points translate them; the domain does not know exit codes.

| Error | Meaning | Exit code |
| :--- | :--- | :--- |
| none | Run completed | 0 |
| `InputRequirementError`, `ConfigurationError`, `CheckAborted` | Inputs, configuration or an `abort` finding | 1 |
| (usage error of the command line) | Unknown arguments | 2 |
| `PortError` | Technical failure of an adapter, e.g. a file cannot be written | 3 |
| `ContractViolation` | Written artifacts do not match the specification | 4 |
| anything else | Internal error | 70 |

## 5. Testing

The tests mirror the package under `tests/<type>/geography/complexity/rix/` and are grouped by type: `unit_tests`, `integration_tests`, `contract_tests`, `e2e_tests`, `regression_tests`.

- **Unit:** one module at a time, with doubles for the ports.
- **Integration:** analyzer with a real domain and an in-memory writer; adapters with real files.
- **Contract:** the port suite for `ResultWriter`, specification against code, written files against the specification, and the snapshot of the contract per version (`UPDATE_SNAPSHOTS=1` renews it).
- **E2E:** `main.main(argv)` with exit codes.
- **Regression:** a synthetic dataset and an independent oracle that does not import the package.
- **`rio` mark:** `rioxarray` registers an accessor for the whole process. Tests that need it carry the mark `rio`; run `-m "not rio"` and `-m rio` separately.

## 6. The decision hierarchy

| Level | Component | Purpose | Persistence |
| :--- | :--- | :--- | :--- |
| 1 | `docs/ARCHITECTURE.md` | Principles and the North Star | Permanent |
| 2 | `docs/adr/` | Specific, versioned decisions | Permanent (historical) |
| 3 | `docs/GLOSSARY.md`, `docs/REQUIREMENTS.md` | What words mean, what is required | Persistent, revised |
| 4 | `docs/plan/` | One document per initiative | Per initiative |

A higher level wins over a lower one. Changes to the output or the parameters also go into the changelog with a version bump.
