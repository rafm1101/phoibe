---
type: Initiative
id: "INI-003"
title: "Initiative: Test suite for version 2.0.0"
status: done
date: 2026-12-23
revision: 1
---

# Initiative: Test suite for version 2.0.0

**Outcome:** The package has a new test suite of unit, integration, contract, e2e and regression tests. Rules and learnings are in `CODING_CONVENTIONS.md`, section 3 and 5.

## 1. Occasion

The tests of the flat package were not carried along with the refactor into `computations`, `pipelines`, `adapters` and `entrypoints`. They no longer matched the code and were replaced module by module, one test type at a time.

## 2. Steps and result

| Step | Content | Result |
| :--- | :--- | :--- |
| 1 | Infrastructure: pytest configuration, `rio` mark, fixtures, doubles | Done |
| 2 | Unit tests of `computations` (`trix`, `evaluate`, `geometry`, `profiles`, `fieldsampler`, `results`, `checks`, `rix`) | Done |
| 3 | Unit tests of `pipelines` (`product`, `checks`, `results`, `publishing`, `requirements`, `errors`) and `entrypoints` | Done |
| 4 | Integration: analyzer with an in-memory writer, adapters with real files | Done |
| 5 | Contract: specification against code, written files, manifest, snapshot, port suite for `ResultWriter` | Done |
| 6 | E2E: `main.main(argv)` with every exit code | Done |
| 7 | Regression: tables against fixed reference values | Done, with an independent oracle |

## 3. Deviations from the plan

- The regression does not compare against a real version 1.1. The reference values come from a synthetic dataset and a computation that does not import the package. They back the package only against an independent calculation. Running them once against a real 1.1 is still open.
- Behaviour that is not pinned on purpose: NaN in the middle of a ray (ADR 0010).
- The old tests of `missing_data` (INI-002) were deleted. Their defects are fixed or documented.
- Defects found on the way (fixes in `results`, `evaluate`, `profiles`, `fieldsampler`, `specification`, `parameters`, `analyzer`, `notebook`) were reported as diffs and have been applied.

## 4. Open

- Run the reference once against a real 1.1 (`make_reference.py export DIR`, then 1.1 on it).
- A test of the output path before the computation. An unwritable target fails after the run (exit code 3).
- Untested: the branch with several datasets in the DEM reader and the mapping of `-v` to the log level.
- The structure of the DEM provenance is open until the DEM project.
- The warning `'crs' was not provided` of `pyogrio` when writing attribute layers.
- Notebook validation on a planar DEM (NFR-8) and the comparison with windPRO (NFR-9).
