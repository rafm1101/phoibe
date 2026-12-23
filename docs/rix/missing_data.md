---
type: Initiative
id: "INI-002"
title: "Initiative: No valid-looking result from missing data"
status: draft
date: 2026-12-22
revision: 1
---

# Initiative: No valid-looking result from missing data

**Goal:** A location without complete elevation data, or with an ambiguous identifier, never produces a number or class that looks like any other (`REQUIREMENTS.md`: G2, FR-10, FR-11).

## 1. Defects

| ID | Situation | Today | Cause |
| :--- | :--- | :--- | :--- |
| 1 | Site or reference outside the DEM | RIX is 0. The pair gets class 2 (transferable) at any distance; tested with 50 km. | T-RIX, A and B are NaN. `distance > NaN` is false, so the initial class 2 remains. |
| 2 | A ray leaves the DEM or crosses a data gap | RIX is too low: 0.375 instead of 0.5 in the test. The only hint is the NaN count in the manifest. | Policy `mask`: the slope of a missing segment is NaN and counts as not steep, but its length stays in the denominator. |
| 3 | Duplicate values in the column `site_id` | Sites: the later one overwrites the earlier one, without a message. References: pandas fails with a message that does not name the cause. | `_validate_inputs` checks the index before `site_id` becomes the index. |

Defects 1 and 2 err on the unsafe side: a lower RIX gives longer distances A and B.

## 2. Tests

Eight cases marked `xfail(strict=True)` state the target behaviour. One control test confirms RIX = 0.5 on the same terrain with complete data.

| File | Covers |
| :--- | :--- |
| `tests/unit/test_trix_missing_data.py` | Defect 1 in `evaluate_transferability_limits` |
| `tests/integration/test_analyzer_missing_data.py` | Defects 1, 2 and 3 through `TRIXAnalyzer.run`, control test |

- `strict=True`: when a defect is fixed, its test fails until the mark is removed. A fix cannot go unnoticed.
- `raises=...`: the test counts as an expected failure only for the described defect, not for any other error.
- The tests for defects 1 and 2 accept a `ValueError` as well as a result that is recognisably invalid, because the decision in section 3 is open. Afterwards they are narrowed to the chosen behaviour.

## 3. Decision needed: incomplete rays

| Option | Behaviour | For | Against |
| :--- | :--- | :--- | :--- |
| **A. Error (recommended)** | The run stops and names the location. | Simple; the policy `error` exists. No schema change. The remedy is usually a larger DEM. | One incomplete location stops the whole run. |
| B. Valid length with coverage | RIX refers to the part of the ray with data. The share of valid length is a new column in `rix_table.csv`. | The run continues. | Assumes that the missing terrain is like the rest. Needs a threshold, a marker for "no class" and a version bump. |
| C. Keep `mask`, add a warning | As today, plus a log entry. | No change to results. | The wrong value stays in the output. Does not satisfy FR-11. |

Option A fits 5 to 20 sites per study. Option B is worth its cost only if there are sites for which no complete DEM can be obtained. A location that itself has no elevation is an error under both A and B, since T-RIX needs its elevation.

## 4. Work packages

| WP | Task | Done when |
| :--- | :--- | :--- |
| 1 | Move the uniqueness check behind `set_index`. | Marks of defect 3 removed. |
| 2 | Reject NaN in `evaluate_transferability_limits`. | Mark of the unit test removed. |
| 3 | Decide section 3 and record it as an ADR. | ADR accepted. |
| 4 | Implement the decision in `compute_regular_rix`; the message names the location, not only the direction of the ray. | Marks of defects 1 and 2 removed, tests narrowed. |
| 5 | Check earlier assessments for `n_sites_with_nans > 0` in `summary.yaml`. | Affected studies are listed. |

WP 1 and 2 do not depend on the decision. In WP 5 the manifest counts assessed sites only, so incomplete **references** do not show up there and have to be checked by rerunning.

**Feasibility:** Options A and B were each tried as a prototype. With either one, all tests listed above pass without their marks.

**Version:** Artifact schema and parameters stay the same under option A, so no bump is required. Results change, though, so the changelog gets an entry under "Fixed".

## 5. Not included

- Level-crossing profiles skip gaps without notice. To be solved before WP 2 of `contour-profiles.md`.
- `TRUNCATE` shortens the ray, and with it the denominator. The analyzer does not use it.