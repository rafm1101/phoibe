---
type: Initiative
id: "INI-001"
title: "Initiative: RIX from contour lines"
status: draft
date: 2026-12-22
revision: 2
---

# Initiative: RIX from contour lines

**Outcome:** Contour lines as vector input are not pursued. What remains is to measure how far the raster result is from a contour-based one, using the level-crossing profile that already exists.

## 1. Occasion

TR6 computes RIX on contour lines that are themselves derived from a raster. According to the windPRO documentation, TR6 requires a raster with cells of 50 m or less, converted to contour lines with a vertical distance of 5 m or less [1] (it might be the case that the vector input is computed from raster data).

This package samples the raster directly at equidistant points. Its result is therefore not computed the way TR6 prescribes, even with all TR6 parameters set.

## 2. Idea

A ray is given by its start and end point. Intersecting it with the contour lines yields the supporting points, and the lines carry the elevations. The profile takes both. Everything below the profile stays unchanged (`ARCHITECTURE.md`, section 1).

## 3. Why it is not pursued

| Problem | Consequence |
| :--- | :--- |
| The location has no elevation of its own. | It has to be interpolated or read from the DEM. T-RIX needs it: an error of 5 m changes T-RIX by 0.5 and A by 0.04 km. |
| The end of the ray has no elevation either. | Cutting the ray at the last crossing removes terrain without crossings, which is mostly flat. The ray length shrinks and RIX rises. A ray without crossings has no length at all. |
| Summits, hollows and changes of slope between two levels are invisible. | The information is lost when the lines are created and cannot be recovered. |
| RIX depends on the contour interval. | At a critical slope of 0.033, a segment between two levels is steep if the crossings are closer than 152 m (5 m interval), 303 m (10 m) or 606 m (20 m). |

Vector input would also need a second interface, a new input type and a schema change. The level-crossing profile avoids the first two problems, because it takes start and end from the raster. The last two belong to the method and remain.

## 4. Size of the effect

Mean RIX in percent over 20 locations with 72 rays on **synthetic, smooth terrain**. This shows direction and order of magnitude and does not replace work package 2.

| Standard deviation of elevation | Regular, 50 m | Levels 5 m | Levels 10 m | Levels 20 m |
| ---: | ---: | ---: | ---: | ---: |
| 5 m | 0.0 | 0.0 | 0.0 | 0.0 |
| 10 m | 2.5 | 1.8 | 0.8 | 0.4 |
| 20 m | 27.3 | 22.6 | 16.5 | 10.8 |
| 40 m | 58.4 | 49.0 | 42.2 | 38.8 |

- The regular profile gives the higher RIX here. T-RIX is then higher and A and B are shorter, so the assessment is stricter.
- If both locations of a pair differ as in the last row (9.4 percentage points at 5 m), T-RIX changes by 8.5, A by 0.7 km and B by 1.2 km. That can change a transferability class.
- Cutting the ray at the last crossing raises RIX by up to 1.3 percentage points.

## 5. Options

| Option | Assessment |
| :--- | :--- |
| A. Contour lines as vector input | Rejected, see section 3. |
| B. Regular profile only, deviation documented | Cheapest. The size of the deviation stays unknown. |
| C. Regular profile as default, level crossings to measure the deviation | **Chosen.** Uses existing code and prepares option D. |
| D. Level crossings at 5 m as default for TR6 | Closest to the prescribed method. Decided at the gate below. |

## 6. Work packages

| WP | Task | Done when |
| :--- | :--- | :--- |
| 1 | Check TR6 chapter 3.1: resolution, contour interval, treatment of the location and the end of the ray. | The passages are cited here. |
| 2 | Compare `create_regular` and `create_levelcrossing` (5, 10 and 20 m) on Copernicus DEM data at real sites. | Differences in RIX, T-RIX and class are tabulated. |
| 3 | Compare both with windPRO at one or more of these sites. | The difference is split into method and implementation. |
| 4 | Decide the default and record it as an ADR. | ADR accepted. |

Prerequisite for WP 2: sample the intermediate ray finely (e.g. 10 m), otherwise crossings between two samples are lost. Handle NaN first (`missing-data.md`), because level crossings skip gaps without notice.

**Gate after WP 3:** Option D if a class changes at a real site or the result is to be used in a report that claims TR6 conformity. Otherwise option C stays and the deviation is stated in the manifest.

**Effort in the code for option D:** `TRIXAnalyzer` can only create regular profiles today. The kind of profile and the interval become parameters, which is a change to the parameter interface and needs a version bump.

## 7. When to reopen option A

- Contour lines from a survey are the only terrain source for a site.
- A client or auditor supplies the contour lines to be used.

## 8. Sources

1. EMD, windPRO wiki, T-RIX (DE). <https://help.emd.dk/mediawiki/index.php/T-RIX_(DE)>
2. Mortensen et al. (2006), *Improving WAsP predictions in (too) complex terrain*: divides each radius at its crossings with the contour lines. <https://www.wasp.dk/-/media/sites/wasp/wasp-support/literature/improving-wasp-predictions-paper-2006-ewec.pdf>