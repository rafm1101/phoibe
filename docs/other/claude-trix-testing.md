# Testing briefing: start of a test session

---
type: session_summary
id: "0003"
title: "Testing briefing"
status: active
date: 2026-10-23
superseded_by: null
---

Paste this document as the first message of a new session and attach the files listed in section 2. Ask the assistant
to (1) summarise what it understood, (2) propose the order of work from section 12, (3) then work module by module.

## 1. Role and ground rules

- Goal: a test suite for the T-RIX product with **unit**, **integration** and **contract** tests, plus a thin end-to-end layer and a regression layer.
- Do not change production code. If a test reveals a defect, report it with a minimal reproduction and propose the fix separately.
- pytest, type hints where they help, ruff and the formatting rules of `pyproject_tools.toml` (line length 120). Deterministic tests only: no network, no sleeps, `tmp_path` for files, an injected clock.
- A test proves one behaviour and names it. Prefer asserting on observable results (tables, manifest, exit codes, files) over asserting on calls. Doubles only for ports (the writer) and for the clock.
- When something is ambiguous, ask once and list the assumptions you make.

## 2. Files to attach

Production code: every module of `computations/`, `pipelines/` (with the subpackages `product`, `checks`, `results`, `publishing`), `adapters/`, `entrypoints/`, `main.py`; the product definition (`pipelines/product/definition.py`) and `manifest_definition.py`; `README.md`, `CHANGELOG.md`, `docs/adr/*`, `pyproject.toml`. If available: reference outputs of version 1.1 for a small dataset (section 12, step 8).

The skeletons below assume the **final** definition: the additional checks (`rix_nan`, `centre_elevation`, `crs_vs_config`, `crs_site_vs_reference`, `unique_ids`, `locked_parameter_changed`), the fixed parameters `trix.decimals` and `sampler.nan_policy`, the `manifest` block of `manifest_definition.py`, and the decision on `requires_input` for `rix_table` and `geopackage`.

## 3. The product in brief

The product assesses terrain ruggedness (RIX) at sites from a DEM and, given reference locations, the transferability of wind data (T-RIX, TR6 Rev. 12). Input: a `Field` (elevation array with CRS, extent, resolution), site locations, optional reference locations. Output: tables (`rix_table`, `trix_table`), layers (`locations_site`, `locations_reference`, `ruggedness`, `trix_table`) and a manifest.

- **One source of truth.** The product definition (a dict) is parsed into a frozen `ProductSpecification`. Names of tables and columns, filenames, layers, severities of checks, thresholds and fixed parameters come from it and nowhere else. The contract is generated from it and embedded in every manifest.
- **Findings, not exceptions, for data anomalies.** Domain functions return `Finding`s (facts). The specification gives each check a severity, "abort" or "warn". A run with warnings completes and reports them.
- **Publishing.** `TRIXAnalyzer.run` returns a `ResultSummary` in memory (`tables` keyed by specification names). `publish` writes the data files, the writer reads them back, the contract check compares them with the specification, and only then the manifest is written (last).
- **Layers.** `computations` (rules on in-memory values) < `pipelines` (use case) < `adapters` | `entrypoints`; `main.py` wires them. Inside `pipelines`: `product` < `checks` < `results` < `ports` < `publishing` | `requirements` < `analyzer`.

## 4. Modules and what each must prove

| Module | Responsibility | Test focus |
|---|---|---|
| `computations/geometry, fieldsampler, profiles, evaluate, results, rix` | rays, sampling, metrics, RIX of a location | analytic results on planar DEMs; NaN policies; level crossings |
| `computations/trix.py` | TRIX, limit distances A and B, transferability | formulas, rounding, boundaries, NaN, distances |
| `computations/checks.py` | rules that return `Finding`s | each rule, thresholds, one-per-location vs per-ray |
| `pipelines/product/specification.py` | parse and validate the definition | shape errors, invariants (also by direct construction), lookups |
| `pipelines/checks/findings.py, inputs.py` | severities, abort/log, input handling | severity lookup, thresholds from the specification |
| `pipelines/results/record.py, tables.py, result_summary.py` | run record, tables from results | caps, counts, column selection by the specification |
| `pipelines/publishing/manifest.py, contract.py, contract_check.py` | manifest, contract, read-back check | purity, YAML-safety, deviation matrix |
| `pipelines/requirements.py` | the specification has what the code uses | every missing item is reported |
| `pipelines/analyzer.py` | the use case | order of steps, abort paths, in-memory result |
| `adapters/dem_reader, locations_reader, writer_files` | files in and out | real temporary files, error translation |
| `entrypoints/config_file, cli, notebook` | configuration, command line, helpers | parsing, exit codes, plots |
| `main.py` | wiring | `main(argv)` end to end |

## 5. Test strategy

| Layer | Folder | What it covers | Allowed |
|---|---|---|---|
| unit | `tests/unit/` | pure functions and value objects | no I/O, no doubles except the clock |
| integration | `tests/integration/` | the use case with doubles; adapters with temporary files | `tmp_path`, in-memory writer |
| contract | `tests/contract/` | specification, code and output agree; port suites | real writer and files |
| e2e | `tests/e2e/` | the command line with real files | `main.main(argv)` |
| regression | `tests/regression/` | results equal known-good outputs | stored reference files |

Contract tests are the ones that fail when someone changes the product without changing its definition, manifest keys, snapshot or version. Run them in CI on every change; keep unit tests fast (the whole suite should take seconds).

`pytest.ini` (or `[tool.pytest.ini_options]`):

```ini
[pytest]
testpaths = tests
addopts = -ra --strict-markers
markers =
    unit: pure functions and value objects, no I/O
    integration: use case with doubles, adapters with temporary files
    contract: specification, manifest and written files agree; port suites
    e2e: command line with real files
```

Markers are set automatically by the folder (hook in `conftest.py`); run `pytest -m contract`.

## 6. Fixtures and doubles (verified)

`conftest.py` provides: `spec` (the real specification), `make_spec(edit)` (a specification from a modified definition),
`clock`, georeferenced planar DEM `field` (z = 0.1 x + 0.05 y, so every slope is known), `sites`, `references`,
`analyzer` (with the file writer), `result`, `published` (the full profile on disk).

```python
# tests/conftest.py
import copy
import datetime

import geopandas as gpd
import numpy as np
import pytest
import rioxarray  # noqa: F401  registers the .rio accessor
import shapely
import xarray as xr

from trix.adapters.writer_files import FileResultWriter
from trix.computations.fieldsampler import Field
from trix.pipelines.analyzer import TRIXAnalyzer
from trix.pipelines.product.definition import PRODUCT_DEFINITION_TRIX
from trix.pipelines.product.parameters import RunParameters, SampleParameters
from trix.pipelines.product.specification import ProductSpecification


@pytest.fixture(scope="session")
def spec() -> ProductSpecification:
    return ProductSpecification.from_dict(copy.deepcopy(PRODUCT_DEFINITION_TRIX))


@pytest.fixture
def make_spec():
    """Specification from a modified definition.

    Example: make_spec(lambda d: d["checks"]["unique_ids"].update(severity="warn")).
    """

    def make(edit) -> ProductSpecification:
        definition = copy.deepcopy(PRODUCT_DEFINITION_TRIX)
        edit(definition)
        return ProductSpecification.from_dict(definition)

    return make


@pytest.fixture
def clock():
    return lambda: datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.UTC)


def points(ids, xs, y=1000.0, crs="EPSG:2056") -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"site_id": ids}, geometry=[shapely.Point(x, y) for x in xs], crs=crs)


@pytest.fixture
def sites():
    return points(["s1", "s2", "s3"], [1000.0, 2000.0, 3000.0])


@pytest.fixture
def references():
    return points(["r1", "r2"], [4000.0, 9000.0])


def planar_dem() -> xr.DataArray:
    """A planar DEM, z = 0.1 x + 0.05 y: every slope is known analytically."""
    x, y = np.arange(0.0, 12000.0, 30.0), np.arange(0.0, 12000.0, 30.0)
    z = 0.1 * x[None, :] + 0.05 * y[:, None]
    return xr.DataArray(z, coords={"y": y, "x": x}, dims=("y", "x"))


@pytest.fixture
def field() -> Field:
    """Georeferenced, as a DEM read from a file is."""
    return Field.from_array(planar_dem().rio.write_crs("EPSG:2056"))


@pytest.fixture
def field_without_georeference() -> Field:
    return Field.from_array(planar_dem())


@pytest.fixture
def analyzer(spec, clock) -> TRIXAnalyzer:
    parameters = RunParameters(n_angles=8, R_km=3.5, dr_km=0.05, slope_critical=0.033, crs="EPSG:2056")
    return TRIXAnalyzer(spec, parameters, SampleParameters("linear"), writer=FileResultWriter(spec), clock=clock)


@pytest.fixture
def result(analyzer, field, sites, references):
    return analyzer.run(field, sites, references, include_steep_segments=True)


@pytest.fixture
def published(analyzer, result, tmp_path):
    """Directory with the full profile written."""
    analyzer.publish(result, tmp_path, profile="full")
    return tmp_path


_MARKERS = ("unit", "integration", "contract", "e2e")


def pytest_collection_modifyitems(items):
    """Mark every test by the folder it lives in: tests/unit, tests/integration, tests/contract, tests/e2e."""
    for item in items:
        for name in _MARKERS:
            if name in item.path.parts:
                item.add_marker(getattr(pytest.mark, name))
```

`doubles.py` holds the in-memory writer. It reports what the specification asks for, so it is a protocol double, not a
check of the real writer.

```python
# tests/doubles.py
"""Test doubles shared by the contract and integration tests."""

from trix.pipelines.ports import WrittenArtifacts


class InMemoryWriter:
    """Test double: reports what the specification asks for. Also used by use-case tests."""

    def __init__(self, spec):
        self._spec = spec
        self.manifest = None
        self.calls: list[str] = []

    def write_artifacts(self, result, target, profile):
        self.calls.append("artifacts")
        present = result.record.present_inputs
        artifacts = [a for a in self._spec.artifacts_for(profile, present) if a.key != "manifest"]
        layers = [layer for a in artifacts for layer in self._spec.layers_for(a.key, present)]
        return WrittenArtifacts(
            profile=profile,
            files={a.key: a.filename for a in artifacts},
            table_columns={a.key: self._spec.table(a.table).column_names for a in artifacts if a.table},
            table_records={a.key: len(result.tables[a.table]) for a in artifacts if a.table},
            layer_columns={
                layer.key: tuple(
                    c
                    for c in self._spec.table(layer.table).column_names
                    if layer.geometry_type is None or c != "geometry"
                )
                for layer in layers
            },
            layer_geometry_types={layer.key: layer.geometry_type for layer in layers},
            layer_records={layer.key: len(result.tables[layer.table]) for layer in layers},
        )

    def write_manifest(self, manifest, target):
        self.calls.append("manifest")
        self.manifest = dict(manifest)
```

## 7. Contract tests (verified skeletons)

Each test was run against the implementation and then against deliberate defects (see the table at the end).

### 7.1 Manifest keys equal the definition (D-A1)

```python
# tests/contract/test_manifest_paths.py
"""D-A1: the keys of the manifest equal the keys declared in the product definition."""

import yaml


def _walk(node: dict, leaves: set[str], prefix: str = ""):
    for key, value in node.items():
        path = f"{prefix}{key}"
        yield path
        if isinstance(value, dict) and value and path not in leaves:
            yield from _walk(value, leaves, f"{path}.")


def _under_null(manifest: dict, path: str) -> bool:
    """True if an ancestor of `path` is an explicit null, e.g. the extent of a DEM without georeference."""
    node = manifest
    for part in path.split(".")[:-1]:
        node = node.get(part) if isinstance(node, dict) else None
        if node is None:
            return True
    return False


def test_manifest_keys_match_the_definition(spec, published):
    manifest = yaml.safe_load((published / spec.filename("manifest")).read_text())
    declared = set(spec.manifest.paths())
    leaves = set(spec.manifest.paths(leaves_only=True))
    actual = set(_walk(manifest, leaves))

    provenance = "spatial_context.source_dem."  # free-form keys supplied by the caller
    undeclared = sorted(p for p in actual if p not in declared and not p.startswith(provenance))
    missing = sorted(p for p in declared - actual if not _under_null(manifest, p))
    assert undeclared == [], f"in the manifest but not in the definition: {undeclared}"
    assert missing == [], f"in the definition but not in the manifest: {missing}"


def test_a_dem_without_crs_gives_a_null_crs_only(spec, analyzer, field_without_georeference, sites, tmp_path):
    result = analyzer.run(field_without_georeference, sites)
    analyzer.publish(result, tmp_path, profile="summary")
    dem = yaml.safe_load((tmp_path / spec.filename("manifest")).read_text())["spatial_context"]["source_dem"]
    assert dem["crs"] is None
    assert dem["extent"] is not None  # taken from the coordinates; null only without the rio accessor
```

### 7.2 Files on disk equal the specification (D-A2)

Reads the files independently of the writer's own read-back, with and without reference locations, for both profiles.

```python
# tests/contract/test_written_files.py
"""D-A2: what is on disk equals the specification. Read independently of the writer's own read-back."""

import pandas as pd
import pyogrio
import pytest

from trix.pipelines.publishing.contract_check import written_artifact_problems


@pytest.mark.parametrize("profile", ["summary", "full"])
@pytest.mark.parametrize("with_references", [True, False])
def test_files_match_the_specification(spec, analyzer, field, sites, references, tmp_path, profile, with_references):
    result = analyzer.run(field, sites, references if with_references else None, include_steep_segments=True)
    written = analyzer.publish(result, tmp_path, profile=profile)
    present = result.record.present_inputs

    expected = [a for a in spec.artifacts_for(profile, present) if a.key != "manifest"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [a.filename for a in expected] + [spec.filename("manifest")]
    )
    for artifact in expected:
        path = tmp_path / artifact.filename
        if artifact.table is not None:
            assert list(pd.read_csv(path).columns) == list(spec.table(artifact.table).column_names)
        for layer in spec.layers_for(artifact.key, present):
            info = pyogrio.read_info(path, layer=layer.name)
            attributes = [
                c for c in spec.table(layer.table).column_names if layer.geometry_type is None or c != "geometry"
            ]
            assert list(info["fields"]) == attributes
            assert info["geometry_type"] == layer.geometry_type
    assert written_artifact_problems(spec, written, present) == []
```

### 7.3 Snapshots and the version bump (D-A3, D-A5)

The snapshot of each released version is committed. Regenerate deliberately with `UPDATE_SNAPSHOTS=1` and review the diff. `required_bump` is a test helper; extend it when the contract grows (see the rules in ADR 0008).

```python
# tests/contract/bump.py
"""Which version bump does a change of the contract require? Helper for the snapshot test (D-A3)."""


def required_bump(old: dict, new: dict) -> str:
    """ "major", "minor", "patch" or "none" for the change from contract `old` to `new`."""
    major, minor = [], []
    for name, item in old["inputs"].items():
        if name not in new["inputs"]:
            major.append(f"input {name} removed")
        elif new["inputs"][name]["required"] and not item["required"]:
            major.append(f"input {name} became required")
    minor += [f"input {n} added" for n in new["inputs"] if n not in old["inputs"]]

    for group, parameters in old["parameters"].items():
        for name, item in parameters.items():
            now = new["parameters"].get(group, {}).get(name)
            if now is None:
                major.append(f"parameter {group}.{name} removed")
            elif item.get("value") != now.get("value") or item["locked"] != now["locked"]:
                major.append(f"parameter {group}.{name}: value or lock changed")
    for group, parameters in new["parameters"].items():
        minor += [f"parameter {group}.{n} added" for n in parameters if n not in old["parameters"].get(group, {})]

    for key, output in old["outputs"].items():
        now = new["outputs"].get(key)
        if now is None or now["file"] != output["file"]:
            major.append(f"output {key} removed or renamed")
            continue
        before, after = [c["name"] for c in output["columns"]], [c["name"] for c in now["columns"]]
        if [c for c in before if c not in after] or [c for c in before if c in after] != [
            c for c in after if c in before
        ]:
            major.append(f"output {key}: column removed or reordered")
        elif after != before:
            minor.append(f"output {key}: column added")
        major += [
            f"output {key}: layer {n} removed" for n in output.get("layers", {}) if n not in now.get("layers", {})
        ]
    minor += [f"output {k} added" for k in new["outputs"] if k not in old["outputs"]]

    if major:
        return "major"
    if minor:
        return "minor"
    return "patch" if old != new else "none"
```

```python
# tests/contract/test_contract_snapshot.py
"""D-A3 and D-A5: the contract is deterministic and lossless in YAML, each release has a snapshot.

A change of the contract needs a version bump.
"""

import copy
import os
import pathlib

import yaml

from trix.pipelines.publishing.contract import render_contract

from .bump import required_bump

SNAPSHOTS = pathlib.Path(__file__).parent / "snapshots"


def test_contract_is_deterministic_and_lossless(spec):
    contract = render_contract(spec)
    assert contract == render_contract(spec)
    assert yaml.safe_load(yaml.safe_dump(contract, sort_keys=False)) == contract
    assert isinstance(contract["version"], str)


def test_contract_equals_the_snapshot_of_its_version(spec):
    """Regenerate deliberately with UPDATE_SNAPSHOTS=1 and review the diff."""
    path = SNAPSHOTS / f"contract_{spec.version}.yaml"
    contract = render_contract(spec)
    if os.environ.get("UPDATE_SNAPSHOTS"):
        SNAPSHOTS.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(contract, sort_keys=False, allow_unicode=True), encoding="utf-8")
    assert path.exists(), f"no snapshot for version {spec.version}; create it with UPDATE_SNAPSHOTS=1"
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == contract, "the contract changed without a new version"


def test_required_bump(spec):
    base = render_contract(spec)

    def changed(edit):
        contract = copy.deepcopy(base)
        edit(contract)
        return required_bump(base, contract)

    assert required_bump(base, base) == "none"
    assert changed(lambda c: c["outputs"]["rix_table"]["columns"].pop()) == "major"
    assert changed(lambda c: c["outputs"]["rix_table"]["columns"].append({"name": "x"})) == "minor"
    assert changed(lambda c: c["outputs"]["rix_table"].update(file="other.csv")) == "major"
    assert changed(lambda c: c["parameters"]["ray"]["R_km"].update(value=5.0)) == "major"
    assert changed(lambda c: c["inputs"]["dem"].update(description="reworded")) == "patch"
```

### 7.4 Port suite for `ResultWriter` (T4)

Every writer implementation runs the same tests. Add a new writer to the `writer` fixture.

```python
# tests/contract/test_port_result_writer.py
"""T4: every ResultWriter implementation passes the same suite. Add new writers to the `writer` fixture."""

import dataclasses

import pytest

from trix.adapters.writer_files import FileResultWriter
from trix.pipelines.errors import ContractViolation
from trix.pipelines.ports import ResultWriter
from trix.pipelines.publishing.contract_check import written_artifact_problems

from ..doubles import InMemoryWriter


@pytest.fixture(params=["files", "memory"])
def writer(request, spec):
    return FileResultWriter(spec) if request.param == "files" else InMemoryWriter(spec)


def test_is_a_result_writer(writer):
    assert isinstance(writer, ResultWriter)


@pytest.mark.parametrize("profile", ["summary", "full"])
def test_writes_what_the_specification_lists_and_no_manifest(writer, spec, result, tmp_path, profile):
    written = writer.write_artifacts(result, tmp_path, profile)
    expected = {a.key for a in spec.artifacts_for(profile, result.record.present_inputs) if a.key != "manifest"}
    assert set(written.files) == expected
    assert "manifest" not in written.files
    assert written_artifact_problems(spec, written, result.record.present_inputs) == []


def test_a_missing_table_is_reported_before_anything_is_written(writer, result, tmp_path):
    if isinstance(writer, InMemoryWriter):
        pytest.skip("the in-memory double does not validate")
    incomplete = dataclasses.replace(result, tables={k: v for k, v in result.tables.items() if k != "ruggedness"})
    with pytest.raises(ContractViolation):
        writer.write_artifacts(incomplete, tmp_path / "out", "full")
    assert not (tmp_path / "out").exists()
```

### 7.5 Order of publishing (DA3, DA4)

```python
# tests/integration/test_publish.py
"""Use case against doubles: the order of publishing (DA3, DA4)."""

import dataclasses

import pytest

from trix.pipelines.analyzer import TRIXAnalyzer
from trix.pipelines.errors import ContractViolation
from trix.pipelines.product.parameters import RunParameters, SampleParameters

from ..doubles import InMemoryWriter


class DeviatingWriter(InMemoryWriter):
    """Reports one column less than the specification lists."""

    def write_artifacts(self, result, target, profile):
        written = super().write_artifacts(result, target, profile)
        columns = dict(written.table_columns)
        columns["rix_table"] = columns["rix_table"][:-1]
        return dataclasses.replace(written, table_columns=columns)


def _analyzer(spec, clock, writer) -> TRIXAnalyzer:
    return TRIXAnalyzer(
        spec, RunParameters(8, 3.5, 0.05, 0.033, "EPSG:2056"), SampleParameters("linear"), writer=writer, clock=clock
    )


def test_the_manifest_is_written_last(spec, clock, field, sites, references, tmp_path):
    writer = InMemoryWriter(spec)
    analyzer = _analyzer(spec, clock, writer)
    analyzer.publish(analyzer.run(field, sites, references), tmp_path, "summary")
    assert writer.calls == ["artifacts", "manifest"]


def test_no_manifest_if_the_written_files_violate_the_contract(spec, clock, field, sites, references, tmp_path):
    writer = DeviatingWriter(spec)
    analyzer = _analyzer(spec, clock, writer)
    with pytest.raises(ContractViolation, match="rix_table"):
        analyzer.publish(analyzer.run(field, sites, references), tmp_path, "summary")
    assert writer.calls == ["artifacts"]
    assert writer.manifest is None


def test_publishing_without_a_writer_is_an_error(spec, clock, field, sites):
    analyzer = _analyzer(spec, clock, None)
    with pytest.raises(RuntimeError, match="writer"):
        analyzer.publish(analyzer.run(field, sites), "unused", "summary")
```

### 7.6 Flat terrain (needs the real domain)

Flat terrain has no steep segments. The layer must be empty but keep its geometry type. This test could not be run against the fakes used to verify the other skeletons, because those ignore the DEM. The mechanism itself was verified (without the type, an empty layer reads back as "Unknown").

```python
# tests/integration/test_flat_terrain.py
"""Flat terrain has no steep segments. The layer is empty but keeps its geometry type."""

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr

from trix.computations.fieldsampler import Field


def test_flat_terrain_gives_an_empty_but_typed_layer(spec, analyzer, sites, references, tmp_path):
    from trix.computations.results import (
        RadialRuggedness as R,  # verification only: the fake ignores the DEM
    )

    R.BEHAVIOUR["flat"] = True
    x = y = np.arange(0.0, 12000.0, 30.0)
    flat = Field.from_array(
        xr.DataArray(np.full((len(y), len(x)), 500.0), coords={"y": y, "x": x}, dims=("y", "x")).rio.write_crs(
            "EPSG:2056"
        )
    )
    result = analyzer.run(flat, sites, references, include_steep_segments=True)
    assert len(result.steep_segments) == 0

    written = analyzer.publish(result, tmp_path, profile="full")
    assert written.layer_records["ruggedness"] == 0
    assert written.layer_geometry_types["ruggedness"] == "LineString"
```

### 7.7 What the skeletons catch

| Deliberate defect | Caught by |
|---|---|
| CSV columns written in reverse order | `test_files_match_the_specification` |
| an undeclared key in the manifest | `test_manifest_keys_match_the_definition` |
| a manifest key renamed in the code | `test_manifest_keys_match_the_definition` |
| an output file renamed in the definition | `test_contract_equals_the_snapshot_of_its_version` |
| a layer written without a geometry type | `test_flat_terrain_gives_an_empty_but_typed_layer` |
| the manifest written before the contract check | `test_no_manifest_if_the_written_files_violate_the_contract` |
| the contract check omitted | same test |

Use the same approach in the session: after writing a test, break the code on purpose and confirm that the test fails.

### 7.8 More contract tests to write

- Code and specification agree: `specification_problems(spec) == []` for the real specification, and one test per
  kind of gap (`make_spec` removes a check, a fixed parameter, a table, an input).
- Every table builder provides every column of its table: build each table once and compare its columns with the
  specification; a column listed but not provided is a `ValueError` of `_frame`.
- The constants for check names, tables and inputs in the code are keys of the definition.
- The configuration file offers exactly the settable parameters of the specification (`RunParameters` and
  `SampleParameters` fields), and the fixed ones are rejected.

## 8. Test catalogue (cases to write)

**computations/checks.py**

- `nan_findings`: fraction above, equal to and below `max_fraction`; default 0.0 reports any NaN; counts come from `sampling_info`, also for truncated rays; `n_points == 0`.
- `rix_findings`: none if all ruggedness values are finite; exactly one finding per location, however many rays are affected; the detail lists at most five directions.
- `centre_elevation_findings`: a single deviating ray is flagged, not all (median); a deviation equal to `atol` is not reported; a NaN centre gives one location-level finding; mixed NaN and deviating values.
- `n_angle_findings`: bounds inclusive. `crs_*` rules: equal, both None, different, configured CRS None, the same CRS in different notations. `unique_id_findings`: counts duplicated ids, at most three examples.

**computations/trix.py**

- `compute_trix`: shape (n_sites, n_references), a hand-computed value, broadcasting of scalars.
- `compute_trix_limit_distances`: the floors 1.5 and 3.0, `decimals=None` and 1. Rounding changes classification:
  TRIX 0.5 and a distance of 8.48 km is "conditional" (1) without rounding and "unconditional" (2) with one decimal.
- `evaluate_transferability_limits`: distance equal to A gives 2, equal to B gives 1, above B gives 0; **NaN gives 0**.
- `pairwise_distances_km`: a 3-4-5 triangle (3000 m, 4000 m) gives 5 km; shape errors. `assess_transferability`: size
  mismatches raise; result equals an independent numpy computation.
- Planar DEM for RIX: for z = a x + b y the slope along a compass bearing theta (0 = North, clockwise) is
  a sin(theta) + b cos(theta). Rays above the critical slope are fully steep (ruggedness 1), below it 0.

**pipelines/product/specification.py**

- Every shape error (unknown key, missing key, wrong type, dtype inference, range, locked without value or source).
- Invariants hold for `from_dict`, for direct construction and for `dataclasses.replace`: unknown references, filenames and layer names unique, profile without manifest, mapping key differs from the name, parameter names unique across groups, version format. Mappings are read-only afterwards.
- `artifacts_for` and `layers_for` with and without reference locations; lookups raise `KeyError` listing the available
  ids.

**pipelines/checks**

- `locate`: severity from the specification; an unknown check raises a `KeyError` listing the available checks.
- `location_findings`: thresholds (`max_fraction`, `atol`) are read from the specification.
- `locked_parameter_findings`: floats compared with tolerance, missing names skipped, a bool is not a number. `parameter_findings`: `n_angle` range from the specification.
- `raise_on_abort`: only "abort" raises, the message lists the findings. `log_findings`: one log record per location and check (`caplog`).
- `check_required_inputs`: missing required, unknown input. `normalise_locations`: the id column becomes the index, without it the index is kept, the input is not modified. `input_findings`: with and without references.

**pipelines/results**

- `CollectionRecord.from_results`: sums, locations with NaN, distinct CRS and messages in order of appearance, empty messages dropped. `build_run_record`: findings capped per check (100) while the counts stay complete, `n_findings_omitted`; a naive `created_at` is rejected; `present_inputs`, `computed`.
- `parameter_values`: fixed values fill in what the caller cannot set, supplied values win, duplicate names and names repeated across groups raise. `fixed_parameter` raises for a parameter that is not locked.
- `tables._frame`: a listed column that cannot be provided raises, an unlisted quantity is dropped, an unnamed index raises. `rix_table`: columns in the order of the specification. `trix_table`: site-major rows, `MultiIndex`, values equal the raveled matrices. `locations_table`: identifier and geometry only, CRS kept. `steep_segments`: empty result keeps columns and CRS. `transferability_counts`: plain ints.

**pipelines/publishing**

- `build_manifest`: deterministic, equal after a YAML round trip (numpy integers as location ids!), a parameter that the run lacks or that the specification does not define raises, `extent` and `resolution` are `None` without georeference information, the manifest file is listed last, `n_references` is 0 without references.
- `render_contract`: locked parameters carry `value`, free ones do not; `requires_input` of artifacts and layers; column `type` is `None` until `dtype` is declared.
- `written_artifact_problems`: one test per deviation (missing, unexpected, wrong filename, columns, order, layer columns, geometry type, missing counts, unexpected layer). `tables_missing_for`.

**pipelines/analyzer.py (integration, doubles)**

- Both profiles with and without references; steep segments skipped with profile "full" raises `ContractViolation` before anything is written.
- Abort paths stop before the expensive part: duplicate ids, CRS mismatch between sites and references, `n_angle` outside the range (assert that no sampler is created).
- Warn paths complete and are counted in the record: NaN above the threshold, `rix_nan`, a deviating or missing centre elevation, a locked parameter changed (`n_angles=8` gives `locked_parameter_changed`; use 72 for conformance tests).
- The in-memory result equals what is published. Construction fails with `SpecificationError` if the specification lacks a check or fixed parameter. `publish` without a writer raises.

**adapters**

- `dem_reader`: nodata becomes NaN, the array is loaded (no dask), CRS, extent and resolution are filled, band selection, missing file or band and sub-datasets raise `PortError`, missing rioxarray raises `PortError` (monkeypatch the import).
- `locations_reader`: points only, empty file, layer selection, missing file or layer raises `PortError`.
- `writer_files`: CSV column order, layers, an attribute-only layer reads back with geometry type `None`, an empty geometry layer keeps its type, writing again leaves no stale layers, an unwritable target raises `PortError`, a missing table raises `ContractViolation` without writing, `write_artifacts` never writes the manifest.

**entrypoints and main**

- `config_file`: defaults, overrides, file and mapping, empty file, unknown top-level key, unknown and fixed parameters, wrong types (a float for an int, a bool for an int, text for a number), range, invariant of `RunParameters`, an unknown interpolation method, `None` only where the default is `None`.
- `cli`: every exit code (below), `-v` before and after the command, usage errors, `--dem-meta KEY=VALUE`, `--references-layer` without `--references`, `format_summary`.
- `main.main(argv, spec=...)`: success with both profiles, sites only, `contract` to stdout and to a file.
- `notebook`: `ray_metrics` columns, `steep_segments_geodataframe` equals the table of the product, `plot_polar` with and without an axis (backend Agg), the rose helper after it has moved here.

Exit codes: 0 success, 1 inputs or configuration (`InputRequirementError`, `ConfigurationError`, `CheckAborted`), 2 usage, 3 `PortError`, 4 `ContractViolation`, 70 unexpected.

## 9. Behaviours the tests must pin

- Transferability is 0 if the distance or a limit is NaN (it used to be 2).
- Rounding of A and B happens before the comparison with the distance and changes the classification.
- `nan_policy` is fixed to `mask`. `trix.decimals` is fixed. Neither can be configured; locked parameters that can be set (`n_angles`, `R_km`, `slope_critical`) produce `locked_parameter_changed` when changed.
- Findings: `nan_count` per ray by fraction (`max_fraction` of the definition), `rix_nan` once per location, `centre_elevation` per deviating ray plus once per location for a missing elevation, `n_angle` and the input rules with the severities of the definition.
- Distances are Euclidean in the x/y plane. The TRIX layer is a table without geometry and is called `trix_table`. `locations_*` tables contain the identifier and the geometry only.
- Findings in the manifest: counts always, the list capped at 100 per check.
- The manifest is written last, and not at all if the contract check fails. Data files may remain.
- Results stay in memory after `run`; `publish` is separate.

## 10. Environment and commands

Development dependencies: pytest, rasterio and rioxarray (GeoTIFF fixtures), matplotlib with the Agg backend, plus the tools of `pyproject_tools.toml`.

```
pytest                      # everything
pytest -m "not contract"    # quick loop
pytest -m contract          # before every merge
UPDATE_SNAPSHOTS=1 pytest tests/contract/test_contract_snapshot.py   # deliberately, then review the diff
ruff check . && ruff format --check . && mypy && lint-imports
```

## 11. Things that may still change

- `requires_input` of `rix_table` and `geopackage` in the definition. It decides what a run without references writes.
- `ruggedness_roses` leaves `ResultSummary`; the rose becomes a helper in `entrypoints/notebook.py`.
- `elevation_std` leaves `rix_table`, and `RadialRuggedness.z` becomes a single elevation.
- The final home of `RunParameters` and `SampleParameters`, and the removal of `Keys` and `definitions/interface.py`.
- The version becomes 2.0.0; the snapshot of 1.1 is not needed, the first snapshot is the one of 2.0.0.

## 12. Order of work and definition of done

1. Infrastructure: `pytest.ini`, `conftest.py`, `doubles.py`; run the skeletons of section 7.
2. Domain unit tests (`checks`, `trix`, RIX on planar DEMs).
3. Pipelines unit tests (`specification`, `findings`, `inputs`, `record`, `tables`, `manifest`, `contract`, `contract_check`, `requirements`).
4. Adapters (integration with real temporary files).
5. The use case with the in-memory writer (flows of section 8).
6. Further contract tests (section 7.8).
7. End to end: `main.main(argv)` with real files and every exit code.
8. Regression: run the product on a small dataset with version 1.1 and compare. Intentional differences, see the changelog of 2.0.0: NaN transferability 0, distances in 2D, `trix_table` layer, removed `elevation_std`, restructured manifest. Everything else must agree numerically (RIX, elevation, TRIX, A, B, distances, transferability).

Definition of done: all tests green; every contract test fails when its defect is introduced (mutation probe); coverage of the computations and the pipelines is high (aim at 90 %), adapters 80 %; ruff, mypy and import-linter pass.

## 13. Pitfalls we met

- `logging.basicConfig` does nothing if the root logger already has handlers. In tests of `main()` use `caplog` and clear the root handlers.
- Importing rioxarray registers the `rio` accessor globally, so `hasattr(da, "rio")` is always true afterwards. A DEM without CRS has `crs = None` but still an extent and a resolution.
- An empty GeoPackage layer reads back as geometry type "Unknown" unless the type is passed when writing.
- Attribute-only layers are written with `pyogrio.write_dataframe` from a plain DataFrame; they read back with geometry type `None`.
- Numpy integers must not reach YAML: location ids and counts are converted by the manifest builder.
- `ConfigurationError`, `InputRequirementError` and `CheckAborted` are also `ValueError`s.
- Use a fake clock; use `n_angles=72` when a test is not about `locked_parameter_changed`.
- The skeletons were verified against fakes for geometry and profiles. Run them first against the real computations.
