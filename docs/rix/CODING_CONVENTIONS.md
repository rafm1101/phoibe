---
type: Conventions
id: "CONV-000"
title: "Coding conventions: T-RIX assessment"
status: active
date: 2026-12-23
revision: 1
---

# Coding conventions

How code and tests of `phoibe.geography.complexity.rix` are written. What the architecture is lies in `ARCHITECTURE.md`, what is decided in `docs/adr/`. Add a rule here when a mistake has cost time twice; the Learnings in section 5 say why a rule exists.

## 1. Tooling

- Python 3.13. Formatting is done by pre-commit; this document does not repeat it.
- `ruff check` (rules E, F, I, W, line length 120), `mypy`, `lint-imports` and the tests pass before a merge.
- Development dependencies are in the group `dev` of `pyproject.toml`.

## 2. Code

- Absolute imports only. No circular imports, none inside functions to hide one (optional dependencies excepted).
- The direction of dependencies between layers is fixed in ADR 0001 and enforced by import-linter.
- Names of tables, columns, files, layers, severities and fixed parameters come from the product specification and nowhere else.
- `FieldSampler` and `ResultWriter` are the only protocols.
- Docstrings in numpy style. A docstring states what the code cannot show: units, assumptions, what is returned.
- Data anomalies are findings with a severity from the specification, not exceptions. Deliberate errors derive from `PipelineError`.
- No factory, builder or abstraction without a second user.

## 3. Tests

### 3.1 Layout

Tests live in `tests/` by type and mirror the package below it:

```
tests/{unit_tests,integration_tests,contract_tests,e2e_tests,regression_tests}/geography/complexity/rix/...
```

| Type | Covers | Allowed |
| :--- | :--- | :--- |
| unit | one module: pure functions and value objects | no I/O; doubles for ports only |
| integration | the use case with an in-memory writer; adapters with `tmp_path` | real temporary files |
| contract | specification, code, written files and manifest agree; port suite | real writer |
| e2e | `main.main(argv)` with real files and every exit code | |
| regression | tables equal fixed reference values | stored reference files |

Work through one type at a time. File names may repeat across types.

### 3.2 Style

- Plain functions, no test classes. Absolute imports. No type hints.
- Name: `test_<function>_returns_<what>` and `test_<function>_raises_given_<what>`.
- One behaviour per test. Assert on observable results (tables, manifest, files, exit codes), not on calls.
- Docstrings only when the test needs an explanation. Expected values are computed by hand or by an independent route, never with the code under test.
- Coverage by relevance. A test that only checks Python or a library is not written.
- Deterministic: no network, no sleeps, an injected clock, `tmp_path`.

### 3.3 Fixtures and doubles

- Shared fixtures are in `tests/conftest.py`: `spec`, `make_spec(edit)`, `clock`, planar DEMs, `make_field`, `make_locations`, `make_analyzer`, `make_writer` and the `InMemoryWriter` double. Module-specific ones are in the nearest `conftest.py`.
- Doubles only for ports and for the clock. A double does not check the real implementation; the port suite does.
- Helpers used by several test modules go into a `conftest.py`. Test modules do not import each other (`--import-mode=importlib`).

### 3.4 The `rio` mark

Importing `rioxarray` registers the `.rio` accessor for the whole process. Tests that need it carry the mark `rio` and import `rioxarray` inside the fixture, never at module level. Run both:

```
pytest -m "not rio"
pytest -m rio
```

### 3.5 Contract tests and snapshots

Contract tests fail when the product changes without its definition, manifest keys, snapshot or version. The snapshot of a version is committed. Renew it deliberately and review the diff:

```
UPDATE_SNAPSHOTS=1 pytest tests/contract_tests/.../test_contract_snapshot.py
```

### 3.6 Defects found by tests

Production code is not changed to make a test pass. A defect is reported with a minimal reproduction and a proposed diff. Until the fix is in, the test is `xfail(strict=True, raises=...)`; the marker is removed together with the fix.

### 3.7 Regression

The reference tables come from a synthetic dataset and an oracle that does not import the package (`regression_tests/.../reference/make_reference.py`). Intentional differences from version 1.1 are listed in the changelog of 2.0.0; everything else agrees numerically.

## 4. Definition of done

- All tests are green in both runs (`-m "not rio"`, `-m rio`); ruff, mypy and import-linter pass.
- Coverage: computations and pipelines high (aim at 90 % or more), adapters 80 % or more.
- A new test is shown to fail when its defect is built in (mutation probe).
- A change of the contract bumps the version, renews the snapshot and enters the changelog.

## 5. Learnings

- **A strict `xfail` hides an outdated test.** A test whose assumption no longer holds does not turn green, it stays "expected to fail" forever. Delete test and marker with the fix, and cite tests in plans by requirement ID, not by path.
- **Mutation probe after each module.** It found tests that would have stayed green with the defect (a string equals a `CRS`; a flag without a check). Keep the script in the repository.
- **The regression oracle is independent.** An oracle that reuses the code only repeats its mistakes.
- **Real GeoTIFFs have descending y.** Test samplers with ascending and descending axes.
- **Write-then-read-back is a test target.** An empty GeoPackage layer reads back as geometry type "Unknown" unless the type is passed. Attribute-only layers read back as `None`. `pyogrio` warns `'crs' was not provided` when writing them.
- **YAML does not take numpy types.** Location ids and counts are converted by the manifest builder.
- **`logging.basicConfig` does nothing under pytest** if the root logger has handlers. Test log output with `caplog`.
- **Documents with a "today" table age first.** Keep them in plans, not in the architecture.
- **Use `n_angles=72`** in tests that are not about `locked_parameter_changed`.
