# Project Status — Comix ImgEdit

**Current phase:** Phase 0 (Bootstrap)
**Next tag:** `v0.1.0` (Phase 1 MVP)

## Done
- Initialized local Git repo on `main`.
- Added `.gitignore` (excludes `.venv/`, `dist/`, `build/`, `test-image/`).
- Added `pyproject.toml`, frozen `src/comix_imgedit/contracts.py`, `docs/schema/manifest.v1.schema.json`, and `src/comix_imgedit/testing/fakes.py`.
- Added boundary test (`core/`, `io/`, `contracts.py` must not import Qt) and contract tests.
- Documented architectural decisions (`docs/DECISIONS.md`).

## Next
- Complete `gh` CLI install + `gh auth login` + create public `Raj-codes/comix-imgedit`.
- Launch Phase 1 swarm (`engine`, `io`, `ui`, `qa`) in parallel `share` workspaces.

## Known Issues
- Krita not detected on PATH or standard install locations at bootstrap; AT-16 auto-skips if absent.

## Benchmarks
*(Measured in Phase 1 / Phase 3 via `scripts/bench.py`.)*

## Manual Smoke Tests
*(Pending Phase 1 exit gate.)*
