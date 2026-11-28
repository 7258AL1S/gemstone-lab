# Gemstone result warnings implementation plan

> Use TDD and fresh verification. This directory is not a Git checkout; no branch or commit operations.

**Goal:** All valid images retain the real GPU ResNeXt Top-5; separate, evidence-backed checks only add a result warning.

**Architecture:** Independent frozen MobileNetV3 encoder + fitted logistic head before one existing ResNeXt forward; ResNeXt avgpool provides optional known-class similarity without a second ResNeXt pass. Evidence and per-photo results stay outside deployable assets. Optional additive API field and accessible result banner.

**Tech Stack:** Paddle GPU, NumPy, Pillow, FastAPI, React, Playwright.

- [x] Add failing tests for binary, scope, uncertainty and unavailable results, each requiring exactly one classifier invocation and unchanged results; extend browser coverage.
- [x] Acquire new licensed negative examples with metadata and deterministic grouped partitions (no previous audit image or historical eval enters fitting). Visually review assets, preserve exact hashes and exclusions. Acquire fixed pretrained encoder from Paddle’s registered source and verify its digest.
- [x] Fit only a lightweight logistic head on frozen encoder features. Use existing training gems only; log threshold selection, fixed-partition metrics, and hold the previous audit for regression. Export a pickle-free head and, if justified, a frozen known-reference bank. Do not misrepresent range uncertainty as a verified unknown identity.
- [x] Wire warning states via an injectable checks service and preserve error paths and legacy schema. Enable reliable checks only with validated artifacts and retain classification if an optional check fails. Render warning above candidates with model-score language.
- [x] Run Python unit/integration tests, frontend unit/build/browser checks, reproduce selected photos on real GPU, verify unchanged ResNeXt hash, and document activation/reload state and limits.

**Verified outcome:** Strong warning is disabled by the external genuine-gem gate; generic uncertainty and qualified scope reminders are active. The GPU LAN service was reloaded. See the run report in the matching research artifact directory.
