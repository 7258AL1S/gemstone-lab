# Gemstone Lab Web Demo

**Goal:** Serve real classifications from the frozen 25-class ResNeXt checkpoint in a local Windows inference-first UI.
**Architecture:** FastAPI calls the existing classifier on one dedicated worker, with a verified GPU default and explicit CPU option. React/Vite proxies same-origin API requests. Copy a curated, attributed set of real examples without altering the original dataset.
**Tech Stack:** Python 3.12, existing PaddlePaddle 3.0, FastAPI, Pillow, React, TypeScript, Vite.

1. Baseline: verify checkpoint SHA-256, CPU CLI, CUDA runtime, package labels and source examples. Keep model architecture, preprocessing, class order and weights unchanged.
2. Backend: add contract tests first; extend only the device argument in the inference entry point. Serve health, metadata, classes, allowlisted examples and bounded, validated multipart predictions. Warm up once, serialize work per process, bind to loopback.
3. Frontend: implement compact responsive recognition workspace, real file/example selection, explicit prediction, score bars, elapsed time and friendly errors. No mock predictions; keep the initial state empty.
4. Verify: compare HTTP output to GPU CLI and CPU baseline, test invalid inputs and upload limits, exercise desktop/mobile browser flows and build. Document dependencies, quickstart and limitations.
