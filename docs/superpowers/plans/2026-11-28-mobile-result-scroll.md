# Mobile recognition result scroll

**Goal:** On the existing mobile breakpoint, animate to the result panel when a submitted recognition finishes, whether the result is a prediction or an error. Desktop remains unchanged.

- [x] Add browser regression coverage for real success and a failed request at both motion preference settings; record intermediate scroll positions, verify the destination, and check desktop behavior.
- [x] Separate upload validation/preview messages from recognition errors; on mobile present only recognition errors in the result panel. Keep all desktop feedback in its original place.
- [x] Use a short eased scroll driven by animation frames after the outcome has rendered. Do not change unrelated reduced-motion rules. Cancel animations on new state or when the user takes control.
- [x] Build production assets, run the frontend tests, and check that the already-running LAN server serves the new build.
