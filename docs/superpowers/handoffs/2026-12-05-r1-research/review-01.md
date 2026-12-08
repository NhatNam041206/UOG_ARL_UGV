# Review 01: R1 research

Status: CHANGES_REQUIRED (fix round 1 of 3). The content and the recommended stack are accepted; the issues are about traceability only.

Checked by Claude: direct links spot-checked (ixrbhii/coffee-disease-convnext, MaryPazRB/Paper_CLR_CV, esgario/lara2018, facebookresearch/sam2, JMuBEN on Mendeley, Project-AgML arabica set) all resolve. CPU identification matches the machine.

- RV01-001 MAJOR: 83 citations are `vertexaisearch.cloud.google.com/grounding-api-redirect/...` links. They are opaque, expire, and one already returns HTTP 403. Replace every one with the final destination URL (follow the redirect, e.g. with Python urllib and the final `geturl()`); if a redirect no longer resolves, find the original source by a new search or mark the claim `unverified` and remove the figure. After the fix: zero `vertexaisearch` strings in the file (paste the grep count).
- RV01-002 MINOR: the S2 comparison quotes Ultralytics training-time mAP (0.8545 / 0.8534 / 0.8441). Use the evaluator numbers from runs/eval (val, 503 images): YOLO26n 640 0.8095, 512 0.8141, 416 0.8102; YOLO11n 640 0.8158, 512 0.8066, 416 0.8037; YOLOv8n 640 0.8190 (mAP@0.5), and say they are single-seed.
- RV01-003 MINOR: the local ONNX CPU latency (89-128 ms) came from the web demo while GPU training was running and includes 12-16 MP inputs; label it as such ("measured under load, not a benchmark") so it is not read as the baseline.

Write fix-01.md in this folder, then send the callback with round=fix-01.
