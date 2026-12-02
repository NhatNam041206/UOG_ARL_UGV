# Review 01: demo
Status: APPROVED
Verified by Claude: pages /models, /image, /leaderboard open in Chrome with the YOLO11n model as default, no console errors; my own POST /api/infer/image with a black gram val image (not one of AGY's) returned HTTP 200, 8 leaves, backend onnxruntime-cpu, ~4 s round trip; ruff clean and tests/web/test_cpu_onnx_provider.py passed. Not re-run by me: the 14-minute CPU evaluation/export (numbers taken from the registry), /video and /live flows, full pytest (memory pressure during training).
Note: the running server uses the demo worktree code; keep D:\GW_UNIVERSITY\ARL\UGV\leafbot-vision-demo until the server is restarted from main.
