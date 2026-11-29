# Benchmark: `run.py --det-model best.pt --minimap`

- Nguồn: `../video1.mp4` từ frame 3400; device `mps` (arm64 macOS-27.0-arm64-arm-64bit); ffmpeg H.264: không (bỏ qua bước encode)
- Import thư viện: 3.05 s; nạp model (init): 4.44 s; lần chạy đầu (1 s video): 8.762 s (warm-up GPU ~2.22 s)

| Video | Frame | Xử lý (warm) | x realtime | FPS | Analyse | Tổng hợp/nối | Render | 1 lần `run.py` (import+init+xử lý) |
|---|---|---|---|---|---|---|---|---|
| 1 s | 25 | 6.5 s | 6.54 | 3.82 | 6.494 s | 0.008 s | 0.171 s | ~16.3 s |
| 5 s | 125 | 34.0 s | 6.8 | 3.68 | 33.422 s | 0.03 s | 0.678 s | ~43.7 s |
| 10 s | 250 | 63.8 s | 6.38 | 3.92 | 62.814 s | 0.215 s | 1.391 s | ~73.5 s |

Thời gian theo nhóm bước (giây, lần chạy trung vị):

| Bước | 1 s | 5 s | 10 s |
|---|---|---|---|
| detect+track | 1.43 | 6.84 | 13.04 |
| pitch calib (minimap) | 4.25 | 20.39 | 39.84 |
| shot detect | 0.03 | 0.12 | 0.24 |
| legibility | 0.40 | 4.42 | 6.72 |
| pose | 0.11 | 0.13 | 0.12 |
| PARSeq | 0.13 | 1.01 | 1.99 |
| team | 0.03 | 0.10 | 0.17 |
| decode | 0.04 | 0.17 | 0.31 |
| fill H + smooth + link | 0.00 | 0.01 | 0.19 |
| render + encode | 0.17 | 0.68 | 1.39 |
