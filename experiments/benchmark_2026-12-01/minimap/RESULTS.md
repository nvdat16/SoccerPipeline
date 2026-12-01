# Benchmark: `run.py --det-model best.pt --minimap`

- Nguồn: `../video1.mp4` từ frame 3400; device `mps` (arm64 macOS-27.0-arm64-arm-64bit); ffmpeg H.264: không (bỏ qua bước encode)
- Import thư viện: 3.96 s; nạp model (init): 4.77 s; lần chạy đầu (1 s video): 8.827 s (warm-up GPU ~1.99 s)

| Video | Frame | Xử lý (warm) | x realtime | FPS | Analyse | Tổng hợp/nối | Render | 1 lần `run.py` (import+init+xử lý) |
|---|---|---|---|---|---|---|---|---|
| 1 s | 25 | 6.8 s | 6.84 | 3.66 | 6.702 s | 0.006 s | 0.161 s | ~17.6 s |
| 2 s | 50 | 13.8 s | 6.89 | 3.63 | 13.699 s | 0.007 s | 0.3 s | ~24.5 s |
| 5 s | 125 | 36.5 s | 7.3 | 3.42 | 36.232 s | 0.105 s | 0.754 s | ~47.2 s |
| 10 s | 250 | 65.1 s | 6.51 | 3.84 | 63.939 s | 0.134 s | 1.448 s | ~75.8 s |

Thời gian theo nhóm bước (giây, lần chạy trung vị):

| Bước | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| detect+track | 1.51 | 3.18 | 7.87 | 13.23 |
| pitch calib (minimap) | 4.31 | 8.15 | 20.85 | 40.61 |
| shot detect | 0.02 | 0.05 | 0.13 | 0.23 |
| legibility | 0.44 | 1.47 | 4.97 | 6.89 |
| pose | 0.11 | 0.12 | 0.62 | 0.13 |
| PARSeq | 0.15 | 0.50 | 1.21 | 2.02 |
| team | 0.02 | 0.04 | 0.14 | 0.18 |
| decode | 0.04 | 0.07 | 0.20 | 0.31 |
| fill H + smooth + link | 0.01 | 0.01 | 0.02 | 0.01 |
| render + encode | 0.16 | 0.30 | 0.75 | 1.45 |
