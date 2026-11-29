# Benchmark: `run.py --det-model best.pt`

- Nguồn: `../video1.mp4` từ frame 3400; device `mps` (arm64 macOS-27.0-arm64-arm-64bit); ffmpeg H.264: không (bỏ qua bước encode)
- Import thư viện: 2.82 s; nạp model (init): 1.25 s; lần chạy đầu (1 s video): 3.345 s (warm-up GPU ~1.12 s)

| Video | Frame | Xử lý (warm) | x realtime | FPS | Analyse | Tổng hợp/nối | Render | 1 lần `run.py` (import+init+xử lý) |
|---|---|---|---|---|---|---|---|---|
| 1 s | 25 | 2.2 s | 2.22 | 11.26 | 2.108 s | 0.005 s | 0.134 s | ~7.4 s |
| 5 s | 125 | 12.4 s | 2.48 | 10.08 | 11.781 s | 0.012 s | 0.622 s | ~17.6 s |
| 10 s | 250 | 23.0 s | 2.3 | 10.86 | 21.949 s | 0.017 s | 1.295 s | ~28.2 s |

Thời gian theo nhóm bước (giây, lần chạy trung vị):

| Bước | 1 s | 5 s | 10 s |
|---|---|---|---|
| detect+track | 1.36 | 6.34 | 12.77 |
| legibility | 0.37 | 4.15 | 6.48 |
| pose | 0.06 | 0.06 | 0.07 |
| PARSeq | 0.08 | 0.82 | 1.84 |
| team | 0.02 | 0.09 | 0.17 |
| decode | 0.03 | 0.14 | 0.28 |
| render + encode | 0.13 | 0.62 | 1.29 |
