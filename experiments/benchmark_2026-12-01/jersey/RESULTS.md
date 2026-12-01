# Benchmark: `run.py --det-model best.pt`

- Nguồn: `../video1.mp4` từ frame 3400; device `mps` (arm64 macOS-27.0-arm64-arm-64bit); ffmpeg H.264: không (bỏ qua bước encode)
- Import thư viện: 2.42 s; nạp model (init): 1.2 s; lần chạy đầu (1 s video): 3.341 s (warm-up GPU ~1.15 s)

| Video | Frame | Xử lý (warm) | x realtime | FPS | Analyse | Tổng hợp/nối | Render | 1 lần `run.py` (import+init+xử lý) |
|---|---|---|---|---|---|---|---|---|
| 1 s | 25 | 2.2 s | 2.19 | 11.42 | 2.099 s | 0.004 s | 0.164 s | ~7.0 s |
| 2 s | 50 | 4.8 s | 2.4 | 10.43 | 4.682 s | 0.006 s | 0.255 s | ~9.6 s |
| 5 s | 125 | 12.8 s | 2.56 | 9.77 | 12.626 s | 0.017 s | 0.66 s | ~17.6 s |
| 10 s | 250 | 24.2 s | 2.42 | 10.34 | 23.041 s | 0.034 s | 1.293 s | ~29.0 s |

Thời gian theo nhóm bước (giây, lần chạy trung vị):

| Bước | 1 s | 2 s | 5 s | 10 s |
|---|---|---|---|---|
| detect+track | 1.46 | 2.73 | 6.81 | 13.39 |
| legibility | 0.37 | 1.29 | 4.32 | 6.75 |
| pose | 0.06 | 0.14 | 0.07 | 0.07 |
| PARSeq | 0.09 | 0.33 | 0.97 | 1.98 |
| team | 0.02 | 0.04 | 0.10 | 0.19 |
| decode | 0.03 | 0.06 | 0.15 | 0.30 |
| render + encode | 0.16 | 0.26 | 0.66 | 1.29 |
