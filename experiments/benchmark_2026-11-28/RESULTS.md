# Tốc độ pipeline: có minimap vs không minimap — 2026-11-28

Đo bằng `tools/benchmark.py` trên `video1.mp4` (1280x720, 25 fps) từ frame 3400 (đoạn đang đá), máy Mac arm64, device
`mps`, không có ffmpeg (bỏ bước encode H.264). Mỗi độ dài chạy 2 lần sau warm-up, lấy trung vị.
Cấu hình chung: `best.pt`, dedup 0.7, torso hybrid, legibility 0.5, stride 2, imgsz 1280, ByteTrack; `--ball` tắt.
Chi tiết từng cấu hình: `jersey/RESULTS.md`, `minimap/RESULTS.md` (+ `results.json`).

## Thời gian xử lý

"Đã nạp sẵn" = pipeline đã nạp model (vd. chạy như service, hoặc video thứ 2 trở đi trong 1 lần chạy).
"1 lần `run.py`" = import thư viện + nạp model + warm-up GPU + xử lý.

| Video | Không minimap: đã nạp sẵn | Không minimap: 1 lần `run.py` | Có minimap: đã nạp sẵn | Có minimap: 1 lần `run.py` |
|---|---|---|---|---|
| 1 s (25 frame) | 2.2 s | ~7.4 s | 6.5 s | ~16.3 s |
| 5 s (125 frame) | 12.4 s | ~17.6 s | 34.0 s | ~43.7 s |
| 10 s (250 frame) | 23.0 s | ~28.2 s | 63.8 s | ~73.5 s |
| Tốc độ | ~10–11 fps, chậm ~2.3x thời gian thực | | ~3.7–3.9 fps, chậm ~6.5x thời gian thực | |

Chi phí cố định mỗi lần chạy `run.py`: không minimap ~5 s (import 2.8 s + nạp model 1.3 s + warm-up 1.1 s);
có minimap ~9.7 s (import 3.1 s + nạp model 4.4 s + warm-up 2.2 s).

## Thời gian theo bước (10 s video, giây)

| Bước | Không minimap | Có minimap |
|---|---|---|
| Pitch calib (PnLCalib, minimap) | — | **39.8 (62%)** |
| Detect + track (YOLO 1280 + ByteTrack) | **12.8 (56%)** | 13.0 |
| Legibility (ResNet34) | 6.5 | 6.7 |
| PARSeq | 1.8 | 2.0 |
| Render | 1.3 | 1.4 |
| Decode, chia đội, pose, shot detect, nối định danh | ~0.8 | ~1.0 |

## Ghi chú
- Không minimap: detect+track chiếm hơn nửa, legibility đứng thứ hai (số crop cầu thủ mỗi frame quyết định).
- Có minimap: PnLCalib chiếm ~62% — tăng `--pitch-every` (mặc định 5) hoặc imgsz nhỏ hơn là chỗ tăng tốc lớn nhất.
- Thời gian tỉ lệ gần tuyến tính theo độ dài video; số liệu khác theo nội dung (nhiều cầu thủ to -> legibility nhiều hơn).
- Trên Kaggle GPU (CUDA) số liệu sẽ khác; chạy lại `tools/benchmark.py` trên đó để so. Kaggle có ffmpeg -> thêm bước
  encode H.264 (~vài trăm ms mỗi 10 s video).
