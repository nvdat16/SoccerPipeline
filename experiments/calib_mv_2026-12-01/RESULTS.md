# PnLCalib: weights SV (single-view) vs MV (multi-view) — 2026-12-01

## Cách đo
`tools/calib_compare.py`: lấy 1 frame mỗi 30 frame (1 s) trên `clips/v2_m05-08.mp4` (180 frame, lối chơi bình thường)
và `clips/v2_m10-15.mp4` (300 frame, VAR + phạt đền). Mỗi frame chạy `PitchCalibrator.measure` với từng bộ weights,
dùng cùng các bước lọc: reprojection ≤ 8 px, lật gương, kiểm tra hợp lý.
Weights: `SV_kp`/`SV_lines` và `MV_kp`/`MV_lines`, release v1.0.0 của mguti97/PnLCalib, cùng kiến trúc HRNet-w48.
Kết quả từng frame ở `results.csv`. Ảnh vạch sân chiếu ngược (đỏ = SV, xanh = MV) cho các frame chỉ 1 bộ có H
ở `sheets/`.

## Kết quả

| Clip | Frame mẫu | SV có H | MV có H | Cả 2 | Chỉ SV | Chỉ MV | Lệch khi cả 2 có H (trung vị) |
|---|---|---|---|---|---|---|---|
| phút 5–8 | 180 | 106 | 112 | 106 | 0 | 6 | 0.24 m |
| phút 10–15 | 300 | 59 | 72 | 59 | 0 | 13 | 0.25 m |
| **Tổng** | 480 | 165 (34%) | **184 (38%)** | 165 | 0 | 19 | — |

- Ở mọi frame SV có H thì MV cũng có H, và hai kết quả trùng nhau (lệch dưới 5 m: 0 frame). Trên camera chính,
  MV và SV cho kết quả như nhau.
- 19 frame chỉ MV có H, kiểm tra bằng vạch chiếu ngược (`mv_only_check.jpg`, `mv_only_check2.jpg`, `mv_only_m0508.jpg`):
  - **13 frame lúc chuẩn bị đá phạt đền** (phút 10–15, f4440–4800, góc sau khung thành và góc trên cao): **đúng**.
    Vạch 5.5 m, vạch 16.5 m và cung phạt đền khớp vạch thật, có chỗ lệch khoảng 20 px.
  - **6 frame camera thấp cạnh khung thành lúc phạt góc** (phút 5–8, f390–630): ít nhất 3 frame **sai rõ**
    (f570, f600, f630: vẽ ra vạch không có thật, vạch 16.5 m bị lệch). 3 frame còn lại không kiểm chứng được.
- Lỗi reprojection không tách được frame đúng và frame sai: frame sai có lỗi 1.3–2.1 px, frame đúng 1.7–3.8 px.
  Đây cùng kiểu lỗi đã gặp với model Roboflow: các điểm mốc sai nhưng nhất quán với nhau.

## Quyết định
`config.PNL_KP_FILE` / `PNL_LINE_FILE` chuyển sang MV. MV không mất frame nào so với SV, cho kết quả như SV trên
camera chính, và thêm được góc sau khung thành. Rủi ro là camera thấp cạnh khung thành: MV trả về H sai thay vì không
trả về gì, nên cầu thủ trong các shot đó bị đặt sai chỗ trên minimap.

## Hướng tiếp theo
- Lọc camera thấp: PnLCalib ước lượng cả tham số camera. Bỏ H khi camera thấp hơn khoảng 6 m có thể chặn được các
  frame sai. Cần kiểm tra trên các frame trong `sheets/`.
- Chạy lại pipeline với MV trên `v2_m10-15` để xem độ phủ thực tế (có optical flow nối giữa các lần đo), thay vì chỉ
  1 frame mỗi giây.
