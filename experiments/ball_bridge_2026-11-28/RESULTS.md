# Nối định danh qua cắt cảnh bằng người giữ bóng — 2026-11-28

## Ý tưởng
Cầu thủ giữ bóng ngay trước và ngay sau khi camera cắt cảnh thường là cùng một người. Nối 2 track đó
thì số áo đọc được ở close-up (không có phép chiếu, IdentityLinker không nối được) sẽ gắn sang cầu thủ trên minimap.

## Cài đặt
- `pipeline/ball.py`: detector bóng riêng (`yolo26s-soccer.pt`, class `ball`, conf 0.25, imgsz 1280, 1 bóng/frame);
  người giữ bóng = chân (đáy-giữa bbox) gần bóng nhất, khoảng cách / chiều cao box <= `BALL_HOLD_R`, người thứ 2 phải
  xa hơn >= `BALL_HOLD_MARGIN`; cặp nối = người giữ bóng đa số trong `BALL_WINDOW_S` cuối shot s và đầu shot s+1,
  cùng đội, cùng vai trò.
- `IdentityLinker.run(..., bridges=)`: áp dụng trước bước ghép theo chuyển động, vẫn qua luật khác số áo + cannot-link.
- `run.py --ball` (cần `--minimap --link`), `tools/relink.py --ball` (chạy lại offline từ `ball.csv`).
- Detector cầu thủ: `best.pt`, torso hybrid, dedup 0.7.

## Dữ liệu
`video1.mp4` frame 3400–6399 (3000 frame, 25 fps), `--minimap` (PnLCalib). Chạy 3.4 fps; detect bóng thêm ~48 ms/frame.

## Kết quả

| Cấu hình | Cặp nối bóng | Minimap: chấm có số áo |
|---|---|---|
| Không bóng | — | 38.5% (24 356 chấm) |
| Ngưỡng chuẩn (R 0.5, cửa sổ 1 s, ≥3 frame, share 0.6) | 0 | 38.5% |
| Nới (R 1.0, 2 s, ≥2 frame, share 0.5) | 2 | 38.5% |
| Rất nới (R 1.5, 3 s, ≥1 frame, margin 0.05, shot ≥0.2 s) | 8 | **37.5%** |

Bóng detect được ở 1201/3000 frame; xác định được người giữ bóng ở 439 frame (ngưỡng chuẩn).

8 cặp ở ngưỡng rất nới (`bridges_loose_0.jpg`, `ball_links_loose.json`), kiểm tra bằng mắt:
- 3 cặp vô nghĩa: detector coi logo Premier League (hiệu ứng chuyển cảnh replay) là cầu thủ; "bóng" = logo CLB trên ngực áo.
- 2 cặp SAI: Casemiro <-> trợ lý trọng tài (trọng tài bị gán "A28").
- 2 cặp đúng nhưng do may: cắt cảnh giả bên trong cùng 1 close-up Casemiro, "bóng" là logo CLB.
- 1 cặp không xác định được.

## Vì sao không chạy được (22 cắt cảnh, `cuts_*.jpg`)
- ~8 là chuyển cảnh logo Premier League / hoà tan (vào/ra replay), không phải đổi góc máy.
- Close-up xuất hiện khi bóng đã chết: phạm lỗi (Fernandes nằm sân), ăn mừng bàn thắng, cầu thủ phản ứng -> không ai giữ bóng.
- Cắt sang ghế HLV, trọng tài biên, khán giả.
- Chỉ 1/22 đúng mẫu "cảnh rộng có người dẫn bóng -> cảnh trung bình cùng người dẫn bóng" (shot 17->18), và ở đó
  bóng không detect được sau khi cắt.
- Detector bóng báo nhầm logo CLB ở close-up; best.pt detect logo PL và trọng tài biên như cầu thủ.

## Kết luận
`BALL = False` mặc định; giữ code để thử trên footage khác (vd. camera chiến thuật/live không có replay).

## Phát hiện phụ (đáng làm tiếp)
- ShotDetector cắt nhầm bên trong 1 close-up (shot 12->13->14, Casemiro) và tạo shot 10 frame ở mỗi hiệu ứng logo PL
  -> track bị reset vô ích. Nối track qua "cắt giả" bằng độ chồng box (IoU) trước/sau, hoặc bỏ qua cắt khi box không đổi.
- Detector nhầm logo PL (chuyển cảnh) là cầu thủ -> có thể bỏ các frame chuyển cảnh (frame gần trắng toàn phần).
