# Giữ số áo qua cắt cảnh (hướng A) — 2026-11-30

## Bài toán
Ở cảnh xa cầu thủ quá nhỏ để đọc số, nên số đã đọc được phải gắn liên tục cho cầu thủ đó khi camera đổi góc.
Hướng A xét trường hợp: shot rộng → (close-up / replay) → shot rộng. Cầu thủ ở cuối shot trước được ghép với cầu thủ ở
đầu shot sau theo **vị trí trên sân** (mét). Hướng này cần calibration nhưng không cần vẽ minimap: tọa độ ảnh trước và
sau khi cắt không so được với nhau.

## Cài đặt
- `pipeline/identity.py`, `XCUT` (mặc định tắt; `run.py --xcut`, `tools/relink.py --set XCUT=true`).
  - Cặp ứng viên: đoạn kết thúc trong 1 s cuối shot rộng S1 và đoạn bắt đầu trong 1 s đầu shot rộng kế tiếp S2,
    khoảng trống ≤ 30 s. Vị trí là trung vị 10 điểm cuối / đầu, không ngoại suy vận tốc (bóng chết).
  - Ước lượng **một độ dời chung T** cho mỗi lần cắt: bỏ phiếu theo số cặp khớp trong 2 m. Lý do: hai góc máy cho
    tọa độ lệch nhau, và cả đội có thể cùng dịch.
  - Chi phí = |A + T − B| / r, với r = 3 m + 0.2 m/s × khoảng trống (tối đa 8 m). Phải cùng đội, không được khác số áo.
    Ghép Hungarian (dùng `_solve_global`), bỏ cặp mập mờ (< 0.3). Sau đó vẫn qua cannot-link và luật số áo mâu thuẫn.
- `tools/replay_flags.py`: replay = mất bảng tỉ số. `relink.py --replays` bỏ các shot nằm trong replay: replay góc
  rộng có calibration nhưng là thời điểm khác.
- `tools/xcut_review.py`: ảnh kiểm tra từng lần nối (frame và crop của A và B).
- `pipeline/pitch.py` `_orient` (`PITCH_MIRROR="flip"`): phát hiện homography bị lật gương (định thức âm) và lật lại
  x → 105 − x.

## Dữ liệu
1. `video1.mp4`, clip 3000 frame từ frame 3400 (`outputs/clip3000_hybrid`), best.pt + hybrid + minimap.
2. `1_720p.mp4` (Brazil – Na Uy, broadcast nguyên trận, 30 fps), phút 10–15 = `clips/v2_m10-15.mp4` (9000 frame).
   Chạy `run.py --det-model best.pt --minimap` → `outputs/v2_m10-15/v2_m10-15`, 4.3 fps.

## Phát hiện 1: video1 là highlight, không dùng được cho hướng A
Đồng hồ trên bảng tỉ số nhảy ở cắt cảnh (`video1_clock_jumps.jpg`, `video1_transitions.jpg`):

| Chuyển shot rộng | Khoảng trống trong clip | Đồng hồ trận đấu | Loại |
|---|---|---|---|
| 2 → 6 | 3.4 s | 25:44 → 25:47 | liên tục |
| 6 → 9 | 10 s | 25:53 → 38:24 | nhảy 12.5 phút |
| 9 → 17 | 9.7 s | 41:11 → 41:21 | liên tục |
| 17 → 20 | 11.5 s | 42:29 → 43:04 (có bàn thắng 1-0, sau đó giao bóng) | nhảy |

Thêm 2 lỗi phát hiện được:
- ShotDetector bỏ sót cắt cảnh kiểu hòa tan trong shot 17: đồng hồ đi từ 41:28 sang 42:22 chỉ sau 10 frame.
- PnLCalib trả về H lật gương ở 208 frame đầu shot 20. Cảnh giao bóng ở giữa sân bị chiếu sang x ≈ 81.
  Đã sửa bằng `_orient`.

Lần chuyển liên tục 2 → 6 (`video1_xcut_review.jpg`): 6 lần nối, đều hợp lý. Lần nối #3 kiểm chứng được là đúng:
crop A thấy rõ số 4 trên lưng (Van Dijk), B đọc ra số 4. Lần nối #0: hai bên cùng đọc ra số 26.

## Phát hiện 2: phút 10–15 của 1_720p chủ yếu là VAR và phạt đền, calibration chỉ phủ 20% frame
- 50 shot. Có 3 đoạn replay (mất bảng tỉ số, đã kiểm tra bằng ảnh `v2_replays_no_scoreboard.jpg`) gồm 24 shot.
- Calibration: kp 3.9%, flow 16.3%, none 79.7%. Chỉ 4 shot live có tọa độ: 30, 34, 36 và 49 (từ 13:19).
  Phần 10:00–13:00 là close-up, cảnh trung bình, camera thấp cạnh biên và camera sau khung thành (`v2_views.jpg`).
  PnLCalib không calibrate được các góc này, kể cả khi vạch vòng cấm hiện rõ.
- Không có frame nào bị lật gương (định thức âm) trong clip này.

## Kết quả hướng A trên 1_720p phút 10–15 (`01_v2_relink.log`)

| Cấu hình | Nối qua cắt cảnh | Detection có số (đọc + nối) | Chấm minimap có số | Chuỗi bị hạ số (trùng số cùng lúc) |
|---|---|---|---|---|
| Không XCUT | — | 19.7% + 0.5% | 26.0% | 2 |
| **XCUT + độ dời chung** | **6** (bỏ mập mờ 5) | 19.7% + 0.9% | 26.8% | 2 |
| XCUT, không độ dời | 5 (bỏ mập mờ 1) | 19.3% + 2.1% | 28.6% | **4** |

Có 3 lần chuyển shot rộng: 30→34 (8.1 s), 34→36 (4.6 s), 36→49 (27 s, không có ứng viên).
Độ dời ước lượng được: (−7.5, −2.3) m và (−6.8, −7.7) m.

Kiểm tra bằng mắt 6 lần nối của XCUT + độ dời (`v2_xcut_review.jpg`):
- 1 lần chắc chắn đúng: thủ môn áo xanh lá sang thủ môn áo xanh lá.
- 1 lần hai bên cùng số 9 (khớp, nhưng không thêm thông tin).
- 4 lần hợp lý về đội, vị trí và người đứng cạnh. Không có lần nào sai rõ ràng.
- Phụ: crop A của lần nối #5 thấy rõ **số 26**, nhưng PARSeq đọc thành 25.

Không có độ dời chung: điểm độ phủ cao hơn nhưng là **giả**. Hai lần nối gán số 9 cho một cầu thủ vàng khác, trong khi
người mang số 9 (đã đọc được) có mặt cùng lúc, nên số chuỗi bị hạ số tăng từ 2 lên 4. Độ dời chung là cần thiết.


## Kết quả hướng A trên 1_720p phút 5–8 (lối chơi bình thường; `03_*.log`, `04_*.log`)
- Clip `clips/v2_m05-08.mp4` (5400 frame), chạy bằng code mới (có `_orient`), 4.1 fps. 15 shot, không có replay
  (bảng tỉ số hiện suốt clip). **Calibration phủ 68% frame** (kp 11.8%, flow 51%, fill 5%), so với 20% ở phút 10–15.
  `_orient` lật lại 7 lần đo; sau đó 0 frame có định thức âm.
- 4 lần chuyển giữa các shot rộng: 0→3 (4.9 s), 3→5 (20.2 s), 5→10 (21.5 s), 10→14 (2.7 s). Lần cuối đã được linker
  thường (≤ 3 s) nối từ trước nên không còn ứng viên.

| Cấu hình | Nối qua cắt cảnh | Detection có số (đọc + nối) | Chấm minimap có số | Chuỗi bị hạ số |
|---|---|---|---|---|
| Không XCUT | — | 33.7% + 7.5% | 41.7% | 10 |
| XCUT, đội −1 khớp mọi đội (bản đầu) | 12 | 33.4% + 9.2% | 42.8% | 11 |
| **XCUT, đội phải khớp hẳn (đã sửa)** | **6** (bỏ mập mờ 26) | 33.7% + 8.6% | 42.7% | 10 |

Kiểm tra bằng mắt:
- Bản đầu (`v2_m05-08_review_v1/`): **2/12 lần nối sai rõ ràng**, đều là thủ môn Brazil áo tím (đội = −1) bị nối sang
  cầu thủ áo đỏ và áo vàng. Nguyên nhân: điều kiện "đội −1 khớp mọi đội" quá lỏng khi khoảng trống dài và bán kính lớn.
  Có thêm 1 lần đáng ngờ (crop A giống số 4, B đọc ra số 8).
- **Đã sửa** `compatible()` trong `_xcut_pairs`: đội phải khớp hẳn, −1 chỉ ghép với −1. Bản sửa
  (`v2_m05-08_review/`): 6 lần nối, không lần nào sai. 3 lần hai bên cùng số (10/10, 20/20 với cùng mái tóc tẩy màu,
  17/17), 3 lần mang số sang được bên chưa có số (số 5, 3 và 6). Phút 10–15 không đổi (vẫn 6 lần nối).
- Hai lần chuyển dài khoảng 20 s gần như không nối được (26 cặp mập mờ): sau 20 s bán kính 7 m chứa nhiều đồng đội.
  Chỉ lần chuyển 4.9 s cho lợi ích thật.
- Phụ: crop A của lần nối #0 thấy số **13**, nhưng PARSeq đọc thành 10 ở cả hai bên. Lại là lỗi thiên về "10".

## Kết luận
1. Hướng A đúng về nguyên lý trên broadcast liên tục. Sau khi sửa luật đội: 18 lần nối trên 3 đoạn
   (video1: 6, phút 10–15: 6, phút 5–8: 6), không lần nào sai khi xem bằng mắt. Ba điều kiện bắt buộc: độ dời chung
   cho mỗi lần cắt, loại replay (dấu hiệu: mất bảng tỉ số), và đội phải khớp hẳn (thủ môn mặc áo màu riêng).
2. **Lợi ích nhỏ: độ phủ tăng 0.8–1.1 điểm.** Ở phút 5–8, số detection có số nhờ nối tăng từ 7.5% lên 8.6%.
   Ghép theo vị trí chỉ chắc khi khoảng trống ngắn (≤ khoảng 5 s). Từ khoảng 20 s trở lên thì mập mờ, và không nên nới:
   bản nới đã nối nhầm thủ môn.
3. Nút thắt lớn hơn nằm ngoài hướng A:
   - calibration: phút 10–15 chỉ 20% frame có tọa độ;
   - đứt track trong cùng shot vì đám đông: phút 5–8 bỏ 207 cặp, so với 12 lần nối qua cắt cảnh ở bản đầu;
   - PARSeq đọc sai (13→10, 26→25).
4. Trên video highlight (video1), hướng A chỉ đúng ở những lần cắt liên tục. Muốn biết lần cắt nào liên tục thì phải
   đọc đồng hồ trên bảng tỉ số.

## Hướng tiếp theo
- Đo trên cả hiệp để có số liệu ổn định hơn (hiện mới có 18 lần nối).
- Nhãn đúng/sai cho các lần nối: hiện mới chỉ kiểm tra bằng mắt 12 lần.
- Calibration cho camera sau khung thành và camera thấp cạnh biên (hoặc chấp nhận không có tọa độ ở các góc đó).
- Video highlight: đọc đồng hồ để phân biệt cắt liên tục với nhảy thời gian, và bắt cắt hòa tan bị sót.

## Tái lập
```bash
python tools/replay_flags.py clips/v2_m10-15.mp4 outputs/v2_m10-15/replays.json
R=outputs/v2_m10-15/v2_m10-15
python tools/relink.py $R --out $R/relink_base
python tools/relink.py $R --set XCUT=true --replays outputs/v2_m10-15/replays.json --out $R/relink_xcut
python tools/xcut_review.py $R $R/relink_xcut --video clips/v2_m10-15.mp4 --base $R/relink_base --out <dir>
```
