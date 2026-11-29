# Chấm số áo bằng nhãn thật: model cũ vs best.pt vs best.pt + torso hybrid (2026-11-29)

## Dữ liệu
- Tập đánh giá `eval/video1`: 100 track lấy từ `outputs/video1_hybrid/video1` (`tools/label_jerseys.py prepare`, seed 0),
  mỗi track 8 crop. Cách chọn: 40 track pipeline đã gán số, 40 track có box ≥120px nhưng chưa có số, 20 track ngẫu nhiên.
- Nhãn gán tay, không nhìn kết quả pipeline (`labels_snapshot.json`): 45 track có số (tất cả đều thấy số trên ảnh),
  55 track không xác định được. Không track nào bị đánh dấu "không phải cầu thủ" hay có crop "người khác".
- Chấm bằng `tools/score_jerseys.py`, đơn vị chấm là detection: 5913 detection của 45 track có số. Box của lần chạy cần
  chấm được ghép với box tham chiếu khi IoU ≥ 0.5 trong cùng frame.

| Lần chạy | Detector | Torso crop |
|---|---|---|
| video1_old | yolo26s-soccer.pt | bbox |
| video1_best | best.pt + dedup 0.7 | bbox |
| video1_hybrid | best.pt + dedup 0.7 | hybrid (pose cho box ≥200px / chạm đáy frame) |

## Kết quả (`score.log`)

| Lần chạy | Precision | Recall | Track đúng / sai / không số (45) | Mất box |
|---|---|---|---|---|
| video1_old | 64.5% | 49.8% | 22 / 11 / 12 | 458 |
| video1_best | 61.0% | 53.8% | 22 / 13 / 10 | 0 |
| **video1_hybrid** | **63.8%** | **56.5%** | **24 / 12 / 9** | 0 |

Theo cỡ box (precision / recall):

| Box | n | old | best | hybrid |
|---|---|---|---|---|
| <80px | 1317 | 33.6 / 21.4 | 34.1 / 24.8 | 34.1 / 24.8 |
| 80–150px | 4159 | 71.6 / 63.2 | 69.3 / 66.9 | 69.3 / 66.9 |
| ≥150px | 437 | 66.7 / 8.2 | 30.3 / 16.7 | **87.4 / 52.4** |

Kiểm tra độ nhạy: loại crop của người khác trong 3 track bị hoán ID (t788, t3913, t2862; nhãn gốc không đổi,
`score_excl_mixed.log`) -> old 66.8 / 51.9, best 63.9 / 56.1, hybrid 66.8 / 58.8. Thứ hạng không đổi.

## Lỗi của hybrid (12 track sai, `hybrid_wrong_tracks_*.jpg`; số vàng = số pipeline gán)
- 8 track PARSeq đọc sai một số rõ ràng: 11→10 (t1978, t2285; Salah), 19→10 (t1507), 18→28 (t824), 66→62 (t620),
  66→6 (t4580), 19→9 (t2617, close-up), 11→14 (t2877). Lỗi lặp lại theo kiểu: rơi mất 1 chữ số, hoặc nhầm 1↔0, 1↔2.
- 3 track tracker hoán ID giữa 2 người (t788, t3913, t2862) -> một số cho cả track thì chắc chắn sai một phần.
- 1 track không rõ (t1138: #4 ở đầu, phần sau khó nhìn).

## Kết luận
1. **Hybrid là cấu hình tốt nhất**, nhưng chênh lệch so với 2 lần chạy còn lại nhỏ: 2 track đúng hơn, recall +6.7 điểm
   so với model cũ, precision ngang nhau. Với 45 track, chênh 1–2 track chưa có ý nghĩa thống kê.
2. Phần thắng rõ duy nhất là box ≥150px (close-up): precision 30% -> 87%, recall 17% -> 52% so với best.pt + bbox.
   best.pt + bbox đọc close-up nhiều hơn model cũ nhưng sai nhiều hơn (66.7% -> 30.3%), hybrid sửa được việc này.
3. Ước lượng bằng mắt trước đây (~30% lỗi trên close-up) đúng hướng, nhưng **precision chung chỉ ~64%**: 1/3 detection
   có số đang mang số sai. Nút thắt là PARSeq (8/12 track sai), sau đó là hoán ID (3/12).
4. Bỏ sót ở box to phần lớn là hợp lý: 32/40 track "box to chưa có số" người cũng không đọc được.
   Pipeline bỏ sót 8 track người đọc được.
5. Detection-level bị chi phối bởi vài track dài (t1978 = 509 detection, 9%). Mức track ổn định hơn để so cấu hình.

## Hướng tiếp theo (theo mức ảnh hưởng ước lượng trên 12 track sai)
- Ràng buộc đội hình: nhập danh sách số áo của từng đội (theo đội = màu áo), chỉ cho bỏ phiếu số có trong đội đó.
  Sửa được các lỗi đọc ra số không có trong đội (ví dụ 11→10 nếu đội đó không có số 10). Rẻ, không cần train.
- Fine-tune PARSeq trên crop cầu thủ của chính kiểu footage này (lỗi rơi chữ số / 1↔0 lặp lại có hệ thống).
- Tách track ở chỗ đổi đội hoặc đổi số giữa chừng (3/45 track có nhãn bị hoán ID).
- Tăng tập nhãn (thêm video, đánh dấu crop "người khác") để chênh 1–2 track có ý nghĩa.

## Tái lập
```bash
python tools/score_jerseys.py eval/video1 outputs/video1_old/video1 outputs/video1_best/video1 \
    outputs/video1_hybrid/video1 --out experiments/jersey_eval_2026-11-29/score.json
```
