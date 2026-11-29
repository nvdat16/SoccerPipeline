# Các phiên bản pipeline

Tóm tắt từng phiên bản: cải tiến, kết quả đo được, hạn chế còn lại. Mỗi phiên bản ứng với một commit trên `main`.
Chi tiết cách dùng xem [README.md](README.md).

| Phiên bản | Ngày | Commit | Nội dung chính |
|---|---|---|---|
| v1 | 14/11 | `eb1a817` | Pipeline gốc: detect người (COCO) → track → đọc số áo |
| v1.1 | 15/11 | `bce4bc1` | Đo thời gian từng bước, hỗ trợ YOLO26 |
| v2 | 16/11 | `10a484c`, `2f15bc6` | Detector bóng đá `yolo26s-soccer`, cắt thân áo theo bbox, công cụ chẩn đoán |
| v3 | 18/11 | `717ad8f` | Minimap 2D: cắt cảnh, calibration sân, chiếu cầu thủ lên sân |
| v4 | 19/11 | `c81ad73` | Chia đội theo màu áo |
| v5 | 20/11 | `2c33f2f`, `3f31a34` | Định danh cầu thủ trên minimap, tinh chỉnh tracker, công cụ đánh giá |

Video dùng để đo:
- `liver-mu.mp4`: Liverpool đỏ / MU trắng, dùng 1500–2500 frame đầu.
- `clip_3400`: 1500 frame (60 s, 720p, 18 shot) của `video1.mp4` tính từ frame 3400.

---

## v1: pipeline gốc (14/11)

```
video ─► YOLO11m-pose (COCO: detect người + 17 keypoint) ─► ByteTrack
      ─► legibility (ResNet34) ─► crop thân áo theo vai/hông ─► PARSeq (số 0–99)
      ─► bỏ phiếu theo track ─► video + tracks.json + detections.csv
```

**Cải tiến**
- Dựng luồng inference theo paper Koshkina & Elder (CVPRW 2024), dùng lại weights legibility và PARSeq đã
  fine-tune trên SoccerNet.
- Bỏ phiếu số áo theo track: cộng xác suất qua nhiều frame, ưu tiên số 2 chữ số.
- Chạy trên Kaggle GPU (notebook + `download_models.py`).

**Hạn chế**
- Detector COCO bắt mọi "person": khán giả sát biên, trọng tài, ban huấn luyện đều được track và đọc số.
- Crop thân áo phụ thuộc keypoint vai/hông. Cầu thủ nhỏ hoặc nghiêng thì keypoint yếu, crop bị bỏ.
- Chưa đo thời gian từng bước, không biết chỗ nào chậm.

## v1.1: đo thời gian (15/11)

**Cải tiến**
- `pipeline/profiler.py`: ghi thời gian từng bước (decode, detect+track, legibility, pose, crop, PARSeq, vote,
  render) ra `timing.json`.
- Yêu cầu `ultralytics>=8.4` để chạy được model YOLO26.

## v2: detector bóng đá + cắt thân áo theo bbox (16/11)

**Cải tiến**
- Detector riêng `yolo26s-soccer.pt` (4 class: ball, goalkeeper, player, referee). Train trên `dataset.zip`
  của [DatNguyen05/soccer_dataset](https://huggingface.co/datasets/DatNguyen05/soccer_dataset), không distillation.
- `--torso-mode bbox`: cắt thân áo theo tỉ lệ bbox (`0.22 0.20 0.78 0.52`), không cần model pose.
- Tự chọn class cầu thủ theo tên (`player`, `goalkeeper`, `person`...).
- `tools/diagnose.py`: chạy mọi bước trên mọi cầu thủ, ghi `attempts.csv` để tìm vì sao số rõ mà không nhận.
- Script cho từng luồng (`run_bbox.sh`, `run_pose.sh`, `run_coco.sh`, `compare.sh`...).

**Kết quả**

Detector, đánh giá trên cùng một tập test (commit `2c33f2f` ghi lại):

| Cấu hình | mAP50:95 all | mAP50 ball | Recall ball | mAP50 goalkeeper |
|---|---|---|---|---|
| yolo26s, `dataset_cu` (SoccerNet Tracking) | 0.465 | 0.407 | 0.443 | 0.871 |
| yolo26l (gk + ball) ⇒ yolo26s, `dataset_cu` | 0.446 | 0.443 | 0.501 | 0.904 |
| **yolo26s, `dataset.zip` (đang dùng)** | **0.514** | 0.638 | 0.677 | 0.849 |
| yolo26l (ball) ⇒ yolo26s, `dataset.zip` | 0.507 | 0.645 | 0.647 | 0.860 |

Các luồng đọc số áo trên `liver-mu.mp4` (2500 frame):

| Luồng | Track có số | Ghi chú |
|---|---|---|
| **bbox (mặc định)** | **35** | 8/12 số nhận thêm so với pose là đúng; 4 lỗi đều là "#10" |
| pose | 22 | 167 crop bị bỏ vì keypoint vai/hông yếu |
| bỏ legibility | 109 | 35 track "#10", 17 track "#27": PARSeq đọc ra số không có thật |

**Hạn chế**
- `yolo26s-soccer` gần như không detect được cầu thủ ở **cảnh cận** (box > ~300 px), đúng lúc số áo rõ nhất.
  Dữ liệu train có lẽ chỉ gồm cảnh rộng.
- Legibility loại khoảng 90% crop cảnh cận (mặt trước, ăn mừng: nằm ngoài phân phối SoccerNet).
- PARSeq có xu hướng đọc ra "10" khi số mờ hoặc crop lẫn logo. Phải giữ legibility để chặn.
- Class `ball` vẫn yếu nhất (mAP50:95 0.261), pipeline chưa dùng tới.

## v3: minimap 2D (18/11)

```
frame ─► phát hiện cắt cảnh (histogram HSV) ── cut? ─► reset tracker + reset phép chiếu
      ─► calibration (PnLCalib, mỗi 5 frame) ─► homography ảnh → sân 105 × 68 m
      ─► kiểm tra (lỗi reprojection, vùng nhìn thấy, không nhảy) ─► optical flow nối giữa các lần đo
      ─► chân cầu thủ × H ─► (x, y) mét ─► làm mượt ─► minimap + positions.csv
```

**Cải tiến**
- `pipeline/shots.py`: phát hiện cắt cảnh, reset ByteTrack để ID không bị kéo sang góc máy khác.
- `pipeline/pitch.py`: tính homography mỗi frame, loại H lệch > 5 m so với dự đoán, nối qua optical flow (tối đa ~2 s).
- Hai backend calibration: Roboflow (YOLOv8x-pose, 32 điểm mốc) và PnLCalib (2 HRNet-w48, 57 điểm mốc + 23 vạch).
  PnLCalib là mặc định.
- Minimap ở góc video, `--pitch-debug` vẽ vạch sân chiếu ngược để kiểm tra.

**Kết quả** (`video1.mp4`, đoạn tấn công khung thành phải)
- Thủ môn đứng sát khung thành phải: PnLCalib đặt ở x = 102.3 m (vạch cầu môn 105 m), Roboflow ở x = 67.5 m.
- Roboflow sai 7/8 frame kiểm tra gần vòng cấm: nhầm vạch 16.5 m + cung phạt đền thành vạch giữa sân + vòng tròn
  giữa sân. Các điểm sai vẫn nhất quán với nhau nên lỗi reprojection thấp (0.07–0.15 m) và không bị kiểm tra
  hình học nào bắt được.

**Hạn chế**
- PnLCalib chậm: khoảng 0.8 s/lần trên M1 (MPS), nên chỉ đo mỗi 5 frame.
- Cảnh chỉ thấy vạch biên + cỏ có ít điểm mốc: sau ~2 s optical flow thì mất phép chiếu.
- Homography coi sân là mặt phẳng, bỏ qua méo ống kính: mép khung hình góc rộng lệch 1–2 m.
- Chưa vẽ bóng lên minimap. Góc máy lạ (tactical cam, sau khung thành) có thể không nhận ra.

## v4: chia đội theo màu áo (19/11)

**Cải tiến**
- `pipeline/team.py`: histogram HSV 21 chiều vùng thân áo (bỏ pixel cỏ) → KMeans 2 cụm. Không cần train.
- Gán đội **theo từng frame**, vì ByteTrack hay đổi ID giữa 2 cầu thủ khác đội khi chạm nhau.
- Mẫu xa cả 2 tâm cụm bị coi là màu lạ (ví dụ trọng tài bị detect thành player).
- Track bị detector gọi là `goalkeeper` nhưng áo khớp màu một đội (≥ 70% mẫu) được đổi lại thành `player`.
  `yolo26s-soccer` nhận nhầm 12/27 track goalkeeper trên `liver-mu`.

**Kết quả**
- `liver-mu` (1500 frame): 94% detection cầu thủ có đội. Các track bị đổi ID (trắng → đỏ giữa chừng) được tách
  đúng theo frame.

**Hạn chế**
- Thủ môn thật không được gán đội (`team = -1`). Các heuristic theo vị trí (cầu thủ sâu nhất, trọng tâm đội, số
  cầu thủ gần khung thành) đều sai khi một đội tấn công suốt clip.
- Hai đội áo gần màu nhau (đỏ/cam, xanh đậm/đen) dễ lẫn: cần embedding (SigLIP/CLIP).
- Áo xanh lá bị lẫn với cỏ. Hai cầu thủ chồng nhau thì crop lẫn màu người phía sau.

## v5: định danh cầu thủ trên minimap (20/11)

**Cải tiến**
- `pipeline/identity.py` (`--link`, bật cùng `--minimap`): nối các đoạn track bị đứt thành một cầu thủ dựa trên
  vị trí, vận tốc và hướng chạy (mét) trên sân. Định danh = (đội, số áo), ví dụ `A26`. Số áo truyền cho cả chuỗi.
- Ràng buộc cứng: hai chuỗi có mặt trong cùng frame không bao giờ nối; không nối nếu có đồng đội đứng gần
  vị trí dự đoán (đám đông), hoặc hai bên đã đọc ra số khác nhau.
- Ghép toàn cục bằng Hungarian thay cho ghép tham lam.
- Tracker: detector `conf` 0.3 → 0.1 + `trackers/bytetrack_soccer.yaml`. Với conf 0.3, bước ghép thứ 2 của
  BYTE (box 0.1–0.3 giữ track cũ) không bao giờ nhận được box nào.
- Lan ngược homography: frame thiếu H trong shot được lấp từ lần đo tốt kế tiếp qua chuyển động camera.
- Công cụ đánh giá: `tools/far_report.py` (đứt track, độ phủ số áo theo cỡ box), `tools/relink.py` (chạy lại
  định danh từ CSV, không cần GPU), `tools/link_bench.py` (cắt nhân tạo track dài để có đáp án).
- Thử nghiệm, để dạng tùy chọn (mặc định tắt): BoT-SORT + GMC, `--tile`, `--enc-split`, `--reid` (OSNet-AIN).

**Kết quả** (`clip_3400`)

| Thay đổi | Kết quả | Mặc định |
|---|---|---|
| conf 0.3 → 0.1 + `bytetrack_soccer.yaml` | Đứt track giữa shot 10.5 → 7.5 / 1000 detection (−29%); độ phủ số áo 43.9% → 45.8% | **bật** |
| Ghép toàn cục (Hungarian) | Nối lại đúng 56% → 72%, nối sai 48 → 37, độ chính xác 85.8% → 91.0% (link_bench, 518 chỗ đứt) | **bật** |
| Lan ngược homography | +2.0% frame có H; cầu thủ chiếu lên sân 91.2% → 94.1% | **bật** |
| BoT-SORT + GMC | Đứt track không đổi (7.5); độ phủ số áo 38.1%; tracker chậm ~3 lần | tắt |
| `--tile` | 80 frame: full frame thấy 97 cầu thủ < 45 px, tile thêm 0 | tắt |
| `--enc-split` | 2/2 lần "chuyển động nói đã đổi ID" đều sai khi xem lại video; độ phủ −1.8 điểm | tắt |
| `--reid` (OSNet-AIN, MSMT17) | Trong đám đông chọn đúng đồng đội ~62%; +5 nối đúng / +3 nối sai; chậm thêm ~8% | tắt |

Trạng thái cuối trên `clip_3400`: 246 đoạn track, 47 lần nối, 96 cặp bỏ vì đám đông. Detection có số áo:
40.6% đọc trực tiếp + 5.2% nhờ nối. Không có mã cầu thủ nào xuất hiện 2 lần trong cùng frame.

Thời gian (M1, MPS, 1500 frame): 3.59 fps. Pitch calibration chiếm 59.5%, detect + track 18.7%,
legibility 7.3%, PARSeq 2.8%.

**Hạn chế**
- Chỉ nối được khi có phép chiếu. Close-up, replay, khán đài (~40% frame) làm đứt chuỗi định danh.
- Đám đông (phạt góc, tranh chấp trong vòng cấm): linker chủ động không nối. Còn 65 lần đứt track giữa shot
  chưa nối được. Vị trí + vận tốc không phân biệt được 2 cầu thủ cách nhau ~0.5 m (trong nhiễu phép chiếu).
- Re-ID chung (OSNet) không đủ: đồng đội mặc áo giống hệt, 720p không đủ chi tiết. Cần model train trên cầu thủ
  (ví dụ SoccerNet Re-ID).
- Số áo PARSeq đọc sai (18 → 28, 11 → 10) vẫn lan ra cả chuỗi; chỉ bắt được khi hai người cùng số xuất hiện
  cùng lúc.
- Đổi ID giữa 2 cầu thủ **cùng đội** vẫn làm lẫn phiếu bầu số áo.
- Embedding re-ID không được lưu ra file: muốn so sánh bật/tắt `--reid` phải chạy lại cả video.

---

## Hạn chế chung và hướng tiếp theo

| Hạn chế | Ảnh hưởng | Hướng xử lý |
|---|---|---|
| Detector bỏ sót cầu thủ ở cảnh cận | Mất đúng những frame số áo rõ nhất | Bổ sung ảnh cận vào dữ liệu train |
| Định danh đứt qua cắt cảnh và trong đám đông | Chỉ 5.2% detection có số nhờ nối | Re-ID train riêng cho bóng đá |
| Pitch calibration chiếm ~60% thời gian | 3.6 fps trên M1; 1 hiệp 45 phút mất ~5–6 giờ | Giảm tần suất đo, fp16 trên GPU, model nhẹ hơn |
| Thủ môn không có đội, chưa có bóng trên minimap | Thiếu thông tin cho AI Commentator | Gán thủ môn theo vị trí khung thành qua nhiều shot; dùng class `ball` |
| Chỉ đo trên clip ngắn (1–2 phút) | Chưa biết hành vi trên cả trận | Chạy 1 hiệp 45 phút làm baseline |
