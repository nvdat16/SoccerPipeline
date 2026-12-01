# Các luồng CŨ — chỉ để so sánh / debug

Luồng mặc định và tốt nhất là `scripts/run_best.sh` (best.pt + crop thân áo hybrid, `MINIMAP=1` để thêm minimap).
Các script ở đây giữ lại để tái lập các phiên bản trước (xem VERSIONS.md) hoặc để debug:

| Script | Cấu hình | Vì sao không dùng nữa |
|---|---|---|
| `run_bbox.sh` | yolo26s-soccer + crop theo bbox (mặc định v2–v5) | Detector cũ bỏ sót cầu thủ cảnh cận (recall box ≥ 250px 0.16 so với 0.68 của best.pt) |
| `run_pose.sh` | yolo26s-soccer + crop theo vai/hông (giống paper) | Mất crop khi keypoint yếu; liver-mu: 22 track có số so với 35 của bbox |
| `run_coco.sh` | YOLO COCO pose | Bắt cả khán giả, trọng tài, ban huấn luyện |
| `run_minimap.sh` | run_bbox + minimap | Thay bằng `MINIMAP=1 bash scripts/run_best.sh` |
| `run_no_legibility.sh` | bỏ legibility | Chỉ để debug: PARSeq "đọc" ra số trên logo, áo mờ |

`bash scripts/compare.sh <video>` vẫn chạy được cả `best` lẫn các luồng ở đây (`CASES="best bbox"`).
