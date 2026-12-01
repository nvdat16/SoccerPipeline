"""So sánh 2 bộ weights PnLCalib (vd SV vs MV) trên các frame mẫu của 1 hay nhiều video.

    python tools/calib_compare.py clips/v2_m10-15.mp4 clips/v2_m05-08.mp4 --every 30 \\
        --a SV --b MV --out experiments/calib_mv_<date>

Mỗi frame mẫu: chạy PitchCalibrator.measure (PnLCalib + lọc reprojection + lật gương + kiểm tra hợp lý) với từng bộ
weights. Ghi results.csv (frame, có H?, lỗi px, lật gương), in tỉ lệ có H, độ lệch giữa 2 bộ khi cả 2 cùng có H
(trung vị khoảng cách 9 điểm phần dưới frame chiếu lên sân, mét), và vẽ ảnh kiểm tra (vạch sân chiếu ngược lên frame)
cho các frame chỉ 1 bộ có H hoặc 2 bộ lệch nhau > --disagree-m.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from pipeline.calib_pnl import PnLCalibModel  # noqa: E402
from pipeline.pitch import PitchCalibrator, PitchConfig, _view_rows, pitch_lines, project  # noqa: E402


def overlay(frame, H, color):
    im = frame.copy()
    if H is None:
        return im
    Hinv = np.linalg.inv(H)
    lines, _ = pitch_lines(PitchConfig())
    for ln in lines:
        p, w = project(Hinv, ln)
        ok = (w > 0) & np.all(np.isfinite(p), 1) & (np.abs(p) < 1e5).all(1)
        pts = p[ok].astype(np.int32)
        if len(pts) > 1:
            cv2.polylines(im, [pts], False, color, 2, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--a", default="SV")
    ap.add_argument("--b", default="MV")
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--disagree-m", type=float, default=5.0)
    ap.add_argument("--max-sheets", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    md = Path(config.MODELS_DIR)
    out = Path(a.out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    cfg = PitchConfig()
    cals = {}
    for tag in (a.a, a.b):
        pnl = PnLCalibModel(md / f"pnlcalib_{tag}_kp.pth", md / f"pnlcalib_{tag}_lines.pth", dev)
        cals[tag] = PitchCalibrator(None, dev, cfg, pnl=pnl, max_reproj_px=config.PNL_MAX_REPROJ_PX,
                                    mirror=config.PITCH_MIRROR)
    rows, n_sheet = [], 0
    for vp in a.videos:
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for f in range(0, n, a.every):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = cap.read()
            if not ok:
                break
            Hs, r = {}, {"video": Path(vp).stem, "frame": f}
            for tag, cal in cals.items():
                m0 = cal.n_mirror
                H, info = cal.measure(im)
                Hs[tag] = H
                r[f"{tag}_ok"] = int(H is not None)
                r[f"{tag}_err_px"] = round(float(info.get("rep_err_px", np.nan)), 2)
                r[f"{tag}_mirror"] = cal.n_mirror - m0
            d = np.nan
            if Hs[a.a] is not None and Hs[a.b] is not None:
                g = _view_rows(im.shape)
                pa, _ = project(Hs[a.a], g)
                pb, _ = project(Hs[a.b], g)
                d = float(np.median(np.linalg.norm(pa - pb, axis=1)))
            r["diff_m"] = round(d, 2)
            rows.append(r)
            only = (Hs[a.a] is None) != (Hs[a.b] is None)
            if (only or (np.isfinite(d) and d > a.disagree_m)) and n_sheet < a.max_sheets:
                ia = cv2.resize(overlay(im, Hs[a.a], (0, 0, 255)), (640, 360))
                ib = cv2.resize(overlay(im, Hs[a.b], (0, 255, 0)), (640, 360))
                for x, tag in ((ia, a.a), (ib, a.b)):
                    cv2.putText(x, f"{r['video']} f{f} {tag}: {'H' if Hs[tag] is not None else 'none'}"
                                + (f" diff {d:.1f}m" if np.isfinite(d) else ""), (8, 350), 0, 0.6, (0, 255, 255), 2)
                cv2.imwrite(str(out / "sheets" / f"{r['video']}_f{f:05d}.jpg"), np.hstack([ia, ib]),
                            [cv2.IMWRITE_JPEG_QUALITY, 80])
                n_sheet += 1
            print(f"\r{r['video']} {f}/{n}", end="", flush=True)
    print()
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for vid in sorted({r["video"] for r in rows}):
        rr = [r for r in rows if r["video"] == vid]
        n = len(rr)
        both = [r for r in rr if r[f"{a.a}_ok"] and r[f"{a.b}_ok"]]
        diffs = np.array([r["diff_m"] for r in both])
        print(f"{vid}: {n} frame mẫu | {a.a} có H {sum(r[f'{a.a}_ok'] for r in rr)} | {a.b} có H "
              f"{sum(r[f'{a.b}_ok'] for r in rr)} | cả 2 {len(both)} | chỉ {a.a} "
              f"{sum(r[f'{a.a}_ok'] and not r[f'{a.b}_ok'] for r in rr)} | chỉ {a.b} "
              f"{sum(r[f'{a.b}_ok'] and not r[f'{a.a}_ok'] for r in rr)}")
        if len(diffs):
            print(f"    lệch khi cả 2 có H: trung vị {np.median(diffs):.2f} m, > {a.disagree_m} m: "
                  f"{int((diffs > a.disagree_m).sum())} | lật gương {a.a} {sum(r[f'{a.a}_mirror'] for r in rr)} "
                  f"{a.b} {sum(r[f'{a.b}_mirror'] for r in rr)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
