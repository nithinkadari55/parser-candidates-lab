"""ONNX-vs-native-Paddle parity for PP-DocLayoutV4: native PaddleOCR / PaddleX (paddle inference, weights
PaddlePaddle/PP-DocLayoutV4) vs our ONNX path (v4_model.PPV4) on N pages of a page list, threshold 0.3, no layout
NMS, no overlap filter on either side. Boxes match at IoU >= 0.95 with the same label.
usage: v4_parity.py PAGES.jsonl N OUT.json"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from v4_model import NATIVE, NATIVE_REV, PPV4  # noqa: E402


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    pages, N, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    from huggingface_hub import snapshot_download
    from paddleocr import LayoutDetection
    from PIL import Image
    import paddle
    import paddleocr
    import paddlex
    ndir = snapshot_download(NATIVE, revision=NATIVE_REV)
    try:
        nat = LayoutDetection(model_name="PP-DocLayoutV4", model_dir=ndir, engine="paddle_static")
        engine = "paddle_static"
    except Exception as e:  # noqa: BLE001
        print("paddle_static engine refused:", type(e).__name__, str(e)[:200], flush=True)
        nat = LayoutDetection(model_name="PP-DocLayoutV4", model_dir=ndir)
        engine = "default"
    ox = PPV4()
    rows = [json.loads(x) for x in open(pages, encoding="utf-8")]
    rows = rows[:: max(1, len(rows) // N)][:N]
    tmp = os.path.join(os.path.dirname(os.path.abspath(outp)), "parity_img.png")
    tot_n = tot_o = mat = 0
    sdiff, ious, per = [], [], []
    tn = to = 0.0
    filt = True
    for r in rows:
        img = Image.open(r["img"]).convert("RGB")
        img.save(tmp)
        t = time.perf_counter()
        try:
            res = list(nat.predict(tmp, batch_size=1, threshold=0.3, layout_nms=False, filter_overlap_boxes=False))[0]
        except TypeError:
            filt = False
            res = list(nat.predict(tmp, batch_size=1, threshold=0.3, layout_nms=False))[0]
        tn += time.perf_counter() - t
        nb = [(b["label"], float(b["score"]), *map(float, b["coordinate"])) for b in res["boxes"]]
        t = time.perf_counter()
        ob = ox(img, min_score=0.3, topk=1000)
        to += time.perf_counter() - t
        used = set()
        m_ = 0
        for o in ob:
            best, bj = 0.0, -1
            for j, n_ in enumerate(nb):
                if j in used or n_[0] != o[0]:
                    continue
                v = iou(o[2:6], n_[2:6])
                if v > best:
                    best, bj = v, j
            if bj >= 0 and best >= 0.95:
                used.add(bj)
                m_ += 1
                sdiff.append(abs(o[1] - nb[bj][1]))
                ious.append(best)
        tot_n += len(nb)
        tot_o += len(ob)
        mat += m_
        per.append(dict(id=r["id"], native=len(nb), onnx=len(ob), matched=m_))
    s = dict(pages=len(rows), native_boxes=tot_n, onnx_boxes=tot_o, matched_iou95_same_label=mat,
             matched_of_native=mat / max(1, tot_n), matched_of_onnx=mat / max(1, tot_o),
             max_score_diff=max(sdiff) if sdiff else None, mean_score_diff=float(np.mean(sdiff)) if sdiff else None,
             mean_iou=float(np.mean(ious)) if ious else None, native_ms=1000 * tn / len(rows), onnx_ms=1000 * to / len(rows),
             threshold=0.3, native_overlap_filter_off=filt, native_engine=engine,
             versions=dict(paddlepaddle=paddle.__version__, paddleocr=paddleocr.__version__, paddlex=paddlex.__version__))
    print(json.dumps(s, indent=1))
    json.dump(dict(summary=s, pages=per), open(outp, "w"), indent=1)


if __name__ == "__main__":
    main()
