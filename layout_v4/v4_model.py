"""PP-DocLayoutV4 (HF PaddlePaddle/PP-DocLayoutV4_onnx, Apache-2.0) on ONNX Runtime CPU, with the same
pre/post-processing as the round-4 PP-DocLayout_plus-L arm (tables/r4/r4_pp.py), adapted to V4's output.

Pre-processing per inference.yml and PaddleX 3.8.0: RGB, cv2 resize to 800x800 (keep_ratio false, interp 2 =
cubic), /255 with mean 0 / std 1, CHW; inputs im_shape [800, 800] / image / scale_factor [800/h, 800/w].
Output 0 rows are [class, score, x1, y1, x2, y2, x3, y3, x4, y4] (a quadrilateral in original pixels);
PaddleX's _split_quad turns each into its axis-aligned box (min / max of the four corners). Then, as in the
plus-L arm: score threshold, no layout NMS (module default), drop 'image' boxes covering more than 82% (landscape)
/ 93% (portrait) of the page when more than one box remains (area of the quad, as PaddleX 3.8.0 does).
The reading-order, relation and page-deformation outputs are not used."""
import os

import numpy as np

REPO = "PaddlePaddle/PP-DocLayoutV4_onnx"
REV = "70eac53301e3c064b848e7c9ec89b30a6f8d65ff"
NATIVE = "PaddlePaddle/PP-DocLayoutV4"
NATIVE_REV = "d77d29861881a39d6ca2585a586c34d8e0caffb1"


def quad_area(q):
    x, y = q[0::2], q[1::2]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


class PPV4:
    def __init__(self, path=None):
        import onnxruntime as ort
        import yaml
        from huggingface_hub import hf_hub_download
        self.onnx = path or hf_hub_download(REPO, "inference.onnx", revision=REV)
        ymlp = os.path.join(os.path.dirname(self.onnx), "inference.yml")
        if not os.path.exists(ymlp):
            ymlp = hf_hub_download(REPO, "inference.yml", revision=REV)
        cfg = yaml.safe_load(open(ymlp, encoding="utf-8"))
        rs = [t for t in cfg["Preprocess"] if t["type"] == "Resize"][0]
        nm = [t for t in cfg["Preprocess"] if t["type"] == "NormalizeImage"][0]
        assert rs["keep_ratio"] is False and rs["interp"] == 2, rs
        self.th, self.tw = rs["target_size"]
        self.mean, self.std = np.array(nm["mean"], np.float32), np.array(nm["std"], np.float32)
        self.labels = cfg["label_list"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "0"))
        so.log_severity_level = 3
        self.s = ort.InferenceSession(self.onnx, so, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.s.get_inputs()]
        self.file_mb = os.path.getsize(self.onnx) / 1e6
        print("PP-DocLayoutV4 inputs", [(i.name, i.shape) for i in self.s.get_inputs()], "outputs",
              [(o.name, o.shape) for o in self.s.get_outputs()], "labels", self.labels, "size", (self.th, self.tw),
              "file MB", round(self.file_mb, 1), flush=True)

    def __call__(self, img, min_score=0.05, topk=150):
        import cv2
        a = np.asarray(img.convert("RGB"))
        h, w = a.shape[:2]
        x = cv2.resize(a, (self.tw, self.th), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        x = ((x - self.mean) / self.std).transpose(2, 0, 1)[None].astype(np.float32)
        feed = {}
        for n in self.inputs:
            if n == "im_shape":
                feed[n] = np.array([[self.th, self.tw]], np.float32)
            elif n == "scale_factor":
                feed[n] = np.array([[self.th / h, self.tw / w]], np.float32)
            else:
                feed[n] = x
        o = self.s.run(None, feed)
        det = np.asarray(o[0])
        if len(o) > 1 and np.asarray(o[1]).size == 1:
            det = det[: int(np.asarray(o[1]).reshape(-1)[0])]
        det = det[(det[:, 1] > min_score) & (det[:, 0] > -1)]
        if det.shape[1] >= 10:
            pts = det[:, 2:10].reshape(-1, 4, 2)
            quads = det[:, 2:10]
            boxes = np.column_stack([det[:, :2], pts.min(axis=1), pts.max(axis=1)])
        else:
            quads = None
            boxes = det[:, :6]
        if len(boxes) > 1 and "image" in self.labels:
            thr = 0.82 if w > h else 0.93
            ii = self.labels.index("image")
            keep = []
            for k, b in enumerate(boxes):
                if int(b[0]) == ii:
                    if quads is not None:
                        ar = quad_area(quads[k])
                    else:
                        x0, y0, x1, y1 = max(0, b[2]), max(0, b[3]), min(w, b[4]), min(h, b[5])
                        ar = (x1 - x0) * (y1 - y0)
                    if ar > thr * w * h:
                        continue
                keep.append(k)
            if keep:
                boxes = boxes[keep]
        out = [(self.labels[int(b[0])], float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5])) for b in boxes]
        out.sort(key=lambda t: -t[1])
        return out[:topk]
