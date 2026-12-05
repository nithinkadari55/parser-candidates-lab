"""Run heron int8, heron fp32 (docling.rs model files, order/layout/models.py, same code as rounds 6-8) and
PP-DocLayoutV4 (v4_model.py) on the same pages in one process, so CPU times are like for like: every page goes
through all three models back to back, the model order rotates from page to page, and each model gets one
untimed warm-up call first. ONNX Runtime CPU, default thread settings for all three.
Writes OUTDIR/SET-MODEL-K.jsonl in the round-7 detection format (boxes scaled to the page's W / H).
usage: v4_run.py SET PAGES.jsonl SHARD NSHARDS OUTDIR"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "order", "layout"))
import models  # noqa: E402
from PIL import Image  # noqa: E402
from v4_model import PPV4  # noqa: E402

ARMS = ["heron_int8", "heron", "ppv4"]
LIMIT = int(os.environ.get("V4_LIMIT") or 0)


def main():
    ds, pages, k, n, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    os.makedirs(outdir, exist_ok=True)
    m = {}
    for a in ARMS:
        if a == "ppv4":
            m[a] = PPV4(os.environ.get("PPV4_ONNX") or None)
        else:
            m[a] = models.load(a)
            print(a, models.PATHS[a], round(os.path.getsize(models.PATHS[a]) / 1e6, 1), "MB", flush=True)
    rows = [json.loads(x) for x in open(pages, encoding="utf-8")]
    rows = [r for i, r in enumerate(rows) if i % n == k]
    if LIMIT:
        rows = rows[:LIMIT]
    f = {a: open(os.path.join(outdir, f"{ds}-{a}-{k}.jsonl"), "w", encoding="utf-8") for a in ARMS}
    warm = False
    tot = {a: 0.0 for a in ARMS}
    for i, r in enumerate(rows):
        img = Image.open(r["img"]).convert("RGB")
        iw, ih = img.size
        sx, sy = r["W"] / iw, r["H"] / ih
        if not warm:
            for a in ARMS:
                m[a](img)
            warm = True
        order = ARMS[i % 3:] + ARMS[:i % 3]
        for a in order:
            t = time.perf_counter()
            dets = m[a](img)
            sec = time.perf_counter() - t
            tot[a] += sec
            dets = [[d[0], round(d[1], 4), round(d[2] * sx, 1), round(d[3] * sy, 1), round(d[4] * sx, 1), round(d[5] * sy, 1)] for d in dets]
            f[a].write(json.dumps(dict(id=r["id"], src=r.get("src"), W=r["W"], H=r["H"], sec=round(sec, 4), dets=dets)) + "\n")
        if (i + 1) % 200 == 0:
            print(ds, k, i + 1, "pages;", ", ".join(f"{a} {tot[a] / (i + 1):.3f} s/page" for a in ARMS), flush=True)
    for a in ARMS:
        f[a].close()
    print("done", ds, k, len(rows), "pages;", ", ".join(f"{a} {tot[a] / max(1, len(rows)):.3f} s/page" for a in ARMS),
          "peak RSS MB", rss_mb(), "nproc", os.cpu_count(), flush=True)


def rss_mb():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except ImportError:
        return None


if __name__ == "__main__":
    main()
