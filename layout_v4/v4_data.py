"""DocLayNet test and OmniDocBench English pages for the PP-DocLayoutV4 comparison, in the round-7 page format
{id, img, W, H, gt: [[cls, x0, y0, x1, y1], ...], src}. Page ids, GT classes and box conversion are those of the
round-4 layout eval (tables/r4/r4_layout_eval.py, r4_pp_eval.py), so the sets are the same 4,999 / 740 pages.
  dln K : DocLayNet v1.1 test parquet file K (0 or 1; docling-project/DocLayNet-v1.1, CDLA-Permissive-1.0),
          all rows; GT in the 11 DocLayNet classes; src = doc_category.
  odb   : OmniDocBench English pages (opendatalab/OmniDocBench pinned), GT mapped with r4's ODB_GT
          (ignore-flagged boxes dropped); W / H from page_info (detections are scaled to them); src = data_source.
usage: v4_data.py dln K OUT | v4_data.py odb OUT"""
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "order", "layout"))

ODB_REPO, ODB_REV = "opendatalab/OmniDocBench", "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
ODB_GT = {"title": "Title", "text_block": "Text", "figure": "Picture", "figure_caption": "Caption", "figure_footnote": "Footnote",
          "table": "Table", "table_caption": "Caption", "table_footnote": "Footnote", "equation_isolated": "Formula",
          "equation_caption": "Caption", "header": "Page-header", "footer": "Page-footer", "page_footnote": "Footnote",
          "code_txt": "Text", "code_txt_caption": "Caption", "reference": "Text"}


LIMIT = int(os.environ.get("V4_LIMIT") or 0)


def dln(k, out):
    import dln as D
    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    rows = []
    for ri, pid, img, gt, cat, w, h in D.rows(k, lambda r: not LIMIT or r < LIMIT):
        ip = os.path.join(out, "img", f"dln{k}_{ri:05d}.png")
        img.save(ip)
        rows.append(dict(id=pid, img=ip, W=w, H=h, gt=[[g[0]] + [round(float(v), 2) for v in g[1:5]] for g in gt],
                         src=cat or "unknown"))
    p = D.fetch(k)
    try:
        os.remove(p)
    except OSError:
        pass
    return rows


def odb(out):
    from huggingface_hub import hf_hub_download
    from PIL import Image
    root = os.path.join(out, "_hf")
    js = hf_hub_download(ODB_REPO, "OmniDocBench.json", repo_type="dataset", revision=ODB_REV, local_dir=root)
    d = json.load(open(js, encoding="utf-8"))
    recs = [r for r in d if r["page_info"]["page_attribute"].get("language") == "english"]
    if LIMIT:
        recs = recs[:LIMIT]

    def get(rec):
        n = rec["page_info"]["image_path"]
        for attempt in range(5):
            try:
                return hf_hub_download(ODB_REPO, "images/" + n, repo_type="dataset", revision=ODB_REV, local_dir=root)
            except Exception:  # noqa: BLE001
                time.sleep(2 + 3 * attempt)
        return None

    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(get, recs))
    rows = []
    unk = {}
    for rec, ip in zip(recs, paths):
        if not ip:
            continue
        pi = rec["page_info"]
        gt = []
        for e in rec["layout_dets"]:
            if e.get("ignore"):
                continue
            c = "Table" if e["category_type"] == "table_mask" else ODB_GT.get(e["category_type"])
            if c is None:
                unk[e["category_type"]] = unk.get(e["category_type"], 0) + 1
                continue
            pl = e["poly"]
            xs, ys = pl[0::2], pl[1::2]
            gt.append([c, min(xs), min(ys), max(xs), max(ys)])
        Image.open(ip).verify()
        rows.append(dict(id="odb:" + os.path.basename(pi["image_path"]), img=ip, W=float(pi["width"]), H=float(pi["height"]),
                         gt=gt, src=pi["page_attribute"].get("data_source", "unknown")))
    print("odb english records", len(recs), "pages with image", len(rows), "unmapped GT categories", unk, flush=True)
    return rows


def main():
    if sys.argv[1] == "dln":
        k, out = int(sys.argv[2]), sys.argv[3]
        rows = dln(k, out)
    else:
        out = sys.argv[2]
        rows = odb(out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pages.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by = {}
    for r in rows:
        by[r["src"]] = by.get(r["src"], 0) + 1
    print(sys.argv[1], "pages", len(rows), by, flush=True)


if __name__ == "__main__":
    main()
