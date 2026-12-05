"""Score PP-DocLayoutV4 vs heron int8 vs heron fp32 on the same pages.

DocLayNet test / OmniDocBench English: the round-4 PP-DocLayout_plus-L scoring (tables/r4/r4_pp_eval.py):
COCO-style AP (101-point, max 100 detections per page), mAP50-95 per class and the shared-class mean, recall /
precision at score >= 0.5 and IoU 0.5, paired per-page F1 (shared classes, Text+List-item merged) with a 95%
bootstrap CI and Wilcoxon p, per-genre breakdown, CPU ms per page.
D4LA, M6Doc, PubLayNet, ICDAR-2017 POD, DocBank: the round-7/8 scoring (order/layout/r7/r7_eval.py,
order/r8/layout/r8_eval.py): coarse classes (Text merges text, titles, section headers, lists, footnotes; Table
includes Document Index), class-agnostic where the GT is complete, classes limited to eval_classes where it is not.

PP-DocLayoutV4 labels are mapped as the plus-L arm was (r4_pp_eval.PPMAP), with V4's renamed classes added:
display_formula -> Formula (plus-L's 'formula'), vision_footnote -> Footnote. Dropped: number, formula_number,
inline_formula, seal, header_image, footer_image and the extra text classes (abstract, content, reference,
reference_content, algorithm, aside_text, vertical_text). 'V4 ext' additionally maps the extra text classes to Text
(the plus-L report's 'PP extended map').
usage: v4_eval.py DATA_DIR DETS_DIR OUT.md OUT.json"""
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tables", "r4"))
from r4_layout_eval import PRED_MAP, ap_stats, boot, iou_mat, page_f1  # noqa: E402
from r4_common import wilcoxon_p  # noqa: E402

V4MAP = {"doc_title": "Title", "paragraph_title": "Section-header", "image": "Picture", "chart": "Picture",
         "display_formula": "Formula", "table": "Table", "header": "Page-header", "footer": "Page-footer",
         "footnote": "Footnote", "vision_footnote": "Footnote", "figure_title": "Caption", "text": "Text"}
V4EXT = {"abstract", "content", "reference", "reference_content", "algorithm", "aside_text", "vertical_text"}
ARMS = ["heron_int8", "heron", "ppv4", "ppv4x"]
NAMES = {"heron_int8": "heron int8", "heron": "heron fp32", "ppv4": "PP-DocLayoutV4", "ppv4x": "V4 ext-text map"}
DLN_S = ["Table", "Picture", "Text", "Title", "Section-header", "Formula", "Caption", "Footnote", "Page-header", "Page-footer"]
ODB_S = ["Table", "Picture", "Text", "Title", "Formula", "Caption", "Footnote", "Page-header", "Page-footer"]
COARSE = {"Table": "Table", "Document Index": "Table", "Picture": "Picture", "Caption": "Caption",
          "Formula": "Formula", "Page-header": "Page-header", "Page-footer": "Page-footer"}
R7_CLASSES = ["Table", "Picture", "Text", "Caption", "Formula", "Page-header", "Page-footer"]
TITLES = {"dln": "DocLayNet test", "odb": "OmniDocBench English (deciding)", "d4la": "D4LA test (12 document types, scans)",
          "m6doc": "M6Doc test (textbooks, magazines, newspapers, exams; class-agnostic GT)",
          "publaynet": "PubLayNet validation (scientific)", "pod2017": "ICDAR-2017 POD (table subset, Table only)",
          "docbank": "DocBank test sample (Table, Picture, Caption)"}


def to_docling(arm, label):
    """native label -> docling label (None = dropped)"""
    if arm in ("heron", "heron_int8"):
        return PRED_MAP.get(label, label)
    if label in V4MAP:
        return V4MAP[label]
    if arm == "ppv4x" and label in V4EXT:
        return "Text"
    return None


def load(pattern):
    out = {}
    for p in glob.glob(pattern):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def r4_preds(r, arm, ds, merge_list=False):
    out = collections.defaultdict(list)
    for d in sorted(r["dets"], key=lambda d: -d[1])[:100]:
        lab = to_docling(arm, d[0])
        if lab is None:
            continue
        if ds == "odb":
            lab = {"Section-header": "Title", "List-item": "Text"}.get(lab, lab)
        if merge_list and lab == "List-item":
            lab = "Text"
        out[lab].append((d[1], d[2:6]))
    return out


def r7_preds(r, arm, agnostic):
    out = collections.defaultdict(list)
    for d in sorted(r["dets"], key=lambda d: -d[1])[:100]:
        lab = to_docling(arm, d[0])
        if lab is None:
            continue
        out["Any" if agnostic else COARSE.get(lab, "Text")].append((d[1], d[2:6]))
    return out


def gt_dict(p, agnostic=False, merge_list=False):
    g = collections.defaultdict(list)
    for x in p["gt"] or []:
        c = "Any" if agnostic else x[0]
        if merge_list and c == "List-item":
            c = "Text"
        g[c].append(x[1:5])
    return g


def fmt_ci(b):
    return f"{b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}]"


def speed(src, ids):
    res = {}
    for a in ("heron_int8", "heron", "ppv4"):
        s = sorted(src[a][i]["sec"] for i in ids)
        res[a] = dict(p50=1000 * s[len(s) // 2], mean=1000 * float(np.mean(s)))
    return res


def paired(F, a, b):
    d = [x - y for x, y in zip(F[a], F[b])]
    bb = boot(d)
    return dict(diff=list(bb), p=wilcoxon_p(F[a], F[b]), better=sum(x > 1e-9 for x in d), worse=sum(x < -1e-9 for x in d),
                f1_a=float(np.mean(F[a])), f1_b=float(np.mean(F[b])))


def main():
    data, dets, outp, outj = sys.argv[1:5]
    L = []
    P = L.append
    S = {}
    P("# PP-DocLayoutV4 vs heron int8 vs heron fp32: layout benchmarks\n")
    P("All three models ran on the same pages in the same job, one page at a time through all three (rotating order), "
      "ONNX Runtime CPU with default threads (4-vCPU GitHub runner). DocLayNet / OmniDocBench: round-4 plus-L scoring "
      "(tables/r4/r4_pp_eval.py). D4LA / M6Doc / PubLayNet / POD / DocBank: round-7/8 coarse-class scoring "
      "(order/layout/r7/r7_eval.py, order/r8/layout/r8_eval.py). V4 label map = the plus-L map plus display_formula -> Formula "
      "and vision_footnote -> Footnote; 'V4 ext' also maps abstract, content, reference, reference_content, algorithm, "
      "aside_text, vertical_text to Text. Max 100 detections per page (top scores, before dropping unmapped labels).\n")
    for ds in ("dln", "odb", "d4la", "m6doc", "publaynet", "pod2017", "docbank"):
        pf = os.path.join(data, ds, "pages.jsonl")
        pages = [json.loads(x) for x in open(pf, encoding="utf-8")] if os.path.exists(pf) else []
        src = {a: load(os.path.join(dets, f"{ds}-{a}-*.jsonl")) for a in ("heron_int8", "heron", "ppv4")}
        src["ppv4x"] = src["ppv4"]
        pages = [p for p in pages if p.get("gt") is not None and all(p["id"] in src[a] for a in ("heron_int8", "heron", "ppv4"))]
        if not pages:
            P(f"\n## {TITLES[ds]}: no pages\n")
            S[ds] = None
            continue
        ids = [p["id"] for p in pages]
        sp = speed(src, ids)
        P(f"\n## {TITLES[ds]}: {len(pages)} pages\n")
        res = {a: {} for a in ARMS}
        if ds in ("dln", "odb"):
            classes = DLN_S if ds == "dln" else ODB_S
            rows = list(classes) + (["Text+List-item", "List-item"] if ds == "dln" else [])
            P("| class | GT | " + " | ".join(f"{NAMES[a]} mAP50-95" for a in ARMS) + " | " + " | ".join(f"{NAMES[a]} mAP50" for a in ARMS[:3])
              + " | " + " | ".join(f"{NAMES[a]} R / P" for a in ARMS[:3]) + " |")
            P("|" + "---|" * (2 + len(ARMS) + 6))
            for c in rows:
                st = {}
                for a in ARMS:
                    if c == "List-item" and a.startswith("ppv4"):
                        continue
                    if c == "Text+List-item":
                        pp = [(gt_dict(p, merge_list=True), r4_preds(src[a][p["id"]], a, ds, merge_list=True)) for p in pages]
                        cc = "Text"
                    else:
                        pp = [(gt_dict(p), r4_preds(src[a][p["id"]], a, ds)) for p in pages]
                        cc = c
                    st[a] = ap_stats(pp, cc, None)
                if not any(st.values()):
                    continue
                ref = next(v for v in st.values() if v)
                f = lambda a, k: f"{st[a][k]:.3f}" if st.get(a) else "-"  # noqa: E731
                P(f"| {c} | {ref['ngt']} | " + " | ".join(f(a, "map") for a in ARMS) + " | " + " | ".join(f(a, "map50") for a in ARMS[:3]) + " | "
                  + " | ".join(f"{st[a]['R']:.3f} / {st[a]['P']:.3f}" if st.get(a) else "-" for a in ARMS[:3]) + " |")
                for a in ARMS:
                    if st.get(a):
                        res[a][c] = dict(map=st[a]["map"], map50=st[a]["map50"], R=st[a]["R"], P=st[a]["P"], ngt=st[a]["ngt"])
            classes = [c for c in classes if c in res["heron_int8"]]
            mm = {a: float(np.mean([res[a][c]["map"] for c in classes])) for a in ARMS}
            m50 = {a: float(np.mean([res[a][c]["map50"] for c in classes])) for a in ARMS}
            P("| **shared-class mean** | | " + " | ".join(f"**{mm[a]:.3f}**" for a in ARMS) + " | " + " | ".join(f"**{m50[a]:.3f}**" for a in ARMS[:3]) + " | | | |")
            extra = {}
            if ds == "dln":
                for a in ("heron_int8", "heron"):
                    extra[a] = float(np.mean([res[a][c]["map"] for c in classes + ["List-item"]]))
                P(f"\nheron 11-class mean (with List-item): int8 {extra['heron_int8']:.3f}, fp32 {extra['heron']:.3f}. "
                  "PP-DocLayoutV4 has no list class; List-item is excluded from every shared-class mean and V4's list items count as Text.")
            drop = collections.Counter(d[0] for i in ids for d in src["ppv4"][i]["dets"] if d[1] >= 0.5 and d[0] not in V4MAP)
            P(f"V4 detections (score >= 0.5) under dropped labels: {dict(drop.most_common())}.")
            fcls = [c for c in classes if c != "List-item"]
            F = {a: [page_f1(gt_dict(p, merge_list=(ds == 'dln')), r4_preds(src[a][p['id']], a, ds, merge_list=True), fcls) for p in pages] for a in ARMS}
            pv = {a: paired(F, a, "heron_int8") for a in ("ppv4", "ppv4x", "heron")}
            P(f"\nPaired per-page F1 (shared classes, Text+List-item merged, score >= 0.5, IoU 0.5): heron int8 {np.mean(F['heron_int8']):.4f}, "
              f"heron fp32 {np.mean(F['heron']):.4f}, V4 {np.mean(F['ppv4']):.4f}, V4 ext {np.mean(F['ppv4x']):.4f}.")
            for a in ("ppv4", "ppv4x", "heron"):
                P(f"- {NAMES[a]} - heron int8: {fmt_ci(pv[a]['diff'])}, Wilcoxon p {pv[a]['p']:.2g}; better on {pv[a]['better']} pages, worse on {pv[a]['worse']}.")
            P("\nCPU ms per page: " + "; ".join(f"{NAMES[a]} p50 {sp[a]['p50']:.0f} / mean {sp[a]['mean']:.0f}" for a in sp) + ".")
            S[ds] = dict(pages=len(pages), map=mm, map50=m50, per_class=res, paired=pv, speed=sp, heron11=extra or None)
            gkey = "src"
            groups = collections.defaultdict(list)
            for k, p in enumerate(pages):
                groups[p.get(gkey) or "unknown"].append(k)
            P(f"\n**Per {'document category' if ds == 'dln' else 'genre (data_source)'}**: shared-class mean mAP50-95 and paired page F1 vs heron int8")
            P("| group | pages | heron int8 | heron fp32 | V4 | V4 ext | V4 - int8 page F1 [95% CI] | fp32 - int8 page F1 [95% CI] |\n|---|---|---|---|---|---|---|---|")
            gs = {}
            for g in sorted(groups):
                ks = groups[g]
                if len(ks) < 5:
                    continue
                gp = [pages[k] for k in ks]
                vals = {}
                for a in ARMS:
                    aps = [ap_stats([(gt_dict(p), r4_preds(src[a][p["id"]], a, ds)) for p in gp], c, None) for c in classes]
                    aps = [x["map"] for x in aps if x]
                    vals[a] = float(np.mean(aps)) if aps else float("nan")
                b1 = boot([F["ppv4"][k] - F["heron_int8"][k] for k in ks])
                b2 = boot([F["heron"][k] - F["heron_int8"][k] for k in ks])
                gs[g] = dict(pages=len(ks), map=vals, v4_diff=list(b1), fp32_diff=list(b2))
                P(f"| {g} | {len(ks)} | {vals['heron_int8']:.3f} | {vals['heron']:.3f} | {vals['ppv4']:.3f} | {vals['ppv4x']:.3f} | {fmt_ci(b1)} | {fmt_ci(b2)} |")
            S[ds]["groups"] = gs
            continue
        # round-7/8 sets
        agn = ds == "m6doc"
        partial = pages[0].get("eval_classes")
        classes = ["Any"] if agn else (partial or R7_CLASSES)
        shown = classes + ([] if (agn or partial) else ["Any"])
        P("| class | GT boxes | " + " | ".join(f"{NAMES[a]} mAP" for a in ARMS) + " | " + " | ".join(f"{NAMES[a]} mAP50" for a in ARMS[:3])
          + " | " + " | ".join(f"{NAMES[a]} R / P" for a in ARMS[:3]) + " |")
        P("|" + "---|" * (2 + len(ARMS) + 6))
        for c in shown:
            ag = agn or c == "Any"
            st = {a: ap_stats([(gt_dict(p, ag), r7_preds(src[a][p["id"]], a, ag)) for p in pages], c, None) for a in ARMS}
            if not any(st.values()):
                continue
            ref = next(v for v in st.values() if v)
            P(f"| {c} | {ref['ngt']} | " + " | ".join(f"{st[a]['map']:.3f}" for a in ARMS) + " | " + " | ".join(f"{st[a]['map50']:.3f}" for a in ARMS[:3])
              + " | " + " | ".join(f"{st[a]['R']:.3f} / {st[a]['P']:.3f}" for a in ARMS[:3]) + " |")
            for a in ARMS:
                res[a][c] = dict(map=st[a]["map"], map50=st[a]["map50"], R=st[a]["R"], P=st[a]["P"], ngt=st[a]["ngt"])
        cl = [c for c in classes if c in res["heron_int8"]]
        mm = {a: float(np.mean([res[a][c]["map"] for c in cl])) for a in ARMS}
        if len(cl) > 1:
            P("| **mean over scored classes** | | " + " | ".join(f"**{mm[a]:.3f}**" for a in ARMS) + " | | | | | | |")
        F = {a: [page_f1(gt_dict(p, agn), r7_preds(src[a][p["id"]], a, agn), cl) for p in pages] for a in ARMS}
        pv = {a: paired(F, a, "heron_int8") for a in ("ppv4", "ppv4x", "heron")}
        P(f"\nPaired per-page F1 ({', '.join(cl)}; score >= 0.5, IoU 0.5): heron int8 {np.mean(F['heron_int8']):.4f}, heron fp32 {np.mean(F['heron']):.4f}, "
          f"V4 {np.mean(F['ppv4']):.4f}, V4 ext {np.mean(F['ppv4x']):.4f}.")
        for a in ("ppv4", "ppv4x", "heron"):
            P(f"- {NAMES[a]} - heron int8: {fmt_ci(pv[a]['diff'])}, Wilcoxon p {pv[a]['p']:.2g}; better on {pv[a]['better']} pages, worse on {pv[a]['worse']}.")
        P("\nCPU ms per page: " + "; ".join(f"{NAMES[a]} p50 {sp[a]['p50']:.0f} / mean {sp[a]['mean']:.0f}" for a in sp) + ".")
        S[ds] = dict(pages=len(pages), classes=cl, map=mm, per_class=res, paired=pv, speed=sp)
    # overall speed over every page of every set
    allsec = collections.defaultdict(list)
    for ds in S:
        if S[ds]:
            for a in ("heron_int8", "heron", "ppv4"):
                for p in glob.glob(os.path.join(dets, f"{ds}-{a}-*.jsonl")):
                    allsec[a] += [json.loads(x)["sec"] for x in open(p, encoding="utf-8") if x.strip()]
    if allsec:
        sp = {a: dict(n=len(v), p50=1000 * sorted(v)[len(v) // 2], mean=1000 * float(np.mean(v))) for a, v in allsec.items()}
        P("\n## CPU time over all pages\n")
        P("| model | pages | p50 ms | mean ms | mean vs heron int8 |\n|---|---|---|---|---|")
        for a in ("heron_int8", "heron", "ppv4"):
            P(f"| {NAMES[a]} | {sp[a]['n']} | {sp[a]['p50']:.0f} | {sp[a]['mean']:.0f} | {sp[a]['mean'] / sp['heron_int8']['mean']:.2f}x |")
        S["speed_all"] = sp
    text = "\n".join(L) + "\n"
    open(outp, "w", encoding="utf-8").write(text)
    json.dump(S, open(outj, "w"), indent=1, default=float)
    print(text)


if __name__ == "__main__":
    main()
