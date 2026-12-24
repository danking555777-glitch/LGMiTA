"""Extract every image from a .docx (in document order) and build a PDF.

Each page holds one figure, scaled to fit an A4-landscape page, with the nearest
preceding paragraph as a caption line at the top of the page.

Usage:
    python tools/docx_images_to_pdf.py \
        --docx docs/P3-Free_HR-LGMiTA_模型结构逐步流程图详解.docx \
        --out-dir docs/figs_export \
        --pdf docs/P3-Free_HR-LGMiTA_模型结构逐步流程图汇总.pdf
"""
from __future__ import annotations

import argparse
import io
import os
import re
import zipfile

from PIL import Image, ImageDraw, ImageFont

PAGE_W, PAGE_H = 1754, 1240  # A4 landscape at ~150 dpi
MARGIN = 40
TITLE_H = 56


def para_text(para_xml: str) -> str:
    return "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", para_xml)).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pdf", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    z = zipfile.ZipFile(args.docx)
    rels = z.read("word/_rels/document.xml.rels").decode("utf-8", errors="ignore")
    relmap = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels))
    xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
    paras = re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)

    items = []
    texts = [para_text(pa) for pa in paras]
    heading_re = re.compile(r"^\s*\d+(\.\d+)*[\.、]?\s*\S")
    for i, pa in enumerate(paras):
        embeds = re.findall(r'r:embed="(rId\d+)"', pa)
        if not embeds:
            continue
        # nearest preceding heading-like paragraph (e.g. "6.1 AIFI（...）")
        caption = ""
        for j in range(i - 1, max(-1, i - 30), -1):
            t = texts[j]
            if not t:
                continue
            if heading_re.match(t) and len(t) <= 90:
                caption = t
                break
        if not caption:
            for j in range(i - 1, max(-1, i - 6), -1):
                if texts[j]:
                    caption = texts[j]
                    break
        for rid in embeds:
            target = relmap.get(rid)
            if target:
                items.append({"media": "word/" + target.replace("\\", "/"),
                              "caption": caption})
    print(f"found {len(items)} images")

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 26)
    except Exception:
        font = ImageFont.load_default()

    pages = []
    for idx, it in enumerate(items, 1):
        data = z.read(it["media"])
        img = Image.open(io.BytesIO(data)).convert("RGB")
        ext = os.path.splitext(it["media"])[1] or ".png"
        out_img = os.path.join(args.out_dir, f"fig{idx:02d}{ext}")
        img.save(out_img)
        # page
        page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
        draw = ImageDraw.Draw(page)
        caption = it["caption"] or f"Figure {idx}"
        # shrink caption font if too long
        cap_font = font
        while cap_font.size > 14:
            bbox = draw.textbbox((0, 0), caption, font=cap_font)
            if bbox[2] - bbox[0] <= PAGE_W - 2 * MARGIN:
                break
            cap_font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", cap_font.size - 2)
        draw.text((MARGIN, 14), f"{idx}. {caption}", fill="black", font=cap_font)
        avail_w = PAGE_W - 2 * MARGIN
        avail_h = PAGE_H - MARGIN - TITLE_H
        scale = min(avail_w / img.width, avail_h / img.height, 1.0)
        nw, nh = max(1, int(img.width * scale)), max(1, int(img.height * scale))
        resized = img.resize((nw, nh), Image.LANCZOS)
        x = (PAGE_W - nw) // 2
        y = TITLE_H + (avail_h - nh) // 2
        page.paste(resized, (x, y))
        pages.append(page)
        print(f"  {idx:02d} {it['media']} -> {out_img} | {it['caption'][:60]}")

    if not pages:
        print("no images found")
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.pdf)) or ".", exist_ok=True)
    pages[0].save(args.pdf, save_all=True, append_images=pages[1:], resolution=150.0)
    print(f"wrote {args.pdf} ({len(pages)} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
