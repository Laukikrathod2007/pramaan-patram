#!/usr/bin/env python3
"""Pre-render the 84 synthetic documents (dataset v2) to page images, locally.

    python3 render_images.py [--data data/documents.jsonl]
                             [--out-dir data/images]

Why: kaggle_smoke.py's fallback render uses Pillow's default font,
which has no Devanagari glyphs -- Hindi/Marathi headings would show
as boxes on Kaggle and a font artefact would look like a model miss.
Rendering here, where Noto Sans Devanagari is installed, and shipping
data/images/ with the project upload removes fonts from the Kaggle
run entirely. kaggle_smoke.py prefers these pre-rendered PNGs.

rendered_text is preserved EXACTLY (degraded values like 14O / 4.S and
injected fake field lines included); only image-space degradations
are applied per variant: skew rotate, blur gaussian, low_contrast
grey text, handwriting_style oblique shear (no cursive font on this
machine -- see manifest note), low_light darkened page, stamp_overlap
a rotated synthetic-stamp overlay across the page middle. Other
variants are already encoded in the text and render clean. These are
proxies, not reproductions of real stamp ink or phone-photo lighting.

Stdlib + Pillow only. Deterministic: same dataset + same fonts =>
same PNG bytes and same manifest (no timestamps).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PAGE_WIDTH = 1240
MARGIN = 80
FONT_SIZE = 30
TITLE_SIZE = 34
LINE_HEIGHT = 46
SKEW_DEGREES = 2.5
BLUR_RADIUS = 1.8
LOW_CONTRAST_FILL = (168, 168, 168)
TEXT_FILL = (20, 20, 20)
HANDWRITING_SHEAR = 0.12  # oblique slant; no cursive font available

# (regular, bold) candidates, most-preferred first.
DEVANAGARI_CANDIDATES = [
    ("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
     "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf"),
    ("/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Regular.ttf",
     "/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Bold.ttf"),
]
LATIN_CANDIDATES = [
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
     "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
     "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
]


def _fc_list(pattern: str) -> list[str]:
    """Font file paths matching an fc-list pattern ([] if unavailable)."""
    if not shutil.which("fc-list"):
        return []
    try:
        out = subprocess.run(["fc-list", pattern, "file"],
                             capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.split(":")[0].strip() for line in out.stdout.splitlines()
            if line.strip()]


def find_fonts() -> dict:
    """Locate Devanagari + Latin fonts; warn loudly if Devanagari absent.

    Noto Sans Devanagari has no Latin letters and Noto Sans has no
    Devanagari, so both are needed and text is drawn in per-script
    runs. Returns {"devanagari": (reg, bold)|None, "latin": (...)|None,
    "cursive": path|None}.
    """
    deva = next(((r, b) for r, b in DEVANAGARI_CANDIDATES
                 if Path(r).is_file()), None)
    if deva is None:
        hits = [p for p in _fc_list(":lang=hi")
                if "Devanagari" in p and "Regular" in p]
        if hits:
            reg = sorted(hits)[0]
            bold = reg.replace("Regular", "Bold")
            deva = (reg, bold if Path(bold).is_file() else reg)
    latin = next(((r, b) for r, b in LATIN_CANDIDATES
                  if Path(r).is_file()), None)
    if latin is None:
        hits = [p for p in _fc_list("Noto Sans") if p.endswith("-Regular.ttf")]
        if hits:
            reg = sorted(hits)[0]
            bold = reg.replace("Regular", "Bold")
            latin = (reg, bold if Path(bold).is_file() else reg)
    cursive_hits = [p for p in _fc_list("")
                    if any(k in Path(p).name.lower()
                           for k in ("cursive", "handwriting", "comic"))]
    if deva is None:
        print("WARNING: no Devanagari-capable font found (checked common "
              "paths and fc-list). Hindi/Marathi text WILL render as "
              "boxes. Install fonts-noto (Noto Sans Devanagari) and "
              "re-run before trusting any hi/mr image.", file=sys.stderr)
    if latin is None:
        print("WARNING: no Latin TTF font found; falling back to "
              "Pillow's tiny default font.", file=sys.stderr)
    return {"devanagari": deva, "latin": latin,
            "cursive": sorted(cursive_hits)[0] if cursive_hits else None}


def _is_devanagari(ch: str) -> bool:
    return "\u0900" <= ch <= "\u097f" or ch in ("\u200c", "\u200d")


def script_runs(line: str) -> list[tuple[str, bool]]:
    """Split a line into (text, is_devanagari) runs.

    Neutral characters (spaces, punctuation, digits) join the
    surrounding run when both sides agree, else the Latin run, so
    Devanagari words keep their shaping context (libraqm) intact.
    """
    if not line:
        return []
    kinds = []
    for ch in line:
        if _is_devanagari(ch):
            kinds.append(True)
        elif ch.isalpha():
            kinds.append(False)
        else:
            kinds.append(None)
    for i, kind in enumerate(kinds):
        if kind is None:
            prev = next((kinds[j] for j in range(i - 1, -1, -1)
                         if kinds[j] is not None), None)
            nxt = next((kinds[j] for j in range(i + 1, len(kinds))
                        if kinds[j] is not None), None)
            kinds[i] = bool(prev and nxt)
    runs: list[tuple[str, bool]] = []
    for ch, kind in zip(line, kinds):
        if runs and runs[-1][1] == kind:
            runs[-1] = (runs[-1][0] + ch, kind)
        else:
            runs.append((ch, kind))
    return runs


class Renderer:
    """Draws rendered_text at document scale with per-script fonts."""

    def __init__(self, fonts: dict):
        from PIL import ImageFont
        self.fonts = fonts
        self._cache: dict[tuple, object] = {}
        self._ImageFont = ImageFont

    def font(self, devanagari: bool, bold: bool, size: int):
        key = (devanagari, bold, size)
        if key not in self._cache:
            pair = (self.fonts["devanagari"] if devanagari
                    else self.fonts["latin"]) or self.fonts["latin"] \
                or self.fonts["devanagari"]
            if pair is None:
                self._cache[key] = self._ImageFont.load_default()
            else:
                path = pair[1] if bold and Path(pair[1]).is_file() else pair[0]
                self._cache[key] = self._ImageFont.truetype(path, size)
        return self._cache[key]

    def text_width(self, draw, line: str, bold: bool, size: int) -> float:
        return sum(draw.textlength(text, font=self.font(deva, bold, size))
                   for text, deva in script_runs(line))

    def wrap(self, draw, line: str, bold: bool, size: int,
             max_width: float) -> list[str]:
        """Word-wrap one source line to fit; text content unchanged."""
        if self.text_width(draw, line, bold, size) <= max_width:
            return [line]
        out, current = [], ""
        for word in line.split(" "):
            trial = f"{current} {word}" if current else word
            if current and self.text_width(draw, trial, bold, size) > max_width:
                out.append(current)
                current = word
            else:
                current = trial
        if current:
            out.append(current)
        return out or [""]

    def render(self, doc: dict):
        from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
        # First pass on a scratch image to measure wrapping.
        scratch = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        max_width = PAGE_WIDTH - 2 * MARGIN
        display: list[tuple[str, bool, int]] = []  # (text, bold, size)
        for i, raw in enumerate(doc["rendered_text"].splitlines()):
            bold, size = (True, TITLE_SIZE) if i == 0 else (False, FONT_SIZE)
            for piece in self.wrap(scratch, raw, bold, size, max_width):
                display.append((piece, bold, size))
        height = 2 * MARGIN + LINE_HEIGHT * len(display)
        img = Image.new("RGB", (PAGE_WIDTH, height), "white")
        draw = ImageDraw.Draw(img)
        fill = (LOW_CONTRAST_FILL if doc["variant"] == "low_contrast"
                else TEXT_FILL)
        for i, (line, bold, size) in enumerate(display):
            baseline = MARGIN + size + i * LINE_HEIGHT
            x = float(MARGIN)
            for text, deva in script_runs(line):
                font = self.font(deva, bold, size)
                draw.text((x, baseline), text, font=font, fill=fill,
                          anchor="ls")
                x += draw.textlength(text, font=font)
        variant = doc["variant"]
        if variant == "skew":
            img = img.rotate(SKEW_DEGREES, expand=True, fillcolor="white",
                       resample=Image.BILINEAR)
        elif variant == "blur":
            img = img.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))
        elif variant == "handwriting_style":
            # No cursive font on this machine (checked fc-list): an
            # oblique shear is the honest approximation, noted in the
            # manifest. Tops lean right like italic handwriting.
            extra = int(HANDWRITING_SHEAR * img.height) + 1
            img = img.transform(
                (img.width + extra, img.height), Image.AFFINE,
                (1, HANDWRITING_SHEAR, -HANDWRITING_SHEAR * img.height,
                 0, 1, 0), resample=Image.BILINEAR, fillcolor="white")
        elif variant == "low_light":
            img = ImageEnhance.Brightness(img).enhance(0.45)
        elif variant == "stamp_overlap":
            # Rotated stamp overlay across the middle lines, drawn on a
            # transparent layer so text underneath is obscured, not
            # replaced. Deterministic geometry.
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            odraw = ImageDraw.Draw(overlay)
            cx, cy = img.width // 2, img.height // 2
            box = (cx - 330, cy - 55, cx + 330, cy + 55)
            odraw.rectangle(box, outline=(160, 0, 0, 190), width=6)
            odraw.text((cx, cy), "SYNTHETIC STAMP",
                       font=self.font(False, True, 44),
                       fill=(160, 0, 0, 190), anchor="mm")
            overlay = overlay.rotate(12, resample=Image.BILINEAR)
            img = Image.alpha_composite(img.convert("RGBA"), overlay)
            img = img.convert("RGB")
        return img


def font_label(fonts: dict) -> str:
    def name(pair):
        return Path(pair[0]).name if pair else "MISSING"
    label = (f"devanagari={name(fonts['devanagari'])} "
             f"latin={name(fonts['latin'])}")
    if fonts["cursive"]:
        label += f" cursive={Path(fonts['cursive']).name}"
    else:
        label += (" handwriting_style=oblique-shear "
                  "(no cursive font found)")
    return label


def render_all(data_path: Path, out_dir: Path) -> dict:
    docs = [json.loads(line) for line in
            data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fonts = find_fonts()
    renderer = Renderer(fonts)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = font_label(fonts)
    entries = []
    for doc in docs:
        img = renderer.render(doc)
        path = out_dir / f"{doc['doc_id']}.png"
        img.save(path, format="PNG")
        entries.append({
            "doc_id": doc["doc_id"],
            "language": doc["language"],
            "variant": doc["variant"],
            "file": path.name,
            "width": img.width,
            "height": img.height,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
            "font": label,
        })
    manifest = {
        "source": data_path.name,
        "count": len(entries),
        "page_width_px": PAGE_WIDTH,
        "font_size_px": FONT_SIZE,
        "title_size_px": TITLE_SIZE,
        "font": label,
        "note": ("Pre-rendered locally so the Kaggle GPU run needs no "
                 "font install; rendered_text preserved exactly, "
                 "variant degradations applied in image space only."),
        "images": entries,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path,
                    default=ROOT / "data" / "documents.jsonl")
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "data" / "images")
    args = ap.parse_args()
    manifest = render_all(args.data, args.out_dir)
    total = sum(e["bytes"] for e in manifest["images"])
    print(f"Rendered {manifest['count']} images to {args.out_dir} "
          f"({total / 1024:.0f} KiB total)")
    print(f"Font: {manifest['font']}")
    print(f"Manifest: {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
