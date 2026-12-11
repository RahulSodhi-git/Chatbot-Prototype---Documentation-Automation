"""Extract searchable text and source regions from technical PDFs."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import pymupdf


CAPTION = re.compile(r"^(fig(?:ure)?\.?|table)\s+(?:[A-Z]?\d+)\b", re.I)
HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z]|abstract\b|references\b|appendix\b)", re.I
)
MATH = re.compile(r"[=∑∫√≈≠≤≥∂∇]|\([0-9]+[a-z]?\)$")


@dataclass
class Element:
    kind: str
    text: str
    page: int
    bounds: tuple[float, float, float, float]
    section: str = ""
    end_page: int = 0
    end_bounds: tuple[float, float, float, float] | None = None
    asset: str = ""


def reading_order(elements: list[Element], width: float) -> list[Element]:
    """Read each column top-to-bottom between full-width elements."""
    middle = width / 2
    gutter = width * 0.025
    left = [e for e in elements if e.bounds[2] <= middle + gutter]
    right = [e for e in elements if e.bounds[0] >= middle - gutter]
    if not any(len(e.text) >= 70 for e in left) or not any(len(e.text) >= 70 for e in right):
        return sorted(elements, key=lambda e: (e.bounds[1], e.bounds[0]))

    pending = sorted(left + [e for e in right if e not in left], key=lambda e: e.bounds[1])
    separators = sorted(
        (e for e in elements if e not in left and e not in right), key=lambda e: e.bounds[1]
    )
    ordered = []
    for separator in [*separators, None]:
        boundary = separator.bounds[1] if separator else float("inf")
        band = [e for e in pending if e.bounds[1] < boundary]
        pending = [e for e in pending if e.bounds[1] >= boundary]
        ordered.extend(sorted(band, key=lambda e: (e.bounds[0] >= middle - gutter, e.bounds[1])))
        if separator:
            ordered.append(separator)
    return ordered


def save_region(page, rect, asset_root: Path, fingerprint: str) -> str:
    clip = rect & page.rect
    asset = hashlib.sha256(f"{fingerprint}:{page.number}:{tuple(clip)}".encode()).hexdigest()
    path = asset_root / f"{asset}.png"
    if not path.exists():
        scale = min(2, 1600 / max(clip.width, clip.height, 1))
        page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip).save(path)
    return asset


def page_elements(page, asset_root: Path, fingerprint: str, tessdata: Path | None) -> list[Element]:
    number = page.number + 1
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    blocks = page.get_text("dict", flags=flags)["blocks"]
    if tessdata and sum(len(b["lines"]) for b in blocks) < 3:
        ocr = page.get_textpage_ocr(language="eng", dpi=150, full=True, tessdata=str(tessdata))
        blocks = page.get_text("dict", textpage=ocr)["blocks"]
    sizes = [s["size"] for b in blocks for line in b["lines"] for s in line["spans"] if s["text"].strip()]
    typical = median(sizes) if sizes else 10
    elements = []
    for block in blocks:
        lines = ["".join(s["text"] for s in line["spans"]).strip() for line in block["lines"]]
        text = " ".join(line for line in lines if line)
        if not text:
            continue
        top, bottom = block["bbox"][1], block["bbox"][3]
        if (top < page.rect.height * 0.06 or bottom > page.rect.height * 0.96) and text.isdigit():
            continue
        spans = [span for line in block["lines"] for span in line["spans"] if span["text"].strip()]
        large = median([s["size"] for s in spans]) >= typical * 1.16
        bold = any(s["flags"] & pymupdf.TEXT_FONT_BOLD for s in spans)
        kind = "paragraph"
        if CAPTION.match(text):
            kind = "caption"
        elif len(text) < 115 and len(lines) <= 2 and (large or (bold and HEADING.match(text))):
            kind = "heading"
        elif len(text) < 240 and MATH.search(text) and (
            text.count("=") > 0 or bool(re.search(r"[∑∫√≈≠≤≥∂∇]", text))
        ):
            kind = "equation"
        elif re.match(r"^(?:[•▪◦]|\([a-z0-9]+\))\s", text):
            kind = "list"
        elements.append(Element(kind, text, number, tuple(block["bbox"])))

    drawings = page.get_drawings()
    if (4 <= len(drawings) <= 1200 or any(
        e.kind == "caption" and e.text.lower().startswith("table") for e in elements
    )):
        for table in page.find_tables(paths=drawings).tables:
            rows = table.extract()
            if not rows or len(rows) < 2:
                continue
            names = table.header.names if table.header else rows[0]
            body = rows if table.header and table.header.external else rows[1:]
            lines = []
            for row in body:
                cells = [f"{name}: {value}" if name else str(value) for name, value in zip(names, row) if value]
                if cells:
                    lines.append(" | ".join(cells))
            if not lines:
                continue
            rect = pymupdf.Rect(table.bbox)
            elements = [
                e for e in elements if e.kind == "caption"
                or not rect.contains(pymupdf.Rect(e.bounds).top_left)
            ]
            asset = save_region(page, rect, asset_root, fingerprint)
            elements.append(Element("table", "\n".join(lines), number, tuple(rect), asset=asset))

    figures = [e for e in elements if e.kind == "caption" and e.text.lower().startswith("fig")]
    images = [pymupdf.Rect(info["bbox"]) & page.rect for info in page.get_image_info()]
    images = [r for r in images if r.width >= 48 and r.height >= 36 and r.get_area() < page.rect.get_area() * 0.9]
    vector_regions = page.cluster_drawings(drawings=drawings) if figures and len(drawings) < 1200 else []
    for caption in figures:
        cap = pymupdf.Rect(caption.bounds)
        candidates = [
            rect for rect in vector_regions
            if rect.width >= 48 and rect.height >= 25 and 0 <= cap.y0 - rect.y1
            and min(cap.x1, rect.x1) > max(cap.x0, rect.x0)
        ]
        candidates.sort(key=lambda rect: rect.y1, reverse=True)
        if candidates and cap.y0 - candidates[0].y1 < 100:
            region = pymupdf.Rect(candidates[0])
            for rect in candidates[1:]:
                overlap = min(region.x1, rect.x1) - max(region.x0, rect.x0)
                if 0 <= region.y0 - rect.y1 <= 48 and overlap >= min(region.width, rect.width) * 0.5:
                    region |= rect
            region = pymupdf.Rect(
                min(cap.x0, region.x0), region.y0 - 8,
                max(cap.x1, region.x1), min(cap.y0, region.y1 + 12),
            ) & page.rect
            if not any((image & region).get_area() > region.get_area() * 0.5 for image in images):
                images.append(region)
    for region in images:
        matching = [
            e for e in figures if min(e.bounds[2], region.x1) > max(e.bounds[0], region.x0)
            and -8 <= e.bounds[1] - region.y1 <= 100
        ]
        caption = min(matching, key=lambda e: abs(e.bounds[1] - region.y1)).text if matching else ""
        labels = page.get_text("text", clip=region).strip()
        if tessdata and not labels:
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), clip=region)
            with pymupdf.open(
                stream=pixmap.pdfocr_tobytes(language="eng", tessdata=str(tessdata)), filetype="pdf"
            ) as recognized:
                labels = recognized[0].get_text().strip()
        text = "\n".join(part for part in (caption, labels) if part) or "Figure without a text caption."
        asset = save_region(page, region, asset_root, fingerprint)
        elements.append(Element("figure", text, number, tuple(region), asset=asset))
    return reading_order(elements, page.rect.width)


def extract_pdf(
    path: Path, asset_root: Path, fingerprint: str, tessdata: Path | None
) -> list[Element]:
    """Preserve sections, visual evidence, and likely continuations across pages."""
    section = ""
    result: list[Element] = []
    with pymupdf.open(path) as pdf:
        for page in pdf:
            elements = page_elements(page, asset_root, fingerprint, tessdata)
            if result and elements:
                last, first = result[-1], elements[0]
                previous_height = pdf[page.number - 1].rect.height if page.number else 0
                if (
                    last.kind == first.kind == "paragraph"
                    and last.page == first.page - 1
                    and last.bounds[3] > previous_height * 0.76
                    and first.bounds[1] < page.rect.height * 0.24
                    and not re.search(r"[.!?;:]\s*$", last.text)
                    and first.text[0].islower()
                ):
                    last.text += " " + first.text
                    last.end_page = first.page
                    last.end_bounds = first.bounds
                    elements = elements[1:]
            for element in elements:
                if element.kind == "heading":
                    section = element.text
                element.section = section
                result.append(element)
    return result
