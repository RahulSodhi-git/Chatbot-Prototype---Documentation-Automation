from __future__ import annotations

import csv
import json
import re
from abc import ABC, abstractmethod
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .models import ParsedSection


class ParserError(RuntimeError):
    pass


class DocumentParser(ABC):
    @abstractmethod
    def parse(self, path: Path) -> list[ParsedSection]:
        raise NotImplementedError


class PlainTextParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        text = _read_text(path)
        return [ParsedSection(text=text, source_path=path, location="file")]


class DelimitedParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        delimiter = "\t" if path.suffix.casefold() == ".tsv" else ","
        sections: list[ParsedSection] = []
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            for number, row in enumerate(csv.reader(handle, delimiter=delimiter), start=1):
                text = " | ".join(cell.strip() for cell in row if cell.strip())
                if text:
                    sections.append(
                        ParsedSection(text=text, source_path=path, location=f"row {number}")
                    )
        return sections


class JsonParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        if path.suffix.casefold() == ".jsonl":
            sections = []
            for number, line in enumerate(_read_text(path).splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                    text = json.dumps(value, ensure_ascii=False, indent=2)
                except json.JSONDecodeError:
                    text = line
                sections.append(ParsedSection(text, path, f"line {number}"))
            return sections

        value = json.loads(_read_text(path))
        return _json_sections(value, path)


class NotebookParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        notebook = json.loads(_read_text(path))
        sections: list[ParsedSection] = []
        for index, cell in enumerate(notebook.get("cells", []), start=1):
            source = cell.get("source", [])
            text = "".join(source) if isinstance(source, list) else str(source)
            text = text.strip()
            if text:
                cell_type = str(cell.get("cell_type", "unknown"))
                sections.append(
                    ParsedSection(
                        text=text,
                        source_path=path,
                        location=f"cell {index}",
                        metadata={"cell_type": cell_type},
                    )
                )
        return sections


class HtmlTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._ignored_depth += 1
        elif tag in {"p", "div", "section", "article", "br", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif tag in {"p", "div", "section", "article", "li"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            self.parts.append(data)


class HtmlParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        extractor = HtmlTextExtractor()
        extractor.feed(_read_text(path))
        text = _normalize_text(" ".join(extractor.parts))
        return [ParsedSection(text=text, source_path=path, location="page")]


class PdfParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ParserError("Install pypdf to read PDF files") from exc
        sections = []
        for number, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = _normalize_text(page.extract_text() or "")
            if text:
                sections.append(ParsedSection(text, path, f"page {number}", {"page": number}))
        return sections


class DocxParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        try:
            from docx import Document
        except ImportError as exc:
            raise ParserError("Install python-docx to read Word files") from exc
        document = Document(str(path))
        sections: list[ParsedSection] = []
        for number, paragraph in enumerate(document.paragraphs, start=1):
            text = _normalize_text(paragraph.text)
            if text:
                style = paragraph.style.name if paragraph.style else ""
                sections.append(
                    ParsedSection(text, path, f"paragraph {number}", {"style": style})
                )
        for number, table in enumerate(document.tables, start=1):
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            text = _normalize_text("\n".join(rows))
            if text:
                sections.append(ParsedSection(text, path, f"table {number}"))
        return sections


class XlsxParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ParserError("Install openpyxl to read Excel files") from exc
        workbook = load_workbook(path, read_only=True, data_only=True)
        sections: list[ParsedSection] = []
        try:
            for sheet in workbook.worksheets:
                for number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                    values = [str(value).strip() for value in row if value not in (None, "")]
                    if values:
                        sections.append(
                            ParsedSection(
                                " | ".join(values),
                                path,
                                f"sheet {sheet.title}, row {number}",
                                {"sheet": sheet.title, "row": number},
                            )
                        )
        finally:
            workbook.close()
        return sections


class PptxParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        try:
            from pptx import Presentation
        except ImportError as exc:
            raise ParserError("Install python-pptx to read PowerPoint files") from exc
        sections = []
        for number, slide in enumerate(Presentation(str(path)).slides, start=1):
            text = _normalize_text("\n".join(
                shape.text for shape in slide.shapes if hasattr(shape, "text") and shape.text.strip()
            ))
            if text:
                sections.append(ParsedSection(text, path, f"slide {number}", {"slide": number}))
        return sections


class ImageOcrParser(DocumentParser):
    def parse(self, path: Path) -> list[ParsedSection]:
        try:
            import pytesseract
            from PIL import Image
        except ImportError as exc:
            raise ParserError("Install the OCR extras and Tesseract to read images") from exc
        with Image.open(path) as image:
            text = _normalize_text(pytesseract.image_to_string(image))
        return [ParsedSection(text, path, "image OCR")] if text else []


class ParserRegistry:
    def __init__(self) -> None:
        text_extensions = {
            ".txt", ".md", ".rst", ".xml", ".yaml", ".yml", ".py", ".js", ".jsx",
            ".ts", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp", ".cs", ".go",
            ".rs", ".sql", ".sh", ".ps1", ".bat", ".toml", ".ini", ".cfg",
            ".properties", ".log",
        }
        self._parsers: dict[str, DocumentParser] = {ext: PlainTextParser() for ext in text_extensions}
        self._parsers.update(
            {
                ".csv": DelimitedParser(), ".tsv": DelimitedParser(),
                ".json": JsonParser(), ".jsonl": JsonParser(), ".ipynb": NotebookParser(),
                ".html": HtmlParser(), ".htm": HtmlParser(), ".pdf": PdfParser(),
                ".docx": DocxParser(), ".xlsx": XlsxParser(), ".pptx": PptxParser(),
            }
        )
        for ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            self._parsers[ext] = ImageOcrParser()

    def parse(self, path: Path) -> list[ParsedSection]:
        parser = self._parsers.get(path.suffix.casefold())
        if parser is None:
            raise ParserError(f"No parser registered for {path.suffix}")
        try:
            return [section for section in parser.parse(path) if section.text.strip()]
        except ParserError:
            raise
        except Exception as exc:
            raise ParserError(f"Could not parse {path}: {exc}") from exc


def _read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _json_sections(value: Any, path: Path, prefix: str = "root") -> list[ParsedSection]:
    if isinstance(value, dict):
        sections = []
        for key, child in value.items():
            sections.extend(_json_sections(child, path, f"{prefix}.{key}"))
        return sections
    if isinstance(value, list):
        sections = []
        for index, child in enumerate(value):
            sections.extend(_json_sections(child, path, f"{prefix}[{index}]"))
        return sections
    return [ParsedSection(text=f"{prefix}: {value}", source_path=path, location=prefix)]

