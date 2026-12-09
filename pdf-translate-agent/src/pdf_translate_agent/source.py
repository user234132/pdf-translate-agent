"""Read text from PDF pages, optionally using local OCR on textless pages."""

import unicodedata
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


class PdfSourceError(Exception):
    """The source PDF or its text could not be read."""


@dataclass(frozen=True)
class SourcePage:
    number: int
    text: str
    used_ocr: bool = False


def _clean_text(text: str | None) -> str:
    value = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()
    if any(
        not ch.isspace() and ch != "\ufffd" and not unicodedata.category(ch).startswith("C")
        for ch in value
    ):
        return value
    return ""


def _ocr_blank_pages(path: Path, pages: Sequence[SourcePage], lang: str) -> list[SourcePage]:
    try:
        import pypdfium2 as pdfium
        import pytesseract
    except (ImportError, OSError) as exc:
        raise PdfSourceError(
            'OCR dependencies are unavailable. Install them with pip install ".[ocr]".'
        ) from exc

    requested = [code.strip() for code in lang.split("+")]
    if not all(requested):
        raise PdfSourceError("Use '+' between Tesseract language codes, for example --ocr-lang chi_sim+eng.")
    try:
        installed = set(pytesseract.get_languages(config=""))
    except pytesseract.TesseractNotFoundError as exc:
        raise PdfSourceError("Install Tesseract and add it to PATH, then run 'tesseract --version'.") from exc
    except (OSError, RuntimeError) as exc:
        raise PdfSourceError("Could not read Tesseract language data. Check 'tesseract --list-langs'.") from exc
    missing = sorted(set(requested) - installed)
    if missing:
        raise PdfSourceError(
            "Missing Tesseract language data: "
            + ", ".join(missing)
            + ". Install the missing data or set --ocr-lang to languages in 'tesseract --list-langs'."
        )

    result = list(pages)
    number = None
    try:
        with path.open("rb") as stream, closing(pdfium.PdfDocument(stream)) as document:
            for index, source in enumerate(pages):
                if source.text:
                    continue
                number = source.number
                with closing(document[index]) as page:
                    # Use 300 DPI for typical pages, but bound the memory needed for oversized ones.
                    scale = min(300 / 72, 4096 / max(page.get_size()))
                    with closing(page.render(scale=scale, grayscale=True)) as bitmap:
                        with bitmap.to_pil() as image:
                            text = pytesseract.image_to_string(
                                image, lang="+".join(requested), timeout=90
                            )
                result[index] = SourcePage(number, _clean_text(text), used_ocr=True)
    except Exception as exc:
        location = f" on source page {number}" if number is not None else ""
        raise PdfSourceError(f"OCR failed{location}. Check the source PDF and Tesseract installation.") from exc
    return result


def read_pages(
    path: Path, *, ocr: bool = False, ocr_lang: str = "chi_sim+chi_tra+eng"
) -> list[SourcePage]:
    """Return one record per source page, including blank pages."""
    pages = []
    try:
        with path.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise PdfSourceError("Could not read the source PDF. The file may be damaged or not a PDF.")
            stream.seek(0)
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise PdfSourceError("The PDF is encrypted. Save an unlocked copy and try again.")
            for number, page in enumerate(reader.pages, 1):
                try:
                    pages.append(SourcePage(number, _clean_text(page.extract_text())))
                except Exception as exc:
                    raise PdfSourceError(f"Could not extract text from source page {number}.") from exc
    except PdfSourceError:
        raise
    except OSError as exc:
        raise PdfSourceError("Could not open the source PDF. Check that the file exists and is readable.") from exc
    except Exception as exc:
        raise PdfSourceError("Could not read the source PDF. The file may be damaged or not a PDF.") from exc

    if ocr and any(not page.text for page in pages):
        return _ocr_blank_pages(path, pages, ocr_lang)
    return pages
