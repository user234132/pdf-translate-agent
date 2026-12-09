"""Lay out translated text as a new, searchable PDF."""

from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import category
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont, TTFError
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Flowable, HRFlowable, Paragraph, SimpleDocTemplate
from reportlab.platypus.doctemplate import LayoutError


_MARGIN = 52
_TITLE = "English Translation"
_FOREGROUND = HexColor("#17232B")
_ACCENT = HexColor("#145F62")
_MUTED = HexColor("#52616B")
_LINE = HexColor("#D1DBDF")


class PdfWriteError(Exception):
    """The translated PDF could not be written."""


@dataclass(frozen=True)
class TranslatedPage:
    source_page: int
    text: str


def _font_names() -> tuple[str, str]:
    module_dir = Path(__file__).resolve().parent
    for directory in (
        module_dir / "assets" / "fonts",
        module_dir.parent.parent / "assets" / "fonts",
    ):
        path = directory / "DejaVuSans.ttf"
        if not path.is_file():
            continue
        regular = "PdfTranslateDejaVu"
        if regular not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(regular, str(path)))
        bold_path = directory / "DejaVuSans-Bold.ttf"
        if not bold_path.is_file():
            return regular, regular
        bold = "PdfTranslateDejaVuBold"
        if bold not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(bold, str(bold_path)))
        return regular, bold
    return "Helvetica", "Helvetica-Bold"


def _clean_line(line: str) -> str:
    return "".join(
        char for char in line if char == "\t" or category(char) not in {"Cc", "Cs"}
    ).strip()


def _paragraph_markup(text: str) -> Iterator[str]:
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = _clean_line(raw_line)
        if line:
            # ReportLab interprets XML-like tags; document text is always literal.
            lines.append(escape(line))
        elif lines:
            yield "<br/>".join(lines)
            lines.clear()
    if lines:
        yield "<br/>".join(lines)


def _story(
    pages: Sequence[TranslatedPage], title: str, regular: str, bold: str
) -> list[Flowable]:
    title_style = ParagraphStyle(
        "DocumentTitle", fontName=bold, fontSize=27, leading=32,
        textColor=_FOREGROUND, spaceAfter=12, keepWithNext=True,
    )
    heading_style = ParagraphStyle(
        "SourcePage", fontName=bold, fontSize=12, leading=16,
        textColor=_ACCENT, spaceBefore=14, spaceAfter=7, keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "TranslationBody", fontName=regular, fontSize=10.5, leading=16,
        textColor=_FOREGROUND, spaceAfter=8, splitLongWords=True, allowWidows=False,
    )
    empty_style = ParagraphStyle("EmptyPage", parent=body_style, textColor=_MUTED)

    story: list[Flowable] = [
        Paragraph(escape(title), title_style),
        HRFlowable(width="100%", color=_LINE, thickness=0.7),
    ]
    for page in pages:
        story.append(Paragraph(f"Source page {page.source_page}", heading_style))
        paragraphs = list(_paragraph_markup(page.text))
        if paragraphs:
            story.extend(Paragraph(paragraph, body_style) for paragraph in paragraphs)
        else:
            story.append(Paragraph("[No text was available for translation.]", empty_style))
    return story


def _footer(canvas: Canvas, doc: SimpleDocTemplate, font_name: str) -> None:
    left = _MARGIN + 6  # Align with SimpleDocTemplate's padded text frame.
    right = A4[0] - left
    canvas.saveState()
    canvas.setStrokeColor(_LINE)
    canvas.setLineWidth(0.6)
    canvas.line(left, 43, right, 43)
    canvas.setFillColor(_MUTED)
    canvas.setFont(font_name, 8)
    canvas.drawString(left, 28, "Chinese to English")
    canvas.drawRightString(right, 28, f"Page {doc.page}")
    canvas.restoreState()


def write_translated_pdf(
    pages: Sequence[TranslatedPage], output_path: Path, *, title: str = _TITLE
) -> None:
    """Write and atomically replace the destination only if the new PDF builds."""
    if not pages:
        raise PdfWriteError("There are no source pages to write.")
    for page in pages:
        if type(page.source_page) is not int or page.source_page < 1:
            raise PdfWriteError("Source page numbers must be positive integers.")

    display_title = " ".join(_clean_line(line) for line in title.splitlines()).strip() or _TITLE
    temporary_path = None
    try:
        regular, bold = _font_names()
        story = _story(pages, display_title, regular, bold)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="wb", prefix=".pdf-translate-", suffix=".tmp",
            dir=output_path.parent, delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            doc = SimpleDocTemplate(
                stream, pagesize=A4, title=display_title, author="PDF Translate Agent",
                subject="Chinese-to-English translation", pageCompression=1,
                leftMargin=_MARGIN, rightMargin=_MARGIN,
                topMargin=_MARGIN, bottomMargin=_MARGIN,
            )

            def draw_footer(canvas: Canvas, document: SimpleDocTemplate) -> None:
                _footer(canvas, document, regular)

            doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
        temporary_path.replace(output_path)
    except (LayoutError, TTFError):
        raise PdfWriteError("Could not lay out the English PDF. Check the text and fonts.") from None
    except OSError:
        raise PdfWriteError(
            "Could not write the output PDF. Check the destination permissions "
            "and close any application using that file."
        ) from None
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)
