import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import MagicMock, Mock, patch

from pypdf import PdfWriter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

from pdf_translate_agent.source import PdfSourceError, SourcePage, read_pages


class SourceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "source.pdf"

    def _make_pdf(self, *, include_blank=True):
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        canvas = Canvas(str(self.path), pagesize=(300, 200))
        canvas.setFont("STSong-Light", 14)
        canvas.drawString(40, 140, "中文测试。")
        canvas.showPage()
        if include_blank:
            canvas.showPage()
            canvas.drawString(40, 140, "Third page")
            canvas.showPage()
        canvas.save()

    def _mock_ocr(self):
        pdfium = ModuleType("pypdfium2")
        document = MagicMock()
        page = MagicMock()
        page.get_size.return_value = (300, 200)
        document.__getitem__.return_value = page
        pdfium.PdfDocument = Mock(return_value=document)

        engine = ModuleType("pytesseract")
        engine.TesseractNotFoundError = FileNotFoundError
        engine.get_languages = Mock(return_value=["chi_sim", "chi_tra", "eng"])
        engine.image_to_string = Mock(return_value="  扫描页。\r\n\x0c")
        imports = patch.dict(sys.modules, {"pypdfium2": pdfium, "pytesseract": engine})
        return document, page, engine, imports

    def test_keeps_chinese_text_and_original_page_numbers(self):
        self._make_pdf()
        self.assertEqual(
            read_pages(self.path),
            [SourcePage(1, "中文测试。"), SourcePage(2, ""), SourcePage(3, "Third page")],
        )

    def test_ocr_only_fills_textless_pages_and_closes_resources(self):
        self._make_pdf()
        document, page, engine, imports = self._mock_ocr()
        with imports:
            pages = read_pages(self.path, ocr=True)
        self.assertEqual(pages[1], SourcePage(2, "扫描页。", True))
        self.assertEqual(pages[0], SourcePage(1, "中文测试。"))
        self.assertEqual(pages[2], SourcePage(3, "Third page"))
        document.__getitem__.assert_called_once_with(1)
        page.render.assert_called_once_with(scale=300 / 72, grayscale=True)
        engine.image_to_string.assert_called_once_with(
            page.render.return_value.to_pil.return_value.__enter__.return_value,
            lang="chi_sim+chi_tra+eng",
            timeout=90,
        )
        page.render.return_value.close.assert_called_once()
        page.close.assert_called_once()
        document.close.assert_called_once()

    @unittest.skipUnless(find_spec("pypdfium2") and find_spec("PIL"), "OCR extras are not installed")
    def test_image_pdf_renders_a_real_bitmap_for_ocr(self):
        from PIL import Image, ImageDraw
        from reportlab.lib.utils import ImageReader

        self.path = self.path.with_name("扫描示例.pdf")
        canvas = Canvas(str(self.path), pagesize=(288, 144))
        with Image.new("L", (288, 144), 255) as raster:
            ImageDraw.Draw(raster).rectangle((20, 20, 80, 80), fill=0)
            canvas.drawImage(ImageReader(raster), 0, 0, width=288, height=144)
            canvas.save()

        engine = ModuleType("pytesseract")
        engine.TesseractNotFoundError = FileNotFoundError
        engine.get_languages = Mock(return_value=["chi_sim", "eng"])

        def check_bitmap(image, *, lang, timeout):
            self.assertEqual(image.size, (1200, 600))
            self.assertEqual(image.convert("L").getextrema(), (0, 255))
            self.assertEqual(lang, "chi_sim+eng")
            return "图像测试。"

        engine.image_to_string = check_bitmap
        self.assertEqual(read_pages(self.path), [SourcePage(1, "")])
        with patch.dict(sys.modules, {"pytesseract": engine}):
            self.assertEqual(
                read_pages(self.path, ocr=True, ocr_lang="chi_sim+eng"),
                [SourcePage(1, "图像测试。", True)],
            )

    def test_no_ocr_dependencies_needed_for_text_only_pdf(self):
        self._make_pdf(include_blank=False)
        with patch.dict(sys.modules, {"pypdfium2": None, "pytesseract": None}):
            self.assertEqual(read_pages(self.path, ocr=True), [SourcePage(1, "中文测试。")])

    def test_missing_ocr_dependencies_are_actionable(self):
        self._make_pdf()
        with patch.dict(sys.modules, {"pypdfium2": None, "pytesseract": None}):
            with self.assertRaisesRegex(PdfSourceError, "OCR dependencies"):
                read_pages(self.path, ocr=True)

    def test_ocr_requires_requested_languages(self):
        self._make_pdf()
        document, _, engine, imports = self._mock_ocr()
        engine.get_languages.return_value = ["chi_sim", "eng"]
        with imports, self.assertRaisesRegex(PdfSourceError, "Missing Tesseract language data: chi_tra"):
            read_pages(self.path, ocr=True)
        document.__getitem__.assert_not_called()

    def test_missing_tesseract_has_actionable_error(self):
        self._make_pdf()
        _, _, engine, imports = self._mock_ocr()
        engine.get_languages.side_effect = engine.TesseractNotFoundError
        with imports, self.assertRaisesRegex(PdfSourceError, "add it to PATH"):
            read_pages(self.path, ocr=True)

    def test_encrypted_source_has_actionable_error(self):
        writer = PdfWriter()
        writer.add_blank_page(width=300, height=200)
        writer.encrypt("test-password")
        writer.write(self.path)
        with self.assertRaisesRegex(PdfSourceError, "encrypted"):
            read_pages(self.path)

    def test_invalid_source_has_actionable_error(self):
        self.path.write_bytes(b"not a PDF")
        with self.assertRaisesRegex(PdfSourceError, "damaged or not a PDF"):
            read_pages(self.path)
