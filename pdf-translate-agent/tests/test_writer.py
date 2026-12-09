import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pypdf import PdfReader

from pdf_translate_agent.writer import PdfWriteError, TranslatedPage, write_translated_pdf


class WritePdfTests(unittest.TestCase):
    def test_preserves_unicode_markup_and_source_page_labels(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "english.pdf"
            translation = (
                "The caf\u00e9 says \u201chello\u201d \u2014 today.\n\n"
                "\u2022 First item\n\u2022 Literal <example> & text"
            )
            write_translated_pdf(
                [TranslatedPage(1, translation), TranslatedPage(3, " \t\n")],
                output,
                title="Project & Notes",
            )

            pdf = PdfReader(output)
            self.assertEqual(pdf.metadata.title, "Project & Notes")
            self.assertEqual(len(pdf.pages), 1)
            # With the unembedded Helvetica fallback, pypdf can decode the
            # WinAnsi bullet at code 0x7f as DEL even though it renders as a bullet.
            text = pdf.pages[0].extract_text().replace("\x7f", "\u2022")
            for fragment in (
                "Project & Notes", "Source page 1", "Source page 3", "Page 1",
                "The caf\u00e9 says \u201chello\u201d \u2014 today.",
                "\u2022 First item\n\u2022 Literal <example> & text",
                "[No text was available for translation.]",
            ):
                self.assertIn(fragment, text)
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_reflows_long_source_page_and_numbers_output_pages(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory) / "long.pdf"
            long_text = ("A translation can flow over more than one output page. " * 145)
            write_translated_pdf(
                [TranslatedPage(1, f"Opening line.\n\n{long_text}Final line.")], output
            )

            rendered_pages = [page.extract_text() for page in PdfReader(output).pages]
            self.assertGreater(len(rendered_pages), 1)
            self.assertIn("Opening line.", rendered_pages[0])
            self.assertIn("Final line.", rendered_pages[-1])
            self.assertEqual("\n".join(rendered_pages).count("Source page 1"), 1)
            for number, text in enumerate(rendered_pages, 1):
                self.assertIn(f"Page {number}", text.splitlines())

    def test_replaces_existing_file_only_after_success(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory) / "english.pdf"
            write_translated_pdf([TranslatedPage(1, "Initial content.")], output)
            original = output.read_bytes()

            def fail_build(doc, *_args, **_kwargs):
                doc.filename.write(b"not a complete PDF")
                raise OSError("simulated disk write failure")

            with patch(
                "pdf_translate_agent.writer.SimpleDocTemplate.build",
                autospec=True,
                side_effect=fail_build,
            ):
                with self.assertRaisesRegex(PdfWriteError, "Could not write"):
                    write_translated_pdf([TranslatedPage(1, "Replacement content.")], output)

            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(list(output.parent.iterdir()), [output])
            write_translated_pdf([TranslatedPage(1, "Replacement content.")], output)
            self.assertIn("Replacement content.", PdfReader(output).pages[0].extract_text())

    def test_rejects_invalid_source_page_numbers_and_empty_input(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory) / "never-written.pdf"
            for pages in ([], [TranslatedPage(0, "text")], [TranslatedPage(-1, "text")]):
                with self.subTest(pages=pages), self.assertRaises(PdfWriteError):
                    write_translated_pdf(pages, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
