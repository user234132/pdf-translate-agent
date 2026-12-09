import io
import json
import os
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pypdf import PdfReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas

from pdf_translate_agent.cli import main


CHINESE = "\u8fd9\u662f\u4e00\u9875\u4e2d\u6587\u793a\u4f8b\u3002"
ENGLISH = "This is a sample page written in Chinese."


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "sample.pdf"
        self.output = self.source.with_suffix(".en.pdf")

    def make_pdf(self, *texts):
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        document = canvas.Canvas(str(self.source))
        for text in texts:
            document.setFont("STSong-Light" if text == CHINESE else "Helvetica", 12)
            document.drawString(72, 740, text)
            document.showPage()
        document.save()

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main([str(self.source), *args])
        return code, stdout.getvalue(), stderr.getvalue()

    def output_text(self):
        with self.output.open("rb") as stream:
            return "\n".join(page.extract_text() for page in PdfReader(stream).pages)

    def test_chinese_to_pdf_over_a_mock_api(self):
        self.make_pdf(CHINESE, "Already in English.")
        received = []

        class MockEndpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                received.append((self.path, self.headers.get("Authorization"), json.loads(body)))
                response = json.dumps({
                    "id": "test-response",
                    "created": 0,
                    "object": "chat.completion",
                    "model": "test-model",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": ENGLISH},
                    }],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        with ThreadingHTTPServer(("127.0.0.1", 0), MockEndpoint) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/v1"
                with patch.dict(os.environ, {
                    "OPENAI_API_KEY": "not-for-local", "PDF_TRANSLATE_API_KEY": "", "NO_PROXY": "127.0.0.1",
                }):
                    code, _, stderr = self.run_cli("--base-url", url, "--model", "test-model")
            finally:
                server.shutdown()
                thread.join(timeout=5)

        self.assertEqual(code, 0, stderr)
        self.assertEqual(len(received), 1)
        path, authorization, body = received[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(authorization, "Bearer ollama")
        self.assertEqual(body["model"], "test-model")
        self.assertIn(CHINESE, body["messages"][-1]["content"])
        self.assertNotIn("tools", body)
        text = self.output_text()
        for expected in ("Source page 1", ENGLISH, "Source page 2", "Already in English."):
            self.assertIn(expected.lower(), text.lower())
        self.assertNotIn(CHINESE, text)

    def test_english_only_does_not_need_credentials(self):
        self.make_pdf("Already in English.", "")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "OPENAI_BASE_URL": "", "PDF_TRANSLATE_API_KEY": ""}):
            code, stdout, stderr = self.run_cli()
        self.assertEqual(code, 0, stderr)
        self.assertIn("Saved:", stdout)
        self.assertIn("no text found", stderr)
        self.assertIn("source page 2", self.output_text().lower())

    def test_missing_key_preserves_existing_output_even_with_force(self):
        self.make_pdf(CHINESE)
        existing = b"existing output"
        self.output.write_bytes(existing)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "OPENAI_BASE_URL": "", "PDF_TRANSLATE_API_KEY": ""}):
            code, _, stderr = self.run_cli("--force")
        self.assertEqual(code, 1)
        self.assertIn("OPENAI_API_KEY", stderr)
        self.assertEqual(self.output.read_bytes(), existing)

    def test_refuses_overwriting_source_or_existing_output(self):
        self.make_pdf("Already in English.")
        source_contents = self.source.read_bytes()
        code, _, stderr = self.run_cli("-o", str(self.source), "--force")
        self.assertEqual(code, 1)
        self.assertIn("different files", stderr)
        self.assertEqual(self.source.read_bytes(), source_contents)
        self.output.write_bytes(b"existing output")
        code, _, stderr = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("--force", stderr)
        self.assertEqual(self.output.read_bytes(), b"existing output")

    def test_empty_pdf_gives_an_ocr_hint(self):
        self.make_pdf("")
        code, _, stderr = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("--ocr", stderr)
        self.assertFalse(self.output.exists())
