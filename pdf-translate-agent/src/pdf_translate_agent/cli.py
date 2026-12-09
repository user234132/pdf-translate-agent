"""Run the PDF translation pipeline from the command line."""

from __future__ import annotations

import argparse
import os
import re
import sys
from contextlib import nullcontext
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

from .source import PdfSourceError, read_pages
from .translator import OpenAITranslator, TranslationError, split_text
from .writer import PdfWriteError, TranslatedPage, write_translated_pdf

DEFAULT_MODEL = "gpt-4.1-mini"
OPENAI_URL = "https://api.openai.com/v1"
HAN = re.compile(r"[\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")


def _positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdf-translate",
        description="Translate Chinese PDF text to a searchable English PDF.",
    )
    parser.add_argument("input", type=Path, help="source PDF")
    parser.add_argument("-o", "--output", type=Path, help="output PDF (default: <input>.en.pdf)")
    parser.add_argument("--force", action="store_true", help="replace an existing output file")
    parser.add_argument("--ocr", action="store_true", help="use local Tesseract on pages without text")
    parser.add_argument("--ocr-lang", default="chi_sim+chi_tra+eng", help="Tesseract languages for --ocr (default: chi_sim+chi_tra+eng)")
    parser.add_argument("--model", help=f"chat model (default: PDF_TRANSLATE_MODEL or {DEFAULT_MODEL})")
    parser.add_argument("--base-url", help="OpenAI-compatible API base URL (also OPENAI_BASE_URL)")
    parser.add_argument("--max-chars", type=_positive_int, default=2400, help="source characters per request (default: 2400)")
    parser.add_argument("--title", default="English Translation", help="English title for the output PDF")
    return parser


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _make_translator(args: argparse.Namespace) -> OpenAITranslator:
    model = (args.model or os.getenv("PDF_TRANSLATE_MODEL", "")).strip() or DEFAULT_MODEL
    url = (args.base_url or os.getenv("OPENAI_BASE_URL", "")).strip() or OPENAI_URL
    try:
        endpoint = urlsplit(url)
        host = endpoint.hostname or ""
        port = endpoint.port
    except ValueError:
        raise TranslationError("Invalid API base URL. Example: https://api.openai.com/v1") from None
    local = _is_loopback(host)
    if not host or endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment:
        raise TranslationError("API base URL must not include credentials, a query or a fragment.")
    if endpoint.scheme != "https" and not (local and endpoint.scheme == "http"):
        raise TranslationError("API base URL must use HTTPS unless it points to localhost.")

    if host == "api.openai.com" and port in (None, 443):
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise TranslationError("Set OPENAI_API_KEY before translating, or configure a local model with --base-url and --model.")
    else:
        key = os.getenv("PDF_TRANSLATE_API_KEY", "").strip()
        if local:
            key = key or "ollama"
        elif not key:
            raise TranslationError("Set PDF_TRANSLATE_API_KEY for a custom remote API. OPENAI_API_KEY is only used for OpenAI.")

    return OpenAITranslator(model=model, api_key=key, base_url=url)


def _validate_paths(source: Path, output: Path, force: bool) -> None:
    if not source.is_file():
        raise PdfSourceError(f"Source PDF not found: {source}")
    if output.suffix.lower() != ".pdf":
        raise PdfWriteError("The output filename must end in .pdf.")
    if output.is_symlink() or (output.exists() and not output.is_file()):
        raise PdfWriteError("Output must be a regular PDF file, not a directory or symbolic link.")
    if output.exists():
        if source.samefile(output):
            raise PdfWriteError("Input and output must be different files.")
        if not force:
            raise PdfWriteError(f"Output already exists: {output}. Choose another path or pass --force.")


def _run(args: argparse.Namespace) -> None:
    source = args.input
    output = args.output or source.with_name(f"{source.stem}.en.pdf")
    _validate_paths(source, output, args.force)

    pages = read_pages(source, ocr=args.ocr, ocr_lang=args.ocr_lang)
    if not any(page.text.strip() for page in pages):
        hint = (
            "Check that the scans are legible and --ocr-lang matches the document."
            if args.ocr else "For scanned files, install the OCR dependencies and rerun with --ocr."
        )
        raise PdfSourceError(f"No usable text found in the PDF. {hint}")

    needs_model = any(HAN.search(page.text) for page in pages)
    result: list[TranslatedPage] = []
    with (_make_translator(args) if needs_model else nullcontext()) as translator:
        for page in pages:
            text = page.text.strip()
            prefix = f"[{page.number}/{len(pages)}]"
            method = " (OCR)" if page.used_ocr else ""
            if not text:
                hint = "" if args.ocr else " For a scanned page, rerun with --ocr."
                print(f"{prefix} Warning: no text found{method}; marking the source page in the output.{hint}", file=sys.stderr)
            elif translator is not None and HAN.search(text):
                chunks = split_text(text, args.max_chars)
                print(f"{prefix} Translating {len(chunks)} text chunk(s){method}.", file=sys.stderr, flush=True)
                try:
                    text = "\n\n".join(
                        translator.translate(chunk) if HAN.search(chunk) else chunk for chunk in chunks
                    )
                except TranslationError as exc:
                    raise TranslationError(f"Source page {page.number}: {exc}") from None
            else:
                print(f"{prefix} Keeping text without Chinese characters{method}.", file=sys.stderr)
            result.append(TranslatedPage(page.number, text))

    _validate_paths(source, output, args.force)
    write_translated_pdf(result, output, title=args.title.strip() or "English Translation")
    print(f"Saved: {output}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except (PdfSourceError, TranslationError, PdfWriteError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Canceled.", file=sys.stderr)
        return 130
    return 0
