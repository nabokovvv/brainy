"""Text from a scanned PDF: macOS Vision OCR in a sandboxed child process.

A PDF made of page pictures has no text layer, so the parser finds nothing and
the bot used to answer "this file needs OCR". The pages are now drawn with
CoreGraphics and read with the Vision framework that ships with macOS - free,
local, Russian and English included, nothing leaves the machine.

The file is untrusted, so the work happens in a child process: no network, no
file writes, a hard timeout and a page cap. A crash in the system PDF parser
costs this one file, never the bot.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

MAX_OCR_PAGES = 20
OCR_SECONDS = 90.0
# Long side of a rendered page. About 200 dpi for A4: enough for body text, and
# a page with a huge media box cannot make the child allocate gigabytes.
MAX_RENDER_SIDE = 2400
LANGUAGES = ("ru-RU", "en-US", "uk-UA", "de-DE", "fr-FR", "es-ES", "it-IT", "pt-BR")
_SANDBOX_EXECUTABLE = "/usr/bin/sandbox-exec"
_SANDBOX = '(version 1)(allow default)(deny network*)(deny file-write* (subpath "/Users"))'


class OcrUnavailable(Exception):
    """OCR cannot run here (not macOS, no framework, child failed or timed out)."""


def available() -> bool:
    if sys.platform != "darwin" or not os.access(_SANDBOX_EXECUTABLE, os.X_OK):
        return False
    try:
        import Quartz  # noqa: F401
        import Vision  # noqa: F401
    except ImportError:
        return False
    return True


def ocr_pdf(
    data: bytes, *, max_pages: int = MAX_OCR_PAGES, timeout: float = OCR_SECONDS
) -> tuple[list[str], int]:
    """Return ``(text per page, total pages)``; raise ``OcrUnavailable`` on any failure."""

    if not available():
        raise OcrUnavailable("ocr is not available")
    command = [
        _SANDBOX_EXECUTABLE,
        "-p",
        _SANDBOX,
        sys.executable,
        # Isolated mode: no user site, no PYTHON* variables, no script directory
        # on the path. The child imports only the system frameworks.
        "-I",
        os.path.abspath(__file__),
        str(max(1, int(max_pages))),
    ]
    env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        completed = subprocess.run(
            command,
            input=data,
            capture_output=True,
            timeout=max(1.0, timeout),
            check=False,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        raise OcrUnavailable("ocr child failed") from None
    if completed.returncode != 0:
        raise OcrUnavailable("ocr child failed")
    try:
        payload = json.loads(completed.stdout.decode("utf-8"))
        pages = [str(page) for page in payload["pages"]]
        total = int(payload["total"])
    except (ValueError, KeyError, TypeError):
        raise OcrUnavailable("ocr child answered garbage") from None
    return pages, total


# --------------------------------------------------------------------------- #
# child process


def _page_image(page, Quartz):
    box = Quartz.CGPDFPageGetBoxRect(page, Quartz.kCGPDFCropBox)
    width, height = box.size.width, box.size.height
    if width <= 0 or height <= 0:
        return None
    scale = min(MAX_RENDER_SIDE / max(width, height), 3.0)
    pixels_w, pixels_h = max(1, int(width * scale)), max(1, int(height * scale))
    space = Quartz.CGColorSpaceCreateDeviceRGB()
    context = Quartz.CGBitmapContextCreate(
        None, pixels_w, pixels_h, 8, 0, space, Quartz.kCGImageAlphaNoneSkipLast
    )
    if context is None:
        return None
    Quartz.CGContextSetRGBFillColor(context, 1, 1, 1, 1)
    Quartz.CGContextFillRect(context, Quartz.CGRectMake(0, 0, pixels_w, pixels_h))
    Quartz.CGContextScaleCTM(context, scale, scale)
    Quartz.CGContextTranslateCTM(context, -box.origin.x, -box.origin.y)
    Quartz.CGContextDrawPDFPage(context, page)
    return Quartz.CGBitmapContextCreateImage(context)


def _recognize(image, Vision) -> str:
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(True)
    request.setRecognitionLanguages_(list(LANGUAGES))
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(image, None)
    ok, _error = handler.performRequests_error_([request], None)
    if not ok:
        return ""
    lines = []
    for observation in request.results() or ():
        candidates = observation.topCandidates_(1)
        if candidates:
            box = observation.boundingBox()
            # Vision's origin is bottom-left: sort top to bottom, then left to right.
            lines.append(
                (
                    -round(box.origin.y + box.size.height, 2),
                    box.origin.x,
                    str(candidates[0].string()),
                )
            )
    lines.sort()
    return "\n".join(text for _top, _left, text in lines)


def _child(max_pages: int) -> int:
    import Quartz
    import Vision
    from Foundation import NSData

    data = sys.stdin.buffer.read()
    provider = Quartz.CGDataProviderCreateWithCFData(NSData.dataWithBytes_length_(data, len(data)))
    document = Quartz.CGPDFDocumentCreateWithProvider(provider) if provider else None
    if document is None or Quartz.CGPDFDocumentIsEncrypted(document):
        return 2
    total = Quartz.CGPDFDocumentGetNumberOfPages(document)
    pages = []
    for number in range(1, min(total, max_pages) + 1):
        page = Quartz.CGPDFDocumentGetPage(document, number)
        image = _page_image(page, Quartz) if page is not None else None
        pages.append(_recognize(image, Vision) if image is not None else "")
    sys.stdout.write(json.dumps({"pages": pages, "total": total}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_child(int(sys.argv[1]) if len(sys.argv) > 1 else MAX_OCR_PAGES))


__all__ = ["MAX_OCR_PAGES", "OcrUnavailable", "available", "ocr_pdf"]
