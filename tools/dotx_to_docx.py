"""One-off converter: Word `.dotx` template → editable `.docx`.

`.dotx` and `.docx` use the same OOXML body schema; the only difference is
the content type declared for the main document part. `python-docx` refuses
to open files whose main part is the template content type, so we rewrite
that declaration and write a fresh ZIP.

Usage:

    python -m tools.dotx_to_docx <source.dotx> <target.docx>

The script is intentionally narrow — it converts the *main document* content
type and nothing else. It does not strip any `<w:attachedTemplate>` link
from `word/settings.xml` (Word ignores that link in a `.docx`) and does not
touch any glossary part. If the source template ever changes, rerun this
script and commit the regenerated artifact.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path


TEMPLATE_MAIN_CT = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml"
)
DOCUMENT_MAIN_CT = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)


def convert(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists():
        # Don't silently overwrite committed artifacts; force the caller to be explicit.
        raise FileExistsError(
            f"{dst} already exists — delete it first if you really want to regenerate"
        )

    tmp = dst.with_suffix(dst.suffix + ".tmp")
    try:
        with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(
            tmp, "w", zipfile.ZIP_DEFLATED
        ) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "[Content_Types].xml":
                    text = data.decode("utf-8")
                    if TEMPLATE_MAIN_CT not in text:
                        raise RuntimeError(
                            f"{src.name}: expected template content type not found — "
                            "is this really a .dotx?"
                        )
                    text = text.replace(TEMPLATE_MAIN_CT, DOCUMENT_MAIN_CT)
                    data = text.encode("utf-8")
                zout.writestr(item, data)
        shutil.move(str(tmp), str(dst))
    finally:
        if tmp.exists():
            tmp.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the .dotx template")
    parser.add_argument("target", type=Path, help="Path to write the .docx to")
    args = parser.parse_args()
    convert(args.source, args.target)
    print(f"Converted: {args.source} -> {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
