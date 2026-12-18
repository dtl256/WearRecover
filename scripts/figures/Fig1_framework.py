"""Figure 1 (study framework): render the editable vector source to SVG, PDF and PNG.

The schematic is drawn as an editable SVG (figures/fig1_source/Fig1_framework_source.svg); this script only
converts it, so the figure can be retouched in any vector editor and re-rendered without other inputs.
"""
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "figures/fig1_source/Fig1_framework_source.svg"
RSVG = os.environ.get("RSVG", shutil.which("rsvg-convert") or "rsvg-convert")


def main():
    out = ROOT / "figures/Fig1_framework"
    shutil.copy(SRC, out.with_suffix(".svg"))
    subprocess.run([RSVG, "-f", "pdf", "-o", str(out.with_suffix(".pdf")), str(SRC)], check=True)
    subprocess.run([RSVG, "-f", "png", "-w", "2400", "-b", "white", "-o", str(out.with_suffix(".png")), str(SRC)], check=True)
    print("Fig1_framework rendered from vector source")


if __name__ == "__main__":
    main()
