"""Artwork files for upload to Applied Thermal Engineering: one file per figure, named Figure_1, Figure_2, ... in the order of
the article (Guide for Authors: separate files, logical naming, bitmapped line drawings at 1000 dpi; vector PDF also accepted),
plus the graphical abstract (TIFF, at least 1328 pixels wide). Supplementary figures stay inside the supplement file."""
import glob
import os
import re
import shutil

from PIL import Image

from common import DPI, FIG, ROOT

OUT = os.path.join(ROOT, "Figures_ATE")
os.makedirs(OUT, exist_ok=True)
for f in glob.glob(os.path.join(OUT, "*")):
    os.remove(f)
Image.MAX_IMAGE_PIXELS = None
src = {int(re.match(r"Fig(\d+)_", os.path.basename(p)).group(1)): p[:-4]
       for p in glob.glob(os.path.join(FIG, "Fig[0-9]*_*.tif"))}
assert sorted(src) == list(range(1, len(src) + 1)), sorted(src)
for n, base in sorted(src.items()):
    for ext in (".tif", ".pdf"):
        shutil.copy2(base + ext, os.path.join(OUT, f"Figure_{n}{ext}"))
    im = Image.open(base + ".tif")
    assert round(im.info["dpi"][0]) >= 1000 and DPI >= 1000, (base, im.info.get("dpi"))
    print(f"Figure_{n}: {os.path.basename(base)}  {im.size[0]} x {im.size[1]} px at {round(im.info['dpi'][0])} dpi")
ga = os.path.join(FIG, "Graphical_abstract.tif")
assert Image.open(ga).size[0] >= 1328
for ext in (".tif", ".pdf"):
    shutil.copy2(os.path.join(FIG, "Graphical_abstract" + ext), os.path.join(OUT, "Graphical_abstract" + ext))
print("written to", OUT)
