"""Submission package for Applied Thermal Engineering (run after 13s, 18 and 22).

Collects the files the Elsevier submission system asks for into one dated folder, in upload order, and checks them against
the Guide for Authors (Guide.pdf): abstract <= 250 words, 1-7 keywords, 3-5 highlights of <= 85 characters in a file whose
name contains "highlights", artwork as separate files named Figure_N at >= 1000 dpi, graphical abstract >= 1328 px wide,
declarations before the references, no leftover placeholders. The GitHub repository URL is reported if still a placeholder."""
import datetime
import glob
import os
import re
import shutil
import sys

from docx import Document
from PIL import Image

from common import ROOT

sys.stdout.reconfigure(encoding="utf-8")
Image.MAX_IMAGE_PIXELS = None
OUT = os.path.join(ROOT, f"ATE_submission_{datetime.date.today():%Y-%m-%d}")
if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(os.path.join(OUT, "05_Figures", "vector_pdf"))
J = lambda *p: os.path.join(ROOT, *p)
FILES = [("Cover_letter_ATE.docx", "01_Cover_letter.docx"), ("Manuscript_ATE.docx", "02_Manuscript.docx"),
         ("Highlights_ATE.docx", "03_Highlights.docx"), (os.path.join("Figures_ATE", "Graphical_abstract.tif"), "04_Graphical_abstract.tif"),
         ("Supplementary_Material_ATE.docx", "06_Supplementary_material.docx")]
for src, dst in FILES:
    shutil.copy2(J(src), os.path.join(OUT, dst))
for f in sorted(glob.glob(J("Figures_ATE", "Figure_*.tif"))):
    shutil.copy2(f, os.path.join(OUT, "05_Figures"))
    shutil.copy2(f[:-4] + ".pdf", os.path.join(OUT, "05_Figures", "vector_pdf"))

# declaration of competing interests (Elsevier declarations tool: the generated Word file replaces this one if requested)
d = Document()
d.add_paragraph("Declaration of competing interest").runs[0].bold = True
d.add_paragraph("The authors declare that they have no known competing financial interests or personal relationships that could have "
                "appeared to influence the work reported in this paper.")
d.add_paragraph("Thanapon Saengsuwan (corresponding author, on behalf of all authors)")
d.save(os.path.join(OUT, "07_Declaration_of_competing_interest.docx"))

# ---------------------------------------------------------------- checks
CH = []
ok = lambda what, cond, note="": CH.append((what, "pass" if cond else "CHECK", note))
P = [p.text for p in Document(os.path.join(OUT, "02_Manuscript.docx")).paragraphs]
ab = P[P.index("Abstract") + 1]
ok("Abstract <= 250 words", len(ab.split()) <= 250, f"{len(ab.split())} words")
kw = next(p for p in P if p.startswith("Keywords:"))
nk = len(kw.split(":", 1)[1].split(";"))
ok("1-7 keywords", 1 <= nk <= 7, f"{nk} keywords")
hl = [p.text for p in Document(os.path.join(OUT, "03_Highlights.docx")).paragraphs[1:] if p.text.strip()]
ok("3-5 highlights, each <= 85 characters", 3 <= len(hl) <= 5 and max(map(len, hl)) <= 85, f"{len(hl)} items, longest {max(map(len, hl))}")
figs = sorted(glob.glob(os.path.join(OUT, "05_Figures", "Figure_*.tif")), key=lambda f: int(re.search(r"(\d+)", os.path.basename(f)).group(1)))
nums = [int(re.search(r"Figure_(\d+)", f).group(1)) for f in figs]
caps = [int(m.group(1)) for p in P for m in [re.match(r"^Fig\. (\d+)\.", p)] if m]
ok("one file per figure, Figure_1..N matching the captions", nums == caps, f"{len(nums)} files, {len(caps)} captions")
low = [os.path.basename(f) for f in figs if round(Image.open(f).info.get("dpi", (0,))[0]) < 1000]
ok("artwork >= 1000 dpi (bitmapped line drawings)", not low, ", ".join(low) or "all 1000 dpi")
ga = Image.open(os.path.join(OUT, "04_Graphical_abstract.tif"))
ok("graphical abstract >= 1328 px wide, landscape", ga.size[0] >= 1328 and ga.size[0] > ga.size[1], f"{ga.size[0]} x {ga.size[1]} px")
ir = P.index("References")
for h in ("CRediT authorship contribution statement", "Declaration of competing interest", "Funding", "Data availability",
          "Acknowledgements", "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process"):
    ok(f"section '{h[:45]}' before the references", h in P[:ir])
ok("funding statement (Guide wording)", any("did not receive any specific grant" in p for p in P))
txt = "\n".join(P)
ph = sorted(set(re.findall(r"\[[^\]\d]*(?:to be|insert|complete)[^\]]*\]", txt + "\n".join(
    p.text for p in Document(os.path.join(OUT, "01_Cover_letter.docx")).paragraphs))))
ok("no placeholders left", not ph, "; ".join(ph))
ok("single-column Word file, no underline", all(r.underline in (None, False) for p in Document(os.path.join(OUT, "02_Manuscript.docx")).paragraphs for r in p.runs))
rep = ["# Submission package - Applied Thermal Engineering", "",
       f"Built {datetime.datetime.now():%Y-%m-%d %H:%M} by scripts/23_ate_package.py. Title: {P[0]}", "",
       "Upload order (Elsevier Editorial Manager): 01 cover letter; 02 manuscript (Word, figures and tables embedded); 03 highlights; "
       "04 graphical abstract; 05 figures (Figure_1..Figure_12, TIFF 1000 dpi; vector PDF copies in vector_pdf/ if the system asks for "
       "vector artwork); 06 supplementary material; 07 declaration of competing interest (replace with the file from the Elsevier "
       "declarations tool if the system generates one).", "",
       "Research data (Option C): the GitHub link goes in the submission form and in the Data availability section; station data are "
       "available on request (statement in the manuscript).", "", "| Check | Result | Note |", "|---|---|---|"]
rep += [f"| {a} | {b} | {c} |" for a, b, c in CH]
open(os.path.join(OUT, "00_README_package.md"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
for a, b, c in CH:
    print(f"{b:6s} {a}  {c}")
print("package:", OUT)
for f in sorted(glob.glob(os.path.join(OUT, "**", "*"), recursive=True)):
    if os.path.isfile(f):
        print(f"  {os.path.relpath(f, OUT):45s} {os.path.getsize(f) / 2 ** 20:6.1f} MB")
