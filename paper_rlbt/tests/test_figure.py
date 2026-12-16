"""Regenerate paper figures through the paper_rlbt/figures symlinks into a scratch folder and compare them pixel by pixel with the
PNG copies the paper build wrote (paper/figures/data_1105/<fig>_<lang>.png). Nothing is written into paper/figures.
How: style_1106.save() writes to style_1106.HERE/<lang>/<fig>.pdf and HERE/data_1105/<fig>_<lang>.png; HERE is pointed at the scratch
folder before figs_1106 runs (runpy, as `python figs_1106.py <lang> <figs>` would).
usage: python test_figure.py [lang] [fig ...]      (default: en fig_budget fig_decline)   output: $RLBT_TEST_OUT/figures
"""
import os as _os
_ROOT, _REPO = _os.environ["RLBT_ROOT"], _os.environ["RLBT_REPO"]   # source paper_rlbt/env.sh first (paths: configs/paths.yaml)
import os, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"                                       # symlinks to paper/figures/*.py
OUT = Path(os.environ.get("RLBT_TEST_OUT", (_ROOT + "/tmp/paper_rlbt_test"))) / "figures"
lang = sys.argv[1] if len(sys.argv) > 1 else "en"
figs = sys.argv[2:] or ["fig_budget", "fig_decline"]
(OUT / "data_1105").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(FIGDIR))
import style_1106                                                 # noqa: E402
REF = style_1106.HERE / "data_1105"                               # resolved paper/figures/data_1105
style_1106.HERE = OUT                                             # redirect save()
sys.argv = ["figs_1106.py", lang] + figs
os.chdir(FIGDIR)
runpy.run_path(str(FIGDIR / "figs_1106.py"), run_name="__main__")

from PIL import Image, ImageChops                                 # noqa: E402
bad = 0
for f in figs:
    new, ref = OUT / "data_1105" / f"{f}_{lang}.png", REF / f"{f}_{lang}.png"
    assert (OUT / lang / f"{f}.pdf").exists(), f"no PDF for {f}"
    a, b = Image.open(new).convert("RGB"), Image.open(ref).convert("RGB")
    if a.size != b.size:
        print(f"DIFFER {f}: size {a.size} vs {b.size} (reference {ref})"); bad += 1; continue
    d = ImageChops.difference(a, b); box = d.getbbox()
    n = sum(1 for px in d.getdata() if px != (0, 0, 0)) if box else 0
    print(f"{'MATCH ' if not box else 'DIFFER'} {f} {lang}: {a.size[0]}x{a.size[1]} px, {n} differing pixels  (new {new})")
    bad += bool(box)
sys.exit(1 if bad else 0)
