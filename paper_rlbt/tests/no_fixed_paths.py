"""Fail if a string in the code (docstrings and comments excepted) names a folder of one machine. usage: no_fixed_paths.py DIR"""
import ast
import sys
from pathlib import Path

BAD, found = ("/hdd_data/", "/home/ubuntu/"), []
for p in Path(sys.argv[1]).rglob("*.py"):
    if p.is_symlink() or p.name == Path(__file__).name:
        continue
    tree = ast.parse(p.read_text(encoding="utf8"))
    doc = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    found += [f"{p}:{n.lineno}" for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc and any(b in n.value for b in BAD)]
print("\n".join(found) if found else "no fixed paths")
sys.exit(bool(found))
