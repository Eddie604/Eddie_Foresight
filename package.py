"""Create an offline zipapp with the runtime, built web UI, and archived review assets."""

from pathlib import Path
import zipfile


def build():
    root = Path(__file__).parent
    path = root / "dist" / "Rinko.pyz"
    path.parent.mkdir(exist_ok=True)
    parts = [
        *root.glob("rinko/*.py"),
        *root.glob("rinko/*.npz"),
        *root.glob("rinko/science/*.py"),
        *(p for p in (root / "rinko" / "web").rglob("*") if p.is_file()),
        *root.glob("research/solvers/*.py"),
        root / "research/__init__.py",
        root / "research/实验复核.html",
        root / "research/Foresight-自主认知闭环与成本边界.md",
        root / "research/README.md",
        root / "LICENSE",
    ]
    third_party = root / "THIRD_PARTY_LICENSES.md"
    if third_party.is_file():
        parts.append(third_party)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("__main__.py", "from rinko.__main__ import main\nmain()\n")
        for f in sorted(set(parts)):
            z.write(f, f.relative_to(root))
    return path


if __name__ == "__main__":
    print(build())
