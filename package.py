"""Create an offline zipapp with only the runtime and the archived review page."""

from pathlib import Path
import zipfile


def build():
    root = Path(__file__).parent
    path = root / "dist" / "Rinko.pyz"
    path.parent.mkdir(exist_ok=True)
    parts = [
        *root.glob("rinko/*.py"),
        *root.glob("rinko/web/*"),
        *root.glob("research/solvers/*.py"),
        root / "research/__init__.py",
        root / "research/实验复核.html",
        root / "LICENSE",
    ]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("__main__.py", "from rinko.__main__ import main\nmain()\n")
        for f in sorted(parts):
            z.write(f, f.relative_to(root))
    return path


if __name__ == "__main__":
    print(build())
