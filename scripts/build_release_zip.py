"""Build distributable dist/Eddie_Foresight.zip cleanly under Eddie_Foresight/ prefix."""

from pathlib import Path
import zipfile


EXCLUDE_DIRS = {".git", ".ruff_cache", "__pycache__", "node_modules"}


def build_zip():
    root = Path(__file__).resolve().parent.parent
    dist_dir = root / "dist"
    dist_dir.mkdir(exist_ok=True)
    out_zip = dist_dir / "Eddie_Foresight.zip"

    files_to_pack = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if rel == Path("dist/Eddie_Foresight.zip"):
            continue
        # Only keep Rinko.pyz in dist/ for the release zip
        if rel.parts[0] == "dist" and rel.name != "Rinko.pyz":
            continue
        files_to_pack.append((p, Path("Eddie_Foresight") / rel))

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in files_to_pack:
            zf.write(src, arc)

    print(f"Built {out_zip} ({len(files_to_pack)} files, {out_zip.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_zip()
