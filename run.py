"""Cross-platform launcher and environment check for STADEL."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
DATA_FILES = (ROOT / "data" / "atomic43.npz", ROOT / "data" / "relax43.npz")
REQUIRED_MODULES = (
    ("numpy", "numpy"),
    ("PIL", "pillow"),
    ("PySide6.QtWidgets", "PySide6-Essentials"),
)


def _check_environment() -> int:
    if sys.version_info < (3, 10):
        print(
            f"[HATA / ERROR] Python 3.10+ gereklidir (mevcut: {sys.version.split()[0]}).\n"
            "Önerilen sürüm / Recommended: Python 3.10 - 3.13."
        )
        return 1

    missing_data = [str(p.relative_to(ROOT)) for p in DATA_FILES if not p.is_file()]
    if missing_data:
        print(
            "[HATA / ERROR] Gerekli veri dosyaları eksik / Missing required data files:\n  - "
            + "\n  - ".join(missing_data)
            + "\nDepoyu eksiksiz klonladığınızdan veya ZIP arşivini tamamen çıkardığınızdan emin olun."
        )
        return 1

    missing_pkgs: list[str] = []
    versions: dict[str, str] = {}
    for mod_name, pkg_name in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            missing_pkgs.append(pkg_name)
            continue
        root_mod = mod_name.split(".")[0]
        if root_mod not in versions:
            base = importlib.import_module(root_mod)
            versions[pkg_name] = getattr(base, "__version__", "kurulu")

    if missing_pkgs:
        print(
            "[HATA / ERROR] Eksik Python paketleri / Missing Python packages:\n  - "
            + "\n  - ".join(missing_pkgs)
            + "\n\nKurulum için / To install:\n"
            "  python -m pip install -r requirements.txt\n"
            "Windows'ta tek tık kurulum için / One-click on Windows:\n"
            "  baslat.bat"
        )
        return 1

    if "--check" in sys.argv[1:]:
        print(f"Python: {sys.version.split()[0]} [OK]")
        for pkg_name, ver in versions.items():
            print(f"{pkg_name}: {ver} [OK]")
        for data_path in DATA_FILES:
            print(f"{data_path.relative_to(ROOT).as_posix()}: OK ({data_path.stat().st_size} bayt)")
        print("Tüm gereksinimler hazır / All requirements ready.")
        return 0

    return -1


def main() -> int:
    status = _check_environment()
    if status >= 0:
        return status

    src_str = str(SRC)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    import stadel3

    return int(stadel3.main(sys.argv) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
