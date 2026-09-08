"""PQFMLib public API."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tomllib

from pqfmlib.maps.xyz import XYZProjectiveQFM
from pqfmlib.maps.cd_ising import CDIsingProjectiveQFM
from pqfmlib.maps.heisenberg import HeisenbergProjectiveQFM


def _package_version() -> str:
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject_path.is_file():
        try:
            pyproject = tomllib.loads(pyproject_path.read_text())
            return pyproject["project"]["version"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            pass

    try:
        return version("pqfmlib")
    except PackageNotFoundError:
        return "0.1.1"


__version__ = _package_version()

__all__ = [
    "__version__",
    "XYZProjectiveQFM",
    "CDIsingProjectiveQFM",
    "HeisenbergProjectiveQFM",
]
