from pathlib import Path
import tomllib

import pqfmlib


def test_public_version_matches_project_version():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    project_version = pyproject["project"]["version"]

    assert pqfmlib.__version__ == project_version
