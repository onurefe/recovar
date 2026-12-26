"""
The settings file: paths on this machine, the default data settings, and the data preparation settings.
It is settings.json at the top of the repository, unless the environment variable RECOVAR_SETTINGS points elsewhere.
"""
import functools
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = Path(os.environ.get("RECOVAR_SETTINGS", REPO_ROOT / "settings.json"))


@functools.lru_cache(maxsize=None)
def settings():
    with open(SETTINGS_PATH) as f:
        return json.load(f)
