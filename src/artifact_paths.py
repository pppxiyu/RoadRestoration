"""Locate preserved inputs after directory changes without changing provenance."""
from functools import lru_cache
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def locations():
    return json.loads(Path(__file__).with_name('artifact_locations.json').read_text(encoding='utf8'))


def relocated_name(name, expected_sha256=None):
    """Translate a preserved source name without changing the stored record."""
    name = str(name).replace('\\', '/')
    mapping = locations()
    version = mapping['source_versions'].get(name, {}).get(expected_sha256)
    if version is not None:
        name = version
    else:
        for old, new in sorted(mapping['prefixes'].items(), key=lambda row: -len(row[0])):
            if name == old or name.startswith(old + '/'):
                name = new + name[len(old):]
                break
    return name


def recorded_path(name, expected_sha256=None):
    """Resolve a recorded path, optionally selecting its exact saved code version.

    The caller must still verify the original digest. Active readers cannot
    resolve into archive, including through a filesystem junction.
    """
    name = relocated_name(name, expected_sha256)
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Recorded artifact is outside the repository: ' + name)
    if path.is_relative_to(ROOT / 'outputs/archive'):
        raise ValueError('An active artifact cannot depend on archive: ' + name)
    return path
