import hashlib
import json
from pathlib import Path
from typing import Any


class JsonCache:
    """A directory of JSON files, one per key. Keys are sha256 hashes of whatever inputs
    determine the cached value, so a changed input simply misses the cache."""

    def __init__(self, directory: Path) -> None:
        self._dir = Path(directory)

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        path = self._dir / f"{key}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def put(self, key: str, value: Any) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = self._dir / f"{key}.json.tmp"
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(self._dir / f"{key}.json")
