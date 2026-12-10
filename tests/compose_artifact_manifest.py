import hashlib
import json

from pathlib import Path


root = Path("/mlflow/artifacts")

assert root.is_dir()

manifest = {}

for path in sorted(root.rglob("*")):

    if path.is_symlink():

        raise RuntimeError(
            f"Unexpected symbolic link: {path}"
        )

    if not path.is_file():

        continue

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    manifest[
        path.relative_to(root).as_posix()
    ] = {
        "size": path.stat().st_size,
        "sha256": digest.hexdigest()
    }

print(
    json.dumps(
        manifest,
        indent=2,
        sort_keys=True
    )
)
