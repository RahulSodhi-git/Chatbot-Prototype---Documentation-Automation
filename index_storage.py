"""Build an immutable Chroma replacement and publish it after validation."""

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from filelock import FileLock


def read_manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def publish_manifest(path: Path, manifest: dict) -> None:
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(manifest, output)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rebuild(client, manifest_path: Path, paths, config, extract, embed) -> dict:
    """Reuse unchanged vectors and keep the active snapshot on any build failure."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(manifest_path.with_suffix(".lock")), timeout=120):
        return build_snapshot(client, manifest_path, paths, config, extract, embed)


def build_snapshot(client, manifest_path, paths, config, extract, embed) -> dict:
    previous = read_manifest(manifest_path)
    previous_files = previous.get("files", {}) if previous.get("config") == config else {}
    files = {str(path): fingerprint(path) for path in paths}
    changed = {path for path, digest in files.items() if previous_files.get(path) != digest}
    removed = len(set(previous.get("files", {})) - files.keys())
    report = {"pdfs_found": len(paths), "pdfs_failed": 0, "pdfs_changed": len(changed),
              "pdfs_reused": len(paths) - len(changed), "pdfs_removed": removed}
    if previous.get("collection") and not changed and not removed:
        return {**report, "chunks_saved": previous["count"]}

    name = f"chatbot-{uuid4().hex}"
    replacement = client.create_collection(name)
    expected_count = 0
    try:
        old = client.get_collection(previous["collection"]) if previous_files else None
        for path in paths:
            key = str(path)
            if key not in changed:
                rows = old.get(where={"file": key}, include=["documents", "metadatas", "embeddings"])
                documents, metadata, ids = rows["documents"], rows["metadatas"], rows["ids"]
                vectors = rows["embeddings"]
            else:
                documents, metadata, ids = extract(path, files[key])
                vectors = embed(documents)
                if fingerprint(path) != files[key]:
                    raise RuntimeError(f"PDF changed during indexing: {path.name}")
            if not ids or not (len(ids) == len(documents) == len(metadata) == len(vectors)):
                raise RuntimeError(f"No complete index records for {path.name}")
            for start in range(0, len(ids), 128):
                batch = slice(start, start + 128)
                replacement.add(
                    ids=ids[batch], documents=documents[batch], metadatas=metadata[batch],
                    embeddings=vectors[batch],
                )
            expected_count += len(ids)
        if replacement.count() != expected_count or not expected_count:
            raise RuntimeError("The replacement index did not pass validation")
        publish_manifest(manifest_path, {
            "collection": name, "config": config, "files": files, "count": expected_count,
            "previous": previous.get("collection"),
        })
    except Exception:
        client.delete_collection(name)
        raise
    return {**report, "chunks_saved": expected_count}
