"""Minimal local PEP 517 backend for Chronos."""

from __future__ import annotations

from base64 import urlsafe_b64encode
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import tarfile
import tomllib
import zipfile


@dataclass(frozen=True)
class _ProjectMetadata:
    name: str
    version: str
    description: str
    readme: str
    requires_python: str
    dependencies: list[str]


_ROOT = Path(__file__).resolve().parent


def _load_metadata() -> _ProjectMetadata:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)
    project = data["project"]
    return _ProjectMetadata(
        name=project["name"],
        version=project["version"],
        description=project.get("description", ""),
        readme=project.get("readme", "README.md"),
        requires_python=project.get("requires-python", ">=3.11"),
        dependencies=list(project.get("dependencies", [])),
    )


def _distribution_name(metadata: _ProjectMetadata) -> str:
    return metadata.name.replace("-", "_")


def _wheel_name(metadata: _ProjectMetadata) -> str:
    return f"{_distribution_name(metadata)}-{metadata.version}-py3-none-any.whl"


def _sdist_name(metadata: _ProjectMetadata) -> str:
    return f"{metadata.name}-{metadata.version}.tar.gz"


def _iter_project_files() -> list[Path]:
    excluded = {
        ".git",
        ".pytest_cache",
        ".venv",
        "venv",
        "__pycache__",
        "build",
        "dist",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        ".chronos",
        "chronos_engineering_memory.egg-info",
    }
    files: list[Path] = []
    for path in _ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part.lower() in excluded for part in path.parts):
            continue
        files.append(path)
    return files


def _record_line(path: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{path},sha256={encoded},{len(data)}"


def _wheel_metadata(metadata: _ProjectMetadata) -> str:
    return "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: Chronos build_backend",
            "Root-Is-Purelib: true",
            "Tag: py3-none-any",
            "",
        ]
    )


def _dist_info_dir(metadata: _ProjectMetadata) -> str:
    return f"{_distribution_name(metadata)}-{metadata.version}.dist-info"


def _metadata_contents(metadata: _ProjectMetadata) -> str:
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {metadata.name}",
        f"Version: {metadata.version}",
        f"Summary: {metadata.description}",
    ]
    if metadata.requires_python:
        lines.append(f"Requires-Python: {metadata.requires_python}")
    for dep in metadata.dependencies:
        lines.append(f"Requires-Dist: {dep}")
    lines.append("")
    return "\n".join(lines)


def _entry_points(metadata: _ProjectMetadata) -> str:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)
    scripts = data.get("project", {}).get("scripts", {})
    lines = ["[console_scripts]"]
    for name, target in scripts.items():
        lines.append(f"{name} = {target}")
    lines.append("")
    return "\n".join(lines)


def _copy_source_tree_to_sdist(sdist_root: Path) -> None:
    for path in _iter_project_files():
        relative = path.relative_to(_ROOT)
        target = sdist_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())


def get_requires_for_build_wheel(config_settings=None):  # noqa: D401
    return []


def get_requires_for_build_sdist(config_settings=None):  # noqa: D401
    return []


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    metadata = _load_metadata()
    dist_info = Path(metadata_directory) / _dist_info_dir(metadata)
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(_metadata_contents(metadata), encoding="utf-8")
    (dist_info / "WHEEL").write_text(_wheel_metadata(metadata), encoding="utf-8")
    (dist_info / "entry_points.txt").write_text(_entry_points(metadata), encoding="utf-8")
    return dist_info.name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    metadata = _load_metadata()
    wheel_path = Path(wheel_directory) / _wheel_name(metadata)
    dist_info = _dist_info_dir(metadata)
    records: list[tuple[str, bytes]] = []

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in _iter_project_files():
            relative = path.relative_to(_ROOT).as_posix()
            if relative.startswith("chronos/") and path.suffix == ".py":
                data = path.read_bytes()
                zf.writestr(relative, data)
                records.append((relative, data))

        metadata_bytes = _metadata_contents(metadata).encode("utf-8")
        wheel_bytes = _wheel_metadata(metadata).encode("utf-8")
        entry_points_bytes = _entry_points(metadata).encode("utf-8")
        zf.writestr(f"{dist_info}/METADATA", metadata_bytes)
        zf.writestr(f"{dist_info}/WHEEL", wheel_bytes)
        zf.writestr(f"{dist_info}/entry_points.txt", entry_points_bytes)

        records.extend(
            [
                (f"{dist_info}/METADATA", metadata_bytes),
                (f"{dist_info}/WHEEL", wheel_bytes),
                (f"{dist_info}/entry_points.txt", entry_points_bytes),
            ]
        )

        record_lines = [_record_line(path, data) for path, data in records]
        record_lines.append(f"{dist_info}/RECORD,,")
        zf.writestr(f"{dist_info}/RECORD", "\n".join(record_lines).encode("utf-8"))

    return wheel_path.name


def build_sdist(sdist_directory, config_settings=None):
    metadata = _load_metadata()
    sdist_path = Path(sdist_directory) / _sdist_name(metadata)
    root_name = f"{metadata.name}-{metadata.version}"
    temp_root = Path(os.environ.get("TMPDIR") or os.environ.get("TEMP") or os.environ.get("TMP") or _ROOT)
    staging = temp_root / f"chronos_sdist_{os.getpid()}"
    if staging.exists():
        for child in sorted(staging.rglob("*"), reverse=True):
            if child.is_file() or child.is_symlink():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
        staging.rmdir()
    staging.mkdir(parents=True, exist_ok=True)
    source_root = staging / root_name
    source_root.mkdir(parents=True, exist_ok=True)
    _copy_source_tree_to_sdist(source_root)
    (source_root / "PKG-INFO").write_text(_metadata_contents(metadata), encoding="utf-8")
    with tarfile.open(sdist_path, "w:gz") as tf:
        tf.add(source_root, arcname=root_name)
    for child in sorted(staging.rglob("*"), reverse=True):
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    staging.rmdir()
    return sdist_path.name


def get_requires_for_build_editable(config_settings=None):  # noqa: D401
    return []


def prepare_metadata_for_build_editable(metadata_directory, config_settings=None):
    return prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    metadata = _load_metadata()
    wheel_path = Path(wheel_directory) / _wheel_name(metadata)
    dist_info = _dist_info_dir(metadata)
    records: list[tuple[str, bytes]] = []

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        pth_name = f"{_distribution_name(metadata)}.pth"
        pth_content = f"{_ROOT.as_posix()}\n".encode("utf-8")
        zf.writestr(pth_name, pth_content)
        records.append((pth_name, pth_content))

        metadata_bytes = _metadata_contents(metadata).encode("utf-8")
        wheel_bytes = _wheel_metadata(metadata).encode("utf-8")
        entry_points_bytes = _entry_points(metadata).encode("utf-8")
        zf.writestr(f"{dist_info}/METADATA", metadata_bytes)
        zf.writestr(f"{dist_info}/WHEEL", wheel_bytes)
        zf.writestr(f"{dist_info}/entry_points.txt", entry_points_bytes)

        records.extend(
            [
                (f"{dist_info}/METADATA", metadata_bytes),
                (f"{dist_info}/WHEEL", wheel_bytes),
                (f"{dist_info}/entry_points.txt", entry_points_bytes),
            ]
        )

        record_lines = [_record_line(path, data) for path, data in records]
        record_lines.append(f"{dist_info}/RECORD,,")
        zf.writestr(f"{dist_info}/RECORD", "\n".join(record_lines).encode("utf-8"))

    return wheel_path.name

