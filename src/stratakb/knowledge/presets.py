"""Layer presets: a knowledge layer and its sources described in one YAML file.

A preset names the layer, its chunking and routing patterns, and the folders
(source groups) to ingest, relative to a documents root. Applying a preset
creates the layer, or brings an existing layer made by this preset up to the
preset's settings, then clears its chunks and ingests every group, so a whole
documentation domain can be set up, or rebuilt, in one call. A layer with the
same name made another way is refused and left alone.

Example (see examples/ for complete presets):

    name: sepa
    display_name: SEPA Payments
    description: SEPA rulebooks, implementation guidelines and reason codes.
    chunk_config: {chunk_size: 1500, chunk_overlap: 200}
    routing_patterns: ['\\bsepa\\b', '\\bsct\\s*inst\\b']
    structure_patterns: ['(?P<label>AT-\\d{2,3})\\b']   # extra section starts
    answer_mode: grounded    # or extractive; grounded for a new layer when left out
    # Quoted, or YAML reads a leading * or ! as its own syntax; a layer keeps
    # its list when left out, and [] clears it
    archived_patterns: ['archive/', '*-2024.md', '!keep.md']
    sources:
      - name: rulebooks
        path: rulebooks
        description: Rulebook PDFs
        download: https://www.europeanpaymentscouncil.eu/
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import structlog
import yaml

from stratakb.core.audit import write_audit_log
from stratakb.knowledge.ingestion import _chunk_document, _discover_files, _parse_file
from stratakb.knowledge.layers import (
    DEFAULT_ANSWER_MODE,
    LayerError,
    LayerExistsError,
    LayerNotFoundError,
    LayerOriginError,
    LayerValidationError,
    _validate_answer_mode,
    _validate_archived_patterns,
    _validate_chunk_config,
    _validate_display_name,
    _validate_metadata_schema,
    _validate_name,
    _validate_routing_patterns,
    _validate_structure_patterns,
    create_layer,
    get_layer,
    may_claim,
    update_layer,
)
from stratakb.knowledge.outcomes import flagged_row
from stratakb.knowledge.policy import is_secret_name

if TYPE_CHECKING:
    from stratakb.config import Settings

logger = structlog.get_logger()

# A YAML value that starts with * (an alias) or ! (a tag): a list item, a
# mapping value or an entry in a [...] or {...} flow collection
_VALUE_START = re.compile(r"(?:^\s*-\s+|:\s+|[\[{,]\s*)[*!]")


@dataclass
class SourceGroup:
    """A folder of files to ingest into the preset's layer."""

    name: str
    path: str
    description: str = ""
    download: str = ""


@dataclass
class LayerPreset:
    """A knowledge layer definition plus the sources that fill it."""

    name: str
    display_name: str
    description: str = ""
    metadata_schema: dict = field(default_factory=dict)
    chunk_config: dict = field(default_factory=dict)
    routing_patterns: list[str] = field(default_factory=list)
    # Regular expressions that start a section at a line start, at ingestion
    structure_patterns: list[str] = field(default_factory=list)
    # None: a new layer gets DEFAULT_ANSWER_MODE, an existing layer keeps its mode
    answer_mode: str | None = None
    # None: a new layer has none, an existing layer keeps its list; [] clears it
    archived_patterns: list[str] | None = None
    sources: list[SourceGroup] = field(default_factory=list)
    # Directory the source paths are relative to, unless the caller overrides it
    root: Path | None = None


def _at_value_start(text: str, error: yaml.YAMLError) -> bool:
    """True when the YAML error sits on a line with a value starting with * or !,
    so quoting a pattern is the likely fix (not for a tab or a bad indent)."""
    lines = text.splitlines()
    for name in ("context_mark", "problem_mark"):
        mark = getattr(error, name, None)
        if mark is not None and mark.line < len(lines) and _VALUE_START.search(lines[mark.line]):
            return True
    return False


def load_preset(preset_path: str | Path) -> LayerPreset:
    """Read and validate a preset YAML file.

    Raises:
        FileNotFoundError: If the file does not exist.
        LayerValidationError: If the preset is malformed.
    """
    path = Path(preset_path)
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        hint = "; quote a pattern that starts with * or !" if _at_value_start(text, e) else ""
        raise LayerValidationError(f"Preset {path} is not valid YAML{hint}: {e}") from e
    if not isinstance(data, dict):
        raise LayerValidationError(f"Preset {path} must be a YAML mapping.")

    for key in ("name", "display_name", "sources"):
        if not data.get(key):
            raise LayerValidationError(f"Preset {path} is missing '{key}'.")
    # Wrong YAML types would otherwise end in a TypeError further down
    if not isinstance(data["name"], str):
        raise LayerValidationError(f"Preset {path}: 'name' must be a string.")
    if not isinstance(data["sources"], (list, str)):
        raise LayerValidationError(f"Preset {path}: 'sources' must be a list.")
    if data.get("root") and not isinstance(data["root"], str):
        raise LayerValidationError(f"Preset {path}: 'root' must be a string.")

    _validate_name(data["name"])
    display_name = _validate_display_name(data["display_name"])
    chunk_config = _validate_chunk_config(data.get("chunk_config") or {})
    routing_patterns = _validate_routing_patterns(data.get("routing_patterns") or [])
    structure_patterns = _validate_structure_patterns(data.get("structure_patterns") or [])
    answer_mode = data.get("answer_mode")
    if answer_mode is not None:
        answer_mode = _validate_answer_mode(answer_mode)
    # Not "or []": an absent key must stay None, and a bare string must be refused
    archived_patterns = data.get("archived_patterns")
    if archived_patterns is not None:
        archived_patterns = _validate_archived_patterns(archived_patterns)
    metadata_schema = _validate_metadata_schema(data.get("metadata_schema") or {})

    sources = []
    for raw in data["sources"]:
        if (
            not isinstance(raw, dict)
            or not raw.get("name")
            or not raw.get("path")
            or not isinstance(raw["name"], str)
            or not isinstance(raw["path"], str)
        ):
            raise LayerValidationError(f"Every source in {path} needs a 'name' and a 'path'.")
        sources.append(
            SourceGroup(
                name=raw["name"],
                path=raw["path"],
                description=raw.get("description", ""),
                download=raw.get("download", ""),
            )
        )

    root = path.parent / data["root"] if data.get("root") else path.parent

    return LayerPreset(
        name=data["name"],
        display_name=display_name,
        description=data.get("description") or "",
        metadata_schema=metadata_schema,
        chunk_config=chunk_config,
        routing_patterns=routing_patterns,
        structure_patterns=structure_patterns,
        answer_mode=answer_mode,
        archived_patterns=archived_patterns,
        sources=sources,
        root=root,
    )


class PresetInputError(Exception):
    """A preset path, preset file or documents root that cannot be used.

    The message is the refusal text shown to the caller.
    """


def open_preset(
    preset_path: str | Path, docs_root: str | Path | None = None
) -> tuple[LayerPreset, Path | None]:
    """Check a preset path and documents root, and load the preset.

    The input checks the MCP tool and scripts/apply_preset.py share, so both
    refuse the same inputs with the same text, before anything is written.

    Args:
        preset_path: Path to the preset YAML file, as the caller gave it.
        docs_root: Directory the source paths are relative to; empty or None
            means the preset's own root.

    Returns:
        The loaded preset and the documents root (None when not given).

    Raises:
        PresetInputError: With the refusal text.
    """
    # On Windows, reading a folder raises PermissionError, so check it first
    if Path(preset_path).is_dir():
        raise PresetInputError(f"Preset path is a folder, not a file: {preset_path}")
    try:
        preset = load_preset(preset_path)
    except FileNotFoundError:
        raise PresetInputError(f"Preset not found: {preset_path}") from None
    except UnicodeDecodeError:
        raise PresetInputError(f"Preset {preset_path} is not UTF-8 text.") from None
    except OSError as e:
        raise PresetInputError(
            f"Preset could not be read: {preset_path} ({e.strerror or type(e).__name__})"
        ) from None
    except (LayerError, ValueError) as e:
        raise PresetInputError(str(e)) from None

    if not docs_root:
        return preset, None
    root = Path(docs_root)
    if not root.exists():
        raise PresetInputError(f"Documents root not found: {docs_root}")
    if not root.is_dir():
        raise PresetInputError(f"Documents root is not a folder: {docs_root}")
    return preset, root


# ─── Dry-run parsing ────────────────────────────────────────────────


@dataclass
class DryRunResult:
    """Result of parsing a preset's sources without a database or embeddings."""

    total_files: int = 0
    parsed_files: int = 0
    failed_files: int = 0
    total_chunks: int = 0
    # Files a real run would store but flag (cut at a limit, probably scanned)
    total_flagged: int = 0
    errors: list[dict] = field(default_factory=list)
    group_stats: dict[str, dict] = field(default_factory=dict)


def dry_run_parse(preset: LayerPreset, root: Path | None = None) -> DryRunResult:
    """Parse every source group of a preset and report file and chunk counts.

    Args:
        preset: The loaded preset.
        root: Documents root; defaults to the preset's own root.

    Returns:
        DryRunResult with file counts, chunk estimates, the files a real run
        would flag, and any errors.
    """
    root = root or preset.root or Path(".")
    result = DryRunResult()

    for group in preset.sources:
        group_result = _parse_source_group(preset, root, group)
        result.total_files += group_result["files"]
        result.parsed_files += group_result["parsed"]
        result.failed_files += group_result["failed"]
        result.total_chunks += group_result["chunks"]
        result.total_flagged += len(group_result["flagged"])
        result.errors.extend(group_result["errors"])
        result.group_stats[group.name] = group_result

    logger.info(
        "preset_dry_run_complete",
        preset=preset.name,
        total_files=result.total_files,
        parsed=result.parsed_files,
        failed=result.failed_files,
        total_chunks=result.total_chunks,
    )
    return result


def dry_run_report(preset: LayerPreset, result: DryRunResult) -> dict:
    """The dry-run report the MCP tool and scripts/apply_preset.py both return."""
    return {
        "status": "dry_run_complete",
        "layer": preset.name,
        "total_files": result.total_files,
        "parsed_files": result.parsed_files,
        "failed_files": result.failed_files,
        "total_chunks": result.total_chunks,
        "total_flagged": result.total_flagged,
        "group_stats": {
            name: {
                "files": stats["files"],
                "parsed": stats["parsed"],
                "failed": stats["failed"],
                "chunks": stats["chunks"],
                "files_flagged": len(stats["flagged"]),
                "flagged": stats["flagged"] or None,
            }
            for name, stats in result.group_stats.items()
        },
        "errors": result.errors[:20] if result.errors else None,
    }


def _parse_source_group(preset: LayerPreset, root: Path, group: SourceGroup) -> dict:
    """Parse a single source group and return stats."""
    stats: dict = {
        "name": group.name,
        "description": group.description,
        "files": 0,
        "parsed": 0,
        "failed": 0,
        "chunks": 0,
        "flagged": [],
        "errors": [],
    }

    source_path = root / group.path
    if not source_path.exists():
        error = f"Source path not found: {source_path}"
        if group.download:
            error += f" (download from {group.download})"
        stats["errors"].append({"group": group.name, "error": error})
        return stats

    # Secret-looking names are never opened, as in a real ingest
    files = [f for f in _discover_files(source_path) if not is_secret_name(f.name)]
    stats["files"] = len(files)

    for file_path in files:
        parsed = _parse_file(file_path)
        if parsed.error:
            stats["failed"] += 1
            stats["errors"].append({
                "group": group.name,
                "file": str(file_path.name),
                "error": parsed.error,
            })
            continue

        chunks = _chunk_document(
            parsed,
            layer_name=preset.name,
            chunk_size=preset.chunk_config["chunk_size"],
            chunk_overlap=preset.chunk_config["chunk_overlap"],
            structure_patterns=preset.structure_patterns,
        )
        stats["parsed"] += 1
        stats["chunks"] += len(chunks)
        # A real run drops a file without chunks as no_text before flagging it
        if parsed.flag is not None and chunks:
            rel = (
                file_path.name
                if source_path.is_file()
                else file_path.relative_to(source_path).as_posix()
            )
            stats["flagged"].append(flagged_row(rel, parsed.flag.reason, parsed.flag.count))

    return stats


# ─── Layer creation and ingestion ────────────────────────────────────


def _preset_settings(preset: LayerPreset) -> dict:
    """The layer settings a preset sets, in reporting order, as they are stored.

    answer_mode and archived_patterns are left out when the preset does not set
    them, so the layer keeps its own.
    """
    settings = {
        "display_name": preset.display_name,
        "description": preset.description or "",
        "metadata_schema": preset.metadata_schema,
        "chunk_config": preset.chunk_config,
        "routing_patterns": preset.routing_patterns,
        "structure_patterns": preset.structure_patterns,
    }
    if preset.answer_mode is not None:
        settings["answer_mode"] = preset.answer_mode
    if preset.archived_patterns is not None:
        settings["archived_patterns"] = preset.archived_patterns
    return settings


def preset_layer_changes(existing: dict, preset: LayerPreset) -> list[str]:
    """Names of the settings whose stored value differs from the preset's."""
    return [
        key for key, value in _preset_settings(preset).items() if existing.get(key) != value
    ]


def _preset_origin(preset: LayerPreset) -> str:
    """The origin recorded on a layer made by the preset."""
    return f"preset:{preset.name}"


def _refused(origin: str | None, preset: LayerPreset) -> dict:
    message = (
        f"The layer '{preset.name}' was not made by this preset "
        f"(origin '{origin}'). "
        "Rename the preset's 'name' or delete that layer."
    )
    return {"status": "refused", "changes": [], "message": message}


def _layer_decision(existing: dict, preset: LayerPreset) -> dict:
    """What applying the preset does to its existing layer, as the dry run reports it.

    "would_claim" is a layer with no recorded origin whose settings already
    match: applying the preset only marks it as made by the preset.

    Returns {"status": "refused", "changes": [], "message": ...} or
    {"status": "would_update" | "would_claim" | "unchanged", "changes": [setting names]}.
    """
    if not may_claim(existing.get("origin"), _preset_origin(preset)):
        return _refused(existing.get("origin"), preset)
    changes = preset_layer_changes(existing, preset)
    if changes:
        status = "would_update"
    elif existing.get("origin") is None:
        status = "would_claim"
    else:
        status = "unchanged"
    return {"status": status, "changes": changes}


async def check_preset_layer(database_url: str, preset: LayerPreset) -> dict:
    """Report, without writing, what applying the preset would do to its layer.

    Returns {"status": "would_create" | "would_update" | "would_claim" | "unchanged"
    | "refused", "changes": [setting names]}, plus a "message" when refused.
    """
    try:
        existing = await get_layer(database_url, name=preset.name)
    except LayerNotFoundError:
        return {"status": "would_create", "changes": []}
    return _layer_decision(existing, preset)


async def create_preset_layer(database_url: str, preset: LayerPreset) -> dict:
    """Create the preset's knowledge layer, or bring an existing one up to the preset.

    An existing layer made by this preset, or with no recorded origin (made
    before origins were recorded, then marked as coming from this preset),
    takes the preset's settings; only those that differ are written, in the
    same UPDATE as the origin, which only succeeds while no other origin is
    stored. An existing layer made another way is refused and left unchanged.

    Returns {"status": "created" | "updated" | "exists" | "refused",
    "changes": [setting names]}, plus "layer" when created and "message"
    otherwise.
    """
    origin = _preset_origin(preset)
    try:
        layer = await create_layer(
            database_url,
            name=preset.name,
            display_name=preset.display_name,
            description=preset.description,
            metadata_schema=preset.metadata_schema,
            chunk_config=preset.chunk_config,
            routing_patterns=preset.routing_patterns,
            answer_mode=preset.answer_mode or DEFAULT_ANSWER_MODE,
            structure_patterns=preset.structure_patterns,
            archived_patterns=preset.archived_patterns,
            origin=origin,
        )
        return {"status": "created", "layer": layer, "changes": []}
    except LayerExistsError:
        existing = await get_layer(database_url, name=preset.name)
        decision = _layer_decision(existing, preset)
        if decision["status"] == "refused":
            logger.warning(
                "preset_layer_refused", preset=preset.name, origin=existing.get("origin")
            )
            return decision

        status = decision["status"]
        changes = decision["changes"]
        # Already this preset's and up to date: no write (it would bump updated_at)
        if status != "unchanged":
            settings = _preset_settings(preset)
            try:
                await update_layer(
                    database_url,
                    preset.name,
                    claim_origin=origin,
                    **{key: settings[key] for key in changes},
                )
            except LayerOriginError as e:
                # Another origin was written after the read above
                logger.warning("preset_layer_refused", preset=preset.name, origin=e.origin)
                return _refused(e.origin, preset)
        if status != "would_update":
            return {
                "status": "exists",
                "changes": [],
                "message": f"Layer '{preset.name}' already exists",
            }
        return {
            "status": "updated",
            "changes": changes,
            "message": f"Layer '{preset.name}' updated: {', '.join(changes)}",
        }


async def ingest_preset(
    database_url: str,
    openai_api_key: str,
    preset: LayerPreset,
    root: Path | None = None,
    *,
    settings: Settings | None = None,
) -> dict:
    """Replace the preset layer's chunks with a fresh ingestion of every source group.

    Args:
        database_url: PostgreSQL connection URL.
        openai_api_key: OpenAI API key (only needed for the openai embedding backend).
        preset: The loaded preset.
        root: Documents root; defaults to the preset's own root.
        settings: The settings every group's embedding uses. Without them,
            the environment's, read when embedding.

    Returns:
        Combined ingestion results across all source groups. Each completed
        group carries files_flagged and flagged (the files stored but flagged,
        with paths relative to that group's folder, or None); total_flagged
        sums them.
    """
    from stratakb.knowledge.ingestion import clear_layer, ingest_documents

    root = root or preset.root or Path(".")

    # Clear the layer once (full re-ingestion); each group then syncs from its own root
    await clear_layer(database_url, preset.name)

    results: dict = {
        "layer_name": preset.name,
        "groups": {},
        "total_docs": 0,
        "total_chunks": 0,
        "total_errors": 0,
        "total_flagged": 0,
    }

    for group in preset.sources:
        source_path = root / group.path

        if not source_path.exists():
            skipped: dict = {"status": "skipped", "error": f"Path not found: {source_path}"}
            if group.download:
                skipped["download"] = group.download
            results["groups"][group.name] = skipped
            continue

        logger.info("preset_ingesting_group", preset=preset.name, group=group.name)

        try:
            result = await ingest_documents(
                database_url,
                openai_api_key,
                layer_name=preset.name,
                source_path=str(source_path),
                settings=settings,
            )
            results["groups"][group.name] = {
                "status": result.status,
                "docs_processed": result.docs_processed,
                "docs_failed": result.docs_failed,
                "chunks_created": result.chunks_created,
                "files_flagged": result.files_flagged,
                "flagged": result.flagged_rows(),
                "duration_seconds": round(result.duration_seconds, 1),
            }
            results["total_docs"] += result.docs_processed
            results["total_chunks"] += result.chunks_created
            results["total_errors"] += result.docs_failed
            results["total_flagged"] += result.files_flagged
        except Exception as e:
            results["groups"][group.name] = {"status": "error", "error": str(e)}
            results["total_errors"] += 1

    return results


async def apply_preset(
    database_url: str,
    openai_api_key: str,
    preset: LayerPreset,
    root: Path | None = None,
    *,
    settings: Settings,
    tool_name: str,
    parameters: dict,
) -> dict:
    """Apply a preset for real: check the embedding path, write the layer, ingest, audit.

    tool_name names the caller in both audit entries; parameters are the
    apply_preset entry's. Returns {"status": "error", "error": ...} when nothing
    was written (embedding setup, a refused layer, a LayerError), else
    {"status": "completed", "layer", "layer_changes", "ingestion"}.
    """
    # Imported here so tests that patch it in its own module reach this call
    from stratakb.knowledge.embeddings import embedding_key_error

    if err := embedding_key_error(settings, openai_api_key):
        return {"status": "error", "error": err}

    try:
        layer_result = await create_preset_layer(database_url, preset)
        error = layer_result["message"] if layer_result["status"] == "refused" else None
    except LayerError as e:
        error = str(e)
    if error is not None:
        # Nothing was changed, so there is nothing to audit
        return {"status": "error", "error": error}
    # Written before the ingest: the patterns are stored, and it can raise
    if "archived_patterns" in layer_result["changes"] or (
        layer_result["status"] == "created" and preset.archived_patterns
    ):
        await write_audit_log(
            database_url,
            action="set_archived_patterns",
            tool_name=tool_name,
            parameters={"layer": preset.name, "patterns": preset.archived_patterns},
        )
    ingest_result = await ingest_preset(
        database_url, openai_api_key, preset, root, settings=settings
    )

    layer_text = f"Layer '{preset.name}': {layer_result['status']}"
    if layer_result["changes"]:
        layer_text += f" ({', '.join(layer_result['changes'])})"
    await write_audit_log(
        database_url,
        action="apply_preset",
        tool_name=tool_name,
        parameters=parameters,
        result_summary=(
            f"{layer_text}, ingested {ingest_result['total_docs']} docs, "
            f"{ingest_result['total_chunks']} chunks"
        ),
    )

    return {
        "status": "completed",
        "layer": layer_result["status"],
        "layer_changes": layer_result["changes"],
        "ingestion": ingest_result,
    }
