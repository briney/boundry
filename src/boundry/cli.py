"""Agent-first Typer CLI for boundry (manual, runtime, score, optimize, oracle-dataset, and benchmark)."""

from __future__ import annotations

import csv
import http.client
import io
import json
import logging
import os
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, NoReturn, cast

import typer

from boundry.benchmarks.runner import (
    BenchmarkRunConfig,
    BenchmarkShardPreflight,
    BenchmarkShardSummary,
    BenchmarkSummaryReport,
    check_benchmark_shard,
    run_benchmark_shard,
    summarize_benchmark_runs,
)
from boundry.benchmarks.skempi import (
    DEFAULT_SKEMPI_CSV_URL,
    DEFAULT_SKEMPI_PDBS_URL,
    fetch_benchmark_data,
    resolve_benchmark_data_dir,
)
from boundry.core.errors import BoundryError, RuntimeEnvironmentError, ValidationError
from boundry.core.runtime import RuntimeInfo, detect_runtime
from boundry.core.types import (
    ComplexSpec,
    DdGResult,
    HetatmPolicy,
    MutationSet,
    PreflightReport,
    parse_mutation_set,
)
from boundry.ensembles.base import parse_protocol_config
from boundry.manual import AVAILABLE_TOPICS, load_manual
from boundry.scoring.gam import load_gam_from_path, normalize_gam_split
from boundry.scoring.phase2 import Phase2Config
from boundry.workflows.design import (
    STANDARD_AMINO_ACIDS_3,
    LeadMaterializationMode,
    LiabilityFilterConfig,
)
from boundry.workflows.optimize import (
    OptimizeConfig,
    OptimizePreflightReport,
    OptimizeResult,
    check_optimize,
    optimize_interface,
)
from boundry.workflows.oracle import (
    OracleConfig,
    OracleShardPreflight,
    OracleShardSummary,
    check_oracle_shard,
    run_oracle_shard,
)
from boundry.workflows.score import check_mutations, score_mutations

app = typer.Typer(
    rich_markup_mode=None,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

benchmark_app = typer.Typer(
    help="Head-to-head SKEMPI v2 / AB-Bind / ZEMu benchmark workflows.",
    rich_markup_mode=None,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
app.add_typer(benchmark_app, name="benchmark")


class _DynamicStderrHandler(logging.Handler):
    """Logging handler that resolves active sys.stderr dynamically inside emit()."""

    def emit(self, record: logging.LogRecord) -> None:
        stream = sys.stderr
        if stream is None or getattr(stream, "closed", False):
            return
        try:
            msg = self.format(record)
            stream.write(msg + "\n")
            stream.flush()
        except (OSError, ValueError, TypeError):
            self.handleError(record)


@contextmanager
def _cli_stderr_logging() -> Iterator[None]:
    """Temporarily route boundry logs exclusively to active sys.stderr."""
    boundry_logger = logging.getLogger("boundry")
    prev_handlers = list(boundry_logger.handlers)
    prev_propagate = boundry_logger.propagate
    prev_level = boundry_logger.level

    handler = _DynamicStderrHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    boundry_logger.handlers = [handler]
    boundry_logger.propagate = False
    boundry_logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        boundry_logger.handlers = prev_handlers
        boundry_logger.propagate = prev_propagate
        boundry_logger.setLevel(prev_level)


@app.callback()
def _cli_callback(ctx: typer.Context) -> None:
    """Configure stream hygiene for the active CLI invocation."""
    ctx.with_resource(_cli_stderr_logging())


def _dump_json(payload: Any, *, indent: int | None = 2) -> str:
    return json.dumps(payload, indent=indent, allow_nan=False)


def _emit_error(err: BoundryError, *, json_output: bool) -> NoReturn:
    if json_output:
        sys.stderr.write(_dump_json(err.to_dict(), indent=None) + "\n")
    else:
        sys.stderr.write(f"{err.error_code}: {err.message}\n")
        if err.hint:
            sys.stderr.write(f"Hint: {err.hint}\n")
    sys.stderr.flush()
    raise typer.Exit(code=err.exit_code)


def _handle_cli_exception(
    exc: Exception,
    *,
    json_output: bool,
    runtime_hint: str = "Use '--device cpu' or verify CUDA availability and device index.",
) -> NoReturn:
    if isinstance(exc, BoundryError):
        _emit_error(exc, json_output=json_output)
    if isinstance(exc, (RuntimeError, OSError, http.client.HTTPException)):
        _emit_error(
            RuntimeEnvironmentError(str(exc), hint=runtime_hint),
            json_output=json_output,
        )
    if isinstance(exc, (ValueError, TypeError)):
        _emit_error(ValidationError(str(exc)), json_output=json_output)
    raise exc


def _write_stdout(text: str) -> None:
    if text and not text.endswith("\n"):
        text = f"{text}\n"
    sys.stdout.write(text)
    sys.stdout.flush()


def _parse_chain_list(raw: str, flag_name: str) -> tuple[str, ...]:
    cleaned = raw.strip()
    if not cleaned:
        raise ValidationError(
            f"Empty {flag_name} chain specification.",
            hint=f"Provide comma-separated chain IDs for {flag_name}, e.g. 'H,L'.",
        )
    parts = [part.strip() for part in cleaned.split(",")]
    if any(not part for part in parts):
        raise ValidationError(
            f"Malformed {flag_name} chain list '{raw}': empty chain entry between commas.",
            hint=f"Remove leading, trailing, or consecutive commas in {flag_name}.",
        )
    return tuple(parts)


def _parse_mutations_inputs(raw_inputs: Sequence[str]) -> list[MutationSet]:
    if not raw_inputs:
        raise ValidationError(
            "No mutations specified.",
            hint="Provide --mutations with inline specs (e.g. 'H:Y100AW') or a mutation file path.",
        )

    mutation_sets: list[MutationSet] = []
    for raw_item in raw_inputs:
        cleaned = raw_item.strip()
        if not cleaned:
            raise ValidationError(
                "Empty --mutations specification.",
                hint="Provide inline mutation specs (e.g. 'H:A3A,H:A3W') or an existing file path.",
            )

        candidate = Path(cleaned)
        try:
            is_file = candidate.is_file()
        except OSError:
            is_file = False
        if is_file:
            file_sets: list[MutationSet] = []
            try:
                content = candidate.read_text(encoding="utf-8")
            except OSError as exc:
                raise ValidationError(
                    f"Failed to read mutation file '{candidate}': {exc}",
                    hint="Verify file permissions and UTF-8 encoding.",
                ) from exc
            for line in content.splitlines():
                stripped_line = line.strip()
                if not stripped_line or stripped_line.startswith("#"):
                    continue
                file_sets.append(parse_mutation_set(stripped_line))
            if not file_sets:
                raise ValidationError(
                    f"Mutation file '{candidate}' contains no mutation entries.",
                    hint="Add one mutation specification per line (e.g. 'H:Y100AW').",
                )
            mutation_sets.extend(file_sets)
            continue

        if ":" not in cleaned and (
            "/" in cleaned
            or "\\" in cleaned
            or candidate.suffix.lower() in {".txt", ".mut", ".list", ".csv"}
        ):
            raise ValidationError(
                f"Mutation file not found: {cleaned}",
                hint="Provide an existing file path or inline mutation specs (e.g. 'H:A3A,H:A3W').",
            )

        if ";" in cleaned:
            groups = [group.strip() for group in cleaned.split(";")]
            if any(not group for group in groups):
                raise ValidationError(
                    f"Malformed --mutations specification '{raw_item}': empty group between semicolons.",
                    hint="Remove leading, trailing, or consecutive semicolons.",
                )
            for group in groups:
                mutation_sets.append(parse_mutation_set(group))
        else:
            entries = [entry.strip() for entry in cleaned.split(",")]
            if any(not entry for entry in entries):
                raise ValidationError(
                    f"Malformed --mutations specification '{raw_item}': empty entry between commas.",
                    hint="Remove leading, trailing, or consecutive commas.",
                )
            for entry in entries:
                mutation_sets.append(parse_mutation_set(entry))

    return mutation_sets


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _format_mutation_set(mut_set: MutationSet) -> str:
    return ",".join(
        f"{m.residue_id.format()}:{m.wt_block}->{m.mut_block}" for m in mut_set.mutations
    )


def _results_to_csv(results: Sequence[DdGResult]) -> str:
    buf = io.StringIO()
    fieldnames = [
        "mutations",
        "label",
        "ddg_raw",
        "ddg_gam",
        "ddg_stability_raw",
        "ddg_std",
        "ddg_sem",
        "ddg_median",
        "n_frames",
        "per_frame_ddg",
        "per_term_interface_deltas",
        "per_term_stability_deltas",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for res in results:
        writer.writerow(
            {
                "mutations": _format_mutation_set(res.mutation_set),
                "label": "" if res.mutation_set.label is None else res.mutation_set.label,
                "ddg_raw": res.ddg_raw,
                "ddg_gam": "" if res.ddg_gam is None else res.ddg_gam,
                "ddg_stability_raw": res.ddg_stability_raw,
                "ddg_std": res.ddg_std,
                "ddg_sem": res.ddg_sem,
                "ddg_median": res.ddg_median,
                "n_frames": len(res.per_frame_ddg),
                "per_frame_ddg": _dump_json(res.per_frame_ddg, indent=None),
                "per_term_interface_deltas": _dump_json(res.per_term_interface_deltas, indent=None),
                "per_term_stability_deltas": _dump_json(res.per_term_stability_deltas, indent=None),
            }
        )
    return buf.getvalue()


def _preflight_to_csv(report: PreflightReport) -> str:
    buf = io.StringIO()
    fieldnames = [
        "structure_path",
        "num_blocks",
        "num_atoms",
        "num_mutations",
        "num_unique_shells",
        "recommended_max_poses_per_batch",
        "warnings",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    payload = report.to_dict()
    payload["warnings"] = _dump_json(payload["warnings"], indent=None)
    writer.writerow(payload)
    return buf.getvalue()


def _format_runtime_human(info: RuntimeInfo) -> str:
    lines = [
        f"device: {info.device}",
        f"device_name: {info.device_name}",
        f"vram_bytes: {info.vram_bytes if info.vram_bytes is not None else 'none'}",
        f"sm_arch: {info.sm_arch if info.sm_arch is not None else 'none'}",
        f"has_cuda: {info.has_cuda}",
        f"has_tmol: {info.has_tmol}",
        f"has_openmm: {info.has_openmm}",
        f"has_tmol_cuda: {info.has_tmol_cuda}",
    ]
    return "\n".join(lines)


def _format_preflight_human(report: PreflightReport) -> str:
    lines = [
        f"structure: {report.structure_path}",
        f"num_blocks: {report.num_blocks}",
        f"num_atoms: {report.num_atoms}",
        f"num_mutations: {report.num_mutations}",
        f"num_unique_shells: {report.num_unique_shells}",
        f"recommended_max_poses_per_batch: {report.recommended_max_poses_per_batch}",
        f"warnings: {len(report.warnings)}",
    ]
    return "\n".join(lines)


def _format_results_human(results: Sequence[DdGResult]) -> str:
    if not results:
        return "No mutations scored."
    lines: list[str] = []
    for res in results:
        mut_label = _format_mutation_set(res.mutation_set)
        gam_str = "none" if res.ddg_gam is None else f"{res.ddg_gam:.4f}"
        lines.append(
            f"{mut_label}\tddg_raw={res.ddg_raw:.4f}\t"
            f"ddg_gam={gam_str}\t"
            f"ddg_stability_raw={res.ddg_stability_raw:.4f}\t"
            f"ddg_std={res.ddg_std:.4f}\tn_frames={len(res.per_frame_ddg)}"
        )
    return "\n".join(lines)


def _format_benchmark_preflight_human(report: BenchmarkShardPreflight) -> str:
    lines = [
        f"split: {report.split}",
        f"total_complexes: {report.total_complexes}",
        f"shard_complexes: {report.shard_complexes}",
        f"shard_mutations: {report.shard_mutations}",
        f"protocols: {', '.join(report.protocols)}",
        f"num_frames_list: {', '.join(str(nf) for nf in report.num_frames_list)}",
        f"shard_index: {report.shard_index}",
        f"num_shards: {report.num_shards}",
    ]
    return "\n".join(lines)


def _format_benchmark_shard_human(summary: BenchmarkShardSummary) -> str:
    lines = [
        f"output_dir: {summary.output_dir}",
        f"shard_index: {summary.shard_index}",
        f"num_shards: {summary.num_shards}",
        f"completed_checkpoints: {summary.completed_checkpoints}",
        f"skipped_checkpoints: {summary.skipped_checkpoints}",
        f"failed_complexes: {summary.failed_complexes}",
        f"checkpoint_paths: {len(summary.checkpoint_paths)}",
    ]
    return "\n".join(lines)


def _format_benchmark_summary_human(report: BenchmarkSummaryReport) -> str:
    lines = [
        f"rows: {len(report.rows)}",
        f"pareto_rows: {len(report.pareto_rows)}",
        f"leaderboard_md_path: {report.leaderboard_md_path}",
        f"leaderboard_csv_path: {report.leaderboard_csv_path}",
        f"predictions_csv_path: {report.predictions_csv_path}",
        f"summary_json_path: {report.summary_json_path}",
        f"exported_gam_paths: {len(report.exported_gam_paths)}",
    ]
    return "\n".join(lines)


def _format_optimize_preflight_human(report: OptimizePreflightReport) -> str:
    positions = ", ".join(report.designable_positions) if report.designable_positions else "none"
    lines = [
        f"structure: {report.structure_path}",
        f"designable_positions: {positions}",
        f"first_round_single_candidates: {report.first_round_single_candidates}",
        f"first_round_liability_filtered: {report.first_round_liability_filtered}",
        f"unique_shells: {report.unique_shells}",
        f"rounds: {report.rounds}",
        f"beam_width: {report.beam_width}",
        f"mutations_per_round: {report.mutations_per_round}",
        f"recommended_max_poses_per_batch: {report.recommended_max_poses_per_batch}",
        f"warnings: {len(report.warnings)}",
    ]
    return "\n".join(lines)


def _format_optimize_result_human(result: OptimizeResult) -> str:
    best = result.best_lead
    cum_muts = _format_mutation_set(best.cumulative_mutations) or "WT"
    lines = [
        f"scoring_metric: {result.scoring_metric}",
        f"halted_early: {result.halted_early}",
        f"halt_reason: {result.halt_reason if result.halt_reason is not None else 'none'}",
        f"best_lead: {best.lead_id}",
        f"best_mutations: {cum_muts}",
        f"best_cumulative_ddg: {best.cumulative_ddg:.4f}",
        f"best_ranking_score: {best.ranking_score:.4f}",
        f"best_structure_path: {best.structure_path if best.structure_path is not None else 'none'}",
        f"final_beam_size: {len(result.final_beam)}",
        f"rounds_completed: {len(result.history.rounds)}",
        f"total_candidates_scored: {len(result.history.records)}",
        (
            "round_history_parquet_path: "
            f"{result.round_history_parquet_path if result.round_history_parquet_path is not None else 'none'}"
        ),
        (
            "summary_json_path: "
            f"{result.summary_json_path if result.summary_json_path is not None else 'none'}"
        ),
    ]
    return "\n".join(lines)


def _format_oracle_preflight_human(report: OracleShardPreflight) -> str:
    lines = [
        f"manifest_path: {report.manifest_path}",
        f"total_complexes: {report.total_complexes}",
        f"shard_complexes: {report.shard_complexes}",
        f"estimated_shard_mutations: {report.estimated_shard_mutations}",
        f"protocol_id: {report.protocol_id}",
        f"num_frames: {report.num_frames}",
        f"shard_index: {report.shard_index}",
        f"num_shards: {report.num_shards}",
    ]
    return "\n".join(lines)


def _format_oracle_summary_human(summary: OracleShardSummary) -> str:
    lines = [
        f"output_dir: {summary.output_dir}",
        (
            "shard_parquet_path: "
            f"{summary.shard_parquet_path if summary.shard_parquet_path is not None else 'none'}"
        ),
        f"shard_index: {summary.shard_index}",
        f"num_shards: {summary.num_shards}",
        f"completed_complexes: {summary.completed_complexes}",
        f"skipped_complexes: {summary.skipped_complexes}",
        f"failed_complexes: {summary.failed_complexes}",
        f"total_rows_written: {summary.total_rows_written}",
        f"part_paths: {len(summary.part_paths)}",
    ]
    return "\n".join(lines)


def _validate_dir_option(path: Path | None, *, flag_name: str) -> None:
    if path is None:
        return
    try:
        if path.exists() and not path.is_dir():
            raise ValidationError(
                f"{flag_name} path '{path}' exists and is not a directory.",
                hint=f"Specify a directory path for {flag_name}.",
            )
    except OSError as exc:
        raise ValidationError(
            f"Invalid {flag_name} path '{path}': {exc}",
            hint=f"Specify a writable directory path for {flag_name}.",
        ) from exc


def _split_comma_option(
    raw_items: Sequence[str],
    *,
    flag_name: str,
    hint: str,
) -> list[str]:
    parsed: list[str] = []
    for raw_item in raw_items:
        cleaned = raw_item.strip()
        if not cleaned:
            raise ValidationError(f"Empty {flag_name} specification.", hint=hint)
        parts = [part.strip() for part in cleaned.split(",")]
        if any(not part for part in parts):
            raise ValidationError(
                f"Malformed {flag_name} specification '{raw_item}': empty entry between commas.",
                hint=f"Remove leading, trailing, or consecutive commas in {flag_name}.",
            )
        parsed.extend(parts)
    return parsed


def _parse_benchmark_protocols(raw_protocols: Sequence[str] | None) -> tuple[str, ...]:
    if not raw_protocols:
        return ("C-pre",)
    return tuple(
        _split_comma_option(
            raw_protocols,
            flag_name="--protocols",
            hint="Provide protocol names such as 'C-pre' or 'C-pre,D-gbn2'.",
        )
    )


def _parse_benchmark_num_frames(raw_frames: Sequence[str] | None) -> tuple[int, ...]:
    if not raw_frames:
        return (35,)
    tokens = _split_comma_option(
        raw_frames,
        flag_name="--num-frames",
        hint="Provide positive integers such as '35' or '5,15,35'.",
    )
    parsed: list[int] = []
    for part in tokens:
        try:
            parsed.append(int(part))
        except ValueError as exc:
            raise ValidationError(
                f"Invalid integer '{part}' in --num-frames.",
                hint="Specify positive integers such as '35' or '5,15,35'.",
            ) from exc
    return tuple(parsed)


def _validate_score_gam_preflight(gam: str, gam_split: str) -> None:
    normalize_gam_split(gam_split)
    cleaned = gam.strip()
    if not cleaned:
        raise ValidationError(
            "gam specification cannot be empty.",
            hint="Pass 'auto', 'none', or a path to a calibrated GAM JSON artifact.",
        )
    if cleaned.lower() not in {"auto", "none"}:
        load_gam_from_path(Path(cleaned))


def _write_output_file(
    output_path: Path,
    *,
    json_payload: Any,
    csv_text: str,
) -> None:
    suffix = output_path.suffix.lower()
    if suffix == ".json":
        content = _dump_json(json_payload) + "\n"
    elif suffix == ".csv":
        content = csv_text
    else:
        raise ValidationError(
            f"Unsupported output format '{output_path.suffix}' for '{output_path}'.",
            hint="Specify an output path ending in '.json' or '.csv'.",
        )

    try:
        if output_path.is_dir():
            raise ValidationError(
                f"Output path '{output_path}' is an existing directory.",
                hint="Specify a writable file path ending in '.json' or '.csv', not a directory.",
            )
        _atomic_write_text(output_path, content)
    except (IsADirectoryError, NotADirectoryError) as exc:
        raise ValidationError(
            f"Failed to write output file '{output_path}': {exc}",
            hint="Specify a valid file path ending in '.json' or '.csv', not a directory.",
        ) from exc
    except OSError as exc:
        raise RuntimeEnvironmentError(
            f"Failed to write output file '{output_path}': {exc}",
            hint="Verify directory permissions, available disk space, and that the parent path is writable.",
        ) from exc


@app.command()
def manual(
    topic: Annotated[
        str,
        typer.Argument(
            help="Manual topic to display (overview, cli, protocols, workflows, benchmarks, schemas)."
        ),
    ] = "overview",
) -> None:
    """Print packaged plain-Markdown documentation to stdout."""
    try:
        content = load_manual(topic)
    except ValueError as exc:
        valid = ", ".join(AVAILABLE_TOPICS)
        sys.stderr.write(f"{exc}\nValid topics: {valid}\n")
        sys.stderr.flush()
        raise typer.Exit(code=2) from exc
    _write_stdout(content)


@app.command()
def runtime(
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            help="Compute device ('cpu', 'cuda', 'cuda:<index>', or auto-detect if omitted).",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit strict JSON to stdout.",
        ),
    ] = False,
) -> None:
    """Inspect compute device capabilities and available molecular backends."""
    try:
        info = detect_runtime(device)
    except BoundryError as exc:
        _emit_error(exc, json_output=json_output)
    except RuntimeError as exc:
        _emit_error(
            RuntimeEnvironmentError(
                str(exc),
                hint="Use '--device cpu' or verify CUDA availability and device index.",
            ),
            json_output=json_output,
        )
    except ValueError as exc:
        _emit_error(
            ValidationError(
                str(exc),
                hint="Specify --device as 'cpu', 'cuda', or 'cuda:<index>'.",
            ),
            json_output=json_output,
        )

    if json_output:
        _write_stdout(_dump_json(info.to_dict()))
    else:
        _write_stdout(_format_runtime_human(info))


@app.command()
def score(
    structure: Annotated[
        Path,
        typer.Argument(help="Path to input PDB or mmCIF structure."),
    ],
    paratope: Annotated[
        str,
        typer.Option(
            "--paratope",
            help="Comma-separated paratope chain IDs (e.g. 'H,L').",
        ),
    ],
    antigen: Annotated[
        str,
        typer.Option(
            "--antigen",
            help="Comma-separated antigen chain IDs (e.g. 'A').",
        ),
    ],
    mutations: Annotated[
        list[str],
        typer.Option(
            "--mutations",
            help="Inline mutation spec(s) or path to a newline-delimited mutation file.",
        ),
    ],
    protocol: Annotated[
        str,
        typer.Option(
            "--protocol",
            help=(
                "Phase-1 ensemble protocol or preset "
                "(single_frame, A-gbn2, A-tip3p, B-35k, B-short, B-mala, "
                "C-pre, C-post, D-gbn2, D-tip3p)."
            ),
        ),
    ] = "single_frame",
    num_frames: Annotated[
        int | None,
        typer.Option(
            "--num-frames",
            help="Override number of Phase-1 ensemble frames.",
        ),
    ] = None,
    cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--cache-dir",
            help="Optional directory for caching Phase-1 WT PoseStack ensembles.",
        ),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option(
            "--seed",
            help="Override random seed for Phase-1 sampling and Phase-2 scoring.",
        ),
    ] = None,
    hetatm_policy: Annotated[
        HetatmPolicy,
        typer.Option(
            "--hetatm-policy",
            case_sensitive=False,
            help="Policy for non-water HETATM blocks: strict, warn_and_strip, or preserve.",
        ),
    ] = HetatmPolicy.STRICT,
    allow_interface_breaks: Annotated[
        bool,
        typer.Option(
            "--allow-interface-breaks",
            help="Allow polymer chain breaks within the mutation active shell.",
        ),
    ] = False,
    max_poses_per_batch: Annotated[
        int | None,
        typer.Option(
            "--max-poses-per-batch",
            help="Override maximum PoseStack poses per batch.",
        ),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            help="Compute device ('cpu', 'cuda', 'cuda:<index>', or auto-detect if omitted).",
        ),
    ] = None,
    gam: Annotated[
        str,
        typer.Option(
            "--gam",
            help="GAM calibration mode ('auto', 'none', or path to a calibrated GAM JSON artifact).",
        ),
    ] = "auto",
    gam_split: Annotated[
        str,
        typer.Option(
            "--gam-split",
            help="Benchmark split for packaged GAM lookup (e.g., 'ab_bind', 'skempi_all', 'zemu').",
        ),
    ] = "ab_bind",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Optional output path (.json or .csv) written atomically.",
        ),
    ] = None,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Run fast CPU preflight validation without invoking tmol scoring.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit strict JSON to stdout.",
        ),
    ] = False,
) -> None:
    """Validate mutations (--check) or compute Phase-2 interface and stability ddG."""
    try:
        if output is not None:
            try:
                is_dir = output.is_dir()
            except OSError as exc:
                raise ValidationError(
                    f"Invalid output path '{output}': {exc}",
                    hint="Specify a writable file path ending in '.json' or '.csv'.",
                ) from exc
            if is_dir:
                raise ValidationError(
                    f"Output path '{output}' is an existing directory.",
                    hint="Specify a writable file path ending in '.json' or '.csv', not a directory.",
                )
            if output.suffix.lower() not in {".json", ".csv"}:
                raise ValidationError(
                    f"Unsupported output format '{output.suffix}' for '{output}'.",
                    hint="Specify an output path ending in '.json' or '.csv'.",
                )

        if cache_dir is not None:
            try:
                if cache_dir.exists() and not cache_dir.is_dir():
                    raise ValidationError(
                        f"Cache path '{cache_dir}' exists and is not a directory.",
                        hint="Specify a directory path for --cache-dir.",
                    )
            except OSError as exc:
                raise ValidationError(
                    f"Invalid --cache-dir path '{cache_dir}': {exc}",
                    hint="Specify a writable directory path for --cache-dir.",
                ) from exc

        protocol_config = parse_protocol_config(
            protocol,
            num_frames=num_frames,
            seed=seed,
        )
        paratope_chains = _parse_chain_list(paratope, "--paratope")
        antigen_chains = _parse_chain_list(antigen, "--antigen")
        mutation_sets = _parse_mutations_inputs(mutations)
        complex_spec = ComplexSpec(
            structure_path=structure,
            paratope_chains=paratope_chains,
            antigen_chains=antigen_chains,
        )

        if check:
            _validate_score_gam_preflight(gam, gam_split)
            report = check_mutations(
                complex_spec,
                mutation_sets,
                protocol=protocol_config,
                hetatm_policy=hetatm_policy,
                allow_interface_breaks=allow_interface_breaks,
                device=device,
            )
            report_dict = report.to_dict()
            if output is not None:
                _write_output_file(
                    output,
                    json_payload=report_dict,
                    csv_text=_preflight_to_csv(report),
                )
            if json_output:
                _write_stdout(_dump_json(report_dict))
            else:
                _write_stdout(_format_preflight_human(report))
            return

        p2_kwargs: dict[str, Any] = {}
        if max_poses_per_batch is not None:
            p2_kwargs["max_poses_per_batch"] = max_poses_per_batch
        if seed is not None:
            p2_kwargs["seed"] = seed
        config = Phase2Config(**p2_kwargs)
        results = score_mutations(
            complex_spec,
            mutation_sets,
            protocol=protocol_config,
            cache_dir=cache_dir,
            phase2_config=config,
            hetatm_policy=hetatm_policy,
            allow_interface_breaks=allow_interface_breaks,
            device=device,
            gam=gam,
            gam_split=gam_split,
        )
        records = [res.to_dict() for res in results]
        if output is not None:
            _write_output_file(
                output,
                json_payload=records,
                csv_text=_results_to_csv(results),
            )
        if json_output:
            _write_stdout(_dump_json(records))
        else:
            _write_stdout(_format_results_human(results))
    except (BoundryError, RuntimeError, OSError, ValueError, TypeError) as exc:
        _handle_cli_exception(
            exc,
            json_output=json_output,
            runtime_hint=(
                "Use '--device cpu' or verify CUDA availability, file permissions, and disk space."
            ),
        )


@app.command()
def optimize(
    structure: Annotated[
        Path,
        typer.Argument(help="Path to input PDB or mmCIF structure."),
    ],
    paratope: Annotated[
        str,
        typer.Option(
            "--paratope",
            help="Comma-separated paratope chain IDs (e.g. 'H,L').",
        ),
    ],
    antigen: Annotated[
        str,
        typer.Option(
            "--antigen",
            help="Comma-separated antigen chain IDs (e.g. 'A').",
        ),
    ],
    positions: Annotated[
        list[str] | None,
        typer.Option(
            "--positions",
            help=(
                "Explicit designable residue IDs (e.g. 'H:100A,H:101'), comma-separated or repeated. "
                "Auto-selects paratope contacts within --design-radius if omitted."
            ),
        ),
    ] = None,
    design_radius: Annotated[
        float,
        typer.Option(
            "--design-radius",
            help="Auto-selection heavy-atom interface cutoff in Angstroms.",
        ),
    ] = 6.0,
    allowed_aas: Annotated[
        list[str] | None,
        typer.Option(
            "--allowed-aas",
            help=(
                "Allowed canonical amino acids (1- or 3-letter), comma-separated or repeated "
                "(default: all 20 standard amino acids)."
            ),
        ),
    ] = None,
    rounds: Annotated[
        int,
        typer.Option(
            "--rounds",
            help="Number of iterative beam-search optimization rounds (>= 1).",
        ),
    ] = 3,
    beam_width: Annotated[
        int,
        typer.Option(
            "--beam-width",
            help="Maximum top leads retained per round (>= 1).",
        ),
    ] = 4,
    mutations_per_round: Annotated[
        int,
        typer.Option(
            "--mutations-per-round",
            help=(
                "Maximum simultaneous mutations per round "
                "(1 = single-site saturation, >= 2 enables two-stage epistasis)."
            ),
        ),
    ] = 1,
    top_k_singles: Annotated[
        int,
        typer.Option(
            "--top-k-singles",
            help="Top stability-passing single mutants combined in Stage-2 epistasis.",
        ),
    ] = 15,
    max_stability_ddg: Annotated[
        float,
        typer.Option(
            "--max-stability-ddg",
            help="Maximum allowed unbound monomer stability delta (ddg_stability_raw) in REU.",
        ),
    ] = 2.5,
    ucb_lambda: Annotated[
        float,
        typer.Option(
            "--ucb-lambda",
            help="Conservative uncertainty penalty multiplier on ddg_sem (>= 0.0).",
        ),
    ] = 0.0,
    require_improvement: Annotated[
        bool,
        typer.Option(
            "--require-improvement/--no-require-improvement",
            help="Require incremental improvement over the parent lead (halt early otherwise).",
        ),
    ] = True,
    reanchor_every: Annotated[
        int | None,
        typer.Option(
            "--reanchor-every",
            help="Optional round interval for direct cumulative ddG re-anchoring against Round-0 WT.",
        ),
    ] = None,
    lead_materialization: Annotated[
        str,
        typer.Option(
            "--lead-materialization",
            help="Lead PDB materialization mode: parent_backbone_relax or medoid_frame.",
        ),
    ] = "parent_backbone_relax",
    exclude_unpaired_cys: Annotated[
        bool,
        typer.Option(
            "--exclude-unpaired-cys/--allow-unpaired-cys",
            help="Exclude mutations introducing unpaired cysteines.",
        ),
    ] = True,
    exclude_n_glycan_motif: Annotated[
        bool,
        typer.Option(
            "--exclude-n-glycan-motif/--allow-n-glycan-motif",
            help="Exclude mutations creating emergent N-X-[S/T] (X != P) glycosylation sequons.",
        ),
    ] = True,
    exclude_pro_in_helix: Annotated[
        bool,
        typer.Option(
            "--exclude-pro-in-helix/--allow-pro-in-helix",
            help="Exclude proline substitutions inside alpha-helical backbone regions.",
        ),
    ] = False,
    protocol: Annotated[
        str,
        typer.Option(
            "--protocol",
            help=(
                "Phase-1 ensemble protocol or preset "
                "(single_frame, A-gbn2, A-tip3p, B-35k, B-short, B-mala, "
                "C-pre, C-post, D-gbn2, D-tip3p)."
            ),
        ),
    ] = "single_frame",
    num_frames: Annotated[
        int | None,
        typer.Option(
            "--num-frames",
            help="Override number of Phase-1 ensemble frames.",
        ),
    ] = None,
    max_min_iter: Annotated[
        int,
        typer.Option(
            "--max-min-iter",
            help="Maximum Phase-2 Cartesian L-BFGS iterations.",
        ),
    ] = 200,
    cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--cache-dir",
            help="Optional directory for caching Phase-1 WT PoseStack ensembles.",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help=(
                "Optional output directory for materialized lead PDBs, "
                "round_history.parquet/csv, and summary.json."
            ),
        ),
    ] = None,
    gam: Annotated[
        str,
        typer.Option(
            "--gam",
            help="GAM calibration mode ('auto', 'none', or path to a calibrated GAM JSON artifact).",
        ),
    ] = "auto",
    gam_split: Annotated[
        str,
        typer.Option(
            "--gam-split",
            help="Benchmark split for packaged GAM lookup (e.g., 'ab_bind', 'skempi_all', 'zemu').",
        ),
    ] = "ab_bind",
    hetatm_policy: Annotated[
        HetatmPolicy,
        typer.Option(
            "--hetatm-policy",
            case_sensitive=False,
            help="Policy for non-water HETATM blocks: strict, warn_and_strip, or preserve.",
        ),
    ] = HetatmPolicy.STRICT,
    allow_interface_breaks: Annotated[
        bool,
        typer.Option(
            "--allow-interface-breaks",
            help="Allow polymer chain breaks within the active shell.",
        ),
    ] = False,
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            help="Compute device ('cpu', 'cuda', 'cuda:<index>', or auto-detect if omitted).",
        ),
    ] = None,
    seed: Annotated[
        int,
        typer.Option(
            "--seed",
            help="Random seed for Phase-1 sampling and Phase-2 scoring.",
        ),
    ] = 0,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Run fast CPU preflight validation without invoking tmol scoring.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit strict JSON to stdout.",
        ),
    ] = False,
) -> None:
    """Run Mode 2 iterative beam-search affinity optimization (or --check preflight)."""
    try:
        _validate_dir_option(cache_dir, flag_name="--cache-dir")
        _validate_dir_option(output_dir, flag_name="--output-dir")
        paratope_chains = _parse_chain_list(paratope, "--paratope")
        antigen_chains = _parse_chain_list(antigen, "--antigen")
        parsed_positions = (
            tuple(
                _split_comma_option(
                    positions,
                    flag_name="--positions",
                    hint="Provide residue IDs such as 'H:3' or 'H:100A,L:91'.",
                )
            )
            if positions is not None
            else None
        )
        parsed_allowed_aas = (
            tuple(
                _split_comma_option(
                    allowed_aas,
                    flag_name="--allowed-aas",
                    hint=(
                        "Provide canonical 1- or 3-letter amino-acid codes "
                        "such as 'A,W' or 'ALA,TRP'."
                    ),
                )
            )
            if allowed_aas is not None
            else STANDARD_AMINO_ACIDS_3
        )
        protocol_config = parse_protocol_config(
            protocol,
            num_frames=num_frames,
            seed=seed,
        )
        phase2_config = Phase2Config(max_min_iter=max_min_iter, seed=seed)
        liability_filter = LiabilityFilterConfig(
            exclude_unpaired_cys=exclude_unpaired_cys,
            exclude_n_glycan_motif=exclude_n_glycan_motif,
            exclude_pro_in_helix=exclude_pro_in_helix,
        )
        complex_spec = ComplexSpec(
            structure_path=structure,
            paratope_chains=paratope_chains,
            antigen_chains=antigen_chains,
        )
        opt_cfg = OptimizeConfig(
            designable_positions=parsed_positions,
            design_radius_angstrom=design_radius,
            allowed_amino_acids=parsed_allowed_aas,
            rounds=rounds,
            beam_width=beam_width,
            mutations_per_round=mutations_per_round,
            top_k_singles=top_k_singles,
            max_stability_ddg=max_stability_ddg,
            ucb_lambda=ucb_lambda,
            require_improvement=require_improvement,
            reanchor_every_n_rounds=reanchor_every,
            lead_materialization=cast(LeadMaterializationMode, lead_materialization),
            liability_filter=liability_filter,
            protocol=protocol_config,
            phase2_config=phase2_config,
            cache_dir=cache_dir,
            output_dir=output_dir,
            gam=gam,
            gam_split=gam_split,
            hetatm_policy=hetatm_policy,
            allow_interface_breaks=allow_interface_breaks,
            device=device,
            seed=seed,
        )

        if check:
            _validate_score_gam_preflight(gam, gam_split)
            report = check_optimize(complex_spec, opt_cfg)
            if json_output:
                _write_stdout(_dump_json(report.to_dict()))
            else:
                _write_stdout(_format_optimize_preflight_human(report))
            return

        result = optimize_interface(complex_spec, opt_cfg)
        if json_output:
            _write_stdout(_dump_json(result.to_dict()))
        else:
            _write_stdout(_format_optimize_result_human(result))
    except (BoundryError, RuntimeError, OSError, ValueError, TypeError) as exc:
        _handle_cli_exception(
            exc,
            json_output=json_output,
            runtime_hint=(
                "Use '--device cpu' or verify CUDA availability, file permissions, and disk space."
            ),
        )


@app.command("oracle-dataset")
def oracle_dataset(
    manifest: Annotated[
        Path,
        typer.Argument(help="Path to oracle complex manifest (.json, .jsonl, or .csv)."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help=(
                "Output directory for per-complex Parquet parts, consolidated shard Parquet, "
                "shard summary JSON, and error logs."
            ),
        ),
    ],
    structures_dir: Annotated[
        Path | None,
        typer.Option(
            "--structures-dir",
            help="Optional base directory for resolving relative structure_path entries.",
        ),
    ] = None,
    protocol: Annotated[
        str,
        typer.Option(
            "--protocol",
            help=(
                "Phase-1 ensemble protocol or preset "
                "(single_frame, A-gbn2, A-tip3p, B-35k, B-short, B-mala, "
                "C-pre, C-post, D-gbn2, D-tip3p)."
            ),
        ),
    ] = "C-pre",
    num_frames: Annotated[
        int | None,
        typer.Option(
            "--num-frames",
            help="Override number of Phase-1 ensemble frames.",
        ),
    ] = None,
    max_min_iter: Annotated[
        int,
        typer.Option(
            "--max-min-iter",
            help="Maximum Phase-2 Cartesian L-BFGS iterations.",
        ),
    ] = 200,
    cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--cache-dir",
            help="Optional directory for caching Phase-1 WT PoseStack ensembles.",
        ),
    ] = None,
    shard_index: Annotated[
        int,
        typer.Option(
            "--shard-index",
            help="Zero-based shard index in [0, num-shards).",
        ),
    ] = 0,
    num_shards: Annotated[
        int,
        typer.Option(
            "--num-shards",
            help="Total number of complex-level shards (>= 1).",
        ),
    ] = 1,
    allowed_aas: Annotated[
        list[str] | None,
        typer.Option(
            "--allowed-aas",
            help=(
                "Allowed canonical amino acids for saturation scan policies (1- or 3-letter), "
                "comma-separated or repeated (default: all 20 standard amino acids)."
            ),
        ),
    ] = None,
    exclude_unpaired_cys: Annotated[
        bool,
        typer.Option(
            "--exclude-unpaired-cys/--allow-unpaired-cys",
            help="Exclude saturation mutations introducing unpaired cysteines (default: allow).",
        ),
    ] = False,
    exclude_n_glycan_motif: Annotated[
        bool,
        typer.Option(
            "--exclude-n-glycan-motif/--allow-n-glycan-motif",
            help="Exclude saturation mutations creating emergent N-X-[S/T] (X != P) sequons (default: allow).",
        ),
    ] = False,
    exclude_pro_in_helix: Annotated[
        bool,
        typer.Option(
            "--exclude-pro-in-helix/--allow-pro-in-helix",
            help="Exclude proline substitutions inside alpha-helical backbone regions (default: allow).",
        ),
    ] = False,
    gam: Annotated[
        str,
        typer.Option(
            "--gam",
            help="GAM calibration mode ('auto', 'none', or path to a calibrated GAM JSON artifact).",
        ),
    ] = "auto",
    gam_split: Annotated[
        str,
        typer.Option(
            "--gam-split",
            help="Benchmark split for packaged GAM lookup (e.g., 'ab_bind', 'skempi_all', 'zemu').",
        ),
    ] = "ab_bind",
    hetatm_policy: Annotated[
        HetatmPolicy,
        typer.Option(
            "--hetatm-policy",
            case_sensitive=False,
            help="Policy for non-water HETATM blocks: strict, warn_and_strip, or preserve.",
        ),
    ] = HetatmPolicy.STRICT,
    allow_interface_breaks: Annotated[
        bool,
        typer.Option(
            "--allow-interface-breaks",
            help="Allow polymer chain breaks within the active shell.",
        ),
    ] = False,
    on_complex_error: Annotated[
        str,
        typer.Option(
            "--on-complex-error",
            help="Complex failure policy: record (log to errors_shard_*.jsonl) or raise.",
        ),
    ] = "record",
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Skip valid matching per-complex Parquet part files already present in --output-dir/parts/.",
        ),
    ] = True,
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            help="Compute device ('cpu', 'cuda', 'cuda:<index>', or auto-detect if omitted).",
        ),
    ] = None,
    seed: Annotated[
        int,
        typer.Option(
            "--seed",
            help="Random seed for Phase-1 sampling and Phase-2 scoring.",
        ),
    ] = 0,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Run fast CPU shard preflight without invoking tmol scoring.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit strict JSON to stdout.",
        ),
    ] = False,
) -> None:
    """Stream one complex-sharded Mode 3 Parquet/Arrow oracle dataset (or --check preflight)."""
    try:
        _validate_dir_option(output_dir, flag_name="--output-dir")
        _validate_dir_option(cache_dir, flag_name="--cache-dir")
        _validate_dir_option(structures_dir, flag_name="--structures-dir")
        parsed_allowed_aas = (
            tuple(
                _split_comma_option(
                    allowed_aas,
                    flag_name="--allowed-aas",
                    hint=(
                        "Provide canonical 1- or 3-letter amino-acid codes "
                        "such as 'A,W' or 'ALA,TRP'."
                    ),
                )
            )
            if allowed_aas is not None
            else STANDARD_AMINO_ACIDS_3
        )
        liability_filter = (
            LiabilityFilterConfig(
                exclude_unpaired_cys=exclude_unpaired_cys,
                exclude_n_glycan_motif=exclude_n_glycan_motif,
                exclude_pro_in_helix=exclude_pro_in_helix,
            )
            if (exclude_unpaired_cys or exclude_n_glycan_motif or exclude_pro_in_helix)
            else None
        )
        protocol_config = parse_protocol_config(
            protocol,
            num_frames=num_frames,
            seed=seed,
        )
        phase2_config = Phase2Config(max_min_iter=max_min_iter, seed=seed)
        oracle_cfg = OracleConfig(
            manifest_path=manifest,
            output_dir=output_dir,
            structures_dir=structures_dir,
            protocol=protocol_config,
            phase2_config=phase2_config,
            cache_dir=cache_dir,
            shard_index=shard_index,
            num_shards=num_shards,
            allowed_amino_acids=parsed_allowed_aas,
            liability_filter=liability_filter,
            gam=gam,
            gam_split=gam_split,
            hetatm_policy=hetatm_policy,
            allow_interface_breaks=allow_interface_breaks,
            on_complex_error=cast(Literal["record", "raise"], on_complex_error),
            resume=resume,
            device=device,
            seed=seed,
        )

        if check:
            _validate_score_gam_preflight(gam, gam_split)
            preflight = check_oracle_shard(oracle_cfg)
            if json_output:
                _write_stdout(_dump_json(preflight.to_dict()))
            else:
                _write_stdout(_format_oracle_preflight_human(preflight))
            return

        summary = run_oracle_shard(oracle_cfg)
        if json_output:
            _write_stdout(_dump_json(summary.to_dict()))
        else:
            _write_stdout(_format_oracle_summary_human(summary))
    except (BoundryError, RuntimeError, OSError, ValueError, TypeError) as exc:
        _handle_cli_exception(
            exc,
            json_output=json_output,
            runtime_hint=(
                "Verify --device (or use '--device cpu') and permissions for "
                "--output-dir / --cache-dir."
            ),
        )


@benchmark_app.command("fetch-data")
def benchmark_fetch_data(
    data_dir: Annotated[
        str | None,
        typer.Option(
            "--data-dir",
            help="Target directory for staged benchmark CSVs and PDBs (or BOUNDRY_BENCHMARK_DATA).",
        ),
    ] = None,
    skempi_csv_url: Annotated[
        str,
        typer.Option(
            "--skempi-csv-url",
            help="Override SKEMPI v2 CSV download URL.",
        ),
    ] = DEFAULT_SKEMPI_CSV_URL,
    skempi_pdbs_url: Annotated[
        str,
        typer.Option(
            "--skempi-pdbs-url",
            help="Override SKEMPI v2 PDB archive (.tgz) URL.",
        ),
    ] = DEFAULT_SKEMPI_PDBS_URL,
    zemu_csv_url: Annotated[
        str | None,
        typer.Option(
            "--zemu-csv-url",
            help="Optional ZEMu CSV URL to stage.",
        ),
    ] = None,
    ab_bind_csv_url: Annotated[
        str | None,
        typer.Option(
            "--ab-bind-csv-url",
            help="Optional AB-Bind CSV URL to stage.",
        ),
    ] = None,
    timeout_seconds: Annotated[
        float,
        typer.Option(
            "--timeout-seconds",
            help="HTTP download timeout in seconds.",
        ),
    ] = 120.0,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit strict JSON to stdout.",
        ),
    ] = False,
) -> None:
    """Download and stage SKEMPI v2 (and optional ZEMu / AB-Bind) benchmark assets."""
    try:
        if data_dir is None:
            raw_env = os.environ.get("BOUNDRY_BENCHMARK_DATA", "").strip()
            if not raw_env:
                raise ValidationError(
                    "Target benchmark data directory is not configured.",
                    error_code="BENCHMARK_DATA_MISSING",
                    hint=(
                        "Pass --data-dir PATH explicitly or set the "
                        "BOUNDRY_BENCHMARK_DATA environment variable."
                    ),
                )
            target_dir = raw_env
        else:
            if not data_dir.strip():
                raise ValidationError(
                    "Target benchmark data_dir cannot be empty.",
                    error_code="BENCHMARK_DATA_MISSING",
                    hint="Provide a writable directory path for --data-dir.",
                )
            target_dir = data_dir

        staged = fetch_benchmark_data(
            target_dir,
            skempi_csv_url=skempi_csv_url,
            skempi_pdbs_url=skempi_pdbs_url,
            zemu_csv_url=zemu_csv_url,
            ab_bind_csv_url=ab_bind_csv_url,
            timeout_seconds=timeout_seconds,
        )
        payload = {key: str(path) for key, path in staged.items()}
        if json_output:
            _write_stdout(_dump_json(payload))
        else:
            _write_stdout("\n".join(f"{k}: {v}" for k, v in payload.items()))
    except (
        BoundryError,
        RuntimeError,
        OSError,
        http.client.HTTPException,
        ValueError,
        TypeError,
    ) as exc:
        _handle_cli_exception(
            exc,
            json_output=json_output,
            runtime_hint="Check network access and permissions for --data-dir.",
        )


@benchmark_app.command("run")
def benchmark_run(
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Output directory for atomic per-complex benchmark checkpoints and error logs.",
        ),
    ],
    data_dir: Annotated[
        str | None,
        typer.Option(
            "--data-dir",
            help="Staged benchmark data directory (falls back to BOUNDRY_BENCHMARK_DATA).",
        ),
    ] = None,
    split: Annotated[
        str,
        typer.Option(
            "--split",
            help="Benchmark split: ab_ag, ab_bind_homology, zemu, or skempi_all.",
        ),
    ] = "ab_ag",
    protocols: Annotated[
        list[str] | None,
        typer.Option(
            "--protocols",
            help="Protocol preset(s), comma-separated or repeated (default: C-pre).",
        ),
    ] = None,
    num_frames: Annotated[
        list[str] | None,
        typer.Option(
            "--num-frames",
            help="Ensemble frame count(s), comma-separated or repeated (default: 35).",
        ),
    ] = None,
    cache_dir: Annotated[
        Path | None,
        typer.Option(
            "--cache-dir",
            help="Optional directory for caching Phase-1 WT PoseStack ensembles.",
        ),
    ] = None,
    shard_index: Annotated[
        int,
        typer.Option(
            "--shard-index",
            help="Zero-based shard index in [0, num-shards).",
        ),
    ] = 0,
    num_shards: Annotated[
        int,
        typer.Option(
            "--num-shards",
            help="Total number of complex-level shards (>= 1).",
        ),
    ] = 1,
    per_site_shell: Annotated[
        bool,
        typer.Option(
            "--per-site-shell",
            help="Scope Protocol B (tmol_backrub) Phase-1 sampling per 8.0 A mutation shell.",
        ),
    ] = False,
    hetatm_policy: Annotated[
        HetatmPolicy,
        typer.Option(
            "--hetatm-policy",
            case_sensitive=False,
            help="Policy for non-water HETATM blocks: strict, warn_and_strip, or preserve.",
        ),
    ] = HetatmPolicy.WARN_AND_STRIP,
    allow_interface_breaks: Annotated[
        bool,
        typer.Option(
            "--allow-interface-breaks",
            help="Allow polymer chain breaks within the 8.0 A mutation active shell.",
        ),
    ] = False,
    on_complex_error: Annotated[
        str,
        typer.Option(
            "--on-complex-error",
            help="Complex failure policy: record (log to errors_shard_*.jsonl) or raise.",
        ),
    ] = "record",
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Skip valid matching checkpoints already present in --output-dir.",
        ),
    ] = True,
    max_min_iter: Annotated[
        int,
        typer.Option(
            "--max-min-iter",
            help="Maximum Phase-2 Cartesian L-BFGS iterations.",
        ),
    ] = 200,
    seed: Annotated[
        int,
        typer.Option(
            "--seed",
            help="Random seed for Phase-1 sampling and Phase-2 scoring.",
        ),
    ] = 0,
    device: Annotated[
        str | None,
        typer.Option(
            "--device",
            help="Compute device ('cpu', 'cuda', 'cuda:<index>', or auto-detect if omitted).",
        ),
    ] = None,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Run fast CPU shard preflight without invoking tmol scoring.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit strict JSON to stdout.",
        ),
    ] = False,
) -> None:
    """Run (or preflight with --check) one complex-sharded benchmark evaluation."""
    try:
        resolved_data_dir = resolve_benchmark_data_dir(data_dir)
        parsed_protocols = _parse_benchmark_protocols(protocols)
        parsed_frames = _parse_benchmark_num_frames(num_frames)
        run_cfg = BenchmarkRunConfig(
            data_dir=resolved_data_dir,
            output_dir=output_dir,
            split=cast(Any, split),
            protocols=parsed_protocols,
            num_frames_list=parsed_frames,
            cache_dir=cache_dir,
            shard_index=shard_index,
            num_shards=num_shards,
            per_site_shell=per_site_shell,
            hetatm_policy=hetatm_policy,
            allow_interface_breaks=allow_interface_breaks,
            on_complex_error=cast(Literal["record", "raise"], on_complex_error),
            resume=resume,
            max_min_iter=max_min_iter,
            seed=seed,
            device=device,
        )
        if check:
            preflight = check_benchmark_shard(run_cfg)
            if json_output:
                _write_stdout(_dump_json(preflight.to_dict()))
            else:
                _write_stdout(_format_benchmark_preflight_human(preflight))
            return

        summary = run_benchmark_shard(run_cfg)
        if json_output:
            _write_stdout(_dump_json(summary.to_dict()))
        else:
            _write_stdout(_format_benchmark_shard_human(summary))
    except (BoundryError, RuntimeError, OSError, ValueError, TypeError) as exc:
        _handle_cli_exception(
            exc,
            json_output=json_output,
            runtime_hint=(
                "Verify --device (or use '--device cpu') and permissions for "
                "--output-dir / --cache-dir."
            ),
        )


@benchmark_app.command("summarize")
def benchmark_summarize(
    runs_dir: Annotated[
        Path,
        typer.Option(
            "--runs-dir",
            help="Directory containing sharded benchmark checkpoints.",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Output directory for leaderboard.md, leaderboard.csv, predictions.csv, and summary.json.",
        ),
    ],
    fit_gam: Annotated[
        bool,
        typer.Option(
            "--fit-gam/--no-fit-gam",
            help="Fit nested-CV beta2016 spline GAM heads alongside raw scoring.",
        ),
    ] = True,
    export_gam_dir: Annotated[
        Path | None,
        typer.Option(
            "--export-gam-dir",
            help="Optional directory to export calibrated GAM JSON artifacts.",
        ),
    ] = None,
    parent_gam_dir: Annotated[
        Path | None,
        typer.Option(
            "--parent-gam-dir",
            help="Optional directory of parent GAM artifacts (skempi_all.json) for hierarchical shrinkage.",
        ),
    ] = None,
    min_complex_mutations: Annotated[
        int,
        typer.Option(
            "--min-complex-mutations",
            help="Minimum uncensored mutations per complex required for per-complex correlations.",
        ),
    ] = 3,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit strict JSON to stdout.",
        ),
    ] = False,
) -> None:
    """Aggregate sharded benchmark checkpoints, fit nested-CV GAMs, and write leaderboards."""
    try:
        report = summarize_benchmark_runs(
            runs_dir,
            output_dir,
            fit_gam_models=fit_gam,
            export_gam_dir=export_gam_dir,
            parent_gam_dir=parent_gam_dir,
            min_complex_mutations=min_complex_mutations,
        )
        if json_output:
            _write_stdout(_dump_json(report.to_dict()))
        else:
            _write_stdout(_format_benchmark_summary_human(report))
    except (BoundryError, RuntimeError, OSError, ValueError, TypeError) as exc:
        _handle_cli_exception(
            exc,
            json_output=json_output,
            runtime_hint="Verify runs_dir and output_dir paths and permissions.",
        )


if __name__ == "__main__":
    app()
