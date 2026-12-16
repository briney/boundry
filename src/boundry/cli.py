"""Agent-first Typer CLI for boundry (manual, runtime, and score)."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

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
from boundry.scoring.phase2 import Phase2Config
from boundry.workflows.score import check_mutations, score_mutations

app = typer.Typer(
    rich_markup_mode=None,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)


class _CliStderrHandler(logging.StreamHandler):
    """StreamHandler that dynamically tracks active sys.stderr without caching closed streams."""

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stderr
        super().emit(record)

    def flush(self) -> None:
        self.stream = sys.stderr
        if self.stream is not None and not getattr(self.stream, "closed", False):
            super().flush()


def _configure_logging() -> None:
    """Route boundry library logs exclusively to the active stderr stream."""
    boundry_logger = logging.getLogger("boundry")
    if not any(isinstance(h, _CliStderrHandler) for h in boundry_logger.handlers):
        boundry_logger.handlers.clear()
        handler = _CliStderrHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        boundry_logger.addHandler(handler)
    boundry_logger.propagate = False
    boundry_logger.setLevel(logging.INFO)


@app.callback()
def _cli_callback() -> None:
    """Configure stream hygiene before any subcommand runs."""
    _configure_logging()


def _emit_error(err: BoundryError, *, json_output: bool) -> NoReturn:
    if json_output:
        sys.stderr.write(json.dumps(err.to_dict()) + "\n")
    else:
        sys.stderr.write(f"{err.error_code}: {err.message}\n")
        if err.hint:
            sys.stderr.write(f"Hint: {err.hint}\n")
    sys.stderr.flush()
    raise typer.Exit(code=err.exit_code)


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
                "per_frame_ddg": json.dumps(res.per_frame_ddg),
                "per_term_interface_deltas": json.dumps(res.per_term_interface_deltas),
                "per_term_stability_deltas": json.dumps(res.per_term_stability_deltas),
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
    payload["warnings"] = json.dumps(payload["warnings"])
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
        lines.append(
            f"{mut_label}\tddg_raw={res.ddg_raw:.4f}\t"
            f"ddg_stability_raw={res.ddg_stability_raw:.4f}\t"
            f"ddg_std={res.ddg_std:.4f}\tn_frames={len(res.per_frame_ddg)}"
        )
    return "\n".join(lines)


def _write_output_file(
    output_path: Path,
    *,
    json_payload: Any,
    csv_text: str,
) -> None:
    suffix = output_path.suffix.lower()
    if suffix == ".json":
        content = json.dumps(json_payload, indent=2) + "\n"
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
        typer.Argument(help="Manual topic to display (overview, cli, protocols, schemas)."),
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
        _write_stdout(json.dumps(info.to_dict(), indent=2))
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
                _write_stdout(json.dumps(report_dict, indent=2))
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
        )
        records = [res.to_dict() for res in results]
        if output is not None:
            _write_output_file(
                output,
                json_payload=records,
                csv_text=_results_to_csv(results),
            )
        if json_output:
            _write_stdout(json.dumps(records, indent=2))
        else:
            _write_stdout(_format_results_human(results))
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
    except (ValueError, TypeError) as exc:
        _emit_error(ValidationError(str(exc)), json_output=json_output)


if __name__ == "__main__":
    app()
