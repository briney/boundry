"""SKEMPI v2, AB-Bind, and ZEMu benchmark staging, curation, clustering, and stratifications."""

from __future__ import annotations

import csv
import http.client
import io
import math
import os
import re
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from boundry.core.errors import RuntimeEnvironmentError, ValidationError
from boundry.core.types import AA_1TO3, Mutation, MutationSet, ResidueId, parse_mutation

BenchmarkSplit = Literal["ab_ag", "ab_bind_homology", "zemu", "skempi_all"]
SourceDataset = Literal["skempi_v2", "ab_bind", "zemu"]

R_KCAL_MOL_K: float = 1.98720425864083e-3
DEFAULT_TEMPERATURE_KELVIN: float = 298.15
DEFAULT_SKEMPI_CSV_URL: str = (
    "https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv"
)
DEFAULT_SKEMPI_PDBS_URL: str = (
    "https://life.bsc.es/pid/skempi2/database/download/SKEMPI2_PDBs.tgz"
)

# Standard Zamyatnin (1972) 20-amino-acid residue volumes in A^3.
RESIDUE_VOLUME_A3: dict[str, float] = {
    "GLY": 60.1,
    "ALA": 88.6,
    "SER": 89.0,
    "CYS": 108.5,
    "ASP": 111.1,
    "PRO": 112.7,
    "ASN": 114.1,
    "THR": 116.1,
    "GLU": 138.4,
    "VAL": 140.0,
    "GLN": 143.8,
    "HIS": 153.2,
    "MET": 162.9,
    "ILE": 166.7,
    "LEU": 166.7,
    "LYS": 168.6,
    "ARG": 173.4,
    "PHE": 189.9,
    "TYR": 193.6,
    "TRP": 227.8,
}

_VALID_SPLITS: frozenset[str] = frozenset(
    {"ab_ag", "ab_bind_homology", "zemu", "skempi_all"}
)
_NULL_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "none", "null", "nan", "-"})
_SKEMPI_MUT_RE = re.compile(r"^([A-Za-z])([A-Za-z0-9])(-?\d+)([A-Za-z]?)([A-Za-z])$")
_LEADING_FLOAT_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
_ANTIBODY_KEYWORD_RE = re.compile(
    r"\b(?:antibody|antibodies|fab|fv|scfv|vhh|nanobody|igg|mab|heavy|light)\b",
    re.IGNORECASE,
)
_ALLOWED_URL_SCHEMES: frozenset[str] = frozenset({"http", "https", "file"})

CanonicalMutationKey = tuple[tuple[str, int, str, str, str], ...]


@dataclass(frozen=True)
class BenchmarkEntry:
    """Curated, replicate-averaged experimental ddG benchmark entry."""

    entry_id: str
    pdb_id: str
    structure_path: Path
    paratope_chains: tuple[str, ...]
    antigen_chains: tuple[str, ...]
    mutation_set: MutationSet
    ddg_exp: float
    temperature_kelvin: float
    replicate_count: int
    replicate_std: float
    is_censored: bool
    censor_direction: Literal["gt", "lt"] | None
    cluster_id: str
    source_dataset: SourceDataset
    is_antibody: bool
    is_homology_model: bool
    delta_sidechain_volume_a3: float
    is_single_point: bool
    is_multi_point: bool
    is_small_to_large: bool
    is_affinity_improving: bool

    def __post_init__(self) -> None:
        if not isinstance(self.structure_path, Path):
            object.__setattr__(self, "structure_path", Path(self.structure_path))


@dataclass(frozen=True)
class _ParsedRow:
    """Intermediate curated CSV row before replicate grouping and split filtering."""

    pdb_id: str
    paratope_chains: tuple[str, ...]
    antigen_chains: tuple[str, ...]
    mutation_set: MutationSet
    canonical_key: CanonicalMutationKey
    ddg_exp: float
    temperature_kelvin: float
    is_censored: bool
    censor_direction: Literal["gt", "lt"] | None
    hold_out_pdbs: tuple[str, ...]
    explicit_cluster_id: str | None
    source_dataset: SourceDataset
    is_antibody: bool
    is_homology_model: bool


class _UnionFind:
    """Disjoint-set union-find tracking deterministic minimum PDB ID per component."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._rank: dict[str, int] = {}
        self._min_id: dict[str, str] = {}

    def add(self, node: str) -> str:
        norm = node.upper()
        if norm not in self._parent:
            self._parent[norm] = norm
            self._rank[norm] = 0
            self._min_id[norm] = norm
        return norm

    def find(self, node: str) -> str:
        norm = self.add(node)
        root = norm
        while self._parent[root] != root:
            root = self._parent[root]
        curr = norm
        while curr != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def union(self, a: str, b: str) -> str:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1
        self._min_id[ra] = min(self._min_id[ra], self._min_id[rb])
        return ra

    def component_min(self, node: str) -> str:
        return self._min_id[self.find(node)]


def resolve_benchmark_data_dir(data_dir: Path | str | None = None) -> Path:
    """Resolve and validate the explicit benchmark data directory or BOUNDRY_BENCHMARK_DATA."""
    if data_dir is None:
        raw_env = os.environ.get("BOUNDRY_BENCHMARK_DATA", "").strip()
        if not raw_env:
            raise ValidationError(
                "Benchmark data directory is not configured.",
                error_code="BENCHMARK_DATA_MISSING",
                hint=(
                    "Pass --data-dir / data_dir explicitly or set the "
                    "BOUNDRY_BENCHMARK_DATA environment variable."
                ),
            )
        resolved = Path(raw_env)
    else:
        if isinstance(data_dir, str) and not data_dir.strip():
            raise ValidationError(
                "Benchmark data directory cannot be empty.",
                error_code="BENCHMARK_DATA_MISSING",
                hint="Provide a valid directory path for --data-dir.",
            )
        resolved = Path(data_dir)

    if not resolved.exists() or not resolved.is_dir():
        raise ValidationError(
            f"Benchmark data directory '{resolved}' does not exist or is not a directory.",
            error_code="BENCHMARK_DATA_MISSING",
            hint=(
                "Verify --data-dir / BOUNDRY_BENCHMARK_DATA points to a staged directory "
                "or run 'boundry benchmark fetch-data'."
            ),
        )
    return resolved


def parse_skempi_mutation(token: str) -> Mutation:
    """Parse SKEMPI '<WT><Chain><ResSeq>[<icode>]<Mut>' or boundry '<chain>:<mut>' token."""
    if not isinstance(token, str):
        raise ValidationError(
            f"Mutation token must be a string, got {type(token).__name__}.",
            hint="Provide a SKEMPI token like 'RA100aA' or boundry spec 'A:R100aA'.",
        )
    cleaned = token.strip()
    if not cleaned:
        raise ValidationError(
            "Empty mutation token.",
            hint="Provide a SKEMPI token like 'YB50W' or boundry spec 'B:Y50W'.",
        )
    if ":" in cleaned:
        return parse_mutation(cleaned)

    match = _SKEMPI_MUT_RE.fullmatch(cleaned)
    if match is None:
        raise ValidationError(
            f"Invalid SKEMPI mutation token '{token}'.",
            hint=(
                "Expected '<WT><Chain><ResSeq>[<icode>]<Mut>' (e.g. 'YB50W', 'RA100aA') "
                "or '<chain>:<wt><resseq>[<icode>]<mut>' (e.g. 'B:Y50W')."
            ),
        )

    wt_raw, chain, resseq_raw, icode, mut_raw = match.groups()
    wt_block = AA_1TO3.get(wt_raw.upper())
    if wt_block is None:
        raise ValidationError(
            f"Unknown wild-type amino acid '{wt_raw}' in SKEMPI mutation '{token}'.",
            hint="Use one of the 20 standard 1-letter amino-acid codes (ACDEFGHIKLMNPQRSTVWY).",
        )
    mut_block = AA_1TO3.get(mut_raw.upper())
    if mut_block is None:
        raise ValidationError(
            f"Unknown mutant amino acid '{mut_raw}' in SKEMPI mutation '{token}'.",
            hint="Use one of the 20 standard 1-letter amino-acid codes (ACDEFGHIKLMNPQRSTVWY).",
        )

    return Mutation(
        residue_id=ResidueId(chain=chain, resseq=int(resseq_raw), icode=icode),
        wt_block=wt_block,
        mut_block=mut_block,
    )


def parse_skempi_mutation_set(raw: str) -> MutationSet:
    """Parse comma-separated SKEMPI or boundry mutation tokens into a MutationSet."""
    if not isinstance(raw, str):
        raise ValidationError(
            f"Mutation set must be a string, got {type(raw).__name__}.",
            hint="Provide comma-separated mutation tokens, e.g. 'RA100aA,HB100AW'.",
        )
    cleaned = raw.strip()
    if not cleaned:
        raise ValidationError(
            "Empty mutation set specification.",
            hint="Provide one or more comma-separated mutations.",
        )

    raw_items = [item.strip() for item in cleaned.split(",")]
    if any(not item for item in raw_items):
        raise ValidationError(
            f"Malformed mutation set '{raw}': empty entry between commas.",
            hint="Remove leading, trailing, or consecutive commas.",
        )

    mutations = tuple(parse_skempi_mutation(item) for item in raw_items)
    seen: set[ResidueId] = set()
    for mut in mutations:
        if mut.residue_id in seen:
            raise ValidationError(
                f"Duplicate target residue {mut.residue_id.format()} in mutation set '{raw}'.",
                hint="Each residue (chain, resseq, case-sensitive icode) may appear at most once.",
            )
        seen.add(mut.residue_id)

    return MutationSet(mutations=mutations)


def compute_delta_sidechain_volume(mutation_set: MutationSet) -> float:
    """Return total mutant minus wild-type Zamyatnin residue volume in A^3."""
    total = 0.0
    for mut in mutation_set.mutations:
        wt_vol = RESIDUE_VOLUME_A3.get(mut.wt_block.upper())
        mut_vol = RESIDUE_VOLUME_A3.get(mut.mut_block.upper())
        if wt_vol is not None and mut_vol is not None:
            total += mut_vol - wt_vol
    return float(total)


def _canonical_mutation_key(mutation_set: MutationSet) -> CanonicalMutationKey:
    return tuple(
        sorted(
            (
                m.residue_id.chain,
                m.residue_id.resseq,
                m.residue_id.icode,
                m.wt_block,
                m.mut_block,
            )
            for m in mutation_set.mutations
        )
    )


def _normalize_col_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def _get_col(row: Mapping[str, str], *candidates: str) -> str:
    for candidate in candidates:
        if candidate in row:
            return row[candidate].strip()
    norm_map = {_normalize_col_key(k): v for k, v in row.items()}
    for candidate in candidates:
        norm = _normalize_col_key(candidate)
        if norm in norm_map:
            return norm_map[norm].strip()
    return ""


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(
            f"Failed to read benchmark CSV '{path}': {exc}",
            error_code="BENCHMARK_DATA_MISSING",
            hint="Verify the benchmark CSV exists and is readable UTF-8 text.",
        ) from exc

    stripped_text = re.sub(r"^(?:[ \t]*\r?\n)+", "", raw_text)
    if not stripped_text.strip():
        return []

    header = stripped_text.split("\n", 1)[0]
    if ";" in header:
        delimiter = ";"
    elif "\t" in header and "," not in header:
        delimiter = "\t"
    else:
        delimiter = ","

    reader = csv.DictReader(io.StringIO(stripped_text, newline=""), delimiter=delimiter)
    rows: list[dict[str, str]] = []
    for raw_row in reader:
        cleaned = {
            k.strip(): ("" if v is None else v.strip())
            for k, v in raw_row.items()
            if k is not None and k.strip()
        }
        if any(cleaned.values()):
            rows.append(cleaned)
    return rows


def _parse_bool_flag(raw: str) -> bool | None:
    norm = raw.strip().lower()
    if norm in {"", "na", "n/a", "none", "null", "-"}:
        return None
    if norm in {"true", "1", "yes", "y"}:
        return True
    if norm in {"false", "0", "no", "n"}:
        return False
    raise ValidationError(
        f"Invalid boolean flag '{raw}' in benchmark CSV.",
        hint="Use true/false or 1/0 for boolean metadata columns.",
    )


def _parse_chain_group(raw: str) -> tuple[str, ...]:
    cleaned = raw.strip()
    if not cleaned:
        return ()
    if "," in cleaned:
        return tuple(part.strip() for part in cleaned.split(",") if part.strip())
    return tuple(ch for ch in cleaned if not ch.isspace())


def _split_pdb_and_raw_partners(
    row: Mapping[str, str],
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    pdb_field = _get_col(row, "#Pdb", "#PDB", "Pdb", "PDB", "pdb_id", "Complex")
    if not pdb_field:
        raise ValidationError(
            "Missing PDB identifier in benchmark CSV row.",
            hint="Ensure '#Pdb' or 'pdb_id' column is populated.",
        )

    p1_chains: tuple[str, ...] = ()
    p2_chains: tuple[str, ...] = ()
    if pdb_field.count("_") >= 2:
        pdb_id, p1_raw, p2_raw = pdb_field.rsplit("_", 2)
        p1_chains = _parse_chain_group(p1_raw)
        p2_chains = _parse_chain_group(p2_raw)
    else:
        pdb_id = pdb_field

    partners_raw = _get_col(row, "Partners(A/B)", "Partners", "Partner_chains")
    if partners_raw and (not p1_chains or not p2_chains):
        if "/" in partners_raw:
            left, right = partners_raw.split("/", 1)
            p1_chains = _parse_chain_group(left)
            p2_chains = _parse_chain_group(right)
        elif "_" in partners_raw:
            left, right = partners_raw.split("_", 1)
            p1_chains = _parse_chain_group(left)
            p2_chains = _parse_chain_group(right)

    p1_col = _get_col(row, "Partner1", "Partner 1", "Chain1")
    p2_col = _get_col(row, "Partner2", "Partner 2", "Chain2")
    if p1_col and not p1_chains:
        p1_chains = _parse_chain_group(p1_col)
    if p2_col and not p2_chains:
        p2_chains = _parse_chain_group(p2_col)

    return pdb_id.strip(), p1_chains, p2_chains


def _orient_partners(
    row: Mapping[str, str],
    *,
    pdb_id: str,
    p1_chains: tuple[str, ...],
    p2_chains: tuple[str, ...],
    source_dataset: SourceDataset,
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    explicit_para = _parse_chain_group(_get_col(row, "paratope_chains"))
    explicit_anti = _parse_chain_group(_get_col(row, "antigen_chains"))

    hold_out_type = _get_col(row, "Hold_out_type", "hold_out_type")
    explicit_ab = _parse_bool_flag(_get_col(row, "is_antibody"))
    if explicit_ab is not None:
        is_antibody = explicit_ab
    elif source_dataset == "ab_bind":
        is_antibody = True
    else:
        ht_upper = hold_out_type.upper()
        is_antibody = "AB/AG" in ht_upper or "AB-AG" in ht_upper

    if explicit_para and explicit_anti:
        return explicit_para, explicit_anti, is_antibody

    if not p1_chains or not p2_chains:
        raise ValidationError(
            f"Unable to determine partner chains for complex '{pdb_id}'.",
            hint="Provide '<pdb>_<p1>_<p2>' in '#Pdb' or explicit 'Partners(A/B)' / chain columns.",
        )

    if not is_antibody:
        return p1_chains, p2_chains, False

    prot1_desc = _get_col(row, "Protein 1", "Protein1", "Partner 1 Description")
    prot2_desc = _get_col(row, "Protein 2", "Protein2", "Partner 2 Description")
    p1_ab = bool(_ANTIBODY_KEYWORD_RE.search(prot1_desc))
    p2_ab = bool(_ANTIBODY_KEYWORD_RE.search(prot2_desc))

    if p2_ab and not p1_ab:
        return p2_chains, p1_chains, True
    if p1_ab and not p2_ab:
        return p1_chains, p2_chains, True

    hl_set = {"H", "L"}
    p1_has_hl = any(ch in hl_set for ch in p1_chains)
    p2_has_hl = any(ch in hl_set for ch in p2_chains)
    if p2_has_hl and not p1_has_hl:
        return p2_chains, p1_chains, True
    return p1_chains, p2_chains, True


def _parse_temperature(raw: str) -> float:
    cleaned = raw.strip()
    if cleaned.lower() in _NULL_TOKENS:
        return DEFAULT_TEMPERATURE_KELVIN
    match = _LEADING_FLOAT_RE.match(cleaned)
    if match is None:
        raise ValidationError(
            f"Invalid temperature specification '{raw}' in benchmark CSV.",
            hint="Provide temperature in Kelvin, e.g. '298' or '298(assumed)'.",
        )
    temp = float(match.group(1))
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValidationError(
            f"Non-positive temperature '{raw}' in benchmark CSV.",
            hint="Temperature in Kelvin must be strictly positive.",
        )
    return temp


def _parse_numeric_with_censor(
    raw_str: str,
    parsed_str: str = "",
) -> tuple[float, Literal["gt", "lt"] | None] | None:
    raw = raw_str.strip()
    parsed = parsed_str.strip()

    censor: Literal["gt", "lt"] | None = None
    candidate = raw
    if not candidate or candidate.lower() in _NULL_TOKENS:
        candidate = parsed
    if not candidate or candidate.lower() in _NULL_TOKENS:
        return None

    if candidate.startswith(">="):
        censor = "gt"
        num_str = candidate[2:].strip()
    elif candidate.startswith(">"):
        censor = "gt"
        num_str = candidate[1:].strip()
    elif candidate.startswith("<="):
        censor = "lt"
        num_str = candidate[2:].strip()
    elif candidate.startswith("<"):
        censor = "lt"
        num_str = candidate[1:].strip()
    else:
        num_str = candidate.lstrip("~=").strip()

    if (not num_str or num_str.lower() in _NULL_TOKENS) and parsed:
        num_str = parsed.lstrip("<>=~ ").strip()

    try:
        value = float(num_str)
    except ValueError:
        if parsed and parsed != num_str:
            try:
                value = float(parsed.lstrip("<>=~ ").strip())
            except ValueError:
                return None
        else:
            return None

    if not math.isfinite(value):
        return None
    return value, censor


def _parse_row_ddg_and_censoring(
    row: Mapping[str, str],
    temperature_kelvin: float,
) -> tuple[float, bool, Literal["gt", "lt"] | None] | None:
    raw_mut = _get_col(row, "Affinity_mut (M)", "Affinity_mut")
    parsed_mut = _get_col(row, "Affinity_mut_parsed")
    raw_wt = _get_col(row, "Affinity_wt (M)", "Affinity_wt")
    parsed_wt = _get_col(row, "Affinity_wt_parsed")

    has_mut_kd = any(val.lower() not in _NULL_TOKENS for val in (raw_mut, parsed_mut))
    has_wt_kd = any(val.lower() not in _NULL_TOKENS for val in (raw_wt, parsed_wt))
    has_kd_fields = has_mut_kd and has_wt_kd
    if has_kd_fields:
        mut_res = _parse_numeric_with_censor(raw_mut, parsed_mut)
        wt_res = _parse_numeric_with_censor(raw_wt, parsed_wt)
        if mut_res is None or wt_res is None:
            return None
        kd_mut, mut_censor = mut_res
        kd_wt, wt_censor = wt_res
        if kd_mut <= 0.0 or kd_wt <= 0.0:
            return None

        # For ddG = R*T*ln(Kd_mut / Kd_wt), '<' on Kd_wt increases the lower bound (>),
        # while '>' on Kd_wt decreases the upper bound (<).
        wt_dir: Literal["gt", "lt"] | None = None
        if wt_censor == "lt":
            wt_dir = "gt"
        elif wt_censor == "gt":
            wt_dir = "lt"

        if mut_censor is not None and wt_dir is not None and mut_censor != wt_dir:
            return None
        censor_dir = mut_censor or wt_dir
        ddg_val = R_KCAL_MOL_K * temperature_kelvin * math.log(kd_mut / kd_wt)
        return ddg_val, (censor_dir is not None), censor_dir

    if has_mut_kd and _parse_numeric_with_censor(raw_mut, parsed_mut) is None:
        return None
    if has_wt_kd and _parse_numeric_with_censor(raw_wt, parsed_wt) is None:
        return None

    direct_raw = _get_col(
        row,
        "ddg_exp",
        "ddG (kcal/mol)",
        "ddG(kcal/mol)",
        "ddG",
        "DDG",
    )
    parsed_ddg = _parse_numeric_with_censor(direct_raw)
    if parsed_ddg is None:
        return None
    ddg_val, censor_dir = parsed_ddg

    explicit_censor_flag = _parse_bool_flag(_get_col(row, "is_censored"))
    explicit_dir = _get_col(row, "censor_direction").lower()
    if explicit_dir == "gt":
        censor_dir = "gt"
    elif explicit_dir == "lt":
        censor_dir = "lt"
    is_censored = (censor_dir is not None) if explicit_censor_flag is None else explicit_censor_flag
    if not is_censored:
        censor_dir = None
    return ddg_val, is_censored, censor_dir


def _extract_holdout_pdbs(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return ()
    pdbs: list[str] = []
    for token in re.split(r"[,;\s|]+", raw.strip()):
        cleaned = token.strip()
        if cleaned.lower() in _NULL_TOKENS:
            continue
        if cleaned.lower().startswith("hm_"):
            pdb = cleaned.rsplit("_", 2)[0] if cleaned.count("_") >= 2 else cleaned
        elif "_" in cleaned:
            pdb = cleaned.split("_", 1)[0]
        else:
            pdb = cleaned
        if pdb:
            pdbs.append(pdb.upper())
    return tuple(pdbs)


def _extract_mutation_spec(row: Mapping[str, str]) -> str:
    for col in (
        "Mutation(s)_PDB",
        "Mutation(s)_cleaned",
        "Mutation(s)",
        "Mutations",
        "Mutation",
        "mutation_set",
    ):
        val = _get_col(row, col)
        if val and val.lower() not in _NULL_TOKENS:
            return val
    return ""


def _parse_dataset_csv(
    csv_path: Path,
    *,
    source_dataset: SourceDataset,
) -> tuple[list[_ParsedRow], list[tuple[str, tuple[str, ...]]]]:
    raw_rows = _read_csv_rows(csv_path)
    parsed: list[_ParsedRow] = []
    homology_edges: list[tuple[str, tuple[str, ...]]] = []
    for row in raw_rows:
        mut_spec = _extract_mutation_spec(row)
        if not mut_spec:
            raise ValidationError(
                f"Missing mutation specification in '{csv_path}' row for '{_get_col(row, '#Pdb', 'pdb_id')}'.",
                hint="Populate 'Mutation(s)_PDB', 'Mutation(s)_cleaned', or 'Mutation'.",
            )
        mutation_set = parse_skempi_mutation_set(mut_spec)
        canonical_key = _canonical_mutation_key(mutation_set)

        pdb_id, p1_chains, p2_chains = _split_pdb_and_raw_partners(row)
        paratope_chains, antigen_chains, is_antibody = _orient_partners(
            row,
            pdb_id=pdb_id,
            p1_chains=p1_chains,
            p2_chains=p2_chains,
            source_dataset=source_dataset,
        )

        explicit_hm = _parse_bool_flag(_get_col(row, "is_homology_model"))
        is_homology_model = (
            pdb_id.lower().startswith("hm_") if explicit_hm is None else explicit_hm
        )

        hold_out_pdbs = _extract_holdout_pdbs(
            _get_col(row, "Hold_out_proteins", "hold_out_proteins")
        )
        homology_edges.append((pdb_id, hold_out_pdbs))

        temp_k = _parse_temperature(
            _get_col(
                row,
                "Temperature",
                "Temp",
                "Temperature (K)",
                "Temp (K)",
                "temperature_kelvin",
            )
        )
        ddg_parsed = _parse_row_ddg_and_censoring(row, temp_k)
        if ddg_parsed is None:
            continue
        ddg_val, is_censored, censor_dir = ddg_parsed

        raw_cluster = _get_col(row, "cluster_id")
        explicit_cluster = None if raw_cluster.lower() in _NULL_TOKENS else raw_cluster

        parsed.append(
            _ParsedRow(
                pdb_id=pdb_id,
                paratope_chains=paratope_chains,
                antigen_chains=antigen_chains,
                mutation_set=mutation_set,
                canonical_key=canonical_key,
                ddg_exp=ddg_val,
                temperature_kelvin=temp_k,
                is_censored=is_censored,
                censor_direction=censor_dir,
                hold_out_pdbs=hold_out_pdbs,
                explicit_cluster_id=explicit_cluster,
                source_dataset=source_dataset,
                is_antibody=is_antibody,
                is_homology_model=is_homology_model,
            )
        )
    return parsed, homology_edges


def _build_homology_union_find(
    edges: Sequence[tuple[str, tuple[str, ...]]],
) -> _UnionFind:
    uf = _UnionFind()
    for pdb_id, hold_out_pdbs in edges:
        pdb_norm = pdb_id.upper()
        uf.add(pdb_norm)
        for linked_pdb in hold_out_pdbs:
            uf.union(pdb_norm, linked_pdb)
    return uf


def _index_structure_files(data_dir: Path) -> dict[tuple[str, str], Path]:
    """Index structure files under data_dir preserving deterministic priority."""
    index: dict[tuple[str, str], Path] = {}
    search_roots = (
        data_dir / "pdbs",
        data_dir / "pdbs" / "PDBs",
        data_dir / "PDBs",
        data_dir,
    )
    allowed_suffixes = (".pdb", ".cif", ".ent")

    for root in search_roots:
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if entry.is_file() and entry.suffix.lower() in allowed_suffixes:
                key = (entry.stem.lower(), entry.suffix.lower())
                index.setdefault(key, entry)

    pdbs_dir = data_dir / "pdbs"
    if pdbs_dir.is_dir():
        for entry in sorted(pdbs_dir.rglob("*")):
            if entry.is_file() and entry.suffix.lower() in allowed_suffixes:
                key = (entry.stem.lower(), entry.suffix.lower())
                index.setdefault(key, entry)

    return index


def _resolve_structure_path(
    data_dir: Path,
    pdb_id: str,
    file_index: Mapping[tuple[str, str], Path],
    *,
    source_dataset: SourceDataset | None = None,
) -> Path:
    allowed_suffixes = (".pdb", ".cif", ".ent")
    stem_lower = pdb_id.lower()

    if source_dataset is not None:
        for ds_root in (data_dir / "pdbs" / source_dataset, data_dir / source_dataset):
            if not ds_root.is_dir():
                continue
            for stem in (pdb_id, pdb_id.upper(), pdb_id.lower()):
                exact = ds_root / f"{stem}.pdb"
                if exact.is_file():
                    return exact
            by_stem: dict[tuple[str, str], Path] = {}
            for entry in sorted(ds_root.iterdir()):
                if entry.is_file() and entry.suffix.lower() in allowed_suffixes:
                    by_stem.setdefault((entry.stem.lower(), entry.suffix.lower()), entry)
            for suffix in allowed_suffixes:
                matched = by_stem.get((stem_lower, suffix))
                if matched is not None:
                    return matched

    for parent in (data_dir / "pdbs", data_dir / "pdbs" / "PDBs", data_dir / "PDBs", data_dir):
        exact = parent / f"{pdb_id}.pdb"
        if exact.is_file():
            return exact

    for suffix in allowed_suffixes:
        matched = file_index.get((stem_lower, suffix))
        if matched is not None:
            return matched

    return data_dir / "pdbs" / f"{pdb_id}.pdb"


def _format_entry_id(
    source_dataset: SourceDataset,
    pdb_id: str,
    paratope_chains: tuple[str, ...],
    antigen_chains: tuple[str, ...],
    mutation_set: MutationSet,
) -> str:
    sorted_muts = sorted(
        mutation_set.mutations,
        key=lambda m: (
            m.residue_id.chain,
            m.residue_id.resseq,
            m.residue_id.icode,
            m.wt_block,
            m.mut_block,
        ),
    )
    mut_sig = ",".join(
        f"{m.residue_id.format()}:{m.wt_block}->{m.mut_block}" for m in sorted_muts
    )
    return (
        f"{source_dataset}:{pdb_id}:"
        f"{''.join(paratope_chains)}_{''.join(antigen_chains)}:{mut_sig}"
    )


def _aggregate_rows_to_entries(
    rows: Sequence[_ParsedRow],
    *,
    include_censored: bool,
    uf: _UnionFind,
    data_dir: Path,
    file_index: Mapping[tuple[str, str], Path],
) -> list[BenchmarkEntry]:
    grouped: dict[
        tuple[str, tuple[str, ...], tuple[str, ...], CanonicalMutationKey],
        list[_ParsedRow],
    ] = {}
    for row in rows:
        key = (
            row.pdb_id.upper(),
            row.paratope_chains,
            row.antigen_chains,
            row.canonical_key,
        )
        grouped.setdefault(key, []).append(row)

    entries: list[BenchmarkEntry] = []
    for group_rows in grouped.values():
        uncensored = [r for r in group_rows if not r.is_censored]
        censored = [r for r in group_rows if r.is_censored]

        if uncensored:
            active_rows = uncensored
            is_censored = False
            censor_direction: Literal["gt", "lt"] | None = None
        else:
            if not include_censored:
                continue
            dirs = {r.censor_direction for r in censored if r.censor_direction is not None}
            if len(dirs) != 1:
                continue
            active_rows = censored
            is_censored = True
            censor_direction = next(iter(dirs))

        rep = active_rows[0]
        ddgs = [r.ddg_exp for r in active_rows]
        n_rep = len(ddgs)
        ddg_mean = sum(ddgs) / n_rep
        if n_rep >= 2:
            var = sum((x - ddg_mean) ** 2 for x in ddgs) / (n_rep - 1)
            ddg_std = math.sqrt(max(0.0, var))
        else:
            ddg_std = 0.0
        temp_mean = sum(r.temperature_kelvin for r in active_rows) / n_rep

        explicit_clusters = [r.explicit_cluster_id for r in active_rows if r.explicit_cluster_id]
        if explicit_clusters and not any(r.hold_out_pdbs for r in group_rows):
            cluster_id = explicit_clusters[0]
        else:
            cluster_id = f"cluster_{uf.component_min(rep.pdb_id.upper())}"

        delta_vol = compute_delta_sidechain_volume(rep.mutation_set)
        n_muts = len(rep.mutation_set.mutations)
        is_antibody = any(r.is_antibody for r in group_rows)
        is_homology = any(r.is_homology_model for r in group_rows)

        entry = BenchmarkEntry(
            entry_id=_format_entry_id(
                rep.source_dataset,
                rep.pdb_id,
                rep.paratope_chains,
                rep.antigen_chains,
                rep.mutation_set,
            ),
            pdb_id=rep.pdb_id,
            structure_path=_resolve_structure_path(
                data_dir,
                rep.pdb_id,
                file_index,
                source_dataset=rep.source_dataset,
            ),
            paratope_chains=rep.paratope_chains,
            antigen_chains=rep.antigen_chains,
            mutation_set=rep.mutation_set,
            ddg_exp=0.0 if ddg_mean == 0.0 else float(ddg_mean),
            temperature_kelvin=float(temp_mean),
            replicate_count=n_rep,
            replicate_std=0.0 if ddg_std == 0.0 else float(ddg_std),
            is_censored=is_censored,
            censor_direction=censor_direction,
            cluster_id=cluster_id,
            source_dataset=rep.source_dataset,
            is_antibody=is_antibody,
            is_homology_model=is_homology,
            delta_sidechain_volume_a3=0.0 if delta_vol == 0.0 else float(delta_vol),
            is_single_point=(n_muts == 1),
            is_multi_point=(n_muts > 1),
            is_small_to_large=(delta_vol > 0.0),
            is_affinity_improving=(math.isfinite(ddg_mean) and ddg_mean <= -1.0),
        )
        entries.append(entry)
    return entries


def load_benchmark_entries(
    data_dir: Path | str | None = None,
    split: BenchmarkSplit = "ab_ag",
    *,
    include_censored: bool = False,
) -> list[BenchmarkEntry]:
    """Load, curate, deduplicate, and cluster benchmark entries for the requested split."""
    if split not in _VALID_SPLITS:
        raise ValidationError(
            f"Unsupported benchmark split {split!r}.",
            hint=f"Choose one of: {', '.join(sorted(_VALID_SPLITS))}.",
        )

    resolved_dir = resolve_benchmark_data_dir(data_dir)
    skempi_csv = resolved_dir / "skempi_v2.csv"
    ab_bind_csv = resolved_dir / "ab_bind.csv"
    zemu_csv = resolved_dir / "zemu.csv"

    if split == "skempi_all" and not skempi_csv.is_file():
        raise ValidationError(
            f"Missing '{skempi_csv}' for split 'skempi_all'.",
            error_code="BENCHMARK_DATA_MISSING",
            hint="Stage 'skempi_v2.csv' in --data-dir or run 'boundry benchmark fetch-data'.",
        )
    if split == "ab_ag" and not skempi_csv.is_file() and not ab_bind_csv.is_file():
        raise ValidationError(
            f"Missing both '{skempi_csv}' and '{ab_bind_csv}' for split 'ab_ag'.",
            error_code="BENCHMARK_DATA_MISSING",
            hint="Stage 'skempi_v2.csv' (and optionally 'ab_bind.csv') in --data-dir.",
        )
    if split == "ab_bind_homology" and not ab_bind_csv.is_file():
        raise ValidationError(
            f"Missing '{ab_bind_csv}' for split 'ab_bind_homology'.",
            error_code="BENCHMARK_DATA_MISSING",
            hint="Stage 'ab_bind.csv' in --data-dir.",
        )
    if split == "zemu" and not zemu_csv.is_file():
        raise ValidationError(
            f"Missing '{zemu_csv}' for split 'zemu'.",
            error_code="BENCHMARK_DATA_MISSING",
            hint="Stage 'zemu.csv' in --data-dir.",
        )

    skempi_rows, skempi_edges = (
        _parse_dataset_csv(skempi_csv, source_dataset="skempi_v2")
        if skempi_csv.is_file()
        else ([], [])
    )
    ab_bind_rows, ab_bind_edges = (
        _parse_dataset_csv(ab_bind_csv, source_dataset="ab_bind")
        if ab_bind_csv.is_file() and split in {"ab_ag", "ab_bind_homology"}
        else ([], [])
    )
    zemu_rows, zemu_edges = (
        _parse_dataset_csv(zemu_csv, source_dataset="zemu")
        if split == "zemu"
        else ([], [])
    )

    uf = _build_homology_union_find([*skempi_edges, *ab_bind_edges, *zemu_edges])
    file_index = _index_structure_files(resolved_dir)

    if split == "zemu":
        return _aggregate_rows_to_entries(
            zemu_rows,
            include_censored=include_censored,
            uf=uf,
            data_dir=resolved_dir,
            file_index=file_index,
        )

    skempi_entries = _aggregate_rows_to_entries(
        skempi_rows,
        include_censored=include_censored,
        uf=uf,
        data_dir=resolved_dir,
        file_index=file_index,
    )
    if split == "skempi_all":
        return skempi_entries

    ab_bind_entries = _aggregate_rows_to_entries(
        ab_bind_rows,
        include_censored=include_censored,
        uf=uf,
        data_dir=resolved_dir,
        file_index=file_index,
    )
    if split == "ab_bind_homology":
        return [e for e in ab_bind_entries if e.is_homology_model]

    # split == "ab_ag": SKEMPI AB/AG + deduplicated AB-Bind crystal entries
    skempi_dedup_keys = {
        (e.pdb_id.upper(), _canonical_mutation_key(e.mutation_set)) for e in skempi_entries
    }
    ab_ag_skempi = [e for e in skempi_entries if e.is_antibody]
    ab_bind_crystal = [
        e
        for e in ab_bind_entries
        if not e.is_homology_model
        and (e.pdb_id.upper(), _canonical_mutation_key(e.mutation_set))
        not in skempi_dedup_keys
    ]
    return [*ab_ag_skempi, *ab_bind_crystal]


def _validate_url(url: str, *, name: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValidationError(
            f"{name} must be a non-empty URL string.",
            hint=f"Provide a valid http/https/file URL for {name}.",
        )
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES:
        raise ValidationError(
            f"Unsupported URL scheme {parsed.scheme!r} for {name}: '{url}'.",
            hint="Use an 'http://', 'https://', or 'file://' URL.",
        )
    return url.strip()


def _download_to_temp(
    url: str,
    *,
    temp_dir: Path,
    prefix: str,
    timeout_seconds: float,
) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{prefix}.", suffix=".tmp", dir=str(temp_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            with urllib.request.urlopen(url, timeout=timeout_seconds) as resp:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeEnvironmentError(
            f"Failed to download benchmark asset from '{url}': {exc}",
            hint="Check network access, URL availability, or stage files manually into --data-dir.",
        ) from exc
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def _download_file_atomic(
    url: str,
    dest: Path,
    *,
    timeout_seconds: float,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _download_to_temp(
        url,
        temp_dir=dest.parent,
        prefix=dest.name,
        timeout_seconds=timeout_seconds,
    )
    try:
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _validate_tar_members(
    tar: tarfile.TarFile,
    *,
    pdbs_root: Path,
) -> list[tuple[tarfile.TarInfo, Path]]:
    validated: list[tuple[tarfile.TarInfo, Path]] = []
    for member in tar.getmembers():
        if (
            member.issym()
            or member.islnk()
            or member.ischr()
            or member.isblk()
            or member.isfifo()
            or member.isdev()
        ):
            raise ValidationError(
                f"Unsafe link or device member '{member.name}' in benchmark tar archive.",
                hint="Benchmark PDB archives may contain only regular files and directories.",
            )
        if not (member.isdir() or member.isfile()):
            raise ValidationError(
                f"Unsupported tar member type for '{member.name}' in benchmark tar archive.",
                hint="Benchmark PDB archives may contain only regular files and directories.",
            )

        raw_name = member.name
        if not raw_name or raw_name.startswith(("/", "\\")):
            raise ValidationError(
                f"Absolute or empty tar member path '{raw_name}' is not allowed.",
                hint="Tar archive members must use relative paths inside pdbs/.",
            )
        segments = re.split(r"[/\\]", raw_name)
        if ".." in segments or ".." in PurePosixPath(raw_name).parts:
            raise ValidationError(
                f"Path traversal ('..') detected in tar member '{raw_name}'.",
                hint="Tar archive members must not escape the destination directory.",
            )
        if ":" in segments[0]:
            raise ValidationError(
                f"Drive-prefixed tar member path '{raw_name}' is not allowed.",
                hint="Tar archive members must use relative paths.",
            )

        dest_path = (pdbs_root / raw_name).resolve()
        if not dest_path.is_relative_to(pdbs_root):
            raise ValidationError(
                f"Tar member '{raw_name}' resolves outside '{pdbs_root}'.",
                hint="Tar archive members must resolve strictly inside pdbs/.",
            )
        if member.isfile() and dest_path == pdbs_root:
            raise ValidationError(
                f"Invalid file target '{raw_name}' resolves to archive root.",
                hint="Regular files in the archive must have non-root filenames.",
            )
        validated.append((member, dest_path))
    return validated


def _safe_extract_tar_archive(archive_path: Path, pdbs_dir: Path) -> None:
    pdbs_dir.mkdir(parents=True, exist_ok=True)
    pdbs_root = pdbs_dir.resolve()
    try:
        with tarfile.open(archive_path, mode="r:*") as tar:
            members = _validate_tar_members(tar, pdbs_root=pdbs_root)
            for member, dest_path in members:
                if member.isdir():
                    dest_path.mkdir(parents=True, exist_ok=True)
                    continue
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise ValidationError(
                        f"Unable to read regular file member '{member.name}' from archive.",
                        hint="Verify the PDB tar archive is intact.",
                    )
                fd, tmp_name = tempfile.mkstemp(
                    prefix=f".{dest_path.name}.",
                    suffix=".tmp",
                    dir=str(dest_path.parent),
                )
                tmp_path = Path(tmp_name)
                try:
                    with extracted, os.fdopen(fd, "wb") as out_handle:
                        while True:
                            chunk = extracted.read(65536)
                            if not chunk:
                                break
                            out_handle.write(chunk)
                        out_handle.flush()
                    os.replace(tmp_path, dest_path)
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    raise
    except (tarfile.TarError, EOFError) as exc:
        raise ValidationError(
            f"Invalid or corrupt PDB tar archive '{archive_path}': {exc}",
            hint="Verify the downloaded SKEMPI2 PDB archive is a valid .tgz/.tar.gz file.",
        ) from exc


def fetch_benchmark_data(
    data_dir: Path | str,
    *,
    skempi_csv_url: str = DEFAULT_SKEMPI_CSV_URL,
    skempi_pdbs_url: str = DEFAULT_SKEMPI_PDBS_URL,
    zemu_csv_url: str | None = None,
    ab_bind_csv_url: str | None = None,
    timeout_seconds: float = 120.0,
) -> dict[str, Path]:
    """Atomically download benchmark CSVs and safely extract PDB archives into data_dir."""
    if isinstance(data_dir, str) and not data_dir.strip():
        raise ValidationError(
            "Target benchmark data_dir cannot be empty.",
            error_code="BENCHMARK_DATA_MISSING",
            hint="Provide a writable directory path for --data-dir.",
        )
    target_dir = Path(data_dir)
    if target_dir.exists() and not target_dir.is_dir():
        raise ValidationError(
            f"Target benchmark path '{target_dir}' exists and is not a directory.",
            error_code="BENCHMARK_DATA_MISSING",
            hint="Provide a directory path for --data-dir.",
        )

    if isinstance(timeout_seconds, bool) or not math.isfinite(float(timeout_seconds)) or timeout_seconds <= 0:
        raise ValidationError(
            f"timeout_seconds must be a positive finite number, got {timeout_seconds!r}.",
            hint="Specify timeout_seconds > 0.",
        )

    csv_url = _validate_url(skempi_csv_url, name="skempi_csv_url")
    pdbs_url = _validate_url(skempi_pdbs_url, name="skempi_pdbs_url")
    zemu_url = _validate_url(zemu_csv_url, name="zemu_csv_url") if zemu_csv_url is not None else None
    ab_bind_url = (
        _validate_url(ab_bind_csv_url, name="ab_bind_csv_url")
        if ab_bind_csv_url is not None
        else None
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    pdbs_dir = target_dir / "pdbs"
    archive_path = target_dir / "SKEMPI2_PDBs.tgz"

    # Validate PDB archive BEFORE committing archive_path or touching pdbs_dir.
    tmp_archive = _download_to_temp(
        pdbs_url,
        temp_dir=target_dir,
        prefix=archive_path.name,
        timeout_seconds=float(timeout_seconds),
    )
    try:
        try:
            with tarfile.open(tmp_archive, mode="r:*") as tar:
                _validate_tar_members(tar, pdbs_root=pdbs_dir.resolve())
        except (tarfile.TarError, EOFError) as exc:
            raise ValidationError(
                f"Invalid or corrupt PDB tar archive downloaded from '{pdbs_url}': {exc}",
                hint="Verify the archive URL serves a valid .tgz/.tar.gz archive.",
            ) from exc
        os.replace(tmp_archive, archive_path)
    except Exception:
        tmp_archive.unlink(missing_ok=True)
        raise

    _safe_extract_tar_archive(archive_path, pdbs_dir)

    skempi_csv_path = _download_file_atomic(
        csv_url,
        target_dir / "skempi_v2.csv",
        timeout_seconds=float(timeout_seconds),
    )

    staged: dict[str, Path] = {
        "skempi_v2": skempi_csv_path,
        "pdbs_dir": pdbs_dir,
        "skempi_pdbs_archive": archive_path,
    }
    if zemu_url is not None:
        staged["zemu"] = _download_file_atomic(
            zemu_url,
            target_dir / "zemu.csv",
            timeout_seconds=float(timeout_seconds),
        )
    if ab_bind_url is not None:
        staged["ab_bind"] = _download_file_atomic(
            ab_bind_url,
            target_dir / "ab_bind.csv",
            timeout_seconds=float(timeout_seconds),
        )
    return staged
