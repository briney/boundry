from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import biotite.structure as struc
import numpy as np
import pytest
import torch

from boundry.core.errors import ResidueNotFoundError, ValidationError
from boundry.core.prep import PreparedComplex, prepare_complex
from boundry.core.types import ComplexSpec, CovalentLink, HetatmPolicy, ResidueId
from boundry.ensembles.base import (
    EnsembleGenerator,
    EnsembleResult,
    OpenMMMdConfig,
    OpenMMMdFastRelaxConfig,
    ProtocolName,
    SingleFrameConfig,
    TmolBackrubConfig,
    TmolFastRelaxConfig,
    normalize_active_region,
    parse_protocol_config,
    resolve_interface_active_region,
)


def test_parse_protocol_config_presets_and_validation():
    expected = {
        "single_frame": (SingleFrameConfig, ProtocolName.SINGLE_FRAME, {}),
        "openmm_md": (OpenMMMdConfig, ProtocolName.OPENMM_MD, {"solvent": "gbn2"}),
        "A-gbn2": (OpenMMMdConfig, ProtocolName.OPENMM_MD, {"solvent": "gbn2"}),
        "A-tip3p": (OpenMMMdConfig, ProtocolName.OPENMM_MD, {"solvent": "tip3pfb"}),
        "tmol_backrub": (
            TmolBackrubConfig,
            ProtocolName.TMOL_BACKRUB,
            {"sampler": "mc", "num_steps": None},
        ),
        "B-35k": (
            TmolBackrubConfig,
            ProtocolName.TMOL_BACKRUB,
            {"sampler": "mc", "num_steps": 35_000},
        ),
        "B-short": (
            TmolBackrubConfig,
            ProtocolName.TMOL_BACKRUB,
            {"sampler": "mc", "num_steps": 10_000},
        ),
        "B-mala": (
            TmolBackrubConfig,
            ProtocolName.TMOL_BACKRUB,
            {"sampler": "mala", "num_steps": 1_000},
        ),
        "tmol_fastrelax": (
            TmolFastRelaxConfig,
            ProtocolName.TMOL_FASTRELAX,
            {"mode": "pre"},
        ),
        "C-pre": (TmolFastRelaxConfig, ProtocolName.TMOL_FASTRELAX, {"mode": "pre"}),
        "C-post": (TmolFastRelaxConfig, ProtocolName.TMOL_FASTRELAX, {"mode": "post"}),
        "openmm_md_fastrelax": (
            OpenMMMdFastRelaxConfig,
            ProtocolName.OPENMM_MD_FASTRELAX,
            {},
        ),
        "D-gbn2": (
            OpenMMMdFastRelaxConfig,
            ProtocolName.OPENMM_MD_FASTRELAX,
            {},
        ),
        "D-tip3p": (
            OpenMMMdFastRelaxConfig,
            ProtocolName.OPENMM_MD_FASTRELAX,
            {},
        ),
    }

    for alias, (cls, proto_name, attrs) in expected.items():
        cfg = parse_protocol_config(alias)
        assert isinstance(cfg, cls)
        assert cfg.protocol == proto_name
        for attr_name, attr_val in attrs.items():
            assert getattr(cfg, attr_name) == attr_val
        as_dict = cfg.to_dict()
        assert as_dict["protocol"] == proto_name.value
        assert isinstance(cfg.cache_config_dict(), dict)

    d_gbn2 = parse_protocol_config("D-gbn2")
    assert isinstance(d_gbn2, OpenMMMdFastRelaxConfig)
    assert d_gbn2.md_config.solvent == "gbn2"
    d_tip3p = parse_protocol_config("D-tip3p")
    assert isinstance(d_tip3p, OpenMMMdFastRelaxConfig)
    assert d_tip3p.md_config.solvent == "tip3pfb"

    # num_frames / seed overrides work on strings and config objects, including Protocol D.
    c_pre = parse_protocol_config("C-pre", num_frames=12, seed=77)
    assert isinstance(c_pre, TmolFastRelaxConfig)
    assert c_pre.num_frames == 12
    assert c_pre.seed == 77

    d_cfg = parse_protocol_config("D-tip3p", num_frames=8, seed=19)
    assert isinstance(d_cfg, OpenMMMdFastRelaxConfig)
    assert d_cfg.md_config.num_frames == 8
    assert d_cfg.md_config.seed == 19
    assert d_cfg.num_frames == 8
    assert d_cfg.seed == 19

    d_from_obj = parse_protocol_config(d_cfg, num_frames=5, seed=99)
    assert isinstance(d_from_obj, OpenMMMdFastRelaxConfig)
    assert d_from_obj.md_config.num_frames == 5
    assert d_from_obj.md_config.seed == 99

    sf = parse_protocol_config("single_frame", num_frames=3, seed=4)
    assert isinstance(sf, SingleFrameConfig)
    assert sf.num_frames == 3
    assert sf.seed == 4

    # Protocol D delegates its Phase-1 cache key dict directly to md_config.
    md_cfg = OpenMMMdConfig(solvent="gbn2", num_frames=15, seed=13)
    hybrid_cfg = OpenMMMdFastRelaxConfig(md_config=md_cfg)
    assert hybrid_cfg.cache_config_dict() == md_cfg.cache_config_dict()
    assert replace(md_cfg, solvent="tip3pfb").cache_config_dict() != md_cfg.cache_config_dict()

    # Unknown protocol string raises ValidationError with exit_code == 3.
    for bad in ("unknown_protocol", "", "   "):
        with pytest.raises(ValidationError) as exc_info:
            parse_protocol_config(bad)
        assert exc_info.value.exit_code == 3
        assert exc_info.value.hint != ""

    # Config field validation.
    with pytest.raises(ValueError):
        OpenMMMdConfig(num_frames=0)
    with pytest.raises(ValueError):
        OpenMMMdConfig(solvent=cast(Any, "water"))
    with pytest.raises(ValueError):
        TmolBackrubConfig(sampler=cast(Any, "hmc"))
    with pytest.raises(ValueError):
        TmolFastRelaxConfig(mode=cast(Any, "mid"))
    with pytest.raises(ValueError):
        TmolFastRelaxConfig(fa_rep_ramp=(0.2, 0.5))
    with pytest.raises(TypeError):
        OpenMMMdFastRelaxConfig(fa_rep_ramp=cast(Any, {0.5, 1.0}))

    # Protocol / dataclass sanity checks for EnsembleResult & EnsembleGenerator.
    res = EnsembleResult(
        pose_stack=None,
        frame_energies=(-1.0, -2.0),
        active_region_indices=frozenset({0, 1}),
        cache_key="abc123",
        cache_hit=False,
        phase2_override={"fa_rep_ramp": (0.1, 1.0)},
    )
    assert res.frame_energies == (-1.0, -2.0)

    class _DummyGenerator:
        def generate(
            self,
            prepared: PreparedComplex,
            device: torch.device,
            *,
            active_region: frozenset[int] | None = None,
            cache=None,
        ) -> EnsembleResult:
            raise NotImplementedError

    assert isinstance(_DummyGenerator(), EnsembleGenerator)


def _atom(
    coord: list[float],
    chain: str,
    resseq: int,
    res_name: str,
    *,
    atom_name: str = "CA",
    element: str = "C",
    hetero: bool = False,
) -> struc.Atom:
    return struc.Atom(
        coord,
        chain_id=chain,
        res_id=resseq,
        ins_code="",
        res_name=res_name,
        atom_name=atom_name,
        element=element,
        hetero=hetero,
    )


def _backbone_residue(
    x: float,
    chain: str,
    resseq: int,
    res_name: str = "ALA",
) -> list[struc.Atom]:
    return [
        _atom([x, -1.2, 0.0], chain, resseq, res_name, atom_name="N", element="N"),
        _atom([x, 0.0, 0.0], chain, resseq, res_name, atom_name="CA", element="C"),
        _atom([x, 1.2, 0.0], chain, resseq, res_name, atom_name="C", element="C"),
    ]


def test_resolve_interface_active_region_12a_and_explicit_residues(
    tmp_path: Path,
    mini_interface_with_hetatm_pdb: Path,
):
    # 1. Synthetic PDB verifying exact 12.0 A heavy-atom contact across polymer + HETATM.
    atoms = [
        # Paratope H:1 (at x=0) and H:2 (distal at x=50)
        *_backbone_residue(0.0, "H", 1),
        *_backbone_residue(50.0, "H", 2),
        # Antigen A:1 at 10.0 A (IN), A:2 at 12.01 A (OUT), A:3 at exact 12.0 A (IN),
        # A:4 with H at 11.5 A and heavy N/CA/C at 12.5 A (OUT -> heavy atoms only),
        # A:301 NAG HETATM at 11.5 A (IN with HetatmPolicy.PRESERVE).
        *_backbone_residue(10.0, "A", 1),
        *_backbone_residue(12.01, "A", 2),
        *_backbone_residue(12.0, "A", 3),
        *_backbone_residue(12.5, "A", 4),
        _atom([11.5, 0.0, 0.0], "A", 4, "ALA", atom_name="HA", element="H"),
        _atom([11.5, 0.0, 0.0], "A", 301, "NAG", atom_name="C1", element="C", hetero=True),
    ]
    pdb_path = tmp_path / "active_region_synthetic.pdb"
    from biotite.structure.io.pdb import PDBFile

    pdb_file = PDBFile()
    pdb_file.set_structure(struc.array(atoms))
    pdb_file.write(pdb_path)

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    active = resolve_interface_active_region(prepared, radius_angstrom=12.0)
    nmap = prepared.numbering_map
    assert active == frozenset(
        {
            nmap.to_index(ResidueId("H", 1)),
            nmap.to_index(ResidueId("A", 1)),
            nmap.to_index(ResidueId("A", 3)),
            nmap.to_index(ResidueId("A", 301)),
        }
    )

    # 2. Explicit residues selection + missing residue raising ResidueNotFoundError.
    explicit = resolve_interface_active_region(
        prepared,
        explicit_residues=[ResidueId("H", 2), ResidueId("A", 301)],
    )
    assert explicit == frozenset(
        {
            nmap.to_index(ResidueId("H", 2)),
            nmap.to_index(ResidueId("A", 301)),
        }
    )
    with pytest.raises(ResidueNotFoundError) as missing_exc:
        resolve_interface_active_region(
            prepared,
            explicit_residues=[ResidueId("H", 999)],
        )
    assert missing_exc.value.exit_code == 3

    # 3. Real mini_interface_with_hetatm_pdb includes NAG HETATM when PRESERVE is set.
    het_prep = prepare_complex(
        ComplexSpec(
            structure_path=mini_interface_with_hetatm_pdb,
            paratope_chains=("H",),
            antigen_chains=("A",),
        ),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    het_active = resolve_interface_active_region(het_prep, radius_angstrom=12.0)
    assert het_prep.numbering_map.to_index(ResidueId("A", 301)) in het_active

    # 4. Exact 12.0 A boundary under large coordinate offset (>25 heavy atoms per partner).
    large_atoms: list[struc.Atom] = []
    for idx in range(30):
        large_atoms.append(
            _atom(
                [100.25, 100.25, 100.25 + idx * 0.5],
                "H",
                idx + 1,
                "ALA",
                atom_name="CA",
                element="C",
            )
        )
    # Antigen block at exact +12.0 A along x from H:1 (100.25 + 12.0 = 112.25 exact in float32).
    large_atoms.append(
        _atom([112.25, 100.25, 100.25], "A", 1, "ALA", atom_name="CA", element="C")
    )
    # Antigen block at +12.01 A along x from H:1 (outside 12.0 A).
    large_atoms.append(
        _atom([112.26, 100.25, 100.25], "A", 2, "ALA", atom_name="CA", element="C")
    )
    for idx in range(28):
        large_atoms.append(
            _atom(
                [120.25, 100.25, 100.25 + idx * 0.5],
                "A",
                idx + 3,
                "ALA",
                atom_name="CA",
                element="C",
            )
        )

    offset_arr = struc.array(large_atoms)
    from boundry.core.numbering import NumberingMap

    offset_nmap = NumberingMap.from_atom_array(offset_arr)
    offset_prepared = PreparedComplex(
        atom_array=offset_arr,
        numbering_map=offset_nmap,
        block_types=offset_nmap.block_types,
        is_polymer=np.ones(len(offset_nmap), dtype=bool),
        paratope_block_indices=frozenset(range(30)),
        antigen_block_indices=frozenset(range(30, 60)),
        covalent_links=(),
        chain_break_after_indices=frozenset(),
        warnings=(),
    )

    boundary_active = resolve_interface_active_region(offset_prepared, radius_angstrom=12.0)
    assert offset_nmap.to_index(ResidueId("A", 1)) in boundary_active
    assert offset_nmap.to_index(ResidueId("A", 2)) not in boundary_active
    assert offset_nmap.to_index(ResidueId("H", 1)) in boundary_active

    # normalize_active_region handles None default radius, explicit iterables, and invalid inputs.
    assert normalize_active_region(prepared, None, default_radius_angstrom=12.0) == active
    assert normalize_active_region(prepared, [0, 2, 0], default_radius_angstrom=12.0) == frozenset(
        {0, 2}
    )
    with pytest.raises(TypeError):
        normalize_active_region(prepared, cast(Any, "01"), default_radius_angstrom=12.0)
    with pytest.raises(TypeError):
        normalize_active_region(prepared, [True], default_radius_angstrom=12.0)
    with pytest.raises(ValueError):
        normalize_active_region(prepared, [len(nmap)], default_radius_angstrom=12.0)


def test_resolve_interface_active_region_expands_glycosidic_tree_atomically(
    tmp_path: Path,
) -> None:
    from biotite.structure.io.pdb import PDBFile

    # Glycosylated ASN (A:1) inside 12.0 A interface with NAG (A:301) and distal MAN (A:302) at 14.5 A,
    # plus disulfide-linked CYS (A:2 inside 12.0 A -> A:3 distal at 15.0 A) that must NOT expand.
    atoms = [
        *_backbone_residue(0.0, "H", 1),
        *_backbone_residue(10.0, "A", 1, "ASN"),
        _atom([11.0, 0.0, 0.0], "A", 1, "ASN", atom_name="ND2", element="N"),
        *_backbone_residue(10.5, "A", 2, "CYS"),
        _atom([11.5, 5.0, 0.0], "A", 2, "CYS", atom_name="SG", element="S"),
        *_backbone_residue(15.0, "A", 3, "CYS"),
        _atom([13.5, 5.0, 0.0], "A", 3, "CYS", atom_name="SG", element="S"),
        _atom([12.45, 0.0, 0.0], "A", 301, "NAG", atom_name="C1", element="C", hetero=True),
        _atom([13.10, 0.0, 0.0], "A", 301, "NAG", atom_name="O4", element="O", hetero=True),
        _atom([14.50, 0.0, 0.0], "A", 302, "MAN", atom_name="C1", element="C", hetero=True),
    ]
    pdb_path = tmp_path / "glycosylated_active_region.pdb"
    pdb_file = PDBFile()
    pdb_file.set_structure(struc.array(atoms))
    pdb_file.write(pdb_path)

    prepared = prepare_complex(
        ComplexSpec(structure_path=pdb_path, paratope_chains=("H",), antigen_chains=("A",)),
        hetatm_policy=HetatmPolicy.PRESERVE,
    )
    nmap = prepared.numbering_map
    h1 = nmap.to_index(ResidueId("H", 1))
    asn_a1 = nmap.to_index(ResidueId("A", 1))
    cys_a2 = nmap.to_index(ResidueId("A", 2))
    cys_a3 = nmap.to_index(ResidueId("A", 3))
    nag = nmap.to_index(ResidueId("A", 301))
    man = nmap.to_index(ResidueId("A", 302))

    assert CovalentLink(asn_a1, "ND2", nag, "C1", "glycosidic") in prepared.covalent_links
    assert CovalentLink(nag, "O4", man, "C1", "glycosidic") in prepared.covalent_links
    assert CovalentLink(cys_a2, "SG", cys_a3, "SG", "disulfide") in prepared.covalent_links

    active = resolve_interface_active_region(prepared, radius_angstrom=12.0)
    assert active == frozenset({h1, asn_a1, cys_a2, nag, man})
    assert cys_a3 not in active

    # Explicit residues do not auto-expand glycosidic trees.
    explicit = resolve_interface_active_region(
        prepared,
        radius_angstrom=12.0,
        explicit_residues=[ResidueId("A", 1)],
    )
    assert explicit == frozenset({asn_a1})

