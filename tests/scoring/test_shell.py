import biotite.structure as struc
import pytest
import torch

from boundry.core.errors import ResidueNotFoundError, ValidationError
from boundry.core.numbering import NumberingMap
from boundry.core.types import (
    AA_1TO3,
    CovalentLink,
    MutationSet,
    ResidueId,
    parse_mutation_set,
)
from boundry.scoring import ShellGroup, group_mutations_by_shell, resolve_shell
from boundry.scoring.shell import expand_glycosidic_components


def _make_block_atom(
    coord: list[float],
    chain: str,
    resseq: int,
    icode: str,
    res_name: str,
    *,
    atom_name: str = "CA",
    hetero: bool = False,
) -> struc.Atom:
    return struc.Atom(
        coord,
        chain_id=chain,
        res_id=resseq,
        ins_code=icode,
        res_name=res_name,
        atom_name=atom_name,
        element="C",
        hetero=hetero,
    )


def test_resolve_shell_multiframe_union_across_polymer_and_hetatm_at_8a_boundary():
    # Blocks:
    # 0: H:100A (TYR, target) - 2 heavy atoms
    # 1: H:101  (ALA, polymer) - exact 8.0 A boundary in frame 0
    # 2: H:102  (GLY, polymer) - 8.01 A (just outside) across all frames
    # 3: H:301  (NAG, non-polymer) - 15.0 A in frame 0, 7.5 A in frame 1
    # 4: H:401  (ZN, non-polymer) - 20.0 A in frame 0, 8.001 A in frame 1 (outside)
    heavy_block_idx = torch.tensor([0, 0, 1, 2, 3, 3, 4], dtype=torch.long)

    frame0 = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [9.0, 0.0, 0.0],   # 8.0 A from block 0 atom 1 -> IN
            [9.01, 0.0, 0.0],  # 8.01 A from block 0 atom 1 -> OUT
            [15.0, 0.0, 0.0],  # 14.0 A -> OUT in frame 0
            [16.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],  # OUT
        ],
        dtype=torch.float32,
    )
    frame1 = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [12.0, 0.0, 0.0],  # moves out in frame 1, still IN via frame 0 union
            [9.05, 0.0, 0.0],  # still OUT
            [8.5, 0.0, 0.0],   # 7.5 A from block 0 atom 1 -> IN via frame 1 union
            [9.5, 0.0, 0.0],
            [9.001, 0.0, 0.0], # 8.001 A -> OUT
        ],
        dtype=torch.float32,
    )
    heavy_coords = torch.stack([frame0, frame1], dim=0)

    shell = resolve_shell(
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        target_block_indices=[0],
        radius_angstrom=8.0,
    )
    assert shell == frozenset({0, 1, 3})

    # Verify single-frame [A_heavy, 3] path matches frame 0 alone.
    shell_frame0 = resolve_shell(
        heavy_coords=frame0,
        heavy_block_idx=heavy_block_idx,
        target_block_indices=[0],
        radius_angstrom=8.0,
    )
    assert shell_frame0 == frozenset({0, 1})


def test_resolve_shell_exact_boundary_under_large_coordinate_offset():
    # Regression check: >25 atoms at realistic PDB coordinates (~100 A) must not
    # fail exact 8.0 A boundary due to cdist matmul floating-point cancellation.
    target_coords = torch.full((26, 3), 100.3, dtype=torch.float32)
    other_coords = torch.full((30, 3), 100.3, dtype=torch.float32)
    other_coords[0, 0] += 8.0  # Exact 8.0 A distance on block 1

    coords = torch.cat([target_coords, other_coords], dim=0).unsqueeze(0)
    block_idx = torch.cat(
        [
            torch.zeros(26, dtype=torch.long),
            torch.cat(
                [torch.ones(1, dtype=torch.long), torch.full((29,), 2, dtype=torch.long)]
            ),
        ]
    )
    coords[0, 27:, 0] = 200.0

    shell = resolve_shell(coords, block_idx, target_block_indices=[0], radius_angstrom=8.0)
    assert shell == frozenset({0, 1})


def test_group_mutations_by_shell_collapses_19_substitutions_and_preserves_order():
    atoms = [
        _make_block_atom([0.0, 0.0, 0.0], "H", 100, "A", "TYR"),
        _make_block_atom([5.0, 0.0, 0.0], "H", 101, "", "ALA"),
        _make_block_atom([7.0, 0.0, 0.0], "H", 301, "", "NAG", atom_name="C1", hetero=True),
        _make_block_atom([30.0, 0.0, 0.0], "L", 91, "", "SER"),
        _make_block_atom([34.0, 0.0, 0.0], "L", 92, "", "GLY"),
    ]
    nmap = NumberingMap.from_atom_array(struc.array(atoms))
    heavy_coords = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [7.0, 0.0, 0.0],
                [30.0, 0.0, 0.0],
                [34.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    heavy_block_idx = torch.arange(5, dtype=torch.long)

    non_wt_19 = [
        parse_mutation_set(f"H:Y100A{aa}")
        for aa in sorted(AA_1TO3)
        if aa != "Y"
    ]
    assert len(non_wt_19) == 19
    distant = parse_mutation_set("L:S91A")

    # Interleave distant mutation after first H:100A substitution to verify
    # deterministic first-seen shell order and grouping across non-contiguous entries.
    ordered_input = [non_wt_19[0], distant, *non_wt_19[1:]]
    groups = group_mutations_by_shell(
        mutation_sets=ordered_input,
        numbering_map=nmap,
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        radius_angstrom=8.0,
    )

    assert len(groups) == 2
    assert isinstance(groups[0], ShellGroup)
    assert groups[0].shell_indices == frozenset({0, 1, 2})
    assert groups[0].mutation_sets == tuple(non_wt_19)
    assert groups[1].shell_indices == frozenset({3, 4})
    assert groups[1].mutation_sets == (distant,)


def test_group_mutations_by_shell_merges_distinct_sites_with_identical_shell():
    atoms = [
        _make_block_atom([0.0, 0.0, 0.0], "H", 100, "", "ALA"),
        _make_block_atom([4.0, 0.0, 0.0], "H", 101, "", "GLY"),
        _make_block_atom([2.0, 0.0, 0.0], "H", 301, "", "ZN", atom_name="ZN", hetero=True),
    ]
    nmap = NumberingMap.from_atom_array(struc.array(atoms))
    heavy_coords = torch.tensor([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    heavy_block_idx = torch.tensor([0, 1, 2], dtype=torch.long)

    m1 = parse_mutation_set("H:A100V")
    m2 = parse_mutation_set("H:G101A")
    m12 = parse_mutation_set("H:A100V,H:G101A")

    groups = group_mutations_by_shell(
        mutation_sets=[m1, m2, m12],
        numbering_map=nmap,
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        radius_angstrom=8.0,
    )
    assert len(groups) == 1
    assert groups[0].shell_indices == frozenset({0, 1, 2})
    assert groups[0].mutation_sets == (m1, m2, m12)


def test_resolve_shell_and_grouper_edge_cases_and_validation():
    coords = torch.tensor([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]])
    block_idx = torch.tensor([0, 1], dtype=torch.long)

    # Empty targets
    assert resolve_shell(coords, block_idx, target_block_indices=[]) == frozenset()

    # Target block absent from heavy_block_idx is still retained in returned shell
    assert resolve_shell(coords, block_idx, target_block_indices=[3]) == frozenset({3})

    # Invalid radius
    for bad_radius in (0.0, -2.5, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            resolve_shell(coords, block_idx, [0], radius_angstrom=bad_radius)

    # Invalid coords shape / values
    with pytest.raises(ValueError):
        resolve_shell(torch.zeros(2, 3, 3, 3), block_idx, [0])
    with pytest.raises(ValueError):
        resolve_shell(torch.zeros(1, 2, 2), block_idx, [0])
    with pytest.raises(ValueError):
        resolve_shell(torch.zeros(0, 2, 3), block_idx, [0])
    with pytest.raises(ValueError):
        resolve_shell(torch.tensor([[[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]]]), block_idx, [0])

    # Invalid heavy_block_idx
    with pytest.raises(ValueError):
        resolve_shell(coords, torch.tensor([[0, 1]]), [0])
    with pytest.raises(ValueError):
        resolve_shell(coords, torch.tensor([0]), [0])
    with pytest.raises(ValueError):
        resolve_shell(coords, torch.tensor([0.0, 1.0]), [0])
    with pytest.raises(ValueError):
        resolve_shell(coords, torch.tensor([0, -1]), [0])
    with pytest.raises(ValueError):
        resolve_shell(coords, block_idx, [-1])

    nmap = NumberingMap(
        residue_ids=(ResidueId("H", 1, ""), ResidueId("H", 2, "")),
        block_types=("ALA", "GLY"),
    )
    assert group_mutations_by_shell([], nmap, coords, block_idx) == []

    with pytest.raises(ValueError):
        group_mutations_by_shell([], nmap, coords, block_idx, radius_angstrom=-1.0)

    with pytest.raises(ValueError):
        group_mutations_by_shell(
            [parse_mutation_set("H:A1V")],
            nmap,
            coords,
            torch.tensor([0, 5], dtype=torch.long),
        )

    with pytest.raises(ValidationError):
        group_mutations_by_shell([MutationSet(mutations=())], nmap, coords, block_idx)

    with pytest.raises(ResidueNotFoundError):
        group_mutations_by_shell([parse_mutation_set("H:A99V")], nmap, coords, block_idx)


def test_resolve_shell_and_grouping_expand_glycosidic_components_not_disulfides() -> None:
    # Block 0 (target) within 8.0 A of block 1 (ASN host), which is glycosidically linked
    # to block 2 (NAG1, 9.5 A) -> block 3 (MAN, 13.0 A), and block 1 also has a disulfide
    # link to block 4 (CYS, 15.0 A).
    atoms = [
        _make_block_atom([0.0, 0.0, 0.0], "H", 1, "", "ALA"),
        _make_block_atom([5.0, 0.0, 0.0], "A", 1, "", "ASN"),
        _make_block_atom([9.5, 0.0, 0.0], "A", 301, "", "NAG", atom_name="C1", hetero=True),
        _make_block_atom([13.0, 0.0, 0.0], "A", 302, "", "MAN", atom_name="C1", hetero=True),
        _make_block_atom([15.0, 0.0, 0.0], "A", 2, "", "CYS"),
    ]
    nmap = NumberingMap.from_atom_array(struc.array(atoms))
    heavy_coords = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [9.5, 0.0, 0.0],
                [13.0, 0.0, 0.0],
                [15.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    heavy_block_idx = torch.arange(5, dtype=torch.long)
    links = (
        CovalentLink(1, "ND2", 2, "C1", "glycosidic"),
        CovalentLink(2, "O4", 3, "C1", "glycosidic"),
        CovalentLink(1, "SG", 4, "SG", "disulfide"),
    )

    expanded = resolve_shell(
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        target_block_indices=[0],
        radius_angstrom=8.0,
        covalent_links=links,
    )
    assert expanded == frozenset({0, 1, 2, 3})

    # Omitting covalent_links preserves legacy distance-only {0, 1} behavior.
    legacy = resolve_shell(
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        target_block_indices=[0],
        radius_angstrom=8.0,
    )
    assert legacy == frozenset({0, 1})

    mut = parse_mutation_set("H:A1V")
    grouped_expanded = group_mutations_by_shell(
        mutation_sets=[mut],
        numbering_map=nmap,
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        radius_angstrom=8.0,
        covalent_links=links,
    )
    assert len(grouped_expanded) == 1
    assert grouped_expanded[0].shell_indices == frozenset({0, 1, 2, 3})

    grouped_legacy = group_mutations_by_shell(
        mutation_sets=[mut],
        numbering_map=nmap,
        heavy_coords=heavy_coords,
        heavy_block_idx=heavy_block_idx,
        radius_angstrom=8.0,
    )
    assert len(grouped_legacy) == 1
    assert grouped_legacy[0].shell_indices == frozenset({0, 1})

    assert expand_glycosidic_components([1], links) == frozenset({1, 2, 3})
    assert expand_glycosidic_components([3], links) == frozenset({1, 2, 3})
    assert expand_glycosidic_components([0], links) == frozenset({0})
    assert expand_glycosidic_components([], links) == frozenset()
    assert expand_glycosidic_components([1], ()) == frozenset({1})

