from __future__ import annotations

import math
from typing import Any, cast

import pytest
import torch

import boundry.scoring as scoring_pkg
import boundry.scoring.restraints as restraints_mod
from boundry.scoring.restraints import CaPairRestraints


def _random_rotation_matrix(seed: int = 42, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn((3, 3), generator=gen, dtype=dtype)
    q, r = torch.linalg.qr(mat)
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    q = q * signs.unsqueeze(0)
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_ca_pair_restraints_selects_shell_touching_pairs_and_zero_on_ref():
    # 5 chemical blocks with 3 atoms each (15 atoms total); CA is the middle atom of each block.
    # Blocks 0,1,2 are paratope; blocks 3,4 are antigen. Shell = {0, 3}.
    # CA coords:
    #   0 (in shell):     [0.0,  0.0, 0.0]
    #   1 (exterior):     [6.0,  0.0, 0.0]  -> 6.0 A from 0 (in), 10.0 A from 3 (out)
    #   2 (exterior):     [10.5, 0.0, 0.0]  -> 10.5 A from 0 (out), 4.5 A from 1 (both exterior -> out)
    #   3 (in shell):     [0.0,  8.0, 0.0]  -> 8.0 A from 0 (cross-interface -> in)
    #   4 (exterior):     [0.0, 17.5, 0.0]  -> 9.5 A from 3 (out)
    ca_positions = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [10.5, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [0.0, 17.5, 0.0],
        ],
        dtype=torch.float64,
    )
    ref_coords = torch.zeros((1, 15, 3), dtype=torch.float64)
    ca_atom_indices = torch.tensor([1, 4, 7, 10, 13], dtype=torch.long)
    ca_block_indices = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
    ref_coords[0, ca_atom_indices] = ca_positions

    restraints = CaPairRestraints.from_reference_coords(
        ref_coords=ref_coords,
        ca_atom_indices=ca_atom_indices,
        ca_block_indices=ca_block_indices,
        shell_indices=frozenset({0, 3}),
        max_distance=9.0,
        coord_dev=0.5,
        weight=1.0,
    )

    assert scoring_pkg.CaPairRestraints is CaPairRestraints
    assert restraints.num_pairs == 2
    assert restraints.num_frames == 1
    assert torch.equal(restraints.pair_atom_i, torch.tensor([1, 1]))
    assert torch.equal(restraints.pair_atom_j, torch.tensor([4, 10]))
    assert torch.allclose(
        restraints.ref_dists,
        torch.tensor([[6.0, 8.0]], dtype=torch.float64),
        atol=1e-12,
    )

    ref_energy = restraints(ref_coords)
    assert ref_energy.shape == (1,)
    assert torch.allclose(ref_energy, torch.zeros((1,), dtype=torch.float64), atol=1e-12)

    # Moving an excluded exterior residue (block 2) leaves restraint energy zero.
    moved_ext = ref_coords.clone()
    moved_ext[0, 7, 0] += 3.0
    assert torch.allclose(restraints(moved_ext), torch.zeros((1,), dtype=torch.float64), atol=1e-12)

    # Moving non-CA atoms leaves restraint energy zero.
    moved_sidechain = ref_coords.clone()
    moved_sidechain[0, 0, :] += 5.0
    assert torch.allclose(
        restraints(moved_sidechain), torch.zeros((1,), dtype=torch.float64), atol=1e-12
    )

    # Moving block 1 CA from 6.0 -> 7.0 along x gives ((7.0 - 6.0) / 0.5)^2 = 4.0.
    moved_in = ref_coords.clone()
    moved_in[0, 4, 0] = 7.0
    assert torch.allclose(restraints(moved_in), torch.tensor([4.0], dtype=torch.float64), atol=1e-10)

    # Verify custom coord_dev and weight scaling.
    weighted = CaPairRestraints.from_reference_coords(
        ref_coords=ref_coords,
        ca_atom_indices=ca_atom_indices,
        ca_block_indices=ca_block_indices,
        shell_indices=frozenset({0, 3}),
        max_distance=9.0,
        coord_dev=0.25,
        weight=2.5,
    )
    assert torch.allclose(
        weighted(moved_in), torch.tensor([40.0], dtype=torch.float64), atol=1e-10
    )


def test_ca_pair_restraints_se3_invariance_and_gradcheck():
    gen = torch.Generator(device="cpu").manual_seed(7)
    ref_coords = torch.randn((2, 10, 3), generator=gen, dtype=torch.float64) * 3.0
    ca_atom_indices = torch.tensor([0, 2, 4, 6, 8], dtype=torch.long)
    ca_block_indices = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)

    restraints = CaPairRestraints.from_reference_coords(
        ref_coords=ref_coords,
        ca_atom_indices=ca_atom_indices,
        ca_block_indices=ca_block_indices,
        shell_indices=frozenset({0, 2, 4}),
        max_distance=9.0,
        coord_dev=0.5,
        weight=1.0,
    )
    assert restraints.num_pairs > 0

    perturbed = (ref_coords + 0.35 * torch.randn(ref_coords.shape, generator=gen, dtype=torch.float64))
    base_energy = restraints(perturbed)
    assert torch.all(base_energy > 0.1)

    rot = _random_rotation_matrix(seed=99, dtype=torch.float64)
    trans = torch.tensor([123.4, -56.7, 89.1], dtype=torch.float64)
    transformed = perturbed @ rot.T + trans
    transformed_energy = restraints(transformed)
    assert torch.allclose(transformed_energy, base_energy, atol=1e-10, rtol=0.0)

    grad_coords = perturbed.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: restraints(x).sum(),
        (grad_coords,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    frame_idx = torch.tensor([1, 0, 1], dtype=torch.long)
    batch_coords = perturbed[[1, 0, 1]].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: restraints(x, frame_indices=frame_idx).sum(),
        (batch_coords,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # Coincident CA coordinates must still yield finite, zero-valued gradients (no NaN).
    coincident = torch.zeros((2, 10, 3), dtype=torch.float64, requires_grad=True)
    loss = restraints(coincident).sum()
    loss.backward()
    assert coincident.grad is not None
    assert torch.isfinite(coincident.grad).all()
    assert torch.allclose(coincident.grad, torch.zeros_like(coincident))


def test_ca_pair_restraints_multiframe_union_boundary_and_frame_anchoring():
    # Pair (0, 1) is exact 9.0 A at large coordinate offset (~100.3 A).
    # Pair (0, 2) is 11.0 A in frame 0 (outside) and 8.5 A in frame 1 (inside -> union includes).
    offset = 100.3
    ref_coords = torch.tensor(
        [
            [[offset, offset, offset], [offset + 9.0, offset, offset], [offset, offset + 11.0, offset]],
            [[offset, offset, offset], [offset + 9.5, offset, offset], [offset, offset + 8.5, offset]],
        ],
        dtype=torch.float64,
    )
    ca_atom_indices = torch.tensor([0, 1, 2], dtype=torch.long)
    ca_block_indices = torch.tensor([0, 1, 2], dtype=torch.long)

    restraints = CaPairRestraints.from_reference_coords(
        ref_coords=ref_coords,
        ca_atom_indices=ca_atom_indices,
        ca_block_indices=ca_block_indices,
        shell_indices=frozenset({0}),
        max_distance=9.0,
        coord_dev=0.5,
        weight=1.0,
    )
    assert restraints.num_pairs == 2
    assert torch.allclose(restraints(ref_coords), torch.zeros((2,), dtype=torch.float64), atol=1e-12)

    # Evaluating frame 0 coordinates against frame 1 reference gives nonzero energy on frame 1.
    frame0_repeated = ref_coords[0:1].expand(2, -1, -1)
    energies = restraints(frame0_repeated)
    expected_f1 = ((9.0 - 9.5) / 0.5) ** 2 + ((11.0 - 8.5) / 0.5) ** 2
    assert torch.allclose(
        energies, torch.tensor([0.0, expected_f1], dtype=torch.float64), atol=1e-10
    )

    # Explicit frame_indices reorders and broadcasts frames.
    selected = restraints(
        ref_coords[[1, 0, 1]],
        frame_indices=torch.tensor([1, 0, 1], dtype=torch.long),
    )
    assert torch.allclose(selected, torch.zeros((3,), dtype=torch.float64), atol=1e-12)

    # Regression check: >25 shell and total CA atoms at ~100.3 A in float32 must keep exact 9.0 A pair.
    large_coords = torch.full((1, 56, 3), 100.3, dtype=torch.float32)
    large_coords[0, 26, 0] += 9.0  # Exact 9.0 A from shell blocks 0..25
    large_coords[0, 27:, 0] = 200.0
    large_restraints = CaPairRestraints.from_reference_coords(
        ref_coords=large_coords,
        ca_atom_indices=torch.arange(56, dtype=torch.long),
        ca_block_indices=torch.cat(
            [torch.zeros(26, dtype=torch.long), torch.arange(1, 31, dtype=torch.long)]
        ),
        shell_indices=frozenset({0}),
        max_distance=9.0,
    )
    assert (large_restraints.pair_atom_j == 26).sum().item() == 26


def test_ca_pair_restraints_shifted_per_pose_ca_indices_and_2d_coords():
    ref_coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],  # CA block 0
            [9.0, 9.0, 9.0],
            [4.0, 0.0, 0.0],  # CA block 1
            [0.0, 5.0, 0.0],  # CA block 2
        ],
        dtype=torch.float64,
    )
    restraints = CaPairRestraints.from_reference_coords(
        ref_coords=ref_coords,
        ca_atom_indices=torch.tensor([1, 3, 4], dtype=torch.long),
        ca_block_indices=torch.tensor([0, 1, 2], dtype=torch.long),
        shell_indices=frozenset({0, 1}),
        max_distance=9.0,
        coord_dev=0.5,
        weight=1.0,
    )
    assert restraints.num_pairs == 3
    assert torch.allclose(restraints(ref_coords), torch.zeros((1,), dtype=torch.float64), atol=1e-12)

    # Simulate Task 6 PoseStack where pose 0 and pose 1 have different mutant atom offsets.
    pose_coords = torch.zeros((2, 8, 3), dtype=torch.float64)
    pose0_ca = torch.tensor([0, 2, 4], dtype=torch.long)
    pose1_ca = torch.tensor([1, 5, 7], dtype=torch.long)
    pose_coords[0, pose0_ca] = ref_coords[[1, 3, 4]]
    pose_coords[1, pose1_ca] = ref_coords[[1, 3, 4]]
    pose_coords[1, 5, 0] += 0.5  # +0.5 A shift on block 1 in pose 1 only -> d_01=4.5, d_12=sqrt(4.5^2+5^2)

    d01_new = 4.5
    d12_ref = math.hypot(4.0, 5.0)
    d12_new = math.hypot(4.5, 5.0)
    expected_p1 = ((d01_new - 4.0) / 0.5) ** 2 + ((d12_new - d12_ref) / 0.5) ** 2

    # 1D ca_atom_indices override
    e_pose0_only = restraints(
        pose_coords[0:1],
        frame_indices=torch.tensor([0]),
        ca_atom_indices=pose0_ca,
    )
    assert torch.allclose(e_pose0_only, torch.zeros((1,), dtype=torch.float64), atol=1e-12)

    # 2D [B, M] per-pose ca_atom_indices override with gradcheck
    per_pose_ca = torch.stack([pose0_ca, pose1_ca], dim=0)
    e_batch = restraints(
        pose_coords,
        frame_indices=torch.tensor([0, 0]),
        ca_atom_indices=per_pose_ca,
    )
    assert torch.allclose(
        e_batch, torch.tensor([0.0, expected_p1], dtype=torch.float64), atol=1e-10
    )

    pose_coords_grad = pose_coords.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: restraints(
            x, frame_indices=torch.tensor([0, 0]), ca_atom_indices=per_pose_ca
        ).sum(),
        (pose_coords_grad,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


def test_ca_pair_restraints_empty_pairs_preserves_grad_and_validates_inputs():
    ref_coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]],
        dtype=torch.float64,
    )
    ca_idx = torch.tensor([0, 1], dtype=torch.long)
    block_idx = torch.tensor([0, 1], dtype=torch.long)

    # Empty shell_indices, all pairs > max_distance, and zero CA atoms all produce num_pairs == 0.
    empty_cases = [
        CaPairRestraints.from_reference_coords(ref_coords, ca_idx, block_idx, frozenset()),
        CaPairRestraints.from_reference_coords(ref_coords, ca_idx, block_idx, frozenset({0}), max_distance=9.0),
        CaPairRestraints.from_reference_coords(
            ref_coords,
            torch.empty((0,), dtype=torch.long),
            torch.empty((0,), dtype=torch.long),
            frozenset({0}),
        ),
    ]
    for restraints in empty_cases:
        assert restraints.num_pairs == 0
        test_coords = torch.tensor(
            [[[1.0, 2.0, 3.0], [float("nan"), 0.0, 0.0]], [[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        out = restraints(test_coords, frame_indices=torch.tensor([0, 0]))
        assert out.shape == (2,)
        assert out.dtype == torch.float64
        assert out.requires_grad is True
        assert torch.equal(out, torch.zeros((2,), dtype=torch.float64))
        grad = torch.autograd.grad(out.sum(), test_coords)[0]
        assert torch.equal(grad, torch.zeros_like(test_coords))

    # .to(device) returns same device cleanly on CPU
    moved = empty_cases[0].to("cpu")
    assert moved.device == torch.device("cpu")

    # Validation checks
    valid = CaPairRestraints.from_reference_coords(
        torch.tensor([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]], dtype=torch.float32),
        ca_idx,
        block_idx,
        frozenset({0}),
    )
    with pytest.raises(ValueError):
        valid(torch.zeros((2, 2, 3), dtype=torch.float32))  # B != N_frames when frame_indices is None
    with pytest.raises(ValueError):
        valid(torch.zeros((1, 2, 3), dtype=torch.float32), frame_indices=torch.tensor([-1]))
    with pytest.raises(ValueError):
        valid(torch.zeros((1, 2, 3), dtype=torch.float32), frame_indices=torch.tensor([1]))
    with pytest.raises(ValueError):
        valid(torch.zeros((1, 1, 3), dtype=torch.float32))  # A < max pair atom index
    with pytest.raises(ValueError):
        valid(
            torch.zeros((1, 2, 3), dtype=torch.float32),
            ca_atom_indices=torch.tensor([0, 5], dtype=torch.long),
        )
    with pytest.raises(ValueError):
        CaPairRestraints.from_reference_coords(ref_coords, ca_idx, block_idx, frozenset({0}), max_distance=0.0)
    with pytest.raises(ValueError):
        CaPairRestraints.from_reference_coords(ref_coords, ca_idx, block_idx, frozenset({0}), coord_dev=-1.0)
    with pytest.raises(ValueError):
        CaPairRestraints.from_reference_coords(ref_coords, ca_idx, block_idx, frozenset({0}), weight=-0.1)
    with pytest.raises(ValueError):
        CaPairRestraints.from_reference_coords(
            torch.tensor([[[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]]]),
            ca_idx,
            block_idx,
            frozenset({0}),
        )
    with pytest.raises(ValueError):
        CaPairRestraints.from_reference_coords(
            ref_coords, torch.tensor([0, 2]), block_idx, frozenset({0})
        )
    with pytest.raises(ValueError):
        CaPairRestraints.from_reference_coords(
            ref_coords, ca_idx, torch.tensor([0]), frozenset({0})
        )
    with pytest.raises(TypeError):
        CaPairRestraints.from_reference_coords(
            cast(Any, [[[0.0, 0.0, 0.0]]]), ca_idx, block_idx, frozenset({0})
        )
    with pytest.raises(ValueError):
        CaPairRestraints.from_reference_coords(
            torch.zeros((0, 2, 3), dtype=torch.float32), ca_idx, block_idx, frozenset({0})
        )
    with pytest.raises(ValueError):
        CaPairRestraints.from_reference_coords(
            ref_coords, ca_idx, block_idx, frozenset({-1})
        )
    with pytest.raises(ValueError):
        CaPairRestraints.from_reference_coords(
            ref_coords, torch.tensor([[0, 1]]), block_idx, frozenset({0})
        )
    with pytest.raises(ValueError):
        valid(torch.zeros((1, 2, 3), dtype=torch.int32))
    with pytest.raises(ValueError):
        valid(torch.zeros((1, 2, 3), dtype=torch.float32), frame_indices=torch.tensor([0, 0]))
    with pytest.raises(ValueError):
        valid(
            torch.zeros((1, 2, 3), dtype=torch.float32),
            ca_atom_indices=torch.zeros((1, 1, 2), dtype=torch.long),
        )

    # Empty batch B == 0 with empty frame_indices and half-precision coords preserve dtype & grad.
    empty_batch = torch.zeros((0, 2, 3), dtype=torch.float32, requires_grad=True)
    empty_out = valid(empty_batch, frame_indices=torch.empty((0,), dtype=torch.long))
    assert empty_out.shape == (0,)
    assert empty_out.requires_grad is True

    half_coords = torch.tensor([[[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]]], dtype=torch.float16, requires_grad=True)
    half_out = valid(half_coords)
    assert half_out.dtype == torch.float16
    half_grad = torch.autograd.grad(half_out.sum(), half_coords)[0]
    assert torch.isfinite(half_grad).all()

    zero_weight = CaPairRestraints.from_reference_coords(
        torch.tensor([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]], dtype=torch.float64),
        ca_idx,
        block_idx,
        frozenset({0}),
        weight=0.0,
    )
    zw_coords = torch.tensor([[[0.0, 0.0, 0.0], [7.0, 0.0, 0.0]]], dtype=torch.float64, requires_grad=True)
    zw_out = zero_weight(zw_coords)
    assert torch.equal(zw_out, torch.zeros((1,), dtype=torch.float64))
    assert zw_out.requires_grad is True


def test_ca_pair_restraints_validate_false_skips_bounds_sync_and_matches_exact(
    monkeypatch: pytest.MonkeyPatch,
):
    ref_coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]]],
        dtype=torch.float64,
    )
    restraints = CaPairRestraints.from_reference_coords(
        ref_coords=ref_coords,
        ca_atom_indices=torch.tensor([0, 1], dtype=torch.long),
        ca_block_indices=torch.tensor([0, 1], dtype=torch.long),
        shell_indices=frozenset({0}),
    )
    frame_idx = torch.tensor([1, 0], dtype=torch.long)
    ca_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    coords = torch.tensor(
        [[[0.0, 0.0, 0.0], [5.5, 0.0, 0.0]], [[0.0, 0.0, 0.0], [5.5, 0.0, 0.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    expected = restraints(coords, frame_indices=frame_idx, ca_atom_indices=ca_idx)
    expected_grad = torch.autograd.grad(expected.sum(), coords)[0]

    def _forbid_bounds(*_args, **_kwargs):
        raise AssertionError("_validate_bounds must not be called when validate=False")

    monkeypatch.setattr(restraints_mod, "_validate_bounds", _forbid_bounds)
    fast_coords = coords.detach().clone().requires_grad_(True)
    fast = restraints(
        fast_coords,
        frame_indices=frame_idx,
        ca_atom_indices=ca_idx,
        validate=False,
    )
    fast_grad = torch.autograd.grad(fast.sum(), fast_coords)[0]
    assert torch.allclose(fast, expected, atol=1e-12)
    assert torch.allclose(fast_grad, expected_grad, atol=1e-12)
