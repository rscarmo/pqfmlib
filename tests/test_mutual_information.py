"""Regression tests for normalized mutual-information couplings."""

import numpy as np
import pytest

from pqfmlib.core.data import mutual_information_matrix
from pqfmlib.maps.cd_ising import build_layer_mapping_and_Jdict
from pqfmlib.maps.xyz import build_blocks_edge_first, build_layer_mapping_and_Jterms_full_cross


def test_duplicate_mask_preserves_tied_maxima_and_threshold(monkeypatch):
    x = np.arange(8, dtype=float)
    X = np.column_stack([x, x, x**2, -x])
    # The duplicate (0, 1) skips estimation. Both copies couple to feature 2.
    estimates = iter([[2.0], [0.2], [2.0], [0.2], [0.0]])
    monkeypatch.setattr("pqfmlib.core.data.mutual_info_regression", lambda *a, **kw: next(estimates))

    J = mutual_information_matrix(X, rho_thr=0.5)

    expected = np.zeros((4, 4))
    expected[:2, 2] = expected[2, :2] = 2.0 / (2.0 + 1e-12)
    np.testing.assert_array_equal(J, expected)


def test_maximum_mi_seeds_blocks_and_survives_multi_axis_mapping():
    J = np.array([
        [0.0, 0.4, 0.0, 0.999999],
        [0.4, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.999999, 0.0, 0.0, 0.0],
    ])
    blocks = build_blocks_edge_first(J, q_enc=2)
    assert [block["feat_set"] for block in blocks] == [(1, 2), (0, 3)]

    ids, terms = build_layer_mapping_and_Jterms_full_cross(
        J, range(4), 2, [(0, 1)], features_per_qubit=2, axes=("x", "y"),
    )
    assert ids == {"x": [1, 2], "y": [0, 3]}
    assert terms == {("x", "x", 0, 1): 1.0, ("y", "y", 0, 1): 0.999999}


@pytest.mark.parametrize("use_assignment", [False, True])
@pytest.mark.parametrize("mapping", ["cd_ising", "xyz_shared"])
def test_maximum_mi_reaches_assignment_and_circuit_terms(mapping, use_assignment):
    x = np.linspace(-1.0, 1.0, 64)
    J = mutual_information_matrix(np.column_stack([x, x**3]))
    assert J[0, 1] == pytest.approx(1.0)

    def assign(block, edges, **kwargs):
        np.testing.assert_array_equal(block, J)
        return [0, 1], block[0, 1]

    ga = assign if use_assignment else None
    if mapping == "cd_ising":
        _, terms = build_layer_mapping_and_Jdict(J, [0, 1], 2, [(0, 1)], GA_assignment_fn=ga)
        assert terms == {(0, 1): J[0, 1]}
    else:
        _, terms = build_layer_mapping_and_Jterms_full_cross(
            J, [0, 1], 2, [(0, 1)], features_per_qubit=1, axes=("x", "y"),
            encoding_mode="shared_feature", GA_assignment_fn=ga,
        )
        assert terms == {(a, b, 0, 1): J[0, 1] for a in ("x", "y") for b in ("x", "y")}
