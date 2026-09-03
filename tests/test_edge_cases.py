from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import ParameterVector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import EstimatorV2 as Estimator
from qiskit_ibm_runtime.fake_provider import FakeKingston

from pqfmlib import CDIsingProjectiveQFM, HeisenbergProjectiveQFM, XYZProjectiveQFM
from pqfmlib.core.base import BaseProjectiveQFM
from pqfmlib.core.data import load_tabular_dataset, mutual_information_matrix, validate_numeric_dataframe
from pqfmlib.core.execution import run_projected_feature_job
from pqfmlib.core.observables import pauli_string
from pqfmlib.core.observables import z_observables
from pqfmlib.maps import cd_ising
from pqfmlib.maps.cd_ising import makeAlpha1
from scripts.get_job_heisenberg import fallback_heisenberg_names


class MinimalQFM(BaseProjectiveQFM):
    def _load_real_backend(self) -> None:
        self.real_backend = FakeKingston()
        self.service = None

    def run(self):
        return None


def test_pauli_string_uses_qiskit_label_order():
    assert pauli_string(3, [(0, "Z")]) == "IIZ"
    assert pauli_string(3, [(1, "Z")]) == "IZI"
    assert pauli_string(3, [(2, "Z")]) == "ZII"


def test_validate_numeric_dataframe_rejects_non_finite_values():
    df = pd.DataFrame({"f0": [1.0, np.inf], "y": [0.0, 1.0]})

    with pytest.raises(ValueError, match="non-finite"):
        validate_numeric_dataframe(df)


def test_aer_backend_max_qubits_matches_q_enc_for_statevector():
    qfm = MinimalQFM(name_file="toy", ideal=True, q_enc=37, use_gpu_statevector=False)

    qfm.setup_backend_and_estimator()

    assert qfm.backend.num_qubits == 37


def test_aer_backend_max_qubits_matches_q_enc_for_mps():
    qfm = MinimalQFM(name_file="toy", ideal=True, q_enc=80, mps=True)

    qfm.setup_backend_and_estimator()

    assert qfm.backend.num_qubits == 80


def test_fakebackend_aer_max_qubits_covers_q_enc():
    qfm = MinimalQFM(
        name_file="toy",
        ideal=False,
        simulation=True,
        fakebackend=True,
        fakebackend_method="density_matrix",
        q_enc=7,
    )

    qfm.setup_backend_and_estimator()

    assert qfm.backend.num_qubits >= 7


def test_load_tabular_dataset_requires_feature_and_target(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({"y": [0.0, 1.0]}).to_csv(data_dir / "target_only.csv", index=False)

    with pytest.raises(ValueError, match="feature column"):
        load_tabular_dataset("target_only", str(data_dir))


def test_mutual_information_matrix_requires_at_least_one_feature():
    with pytest.raises(ValueError, match="at least one feature"):
        mutual_information_matrix(np.empty((3, 0)))


def test_cd_ising_zero_fields_and_couplings_produce_zero_alpha():
    assert makeAlpha1(np.zeros(3), {}, 0.5) == 0.0


def test_cd_ising_zero_denominator_with_nonzero_numerator_raises(monkeypatch):
    def zero_denominator(_h_x, _j_dict, _s, _sum_hi2, _sum_jij2):
        return 0.0

    monkeypatch.setattr(cd_ising, "makeRt", zero_denominator)
    with pytest.raises(ZeroDivisionError, match="alpha1 is nonzero"):
        makeAlpha1(np.array([1.0]), {}, 0.5)


def test_cd_ising_runs_with_all_zero_features(tmp_path: Path):
    data_dir = tmp_path / "data"
    output_root = tmp_path / "out"
    data_dir.mkdir()
    pd.DataFrame({
        "f0": [0.0, 0.0, 0.0],
        "f1": [0.0, 0.0, 0.0],
        "y": [0.0, 1.0, 0.0],
    }).to_csv(data_dir / "zero.csv", index=False)

    result = CDIsingProjectiveQFM(
        name_file="zero",
        data_dir=str(data_dir),
        output_root=str(output_root),
        ideal=True,
        q_enc=2,
        shots=64,
    ).run()

    assert result["Xq_all_raw"].shape[0] == 3
    assert np.isfinite(result["Xq_all_raw"]).all()


def test_heisenberg_requires_at_least_two_qubits():
    with pytest.raises(ValueError, match="q_enc >= 2"):
        HeisenbergProjectiveQFM(name_file="toy", q_enc=1)


def test_heisenberg_fallback_names_match_observable_order():
    assert fallback_heisenberg_names(6, ["z", "x", "y"]) == [
        "q1_z_0",
        "q1_x_0",
        "q1_y_0",
        "q1_z_1",
        "q1_x_1",
        "q1_y_1",
    ]


def test_run_projected_feature_job_honors_fixed_circuit_in_simulation(tmp_path: Path):
    theta = ParameterVector("theta", 1)
    qc_param = QuantumCircuit(1)
    qc_param.rz(theta[0], 0)

    fixed = QuantumCircuit(1)
    fixed.x(0)
    fixed_path = tmp_path / "fixed.qpy"
    with fixed_path.open("wb") as f:
        qpy.dump(fixed, f)

    obs_list, obs_metadata = z_observables(1)
    backend = AerSimulator(method="statevector")
    estimator = Estimator(backend, options={"default_shots": 64})

    values, metadata = run_projected_feature_job(
        qc_param,
        list(theta),
        np.zeros((1, 1)),
        [0],
        backend,
        estimator,
        obs_list,
        obs_metadata,
        simulation=True,
        fixed_circuit=str(fixed_path),
        base_folder=str(tmp_path),
    )

    assert metadata == obs_metadata
    assert values.shape == (1, 1)
    assert values[0, 0] < -0.5


def test_xyz_fakebackend_path_runs_with_local_fake_backend(tmp_path: Path):
    class LocalFakeXYZ(XYZProjectiveQFM):
        def _load_real_backend(self) -> None:
            self.real_backend = FakeKingston()
            self.service = None

    data_dir = tmp_path / "data"
    output_root = tmp_path / "out"
    data_dir.mkdir()
    pd.DataFrame({
        "f0": [0.1, 0.2, 0.3, 0.4],
        "f1": [0.5, 0.4, 0.3, 0.2],
        "f2": [0.0, 0.1, 0.0, 0.1],
        "y": [0.0, 1.0, 0.0, 1.0],
    }).to_csv(data_dir / "toy.csv", index=False)

    result = LocalFakeXYZ(
        name_file="toy",
        data_dir=str(data_dir),
        output_root=str(output_root),
        ideal=False,
        simulation=True,
        fakebackend=True,
        fakebackend_method="density_matrix",
        q_enc=2,
        features_per_qubit=1,
        shots=32,
    ).run()

    assert result["Xq_all_raw"].shape[0] == 4
    assert np.isfinite(result["Xq_all_raw"]).all()
    assert (Path(result["base_folder"]) / "phys_nodes.json").exists()


def test_resource_estimation_path_does_not_submit_job(tmp_path: Path):
    theta = ParameterVector("theta", 1)
    qc_param = QuantumCircuit(1)
    qc_param.rz(theta[0], 0)
    obs_list, obs_metadata = z_observables(1)
    backend = FakeKingston()
    estimator = Estimator(backend, options={"default_shots": 64, "resilience_level": 0})

    result = run_projected_feature_job(
        qc_param,
        list(theta),
        np.zeros((2, 1)),
        [0],
        backend,
        estimator,
        obs_list,
        obs_metadata,
        simulation=False,
        resource_estimation=True,
        shots=64,
        base_folder=str(tmp_path),
    )

    assert result is None
    assert (tmp_path / "resource_estimation.csv").exists()
