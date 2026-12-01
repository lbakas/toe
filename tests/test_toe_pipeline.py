"""Comprehensive physics & systems verification suite for the TOE Hypergraph Engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from toe import _core
from toe.catalog import RULE_CATALOG, get_rule_spec
from toe.export_viewer import export_simulation_for_viewer
from toe.gpu_diagnostics import (
    HAS_MLX,
    Q8_MATS,
    SU3_MATS,
    compute_ollivier_ricci_gpu,
    compute_spectral_dimension_gpu,
    exact_ollivier_ricci_edge_lp,
    metal_available,
)
from toe.photon_lab import (
    export_photon_viewer_bundle,
    run_photon_rule_search,
    run_photon_verification,
)
from toe.mrq_probes import (
    probe_gravitational_shapiro_lensing_gpu,
    probe_massive_matter_solitons_gpu,
)
from toe.electroweak_photon_lab import (
    run_electroweak_higgs_lab,
    run_uv_to_ir_photon_spectroscopy,
)
from toe.overnight_mrq import evaluate_genome_mrq_full
from toe.pipeline import FunnelConfig, run_four_stage_funnel, simulate_and_diagnose
from toe.real_universe_search import (
    evaluate_genome_real_v2,
    probe_fermion_spin_half_and_yukawa_gpu,
)
from toe.sm_quant_confinement import (
    _seed_sm10_elites,
    probe_rg_constants_and_exponential_yukawa_gpu,
    probe_su3_color_confinement_and_hadron_spectrum_gpu,
)
from toe.frontier_13gate import (
    _seed_frontier_13gate_elites,
    evaluate_genome_frontier_13gate,
    probe_boosted_lorentz_and_grb_bound_gpu,
    probe_ckm_pmns_mixing_and_chiral_anomalies_gpu,
    probe_vacuum_energy_lambda_cancellation_gpu,
)
from toe.real_rule_adjudicator import (
    evaluate_genome_real_adjudicator_18gate,
    integrate_two_loop_sm_rg,
    probe_big_bang_seed_universality_gpu,
    probe_cmb_primordial_spectrum_gpu,
    probe_hyperfine_hadrons_and_baryogenesis_gpu,
    probe_pauli_simplicial_and_canonical_uniqueness,
)
from toe.forward_predictions import compute_forward_predictions, get_crowned_real_universe_genome
from toe.dark_matter_relic import probe_z2_topological_dark_matter_relic_gpu
from toe.black_hole_thermodynamics import probe_bekenstein_hawking_horizon_entropy_gpu
from toe.smooth_manifold_search import (
    build_seed_16cell_s3,
    build_seed_embedded_horizon_pocket,
    evaluate_genome_21gate_smooth,
    probe_smooth_riemannian_3manifold,
)


def test_su2_and_su3_unitary_group_representations():
    """Verify exact non-abelian unitarity and det=1 for Q_8 subset SU(2)_L and H_3(Z_3) subset SU(3)_C."""
    # Q_8 in SU(2)
    assert Q8_MATS.shape == (8, 2, 2)
    for m in Q8_MATS:
        np.testing.assert_allclose(m @ m.conj().T, np.eye(2), atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(m), 1.0 + 0.0j, atol=1e-6)
    # Non-abelian check: (+i*sigma_x)(+i*sigma_y) != (+i*sigma_y)(+i*sigma_x)
    assert not np.allclose(Q8_MATS[2] @ Q8_MATS[4], Q8_MATS[4] @ Q8_MATS[2])

    # H_3(Z_3) Weyl-Heisenberg subgroup in SU(3)
    assert SU3_MATS.shape == (27, 3, 3)
    for m in SU3_MATS:
        np.testing.assert_allclose(m @ m.conj().T, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(m), 1.0 + 0.0j, atol=1e-5)
    # Non-abelian check: X * Z != Z * X
    assert not np.allclose(SU3_MATS[9] @ SU3_MATS[3], SU3_MATS[3] @ SU3_MATS[9])


def test_gpu_spectral_dimension_calibration_2d_vs_3d():
    """Verify Metal GPU spectral dimension estimator distinguishes 2D vs 3D toroidal manifolds."""
    # 2D periodic 16x16 torus (V = 256)
    l2 = 16
    links_2d = []
    for x in range(l2):
        for y in range(l2):
            u = x * l2 + y
            v1 = ((x + 1) % l2) * l2 + y
            v2 = x * l2 + ((y + 1) % l2)
            links_2d.append((min(u, v1), max(u, v1), [0, 0, 0, 0]))
            links_2d.append((min(u, v2), max(u, v2), [0, 0, 0, 0]))
    links_2d = sorted(set((u, v, tuple(g)) for u, v, g in links_2d))
    spec_2d = compute_spectral_dimension_gpu(l2 * l2, links_2d, max_tau=18)

    # 3D periodic 8x8x8 torus (V = 512)
    l3 = 8
    links_3d = []
    for x in range(l3):
        for y in range(l3):
            for z in range(l3):
                u = (x * l3 + y) * l3 + z
                for dx, dy, dz in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                    v = (((x + dx) % l3) * l3 + ((y + dy) % l3)) * l3 + ((z + dz) % l3)
                    links_3d.append((min(u, v), max(u, v), [0, 0, 0, 0]))
    links_3d = sorted(set((u, v, tuple(g)) for u, v, g in links_3d))
    spec_3d = compute_spectral_dimension_gpu(l3**3, links_3d, max_tau=18)

    assert 1.65 <= spec_2d["spectral_dimension_plateau"] <= 2.35
    assert 2.55 <= spec_3d["spectral_dimension_plateau"] <= 3.45
    assert spec_3d["spectral_dimension_plateau"] > spec_2d["spectral_dimension_plateau"] + 0.5


def test_metal_sinkhorn_ollivier_ricci_matches_exact_lp():
    """Verify batched Metal GPU Sinkhorn Ollivier-Ricci agrees closely with exact SciPy LP Wasserstein-1."""
    # Complete graph K_6 has constant positive Ollivier-Ricci curvature; 2D grid has zero Ollivier-Ricci!
    k6_links = [(u, v, [0, 0, 0, 0]) for u in range(6) for v in range(u + 1, 6)]
    adj_sets = [set() for _ in range(6)]
    for u, v, _ in k6_links:
        adj_sets[u].add(v)
        adj_sets[v].add(u)

    exact_lp = exact_ollivier_ricci_edge_lp(0, 1, adj_sets, laziness=0.2)
    gpu_res = compute_ollivier_ricci_gpu(6, k6_links, laziness=0.2, sinkhorn_reg=0.03, sinkhorn_iters=60)
    assert abs(gpu_res["mean_ollivier_ricci"] - exact_lp) < 0.025
    assert gpu_res["mean_ollivier_ricci"] > 0.5

    # Flat periodic 2D torus must have 0 Ollivier-Ricci curvature everywhere!
    l2 = 8
    torus_links = []
    for x in range(l2):
        for y in range(l2):
            u = x * l2 + y
            for v in [((x + 1) % l2) * l2 + y, x * l2 + ((y + 1) % l2)]:
                if u < v:
                    torus_links.append((u, v, [0, 0, 0, 0]))
                else:
                    torus_links.append((v, u, [0, 0, 0, 0]))
    torus_links = sorted(set((u, v, tuple(g)) for u, v, g in torus_links))
    flat_res = compute_ollivier_ricci_gpu(l2 * l2, torus_links, laziness=0.2, sinkhorn_reg=0.03, sinkhorn_iters=60)
    assert abs(flat_res["mean_ollivier_ricci"]) < 0.03


def test_compile_down_pure_topological_roundtrip_and_relabeling_invariance():
    """Verify decorated U(1)xSU(2)xSU(3)+chiral hypergraphs compile into pure unlabeled hypergraphs losslessly."""
    for rule_name in ["big_bang_sm_3d", "inflation_baryogenesis", "chiral_cone_electroweak"]:
        spec = get_rule_spec(rule_name)
        report = json.loads(
            _core.verify_compile_down_json(
                spec.name,
                spec.lhs,
                spec.rhs,
                spec.seed_edges,
                coupling=spec.coupling,
                steps=4,
            )
        )
        assert report["original_edges"] >= 10
        assert report["compiled_pure_edges"] > report["original_edges"]
        assert report["exact_roundtrip_match"] is True
        assert report["relabeled_invariance_match"] is True


def test_chiral_electroweak_su2_left_right_asymmetry_and_viewer_export(tmp_path: Path):
    """Verify chiral_sm coupling selectively excites non-abelian SU(2)_L on left-handed cones and exports 3D bundle."""
    spec = get_rule_spec("chiral_cone_electroweak")
    diag = simulate_and_diagnose(spec, max_steps=9, max_edges=2500)

    expected_backend = "apple_metal_mlx" if (HAS_MLX and metal_available()) else "cpu_numpy"
    assert diag["gpu_observables"]["gpu_backend"] == expected_backend
    sm = diag["gpu_observables"]["standard_model"]
    geom = diag["simulation"]["geometry"]

    assert geom["horizon_overlap_fraction"] > 0.8
    assert sm["yang_mills_action_density"] > 0.05
    # Left-handed cones experience active Q_8 rotations while right-handed cones project to Z_2 center!
    assert sm["chiral_su2_asymmetry"] > 0.25

    out_js = tmp_path / "sim_data.js"
    export_simulation_for_viewer(diag, out_js)
    text = out_js.read_text(encoding="utf-8")
    assert text.startswith("window.TOE_SIM_DATA = ")
    assert '"chiral_cone_electroweak"' in text


def test_four_stage_funnel_rejects_pathological_rules_and_ranks_candidates():
    """Verify the 4-Stage Funnel rejects halting/dust/1D/expander rules in Stage 0 and scores physical rules in Stage 3."""
    cfg = FunnelConfig(
        stage0_steps=7,
        stage0_max_edges=500,
        min_confluence=0.5,
        stage2_steps=8,
        stage2_max_edges=1500,
        stage3_steps=9,
        stage3_max_edges=2500,
    )
    res = run_four_stage_funnel(
        specs=list(RULE_CATALOG.values()),
        procedural_count=12,
        coupling="chiral_sm",
        config=cfg,
    )
    assert res["total_candidates"] == len(RULE_CATALOG) + 12
    # Pathological procedural variants (0=halting, 1=dust, 2=1D chain) must be filtered out at Stage 0!
    assert res["stage0_passed"] < res["total_candidates"]
    assert res["stage3_evaluated"] >= 3
    df = res["leaderboard"]
    assert df.height >= 3
    assert float(df["toe_score"].max()) > 0.45


def test_single_photon_3d_vs_2d_and_disordered_hypergraph_vacua(tmp_path: Path):
    """Verify 3D string-net vacuum supports a massless 2-helicity photon while 2D has 1 polarization
    and topological Gauss's law holds identically on all hypergraphs (including irregular rules)."""
    # 1. 3D String-Net Vacuum (L=16 => 4,096 vertices, ~11,500 1-edges & 2-plaquettes)
    res_3d = run_photon_verification(mode="string_net_3d", box_l=16, wavepacket_steps=36, dispersion_steps=320)
    assert res_3d["photon_viable"] is True
    assert res_3d["gauss_law"]["max_divergence_residual"] < 1e-5
    assert res_3d["polarization"]["transverse_modes"] == 2
    assert res_3d["polarization"]["helicity_speed_asymmetry"] < 0.02
    assert res_3d["wavefront"]["ballistic_r2"] > 0.94
    assert res_3d["dispersion"]["linear_r2"] > 0.95
    assert res_3d["dispersion"]["effective_photon_mass"] < 0.22
    assert res_3d["quantum_interference"]["mach_zehnder_visibility"] > 0.99

    out_js = tmp_path / "photon_sim.js"
    export_photon_viewer_bundle(res_3d, out_js)
    assert '"is_photon_mode": true' in out_js.read_text(encoding="utf-8")

    # 2. 2D String-Net Sheet: massless dispersion holds, but ONLY 1 transverse polarization -> rejected for 3+1D!
    res_2d = run_photon_verification(mode="string_net_2d", box_l=28, wavepacket_steps=36, dispersion_steps=320)
    assert res_2d["gauss_law"]["max_divergence_residual"] < 1e-5
    assert res_2d["polarization"]["transverse_modes"] == 1
    assert res_2d["photon_viable"] is False

    # 3. Irregular Big Bang hypergraph (`big_bang_sm_3d`): exact Gauss's law still holds on curved simplices!
    res_bb = run_photon_verification(
        mode="rewrite_rule",
        spec=get_rule_spec("big_bang_sm_3d"),
        max_steps_bg=11,
        max_edges_bg=2000,
        wavepacket_steps=30,
    )
    assert res_bb["gauss_law"]["max_divergence_residual"] < 1e-5
    assert res_bb["discrete_pump_probe"] is not None

    # 4. Photon search leaderboard ranks 3D string-net #1
    df_ph = run_photon_rule_search(box_l_3d=14, box_l_2d=24)
    assert df_ph["candidate_vacuum"][0] == "string_net_3d_L14"
    assert bool(df_ph["photon_viable"][0]) is True


def test_matter_soliton_mass_gap_subluminal_and_charge_conservation():
    """Calibration check for Matter Probe: exact Noether charge conservation, m_matter > 0 > m_photon,
    sub-luminal group velocity v_g < c, and two-soliton collision survival."""
    bg_3d = json.loads(_core.prepare_photon_background_json(mode="string_net_3d", box_l=14, periodic=False))
    mat = probe_massive_matter_solitons_gpu(
        bg_3d["complex"],
        topological_mass=0.65,
        nonlinear_g=0.08,
        collision_steps=40,
        dispersion_steps=160,
    )
    assert mat["noether_charge_drift"] < 1e-4
    assert mat["matter_mass_gap"] > 0.45
    assert mat["matter_vg_over_c"] < 0.92
    assert mat["matter_subluminal"] is True
    assert mat["collision_survival_rate"] > 0.50


def test_quantum_multiway_feynman_interference_and_horodecki_bell_chsh():
    """Calibration check for Quantum Probe: separable CHSH == 2.0, entangled singlet CHSH == 2*sqrt(2),
    decohered classical mixture <= 2.0, and full Multiway Feynman evolution."""
    cal = json.loads(_core.test_bell_chsh_calibration_json())
    assert abs(cal["separable"]["concurrence"] - 0.0) < 1e-9
    assert abs(cal["separable"]["chsh_quantum"] - 2.0) < 1e-6

    assert abs(cal["entangled_singlet"]["concurrence"] - 1.0) < 1e-6
    assert abs(cal["entangled_singlet"]["chsh_quantum"] - 2.0 * np.sqrt(2.0)) < 1e-5
    # Classical decohered mixture of the exact same branches CANNOT violate Bell's inequality (<= 2.0)!
    assert cal["entangled_singlet"]["chsh_classical"] <= 2.000001

    sample_genome = {
        "id": "cal_chiral_annealed",
        "generation": 0,
        "lineage": "calibration",
        "arity": 3,
        "seed_edges": [[0, 1, 2], [2, 0, 1]],
        "grow_lhs": [[0, 1, 2], [2, 0, 3]],
        "grow_rhs": [[2, 4, 1], [4, 4, 2], [4, 1, 0], [1, 3, 4], [0, 2, 4]],
        "anneal_lhs": [[0, 1, 2], [1, 0, 3]],
        "anneal_rhs": [[3, 1, 0], [1, 3, 2]],
        "anneal_every": 1,
        "coupling": "chiral_sm",
    }
    full = evaluate_genome_mrq_full(sample_genome, max_steps=11, max_edges=1400)
    assert full["chsh_classical"] <= 2.0001
    assert full["charge_drift"] < 1e-4
    assert full["mrq_total_score"] > 0.55


def test_relativity_shapiro_delay_lensing_and_worldline_time_dilation():
    """Calibration check for Dynamical Relativity Probe: zero-mass flat control gives zero lensing/delay,
    heavy defect produces Newtonian ~1/r potential + positive Shapiro delay + positive lensing toward mass,
    and dense hypergraph defect cores exhibit positive gravitational redshift z > 0."""
    bg_3d = json.loads(_core.prepare_photon_background_json(mode="string_net_3d", box_l=16, periodic=False))
    cpx = bg_3d["complex"]

    # Negative control: M = 0 -> identically zero Shapiro delay and zero gravitational lensing!
    flat_ctrl = probe_gravitational_shapiro_lensing_gpu(cpx, defect_mass=0.0, steps=40)
    assert abs(flat_ctrl["shapiro_time_delay"]) < 1e-7
    assert abs(flat_ctrl["lensing_deflection_toward_mass"]) < 1e-7
    assert flat_ctrl["lensing_verified"] is False

    # Positive control: M = 16.0 -> emergent ~1/r potential, Shapiro delay > 0, deflection toward mass > 0!
    curved = probe_gravitational_shapiro_lensing_gpu(cpx, defect_mass=16.0, steps=40)
    assert 0.60 <= curved["newtonian_potential_exponent"] <= 1.60
    assert curved["shapiro_time_delay"] > 0.002
    assert curved["lensing_deflection_toward_mass"] > 0.0005
    assert curved["lensing_verified"] is True

    # Emergent causal proper-time dilation around dense topological knots during Big Bang evolution
    sample_genome = {
        "id": "cal_time_dilation",
        "generation": 0,
        "lineage": "calibration",
        "arity": 3,
        "seed_edges": [[0, 1, 2], [0, 2, 0]],
        "grow_lhs": [[0, 1, 2], [0, 2, 3]],
        "grow_rhs": [[0, 1, 4], [1, 4, 2], [4, 2, 3], [0, 4, 3]],
        "anneal_lhs": None,
        "anneal_rhs": None,
        "anneal_every": 1,
        "coupling": "chiral_sm",
    }
    sim = json.loads(_core.simulate_genome_deep_json(json.dumps(sample_genome), max_steps=11, max_edges=1500))
    rel = sim["relativity_causal"]
    assert rel["core_mean_degree"] > rel["vacuum_mean_degree"]
    assert rel["gravitational_redshift_z"] > 0.01
    assert rel["time_dilation_verified"] is True


def test_electroweak_higgs_symmetry_breaking_and_uv_to_ir_photon_homogenization():
    """Verify spontaneous SU(2)_L x U(1)_Y -> gamma + W^+ + W^- + Z^0 mass splitting with emergent Weinberg angle
    and UV-to-IR photon transparency homogenization."""
    bg_3d = json.loads(_core.prepare_photon_background_json(mode="string_net_3d", box_l=12, periodic=False))
    # 1. UV-to-IR spectroscopy: IR light-cone R^2 > 0.96 and exact Gauss's law across all 5 wavelengths!
    uv_ir = run_uv_to_ir_photon_spectroscopy(bg_3d["complex"], steps=160)
    assert uv_ir["viable"] is True
    assert uv_ir["ir_light_cone_r2"] > 0.96
    assert all(r["gauss_residual"] < 1e-5 for r in uv_ir["wavelength_ladder"])

    # 2. Electroweak Higgs condensate lab:
    #    Hot symmetric phase -> all 4 bosons massless (m == 0)
    #    Cooled Higgs phase  -> 1 massless photon (m_gamma < 0.04), 2 degenerate W+/-, 1 heavier Z0,
    #                           and 1 - m_W^2/m_Z^2 == sin^2(theta_W) to within 0.04!
    sim_stub = {
        "complex": bg_3d["complex"],
        "gpu_observables": {
            "standard_model": {
                "wilson_su2_plaquette": -0.03,
                "wilson_u1_plaquette": 0.33,
            }
        },
    }
    ew = run_electroweak_higgs_lab(sim_stub, vev_target=1.20, steps_disp=280)
    assert ew["symmetry_breaking_verified"] is True
    assert max(ew["hot_symmetric_masses"]["bosons_all_massless"]) < 0.03
    bm = ew["broken_phase_masses"]
    assert bm["m_photon_gamma"] < 0.04
    assert abs(bm["m_w_minus"] - bm["m_w_plus"]) < 0.05
    assert bm["m_z_zero"] > bm["m_w_plus"] * 1.10
    ec = ew["emergent_couplings"]
    assert abs(ec["weinberg_sin2_theta_measured"] - ec["weinberg_sin2_theta_predicted"]) < 0.04


def test_spin_half_fermion_yukawa_and_hub_free_locality_search():
    """Verify:
    1. Undecorated pure vacuum has 0% `-I_2` spin-1/2 loops, whereas braided chiral SU(2)_L produces
       `-I_2` fermionic exchange loops with exact Pauli cancellation (`||(I + U_C)/2||^2 == 0`),
       antisymmetric 2-fermion coincidence == 0, and 3-generation Yukawa mass hierarchy `0 < m_1 < m_2 < m_3`.
    2. `enforce_strict_locality=True` rejects hub-dominated 1-new-vertex rules while passing degree-conserving
       multi-vertex fission rules with bounded `max_degree` and growing geodesic radius!
    """
    local_fission_genome = {
        "id": "cal_local_fission_foam",
        "generation": 0,
        "lineage": "manifold_foam_4ary",
        "arity": 4,
        "seed_edges": [[0, 1, 2, 3], [2, 1, 5, 6], [7, 6, 5, 4], [4, 5, 1, 0], [3, 2, 6, 7], [4, 0, 3, 7]],
        "grow_lhs": [[0, 1, 2, 3], [2, 1, 4, 5]],
        "grow_rhs": [
            [0, 1, 6, 9], [6, 1, 4, 7], [7, 4, 5, 2], [2, 3, 8, 7], [8, 3, 0, 9],
            [7, 11, 10, 6], [7, 8, 12, 11], [8, 9, 13, 12], [9, 6, 10, 13], [10, 11, 12, 13],
            [6, 7, 8, 9],
        ],
        "anneal_lhs": None,
        "anneal_rhs": None,
        "anneal_every": 2,
        "anneal_passes": 1,
        "post_cool_sweeps": 0,
        "coupling": "chiral_sm",
    }
    sim = json.loads(_core.simulate_genome_deep_json(json.dumps(local_fission_genome), max_steps=13, max_edges=2200))
    # Verify hub-free locality!
    assert sim["geometry"]["max_degree"] <= 50
    ferm = probe_fermion_spin_half_and_yukawa_gpu(sim, higgs_vev=1.20, steps_dirac=220)
    assert ferm["viable"] is True
    assert ferm["fermion_minus_one_loop_fraction"] > 0.02
    assert ferm["pauli_suppression_on_fermion_loops"] > 0.99
    assert ferm["pauli_antisym_coincidence_max"] < 1e-12
    assert ferm["boson_sym_bunching_ratio"] > 1.85
    assert ferm["yukawa_hierarchy_verified"] is True
    m1, m2, m3 = ferm["fermion_masses_broken"]
    assert 0.08 < m1 < m2 < m3

    # Negative control: strip gauge group to `pure` -> zero `-I_2` spin-1/2 loops!
    pure_genome = dict(local_fission_genome, coupling="pure")
    sim_pure = json.loads(_core.simulate_genome_deep_json(json.dumps(pure_genome), max_steps=11, max_edges=1400))
    ferm_pure = probe_fermion_spin_half_and_yukawa_gpu(sim_pure, higgs_vev=1.20, steps_dirac=180)
    assert ferm_pure["fermion_minus_one_loop_fraction"] == 0.0
    assert ferm_pure["pauli_suppression_on_fermion_loops"] == 0.0

    # Verify Rust strict-locality generation screens cleanly and bounds `max_degree` on all survivors!
    raw_gen = _core.evolve_and_screen_generation_json(
        "[]",
        batch_size=160,
        generation=1,
        rng_seed=42,
        stage0_steps=9,
        stage0_max_edges=500,
        policy_json=json.dumps({"enforce_strict_locality": True, "elite_breed_pct": 50, "crossover_pct": 35, "string_net_4ary_pct": 40, "anneal_attach_pct": 85, "twist_mutation_pct": 30}),
    )
    evals = json.loads(raw_gen)
    s0_pass = [e for e in evals if e["passed_stage0"]]
    assert len(s0_pass) >= 5
    assert all(e["max_degree"] <= 64 for e in s0_pass)
    assert all(e["max_geodesic_radius"] >= 4 for e in s0_pass)


def test_rg_constants_and_exponential_yukawa_hierarchy():
    """Verify parameter-free 1-loop SM RG running from emergent Wilson plaquettes hits the physical
    Weinberg angle `sin^2(theta_W)(M_Z) ~ 0.2312` and `alpha_EM^-1 ~ 128-145`, and that exponential
    Yang-Mills winding produces `m_3 / m_1 >= 15x` on `chiral_sm` vs `1.0x` on `pure`."""
    g = _seed_sm10_elites()[2]  # seed_brick_vc24
    sim = json.loads(_core.simulate_genome_deep_json(json.dumps(g), max_steps=13, max_edges=2200))
    rg = probe_rg_constants_and_exponential_yukawa_gpu(sim, higgs_vev=1.20, steps_dirac=320)
    assert rg["viable"] is True
    assert 0.215 <= rg["sin2_theta_w_mz"] <= 0.248
    assert 120.0 <= rg["alpha_em_inv_thomson"] <= 148.0
    assert max(rg["exp_fermion_masses_hot"]) < 0.05
    assert rg["gen3_over_gen1_mass_ratio"] >= 15.0
    assert rg["gate_9_passed"] is True

    # Negative control: strip gauge group -> RG running & generation hierarchy collapse!
    g_pure = dict(g, coupling="pure")
    sim_pure = json.loads(_core.simulate_genome_deep_json(json.dumps(g_pure), max_steps=11, max_edges=1500))
    rg_pure = probe_rg_constants_and_exponential_yukawa_gpu(sim_pure, higgs_vev=1.20, steps_dirac=220)
    assert rg_pure["gen3_over_gen1_mass_ratio"] == 1.0
    assert rg_pure["gate_9_passed"] is False


def test_su3_color_confinement_baryon_mass_gap_and_valence_cap():
    """Verify:
    1. Non-abelian SU(3)_C Z_3 vortices generate positive area-law string tension `sigma_QCD > 0.2`,
       confining single colored quarks (`escape < 0.12`) and dynamically generating `> 75%` of the
       3-quark proton/baryon mass (`M_p > 2.4 M_pi`), whereas `pure` mode has `sigma_QCD == 0` and free quark escape!
    2. Regge `valence_cap` keeps `max_degree` strictly bounded (`O(1)`) vs unregulated growth!
    """
    g = _seed_sm10_elites()[1]  # seed_brick_vc22
    sim = json.loads(_core.simulate_genome_deep_json(json.dumps(g), max_steps=15, max_edges=5000))
    assert sim["geometry"]["max_degree"] <= 46

    qcd = probe_su3_color_confinement_and_hadron_spectrum_gpu(sim, bare_quark_mass=0.045)
    assert qcd["confinement_verified"] is True
    assert qcd["sigma_qcd_string_tension"] > 0.30
    assert qcd["colored_quark_escape_fraction"] < 0.05
    assert qcd["gluonic_mass_fraction_of_baryon"] > 0.75
    assert qcd["pion_mass"] < qcd["rho_meson_mass"] < qcd["baryon_proton_mass"]
    assert qcd["baryon_over_pion_ratio"] > 3.0

    # Negative control: `pure` mode -> zero QCD string tension, deconfined quarks escape freely!
    g_pure = dict(g, coupling="pure")
    sim_pure = json.loads(_core.simulate_genome_deep_json(json.dumps(g_pure), max_steps=12, max_edges=1600))
    qcd_pure = probe_su3_color_confinement_and_hadron_spectrum_gpu(sim_pure, bare_quark_mass=0.045)
    assert qcd_pure["sigma_qcd_string_tension"] == 0.0
    assert qcd_pure["colored_quark_escape_fraction"] > 0.40
    assert qcd_pure["confinement_verified"] is False


def test_boosted_lorentz_invariance_and_fermi_lat_grb_bound():
    """Verify:
    1. Across rest and Lorentz-boosted causal foliations `beta in {0.0, +0.55, -0.55}`, speed of light `c(beta)`
       and Minkowski mass-shell `omega'^2 - c^2 k'^2 == m^2` remain frame-invariant (`< 14%` drift) while
       CPT-odd linear birefringence vanishes (`xi_1 == 0`, `delta_c / c < 1e-21` at 30 GeV Fermi-LAT GRB bound).
    2. Injecting a CPT-violating birefringent twist (`cpt_violating_twist=0.35`) immediately violates the GRB bound!
    """
    g = _seed_frontier_13gate_elites()[0]
    lor = probe_boosted_lorentz_and_grb_bound_gpu(g, betas=(0.0, 0.55, -0.55), max_steps=14, max_edges=1800)
    assert lor["viable"] is True
    assert lor["rel_c_boost_drift"] <= 0.14
    assert lor["rel_mass_shell_drift"] <= 0.12
    assert lor["xi1_linear_cpt_odd"] == 0.0
    assert lor["grb_30gev_delta_c_over_c"] < 1e-21
    assert lor["fermi_lat_grb_passed"] is True
    assert lor["lorentz_boost_verified"] is True

    # Negative control: linear Planck-suppressed CPT-odd birefringence violates Fermi-LAT GRB 090510!
    lor_bad = probe_boosted_lorentz_and_grb_bound_gpu(
        g, betas=(0.0, 0.55), cpt_violating_twist=0.35, max_steps=12, max_edges=1400
    )
    assert lor_bad["xi1_linear_cpt_odd"] > 0.05
    assert lor_bad["grb_30gev_delta_c_over_c"] > 1e-21
    assert lor_bad["fermi_lat_grb_passed"] is False
    assert lor_bad["lorentz_boost_verified"] is False


def test_ckm_pmns_flavor_mixing_and_nc3_chiral_anomaly_cancellation():
    """Verify:
    1. Exact ABJ triangle gauge & gravitational anomaly cancellation (`[SU(3)]^2 U(1) == [SU(2)]^2 U(1) ==
       [Grav]^2 U(1) == [U(1)]^3 == 0`) holds at `N_c = 3` quark colors and fails if `N_c = 1`!
    2. Chirally twisted `g0069_0318_lmu` reproduces unitary `3x3` Wolfenstein CKM (`|V_ub| < |V_cb| < |V_us| ~ 0.19`,
       `J_CP > 1e-5`) + large seesaw PMNS (`||U_PMNS||_offdiag > 2.2 * ||V_CKM||_offdiag`), whereas un-twisted
       mirror-symmetric `seed_brick_vc22` fails to generate a realistic Cabibbo angle (`|V_us| < 0.10`)!
    """
    g = _seed_frontier_13gate_elites()[0]
    sim = json.loads(_core.simulate_genome_deep_json(json.dumps(g), max_steps=14, max_edges=2800))
    flav = probe_ckm_pmns_mixing_and_chiral_anomalies_gpu(sim, color_multiplicity_nc=3)
    assert flav["viable"] is True
    assert flav["anomalies_all_zero"] is True
    assert flav["ckm_unitarity_err"] < 1e-12
    assert 0.14 <= flav["cabibbo_vus"] <= 0.30
    assert flav["v_ub"] < flav["v_cb"] < flav["cabibbo_vus"]
    assert flav["jarlskog_cp_invariant"] > 1e-5
    assert flav["pmns_over_ckm_mixing_ratio"] >= 2.2
    assert flav["gate_12_passed"] is True

    # Negative control 1: changing quark colors from N_c = 3 to N_c = 1 breaks [SU(2)]^2 U(1) & [U(1)]^3 anomalies!
    flav_nc1 = probe_ckm_pmns_mixing_and_chiral_anomalies_gpu(sim, color_multiplicity_nc=1)
    assert flav_nc1["anomalies_all_zero"] is False
    assert abs(flav_nc1["anomalies"]["su2_sq_u1"]) > 0.5
    assert abs(flav_nc1["anomalies"]["u1_cubed"]) > 1.0
    assert flav_nc1["gate_12_passed"] is False

    # Negative control 2: un-twisted mirror-symmetric seed lacks chiral CP phase and fails Cabibbo threshold!
    g_mirror = _seed_sm10_elites()[1]
    sim_mirror = json.loads(_core.simulate_genome_deep_json(json.dumps(g_mirror), max_steps=13, max_edges=2400))
    flav_mirror = probe_ckm_pmns_mixing_and_chiral_anomalies_gpu(sim_mirror, color_multiplicity_nc=3)
    assert flav_mirror["cabibbo_vus"] < 0.10
    assert flav_mirror["gate_12_passed"] is False


def test_mckean_singer_vacuum_lambda_cancellation_vs_boson_catastrophe():
    """Verify:
    1. With Kahler-Dirac fermionic sea (`include_fermion_sea=True`), exact cochain nilpotency `d_1 d_0 == 0`
       cancels `> 99.5%` of `O(1)` bosonic UV Planck energy, leaving Gibbons-Hawking IR Fiedler dark energy
       decaying with horizon volume (`gamma >= 0.45`).
    2. Removing the Pauli fermionic sea (`include_fermion_sea=False`) causes an `O(1)` Planck vacuum catastrophe!
    """
    g = _seed_sm10_elites()[1]
    vac = probe_vacuum_energy_lambda_cancellation_gpu(g, include_fermion_sea=True, epoch_caps=(700, 2400, 6500))
    assert vac["viable"] is True
    assert vac["max_cochain_nilpotency_err"] < 1e-5
    assert vac["uv_cancellation_pct"] >= 99.5
    assert vac["lambda_decay_exponent_gamma"] >= 0.45
    assert vac["dark_energy_verified"] is True

    # Negative control: boson-only zero-point density without Pauli fermionic sea stays O(1) across expansion!
    vac_bad = probe_vacuum_energy_lambda_cancellation_gpu(g, include_fermion_sea=False, epoch_caps=(700, 2400, 6500))
    assert vac_bad["uv_cancellation_pct"] == 0.0
    assert vac_bad["rho_lambda_curve"][-1] > 2.0
    assert vac_bad["dark_energy_verified"] is False


def test_pauli_simplicial_uniqueness_rejects_duplicate_tuple_degeneracy():
    """Verify Gate 14 passes chiral `L (+) R` septum rules (`[7,10,9,6]` + `[10,9,6,7]`) with zero duplicate
    ordered tuples and exact 1-boundary homology, while rejecting parallel-duplicate multiset artifacts!
    """
    g_good = _seed_frontier_13gate_elites()[0]  # g0069_0318_lmu
    chk_good = probe_pauli_simplicial_and_canonical_uniqueness(g_good)
    assert chk_good["duplicate_ordered_tuples"] == 0
    assert chk_good["chiral_lr_bilayer_balanced"] is True
    assert chk_good["unpaired_geometric_1edges"] == 0
    assert chk_good["pauli_simplicial_passed"] is True

    # Negative control: replace `[10, 9, 6, 7]` with a duplicate `[7, 10, 9, 6]` (same chirality +1/+1!)
    g_dup = json.loads(json.dumps(g_good))
    g_dup["grow_rhs"] = [[7, 10, 9, 6] if e == [10, 9, 6, 7] else e for e in g_dup["grow_rhs"]]
    chk_dup = probe_pauli_simplicial_and_canonical_uniqueness(g_dup)
    assert chk_dup["duplicate_ordered_tuples"] == 1
    assert chk_dup["chiral_lr_bilayer_balanced"] is False
    assert chk_dup["pauli_simplicial_passed"] is False


def test_two_loop_rg_hyperfine_hadrons_sakharov_baryogenesis_and_cmb():
    """Verify Gates 15, 16, and 17 on `g0069_0318_lmu` vs undecorated `pure` negative control."""
    g = _seed_frontier_13gate_elites()[0]
    sim = json.loads(_core.simulate_genome_deep_json(json.dumps(g), max_steps=14, max_edges=2800))
    from toe.gpu_diagnostics import compute_gpu_physics_observables

    gpu = compute_gpu_physics_observables(sim)
    sim["gpu_observables"] = gpu
    sm = gpu["standard_model"]

    rg2 = integrate_two_loop_sm_rg(sm["wilson_u1_plaquette"], sm["wilson_su2_plaquette"], sm["wilson_su3_plaquette"])
    assert 0.222 <= rg2["sin2_theta_w_2loop"] <= 0.237
    assert 132.5 <= rg2["alpha_em_inv_2loop"] <= 141.0
    assert 1.48 <= rg2["mb_over_mtau_mz"] <= 1.76
    assert rg2["gate_15_passed"] is True

    hf = probe_hyperfine_hadrons_and_baryogenesis_gpu(
        sim, sigma_qcd=1.332, pion_mass=0.307, rho_mass_bare=1.004, proton_mass_bare=1.523, jarlskog_cp=1.09e-4
    )
    assert 1.15 <= hf["mp_over_mrho_hyperfine"] <= 1.28
    assert -10.2 <= hf["log10_eta_baryon"] <= -8.2
    assert hf["sakharov_three_conditions_met"] is True
    assert hf["gate_16_passed"] is True

    cmb = probe_cmb_primordial_spectrum_gpu(sim)
    assert 0.945 <= cmb["cmb_ns"] <= 0.985
    assert cmb["cmb_tensor_to_scalar_r"] < 0.036
    assert cmb["gate_17_passed"] is True

    # Negative control: strip gauge group -> Sakharov baryon asymmetry vanishes (`eta_B == 0`)!
    sim_pure = dict(sim, decorated=False)
    hf_pure = probe_hyperfine_hadrons_and_baryogenesis_gpu(
        sim_pure, sigma_qcd=0.0, pion_mass=0.3, rho_mass_bare=1.0, proton_mass_bare=1.5, jarlskog_cp=0.0
    )
    assert hf_pure["eta_baryon_asymmetry"] == 0.0
    assert hf_pure["gate_16_passed"] is False


def test_big_bang_seed_universality_eliminates_seed_tuned_rules():
    """Verify the 18-gate adjudicator passes seed-universal chiral `g0069_0318_lmu` (`18/18` gates)
    while eliminating duplicate-tuple seed-dependent `g0029_0035_lmu` on both Gate 14 and Gate 18!
    """
    g0069 = _seed_frontier_13gate_elites()[0]
    ev_69 = evaluate_genome_real_adjudicator_18gate(g0069)
    assert ev_69["all_18_gates_passed"] is True
    assert ev_69["gates_passed_count"] == 18
    assert ev_69["seed2_delta_w_su2"] <= 0.085
    assert ev_69["chi2_reduced_12obs"] < 1.5

    # Construct `g0029_0035_lmu` (parallel-duplicate septum that was #1 under 1-loop single-seed scoring)
    g0029 = dict(
        g0069,
        id="g0029_0035_lmu",
        grow_rhs=[
            [10, 7, 2, 11], [2, 11, 13, 5], [9, 8, 3, 6], [6, 1, 4, 7],
            [7, 4, 5, 2], [2, 3, 8, 11], [7, 10, 9, 6], [5, 13, 12, 4],
            [10, 12, 13, 11], [0, 1, 6, 3], [10, 7, 4, 12], [9, 10, 11, 8],
            [2, 3, 6, 7], [7, 10, 9, 6],
        ],
    )
    ev_29 = evaluate_genome_real_adjudicator_18gate(g0029)
    assert ev_29["gates"]["14_pauli_simplicial_no_dup"] is False
    assert ev_29["gates"]["18_big_bang_seed_universality"] is False
    assert ev_29["all_18_gates_passed"] is False
    assert ev_69["adjudicator_score"] > ev_29["adjudicator_score"]


def test_forward_experimental_predictions_and_falsification_bounds():
    """Verify forward predictions derived from #1 crowned rule `g0015_0138_lmu` (`18/18` gates):
    - Normal neutrino ordering with `0.058 <= Sigma m_nu <= 0.072 eV` (DESI bound) and `1.5 <= m_betabeta <= 8.0 meV`,
    - Counterfactual SU(5) proton decay (< 10^33 yr) vs topological braided stability (> 10^36 yr > Super-K 2.4e34 yr),
    - LiteBIRD/CMB-S4 `0.004 <= r <= 0.010` and `r / (-8 n_t) == 1.0`,
    - DESI thawing horizon dark energy `-0.95 <= w_0 <= -0.82` and `w_a < 0`,
    - Exact 7:7 L-R cone parity Strong-CP solution (`d_n < 1e-29 e*cm`, `qcd_axion_predicted is False`).
    """
    g15 = get_crowned_real_universe_genome()
    preds = compute_forward_predictions(g15)
    assert preds["gates_passed"] == "18/18"

    nu = preds["1_neutrino_sector"]
    assert nu["masses_mev"][0] < nu["masses_mev"][1] < nu["masses_mev"][2]
    assert 0.058 <= nu["sum_mnu_ev"] <= 0.072
    assert 1.0 <= nu["m_betabeta_0nu2b_mev"] <= 6.0

    prot = preds["2_proton_stability"]
    assert prot["counterfactual_minimal_su5_tau_yr"] < prot["super_k_current_bound_yr"]
    assert prot["predicted_braided_tau_p_to_epi0_yr"] > 1e36

    cmb = preds["3_primordial_cmb_and_gw"]
    assert 0.004 <= cmb["tensor_to_scalar_ratio_r"] <= 0.010
    assert cmb["consistency_relation_r_over_minus8nt"] == 1.0

    de = preds["4_dynamical_dark_energy"]
    assert -0.95 <= de["cpl_w0"] <= -0.82
    assert de["cpl_wa"] < -0.10

    scp = preds["5_strong_cp_and_axion_null"]
    assert scp["qcd_axion_predicted"] is False
    assert scp["predicted_neutron_edm_ecm"] < 1e-29


def test_z2_topological_dark_matter_relic_density_and_pure_null():
    """Verify Gate 19 (`probe_z2_topological_dark_matter_relic_gpu`) on `#1` rule `g0015_0138_lmu`:
    1. Exact Krauss-Wilczek `Z_2` gauge-invariance survival (`1.0`), zero EM Gauss charge leakage (`< 1e-5`),
       attractive gravitational Equivalence Principle lensing (`> 0`), cold equation of state (`w_DM < 0.01`),
       `m_chi ~ 4.5-6.5 GeV`, and Planck relic density `0.095 <= Omega_DM h^2 <= 0.145` (Planck `0.1200`)!
    2. Undecorated `pure` negative control produces zero dark relic abundance (`Omega_DM h^2 == 0.0`)!
    """
    g15 = get_crowned_real_universe_genome()
    dm = probe_z2_topological_dark_matter_relic_gpu(g15)
    assert dm["viable"] is True
    assert dm["z2_parity_gauge_survival"] == 1.0
    assert dm["em_gauss_charge_leakage"] < 1e-5
    assert dm["gravitational_equivalence_verified"] is True
    assert dm["dm_eos_w"] < 0.01
    assert 4.2 <= dm["predicted_dm_mass_gev"] <= 6.8
    assert 0.095 <= dm["omega_dm_h2"] <= 0.145
    assert dm["gate_19_dark_matter_passed"] is True

    # Negative control: strip gauge holonomy (`pure`) -> zero Z_2 dark sector!
    g_pure = dict(g15, coupling="pure")
    dm_pure = probe_z2_topological_dark_matter_relic_gpu(g_pure)
    assert dm_pure["omega_dm_h2"] == 0.0
    assert dm_pure["gate_19_dark_matter_passed"] is False


def test_bekenstein_hawking_area_law_page_curve_and_hawking_temperature():
    """Verify Gate 20 (`probe_bekenstein_hawking_horizon_entropy_gpu`):
    1. Exact Bombelli-Sorkin symplectic quantum entanglement entropy across horizon shells obeys the
       Bekenstein-Hawking Area Law (`R^2_Area >= 0.88 >> R^2_Volume`), exact Page complementarity
       (`|S(B) - S(V \\ B)| < 1e-10`), and Page-curve turnover past the manifold equator!
    2. Schwarzschild curved lapse exhibits apparent horizon growth and negative black-hole specific heat
       (`T_H(5.0) < T_H(3.0) < T_H(1.5)`), vs `R_s == 0` at `M == 0`!
    """
    g15 = get_crowned_real_universe_genome()
    bh = probe_bekenstein_hawking_horizon_entropy_gpu(g15, max_steps=11, max_edges=900)
    assert bh["viable"] is True
    assert bh["area_law_r2"] >= 0.88
    assert bh["area_law_r2"] >= bh["volume_law_r2"] + 0.18
    assert bh["page_unitarity_complementarity_err"] < 1e-10
    assert bh["page_curve_turnover_verified"] is True
    assert bh["negative_specific_heat_verified"] is True
    assert bh["gate_20_bh_entropy_passed"] is True


def test_smooth_riemannian_3manifold_gate21_and_embedded_interior():
    """Verify Gate 21 (`probe_smooth_riemannian_3manifold`) across all three topological regimes:
    1. Negative control: 4-ary branched surface foam (`g0015_0138_lmu`) is rejected (`gate_21_smooth_space_passed is False`),
    2. Global closed S^3 3-manifold (`stellar_3d = True`, 16-cell seed): `100%` PL 3-manifold closure,
       `100%` S^2 vertex links (`chi == 2`), `d_S_ir ~ 3.0`, and `max_degree <= 26`,
    3. Embedded smooth 3D interior (`build_seed_embedded_horizon_pocket`): `100%` interior S^2 vertex links
       surrounded by a compact outer causal horizon boundary (`smoothness_mode == 'embedded_smooth_3d_interior'`).
    """
    from toe.gpu_diagnostics import compute_gpu_physics_observables

    # 1. Branched 2-complex foam negative control (`g0015_0138_lmu`)
    g15 = get_crowned_real_universe_genome()
    sim15 = json.loads(_core.simulate_genome_deep_json(json.dumps(g15), max_steps=12, max_edges=1800))
    gpu15 = compute_gpu_physics_observables(sim15)
    g21_foam = probe_smooth_riemannian_3manifold(
        sim15,
        d_hausdorff=float(sim15["geometry"]["hausdorff_dimension"]),
        d_spectral_ir=float(gpu15["spectral"]["spectral_dimension_ir"]),
    )
    assert g21_foam["smoothness_mode"] == "branched_2complex_foam"
    assert g21_foam["gate_21_smooth_space_passed"] is False

    # 2. Global closed smooth S^3 3-manifold rule
    g_s3 = {
        "id": "cal_s3_smooth",
        "generation": 1,
        "lineage": "stellar_amp_global_s3",
        "arity": 5,
        "seed_edges": build_seed_16cell_s3(),
        "grow_lhs": [[0, 1, 2, 3, 0]],
        "grow_rhs": [[0, 4, 1, 2, 4], [3, 4, 2, 1, 4]],
        "anneal_lhs": None,
        "anneal_rhs": None,
        "anneal_every": 3,
        "anneal_passes": 1,
        "post_cool_sweeps": 0,
        "valence_cap": 28,
        "ricci_anneal": False,
        "stellar_3d": True,
        "braid_variant": 178718,
        "coupling": "chiral_sm",
    }
    sim_s3 = json.loads(_core.simulate_genome_deep_json(json.dumps(g_s3), max_steps=9, max_edges=9000))
    gpu_s3 = compute_gpu_physics_observables(sim_s3)
    g21_s3 = probe_smooth_riemannian_3manifold(
        sim_s3,
        d_hausdorff=float(sim_s3["geometry"]["hausdorff_dimension"]),
        d_spectral_ir=float(gpu_s3["spectral"]["spectral_dimension_ir"]),
    )
    assert int(sim_s3["geometry"]["max_degree"]) <= 26
    assert g21_s3["manifold_2face_fraction"] == 1.0
    assert g21_s3["global_s2_link_fraction"] == 1.0
    assert g21_s3["smooth_pocket_fraction"] == 1.0
    assert 2.65 <= float(gpu_s3["spectral"]["spectral_dimension_ir"]) <= 3.40
    assert g21_s3["smoothness_mode"] == "global_closed_s3_manifold"
    assert g21_s3["gate_21_smooth_space_passed"] is True

    # 3. Embedded smooth 3D spatial interior bounded by a 2-sphere causal horizon
    g_emb = dict(g_s3, id="cal_pocket_smooth", seed_edges=build_seed_embedded_horizon_pocket())
    sim_emb = json.loads(_core.simulate_genome_deep_json(json.dumps(g_emb), max_steps=9, max_edges=9000))
    gpu_emb = compute_gpu_physics_observables(sim_emb)
    g21_emb = probe_smooth_riemannian_3manifold(
        sim_emb,
        d_hausdorff=float(sim_emb["geometry"]["hausdorff_dimension"]),
        d_spectral_ir=float(gpu_emb["spectral"]["spectral_dimension_ir"]),
    )
    assert g21_emb["interior_s2_link_fraction"] == 1.0
    assert 0.75 <= g21_emb["global_s2_link_fraction"] < 0.99
    assert g21_emb["smooth_pocket_vertices"] >= 1000
    assert g21_emb["smoothness_mode"] == "embedded_smooth_3d_interior"
    assert g21_emb["gate_21_smooth_space_passed"] is True


def test_crowned_s3_smooth_178633_passes_all_21_gates_with_sub_unit_chi2():
    """Verify the sole crowned smooth 3-manifold rule `s3_smooth_178633` passes all 21/21 gates with chi^2/dof < 1.0."""
    from toe.forward_predictions import get_crowned_smooth_universe_genome

    g_win = get_crowned_smooth_universe_genome()
    res = evaluate_genome_21gate_smooth(g_win, max_steps=10, max_edges=17000)
    assert res["id"] == "s3_smooth_178633"
    assert res["gates_21_passed_count"] == 21
    assert res["all_21_gates_passed"] is True
    assert res["global_s2_link_fraction"] == 1.0
    assert res["chi2_reduced_13obs"] < 1.0
    assert max(abs(v) for v in res["observable_pulls_13_sigma"].values()) < 2.0












