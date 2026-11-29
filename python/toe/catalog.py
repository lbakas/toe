"""Curated catalog of hypergraph rewrite rules for Big Bang, Gravity, and Standard Model tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class UniverseSpec:
    name: str
    description: str
    lhs: List[List[int]]
    rhs: List[List[int]]
    seed_edges: List[List[int]]
    coupling: str  # 'pure', 'ym', or 'chiral_sm'
    recommended_steps: int = 10
    recommended_max_edges: int = 6000

    def to_funnel_candidate_dict(self) -> dict:
        coupling_enum = {
            "pure": "PureTopological",
            "ym": "ConservativeYangMills",
            "chiral_sm": "ChiralElectroweakStrong",
        }[self.coupling]
        return {
            "rule": {
                "name": self.name,
                "lhs": self.lhs,
                "rhs": self.rhs,
                "coupling": coupling_enum,
                "num_lhs_vars": max((max(e) for e in self.lhs), default=-1) + 1,
                "num_total_vars": max(
                    max((max(e) for e in self.lhs), default=-1),
                    max((max(e) for e in self.rhs), default=-1),
                )
                + 1,
            },
            "seed_edges": self.seed_edges,
            "decorated": self.coupling != "pure",
        }


RULE_CATALOG: Dict[str, UniverseSpec] = {
    "big_bang_sm_3d": UniverseSpec(
        name="big_bang_sm_3d",
        description=(
            "Chiral Einstein-Yang-Mills simplicial cosmology: boots from a minimal 2-edge Big Bang "
            "seed into a connected ~3D spatial hypergraph with 100% causal horizon overlap, 4D Benincasa-Dowker "
            "action, non-abelian U(1)xSU(2)_LxSU(3)_C Wilson loops, and chiral left-handed SU(2)_L coupling."
        ),
        lhs=[[0, 1, 2], [0, 2, 3]],
        rhs=[[0, 1, 4], [1, 4, 2], [4, 2, 3], [0, 4, 3]],
        seed_edges=[
            [0, 1, 2],
            [0, 2, 0],
        ],
        coupling="chiral_sm",
        recommended_steps=12,
        recommended_max_edges=6000,
    ),
    "gorard_pure_gravity": UniverseSpec(
        name="gorard_pure_gravity",
        description=(
            "Pure unlabeled Wolfram/Gorard topological rule (coupling='pure'): tests emergent ~3D spatial "
            "dimension, foliation covariance, Benincasa-Dowker action, and emergent WL automorphism "
            "symmetry orbits with zero algebraic edge labels."
        ),
        lhs=[[0, 1, 2], [0, 2, 3]],
        rhs=[[0, 1, 4], [1, 4, 2], [4, 2, 3], [0, 4, 3]],
        seed_edges=[
            [0, 1, 2],
            [0, 2, 0],
        ],
        coupling="pure",
        recommended_steps=12,
        recommended_max_edges=6000,
    ),
    "inflation_baryogenesis": UniverseSpec(
        name="inflation_baryogenesis",
        description=(
            "Rapid inflationary baryogenesis rule: expands from a single self-loop Big Bang hyperedge [[0,0,0]] "
            "with exact multiway confluence (1.0), conservative U(1)xSU(2)xSU(3) Yang-Mills flux braiding, "
            "and localized high-clustering topological defects."
        ),
        lhs=[[0, 1, 2]],
        rhs=[[1, 2, 3], [2, 0, 3], [0, 1, 3]],
        seed_edges=[[0, 0, 0]],
        coupling="ym",
        recommended_steps=8,
        recommended_max_edges=6561,
    ),
    "chiral_cone_electroweak": UniverseSpec(
        name="chiral_cone_electroweak",
        description=(
            "Parity-violating oriented causal-cone rule: introduces asymmetric tuple inversions along "
            "rewritten simplices from a minimal 2-edge Big Bang seed to break mirror parity while "
            "activating SU(2)_L transitions selectively on left-handed cones."
        ),
        lhs=[[0, 1, 2], [2, 0, 3]],
        rhs=[[0, 4, 1], [1, 2, 4], [4, 2, 0], [2, 4, 3]],
        seed_edges=[
            [0, 1, 2],
            [2, 0, 1],
        ],
        coupling="chiral_sm",
        recommended_steps=11,
        recommended_max_edges=6000,
    ),
}


def get_rule_spec(name: str) -> UniverseSpec:
    if name not in RULE_CATALOG:
        valid = ", ".join(sorted(RULE_CATALOG))
        raise KeyError(f"Unknown rule '{name}'. Available catalog rules: {valid}")
    return RULE_CATALOG[name]
