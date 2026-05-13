"""Construction du PL et résolution avec HiGHS (scipy.optimize.linprog)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

import numpy as np
from scipy.optimize import linprog

Sense = Literal["<=", ">=", "="]


@dataclass
class Constraint:
    coeffs: List[float]
    rhs: float
    sense: Sense


@dataclass
class SolveResult:
    success: bool
    status: int
    message: str
    optimal_value: Optional[float]
    x: Optional[np.ndarray]
    conclusion_fr: str


def _build_matrices(
    n_vars: int, constraints: List[Constraint]
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    a_ub_rows: List[List[float]] = []
    b_ub_vals: List[float] = []
    a_eq_rows: List[List[float]] = []
    b_eq_vals: List[float] = []

    for c in constraints:
        if len(c.coeffs) != n_vars:
            raise ValueError("Nombre de coefficients incohérent avec le nombre de variables.")
        row = [float(v) for v in c.coeffs]
        rhs = float(c.rhs)
        if c.sense == "<=":
            a_ub_rows.append(row)
            b_ub_vals.append(rhs)
        elif c.sense == ">=":
            a_ub_rows.append([-v for v in row])
            b_ub_vals.append(-rhs)
        elif c.sense == "=":
            a_eq_rows.append(row)
            b_eq_vals.append(rhs)
        else:
            raise ValueError(f"Sens de contrainte non supporté: {c.sense}")

    a_ub = np.array(a_ub_rows, dtype=float) if a_ub_rows else None
    b_ub = np.array(b_ub_vals, dtype=float) if b_ub_vals else None
    a_eq = np.array(a_eq_rows, dtype=float) if a_eq_rows else None
    b_eq = np.array(b_eq_vals, dtype=float) if b_eq_vals else None
    return a_ub, b_ub, a_eq, b_eq


def solve_linear_program(
    n_vars: int,
    constraints: List[Constraint],
    objective_coeffs: List[float],
    maximize: bool,
    non_negative: bool = True,
) -> SolveResult:
    if len(objective_coeffs) != n_vars:
        raise ValueError("La fonction objectif doit avoir un coefficient par variable.")

    c = np.array([float(v) for v in objective_coeffs], dtype=float)
    if maximize:
        c = -c

    a_ub, b_ub, a_eq, b_eq = _build_matrices(n_vars, constraints)
    bounds = [(0.0, None)] * n_vars if non_negative else [(None, None)] * n_vars

    res = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    optimal: Optional[float] = None
    if res.success and res.x is not None:
        optimal = float(-res.fun) if maximize else float(res.fun)

    conclusion = _conclusion_fr(res.status, res.success, optimal, res.x, n_vars, maximize)
    return SolveResult(
        success=bool(res.success),
        status=int(res.status),
        message=str(res.message),
        optimal_value=optimal,
        x=res.x,
        conclusion_fr=conclusion,
    )


def _conclusion_fr(
    status: int,
    success: bool,
    optimal_value: Optional[float],
    x: Optional[np.ndarray],
    n_vars: int,
    maximize: bool,
) -> str:
    obj_word = "maximum" if maximize else "minimum"
    if success and x is not None and optimal_value is not None:
        parts = [
            f"Le programme linéaire admet une solution optimale.",
            f"Valeur {obj_word} de la fonction objectif : {optimal_value:.6g}.",
            "Valeurs des variables de décision :",
        ]
        for j in range(n_vars):
            parts.append(f"  x{j + 1} = {float(x[j]):.6g}")
        parts.append(
            "Interprétation : ces valeurs satisfont toutes les contraintes "
            f"et atteignent le {obj_word} recherché dans le domaine réalisable "
            "(variables non négatives si cette option a été choisie)."
        )
        return "\n".join(parts)

    if status == 2:
        return (
            "Conclusion : le problème est non réalisable (aucun point ne satisfait toutes les contraintes)."
        )
    if status == 3:
        return (
            "Conclusion : le problème est non borné : la fonction objectif peut être améliorée "
            "indéfiniment tout en restant dans le domaine réalisable."
        )
    return (
        f"La résolution n'a pas abouti (statut numérique {status}). "
        "Vérifiez les données ou la formulation du modèle."
    )
