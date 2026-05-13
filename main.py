"""
Application interactive : programme linéaire, saisie utilisateur, résolution.
"""
from __future__ import annotations

from solver import Constraint, solve_linear_program


def _read_int(prompt: str, minimum: int = 1) -> int:
    while True:
        try:
            v = int(input(prompt).strip())
            if v < minimum:
                print(f"  → Entrez un entier >= {minimum}.")
                continue
            return v
        except ValueError:
            print("  → Entrez un entier valide.")


def _read_float(prompt: str) -> float:
    while True:
        try:
            return float(input(prompt).strip().replace(",", "."))
        except ValueError:
            print("  → Entrez un nombre valide.")


def _read_sense() -> str:
    while True:
        s = input("  Sens (<= , >= , =) : ").strip()
        if s in ("<=", ">=", "="):
            return s
        print("  → Tapez exactement <= , >= ou =")


def collect_constraints(n_vars: int, m: int) -> list[Constraint]:
    out: list[Constraint] = []
    print("\n--- Contraintes ---")
    print("Pour chaque contrainte : a1*x1 + ... + an*xn [sense] droite")
    for i in range(m):
        print(f"\nContrainte {i + 1} / {m} :")
        coeffs = []
        for j in range(n_vars):
            coeffs.append(_read_float(f"  Coefficient de x{j + 1} : "))
        sense = _read_sense()
        rhs = _read_float("  Second membre (droite) : ")
        out.append(Constraint(coeffs=coeffs, rhs=rhs, sense=sense))  # type: ignore[arg-type]
    return out


def collect_objective(n_vars: int) -> tuple[list[float], bool]:
    print("\n--- Fonction objectif ---")
    while True:
        mode = input("Objectif : (1) Maximiser   (2) Minimiser [1/2] : ").strip()
        if mode == "1":
            maximize = True
            break
        if mode == "2":
            maximize = False
            break
        print("  → Tapez 1 ou 2.")

    coeffs = []
    for j in range(n_vars):
        coeffs.append(_read_float(f"  Coefficient de x{j + 1} dans Z : "))
    return coeffs, maximize


def main() -> None:
    print("=" * 60)
    print("  Résolution de programme linéaire (scipy / HiGHS)")
    print("=" * 60)

    n = _read_int("\nNombre de variables de décision : ", 1)
    m = _read_int("Nombre de contraintes : ", 0)

    constraints = collect_constraints(n, m) if m > 0 else []
    obj_coeffs, maximize = collect_objective(n)

    nn = input("\nVariables non négatives (x_i >= 0) ? [O/n] : ").strip().lower()
    non_negative = nn not in ("n", "non", "no")

    print("\nRésolution en cours...")
    result = solve_linear_program(n, constraints, obj_coeffs, maximize, non_negative)

    print("\n" + "=" * 60)
    print("RÉSULTAT")
    print("=" * 60)
    print(result.conclusion_fr)
    print("\n(Détail solveur :", result.message, "| statut =", result.status, ")")
    print("\nFin.")


if __name__ == "__main__":
    main()
