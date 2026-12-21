"""
Étape 4 : le conditionnement, ou pourquoi la descente est si lente.

À l'étape 3, on a vu que chaque mode propre de DᵀD est multiplié par
(1 - pas * lambda) à chaque itération. Le mode le plus lent est celui de la
plus petite valeur propre non nulle mu :
    mu = 4 sin²(pi / (2n)) ≈ pi² / n²        (n = plus grand côté de l'image)
Avec pas ≈ 2 / 8, le nombre d'itérations pour gagner un facteur 10 est
    ln(10) / (pas * mu) ≈ ln(10) * 4 n² / pi²       ->  proportionnel à n².
Le gradient conjugué, lui, dépend de racine(conditionnement), donc de n.

Ce script mesure tout ça pour plusieurs tailles d'image, et montre la
reconstruction en cours de descente (les zones unies se remplissent
lentement, comme de la chaleur qui diffuse).

Lancement :
    python code/etape4_conditionnement.py
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import cg

from contours import (charger_image, extraire_contours, figure, operateur_gradient,
                      reconstruire, valeurs_propres_exactes)


LARGEURS_DESCENTE = [24, 32, 48, 64, 96, 128]  # la descente devient trop lente au-delà
LARGEURS_CG = LARGEURS_DESCENTE + [192, 256, 384]
TOLERANCE = 1e-2  # on s'arrête quand ||u_t - u*|| / ||u*|| < 1 %


def preparer(chemin, largeur, pourcentage):
    img = charger_image(chemin, largeur)
    h, w = img.shape
    D = operateur_gradient(h, w)
    g, _ = extraire_contours(img, D, pourcentage)
    A = (D.T @ D).tocsr()  # on précalcule DᵀD et Dᵀg : une itération = un produit A u
    b = D.T @ g
    u_star = reconstruire(D, g, img.mean(), h * w)
    return img, A, b, u_star


def iterations_descente(A, b, u0, u_star, pas, tol, maxiter=500_000, garder=()):
    """Nombre d'itérations de descente pour passer sous `tol` (erreur relative)."""
    u = u0.copy()
    ref = np.linalg.norm(u_star)
    instantanes = {}
    for t in range(1, maxiter + 1):
        u -= pas * (A @ u - b)
        if t in garder:
            instantanes[t] = u.copy()
        if t % 10 == 0 and np.linalg.norm(u - u_star) / ref < tol:
            return t, instantanes
    return None, instantanes


def iterations_cg(A, b, u0, u_star, tol):
    """Nombre d'itérations du gradient conjugué pour passer sous `tol`."""
    ref = np.linalg.norm(u_star)
    compteur = {"t": 0, "atteint": None}

    def rappel(u):
        compteur["t"] += 1
        if compteur["atteint"] is None and np.linalg.norm(u - u_star) / ref < tol:
            compteur["atteint"] = compteur["t"]

    try:
        cg(A, b, x0=u0, rtol=1e-12, maxiter=10_000, callback=rappel)
    except TypeError:
        cg(A, b, x0=u0, tol=1e-12, maxiter=10_000, callback=rappel)
    return compteur["atteint"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default=None)
    parser.add_argument("--pourcentage", type=float, default=10.0)
    parser.add_argument("--nom", default="")
    args = parser.parse_args()
    suffixe = f"_{args.nom}" if args.nom else ""

    print(f"Itérations pour atteindre une erreur de {TOLERANCE:.0%} par rapport à la solution exacte")
    print(f"(pas de descente = 1.9 / lambda_max, {args.pourcentage:g} % de contours)\n")
    print(f"{'taille':>9} | {'pixels':>6} | {'conditionnement':>15} | {'descente':>9} | "
          f"{'théorie':>8} | {'temps':>6} | {'CG':>4}")
    print("-" * 75)

    lignes = []
    garder = (10, 100, 1000, 10000)
    instantanes_128 = None
    for largeur in LARGEURS_CG:
        img, A, b, u_star = preparer(args.image, largeur, args.pourcentage)
        h, w = img.shape
        lam_max, mu = valeurs_propres_exactes(h, w)
        kappa = lam_max / mu
        pas = 1.9 / lam_max
        u0 = np.full(h * w, img.mean())
        e0 = np.linalg.norm(u0 - u_star) / np.linalg.norm(u_star)
        # Théorie : le mode le plus lent est multiplié par (1 - pas * mu) à chaque itération.
        # On compte combien d'itérations il faut pour que e0 * (1 - pas*mu)^t < tol.
        theorie = np.log(TOLERANCE / e0) / np.log(1 - pas * mu)

        t_desc, duree = None, None
        if largeur in LARGEURS_DESCENTE:
            t0 = time.perf_counter()
            t_desc, inst = iterations_descente(A, b, u0, u_star, pas, TOLERANCE,
                                               garder=garder if largeur == 128 else ())
            duree = time.perf_counter() - t0
            if largeur == 128:
                instantanes_128 = (img, inst)
        t_cg = iterations_cg(A, b, u0, u_star, TOLERANCE)

        lignes.append(dict(largeur=largeur, h=h, w=w, n=max(h, w), kappa=kappa,
                           desc=t_desc, theorie=theorie, cg=t_cg))
        desc_txt = f"{t_desc:>9d}" if t_desc else f"{'—':>9}"
        duree_txt = f"{duree:>5.1f}s" if duree is not None else f"{'—':>6}"
        print(f"{h:>4} x {w:<3}| {h * w:>6} | {kappa:>15.0f} | {desc_txt} | "
              f"{theorie:>8.0f} | {duree_txt} | {t_cg:>4}")

    # --- Pente en échelle log-log : on attend 2 pour la descente, 1 pour CG ----
    d = [l for l in lignes if l["desc"]]
    pente_desc = np.polyfit(np.log([l["n"] for l in d]), np.log([l["desc"] for l in d]), 1)[0]
    pente_cg = np.polyfit(np.log([l["n"] for l in lignes]), np.log([l["cg"] for l in lignes]), 1)[0]
    pente_kappa = np.polyfit(np.log([l["n"] for l in lignes]), np.log([l["kappa"] for l in lignes]), 1)[0]
    print(f"\nPentes en log-log (itérations ∝ n^pente, n = plus grand côté) :")
    print(f"  conditionnement : {pente_kappa:.2f}   (théorie : 2)")
    print(f"  descente        : {pente_desc:.2f}   (théorie : 2)")
    print(f"  gradient conj.  : {pente_cg:.2f}   (théorie : 1, car racine(conditionnement) ∝ n)")

    # --- Figure 1 : itérations en fonction de la taille -------------------------
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.loglog([l["n"] for l in d], [l["desc"] for l in d], "o-", label="descente de gradient (mesuré)")
    ax.loglog([l["n"] for l in lignes], [l["theorie"] for l in lignes], "--", color="gray",
              label="descente (théorie, mode le plus lent)")
    ax.loglog([l["n"] for l in lignes], [l["cg"] for l in lignes], "s-", label="gradient conjugué (mesuré)")
    ax.set_xlabel("n = plus grand côté de l'image (pixels)")
    ax.set_ylabel(f"itérations pour une erreur < {TOLERANCE:.0%}")
    ax.set_title("Le conditionnement : la descente coûte n², le gradient conjugué n")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure(f"etape4_iterations{suffixe}.png"), dpi=120, bbox_inches="tight")

    # --- Figure 2 : la reconstruction pendant la descente ------------------------
    if instantanes_128:
        img, inst = instantanes_128
        h, w = img.shape
        fig, axes = plt.subplots(1, len(inst) + 1, figsize=(3 * (len(inst) + 1), 4))
        for ax, (t, u) in zip(axes, sorted(inst.items())):
            ax.imshow(np.clip(u.reshape(h, w), 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"itération {t}")
        ligne_cg = next(l for l in lignes if l["largeur"] == 128)
        _, _, _, u_star = preparer(args.image, 128, args.pourcentage)
        axes[-1].imshow(np.clip(u_star.reshape(h, w), 0, 1), cmap="gray", vmin=0, vmax=1)
        axes[-1].set_title(f"solution exacte\n(CG : {ligne_cg['cg']} itérations)")
        for ax in axes:
            ax.axis("off")
        fig.suptitle("Les bords apparaissent tout de suite, les zones unies se remplissent "
                     "lentement (comme de la chaleur qui diffuse)", y=1.06)
        fig.tight_layout()
        fig.savefig(figure(f"etape4_remplissage{suffixe}.png"), dpi=120, bbox_inches="tight")

    print(f"\nFigures enregistrées dans figures/ : etape4_iterations{suffixe}.png, etape4_remplissage{suffixe}.png")


if __name__ == "__main__":
    main()
