"""
Étape 3 : le seuil du pas (comme au TP3).

On minimise f(u) = 1/2 ||D u - g||² par descente de gradient :
    u_{t+1} = u_t - eta * Dᵀ(D u_t - g)
Si u* est la solution, l'erreur e_t = u_t - u* vérifie
    e_{t+1} = (I - eta * DᵀD) e_t.
Sur chaque vecteur propre de DᵀD (valeur propre lambda), l'erreur est
multipliée à chaque itération par (1 - eta * lambda). Donc :
  - si |1 - eta * lambda_max| < 1 pour tous les modes : ça converge ;
  - si eta > 2 / lambda_max : le mode lambda_max grossit, ça diverge.

Ce script :
  1. compare L (puissance itérée) aux valeurs propres EXACTES de DᵀD ;
  2. refait le tableau du TP3 pour plusieurs pas ;
  3. mesure le facteur de divergence et le compare à la théorie ;
  4. montre à quoi ressemble la divergence (un damier qui change de signe).

Lancement :
    python code/etape3_pas.py
    python code/etape3_pas.py --image images/portrait.png --nom portrait
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from contours import (charger_image, extraire_contours, figure, grad_f,
                      operateur_gradient, puissance_iteree, reconstruire,
                      valeurs_propres_exactes)


FACTEURS = [0.5, 1.0, 1.5, 1.9, 2.0, 2.01, 2.05, 2.5]


def descente_suivie(D, g, u0, pas, iterations, u_ref, garder=()):
    """Descente de gradient qui enregistre ||u_t - u*|| et quelques erreurs e_t."""
    u = u0.copy()
    normes = []
    instantanes = {}
    for t in range(1, iterations + 1):
        u = u - pas * grad_f(u, D, g)
        e = u - u_ref
        normes.append(np.linalg.norm(e))
        if t in garder:
            instantanes[t] = e.copy()
        if not np.isfinite(normes[-1]) or normes[-1] > 1e100:
            break
    return np.array(normes), instantanes


def facteur_mesure(normes, fenetre=200):
    """Facteur moyen par itération sur les `fenetre` dernières itérations."""
    a, b = normes[-fenetre - 1], normes[-1]
    return (b / a) ** (1 / fenetre)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default=None)
    parser.add_argument("--largeur", type=int, default=128)
    parser.add_argument("--pourcentage", type=float, default=10.0)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--nom", default="")
    args = parser.parse_args()
    suffixe = f"_{args.nom}" if args.nom else ""

    img = charger_image(args.image, args.largeur)
    h, w = img.shape
    n = h * w
    D = operateur_gradient(h, w)
    g, _ = extraire_contours(img, D, args.pourcentage)
    moyenne = img.mean()
    u_star = reconstruire(D, g, moyenne, n)  # solution exacte (référence)
    u0 = np.full(n, moyenne)

    # --- 1. L par puissance itérée vs valeur exacte --------------------------
    lam_max, mu = valeurs_propres_exactes(h, w)
    print(f"Image : {h} x {w} pixels, {args.pourcentage:g} % de contours\n")
    print("Plus grande valeur propre de DᵀD :")
    for it in [10, 50, 200, 500, 2000]:
        L_it = puissance_iteree(D, n, iterations=it, rng=np.random.default_rng(0))
        print(f"  puissance itérée, {it:4d} itérations : L = {L_it:.5f}")
    print(f"  valeur exacte (formule)              : {lam_max:.5f}")
    print(f"Plus petite valeur propre non nulle    : mu = {mu:.2e}")
    print(f"Conditionnement lambda_max / mu        : {lam_max / mu:.0f}\n")

    L = puissance_iteree(D, n, iterations=500, rng=np.random.default_rng(0))

    # --- 2. Le tableau du TP3 -------------------------------------------------
    print(f"Descente de gradient, {args.iterations} itérations, pas = c / L avec L = {L:.4f}")
    print(f"{'c':>5} | {'pas':>7} | {'|1 - pas*lambda_max|':>20} | {'erreur finale':>13} | "
          f"{'facteur mesuré':>14} | comportement")
    print("-" * 95)
    garder = (200, 201, 202)
    courbes, damiers = {}, {}
    for c in FACTEURS:
        pas = c / L
        theo = abs(1 - pas * lam_max)
        normes, inst = descente_suivie(D, g, u0, pas, args.iterations, u_star, garder)
        courbes[c] = normes / np.linalg.norm(u_star)
        mes = facteur_mesure(normes, fenetre=min(200, len(normes) - 1))
        err = courbes[c][-1]
        if not np.isfinite(err) or err > 1e3:
            comportement = "diverge"
        elif theo > 1:
            comportement = "diverge (lentement)" if err > courbes[c].min() * 1.01 else "converge… pour l'instant"
        elif theo > 0.9:
            comportement = "converge, en oscillant"
        else:
            comportement = "converge"
        print(f"{c:>5.2f} | {pas:>7.4f} | {theo:>20.4f} | {err:>13.2e} | {mes:>14.5f} | {comportement}")
        if inst:
            damiers[c] = inst

    # --- Le cas limite 2/L, laissé tourner plus longtemps ---------------------
    # La puissance itérée donne un quotient de Rayleigh, toujours <= lambda_max.
    # Donc L est un peu trop petit, 2/L un peu trop grand : ça doit finir par diverger.
    normes, _ = descente_suivie(D, g, u0, 2 / L, 4 * args.iterations, u_star)
    normes = normes / np.linalg.norm(u_star)
    print(f"\nPas = 2/L laissé tourner {4 * args.iterations} itérations :")
    for t in np.linspace(len(normes) / 8, len(normes), 8).astype(int):
        print(f"  itération {t:6d} : erreur = {normes[t - 1]:.3e}")
    print(f"  minimum {normes.min():.3e} atteint à l'itération {normes.argmin() + 1}, "
          f"puis ça diverge")

    # --- Vérification du changement de signe à chaque itération ---------------
    if 2.05 in damiers and len(damiers[2.05]) == 3:
        e0, e1, e2 = (damiers[2.05][t] for t in garder)
        cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        print(f"\nPas 2.05/L : cos(e_200, e_201) = {cos(e0, e1):+.3f}   "
              f"cos(e_200, e_202) = {cos(e0, e2):+.3f}")
        print("  (-1 : l'erreur change de signe ; +1 : elle revient dans le même sens)")

    # --- 3. Figures ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    for c, err in courbes.items():
        ax.semilogy(err, label=f"pas = {c:g}/L")
    ax.set_ylim(1e-2, 1e4)
    ax.set_xlabel("itération")
    ax.set_ylabel("||u_t - u*|| / ||u*||")
    ax.set_title("Le seuil 2/L : convergence ou divergence")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(figure(f"etape3_pas{suffixe}.png"), dpi=120, bbox_inches="tight")

    # La divergence vue de près : un damier qui change de signe à chaque itération.
    c_div = 2.05
    if c_div in damiers and len(damiers[c_div]) == 3:
        fig, axes = plt.subplots(1, 4, figsize=(15, 4))
        e200 = damiers[c_div][200].reshape(h, w)
        echelle = np.abs(e200).max()
        axes[0].imshow(e200, cmap="RdBu", vmin=-echelle, vmax=echelle)
        axes[0].set_title(f"erreur e_200 (pas {c_div}/L), image entière")
        zone = (slice(h // 2 - 8, h // 2 + 8), slice(w // 2 - 8, w // 2 + 8))
        for ax, t in zip(axes[1:], garder):
            e = damiers[c_div][t].reshape(h, w)[zone]
            ax.imshow(e, cmap="RdBu", vmin=-echelle, vmax=echelle)
            ax.set_title(f"zoom 16×16, itération {t}")
        for ax in axes:
            ax.axis("off")
        fig.suptitle("Rouge = négatif, bleu = positif : le motif en damier change de signe "
                     "à chaque itération (facteur 1 - pas·lambda_max < -1)")
        fig.tight_layout()
        fig.savefig(figure(f"etape3_damier{suffixe}.png"), dpi=120, bbox_inches="tight")

    print(f"\nFigures enregistrées dans figures/ : etape3_pas{suffixe}.png, etape3_damier{suffixe}.png")


if __name__ == "__main__":
    main()
