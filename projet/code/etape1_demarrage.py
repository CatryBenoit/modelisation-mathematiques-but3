"""
Étape 1 : démonstration du principe sur une image.

Idée
----
1. Les contours d'une image sont les endroits où son gradient est fort.
   On calcule ce gradient par différences finies (TP3, étape 1).
2. On ne garde que les p % de pixels où le gradient est le plus fort
   (position + gx + gy), plus la luminosité moyenne de l'image.
3. On reconstruit l'image u en minimisant
        f(u) = 1/2 * || D u - g ||²
   où D est l'opérateur gradient et g les contours gardés (0 ailleurs).
   On le fait par descente de gradient (TP3, étapes 3-4), avec un pas
   eta < 2/L, où L est la plus grande valeur propre de DᵀD, obtenue par
   puissance itérée (TP1).
4. On compare, à budget de bits égal (comptage entropique, étape 5), avec la SVD
   tronquée (TP1).

Lancement
---------
    python code/etape1_demarrage.py                      # photo de Grace Hopper
    python code/etape1_demarrage.py --image ma_photo.jpg --pourcentage 5
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compression import methode_contours, svd_meme_budget
from contours import (charger_image, descente, erreur_relative, extraire_contours,
                      figure, operateur_gradient, puissance_iteree, reconstruire,
                      verifier_gradient)


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default=None, help="chemin d'une image (défaut : Grace Hopper)")
    parser.add_argument("--largeur", type=int, default=128, help="largeur après redimensionnement")
    parser.add_argument("--pourcentage", type=float, default=10.0, help="%% de pixels de contour gardés")
    parser.add_argument("--iterations", type=int, default=20000, help="itérations de la descente principale")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    img = charger_image(args.image, args.largeur)
    h, w = img.shape
    n = h * w
    print(f"Image : {h} x {w} pixels")

    D = operateur_gradient(h, w)
    g, masque = extraire_contours(img, D, args.pourcentage)
    moyenne = img.mean()
    print(f"Contours gardés : {masque.sum()} pixels ({args.pourcentage:g} %)")

    # --- Vérifications ---------------------------------------------------
    print(f"Test du gradient (différence centrée) : écart relatif = "
          f"{verifier_gradient(D, g, n, rng):.1e}")

    L = puissance_iteree(D, n, rng=rng)
    print(f"Puissance itérée : L = {L:.3f}  ->  pas maximal 2/L = {2 / L:.4f}")

    # --- Solution exacte par gradient conjugué (référence) ----------------
    u0 = np.full(n, moyenne)
    t0 = time.perf_counter()
    u_cg = reconstruire(D, g, moyenne, n)
    t_cg = time.perf_counter() - t0
    print(f"Gradient conjugué (scipy) : {t_cg:.2f} s, "
          f"erreur vs image = {erreur_relative(u_cg, img.ravel()):.3f}")

    # --- Le seuil du pas (comme au TP3) -----------------------------------
    print("\nEffet du pas (2000 itérations) :")
    courbes = {}
    for c in [0.5, 1.0, 1.9, 2.0, 2.05]:
        u, err = descente(D, g, u0, c / L, 2000, u_ref=u_cg)
        courbes[c] = err
        print(f"  pas = {c:4.2f}/L : erreur finale vs solution exacte = {err[-1]:.2e}")

    # --- Descente longue ----------------------------------------------------
    t0 = time.perf_counter()
    u_gd, err_gd = descente(D, g, u0, 1.9 / L, args.iterations, u_ref=u_cg)
    t_gd = time.perf_counter() - t0
    err_img_gd = erreur_relative(u_gd, img.ravel())
    print(f"\nDescente ({args.iterations} itérations, pas 1.9/L) : {t_gd:.1f} s, "
          f"erreur vs image = {err_img_gd:.3f}, vs solution exacte = {err_gd[-1]:.2e}")

    # --- Comparaison avec la SVD à budget égal (en bits, comptage entropique) --
    # Le coût des contours : position (entropie conditionnelle) + valeurs gx, gy sur
    # 8 bits (entropie) + moyenne et échelle. Même calcul qu'à l'étape 5.
    bits_contours = methode_contours(img, D, args.pourcentage)[2]["entropique"]
    k, img_svd, err_svd, bits_svd = svd_meme_budget(img, bits_contours)
    print(f"\nBudget des contours : {bits_contours / n:.2f} bits par pixel (comptage entropique)")
    print(f"SVD de rang {k} (même budget, {bits_svd / n:.2f} bits par pixel) : "
          f"erreur vs image = {err_svd:.3f}")
    print(f"Contours (solution exacte)      : erreur vs image = "
          f"{erreur_relative(u_cg, img.ravel()):.3f}")

    # --- Figures -----------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5))
    vues = [
        (img, "Image d'origine"),
        (masque.reshape(h, w), f"Contours gardés ({args.pourcentage:g} %)"),
        (u_gd.reshape(h, w), f"Reconstruction par contours\nerreur {err_img_gd:.3f}"),
        (img_svd, f"SVD rang {k} (même budget)\nerreur {err_svd:.3f}"),
    ]
    for ax, (im, titre) in zip(axes, vues):
        ax.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(titre)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(figure("etape1_reconstructions.png"), dpi=120, bbox_inches="tight")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for c, err in courbes.items():
        ax1.semilogy(err, label=f"pas = {c:g}/L")
    ax1.set_xlabel("itération")
    ax1.set_ylabel("||u_t - u*|| / ||u*||")
    ax1.set_title("Le seuil 2/L (2000 itérations)")
    ax1.set_ylim(1e-3, 1e3)
    ax1.legend()
    ax2.loglog(np.arange(1, len(err_gd) + 1), err_gd)
    ax2.set_xlabel("itération")
    ax2.set_ylabel("||u_t - u*|| / ||u*||")
    ax2.set_title("Descente longue, pas 1.9/L : le conditionnement")
    fig.tight_layout()
    fig.savefig(figure("etape1_convergence.png"), dpi=120, bbox_inches="tight")
    print("\nFigures enregistrées dans figures/ : etape1_reconstructions.png, etape1_convergence.png")


if __name__ == "__main__":
    main()
