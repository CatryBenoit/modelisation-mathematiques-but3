"""
Étape 2 : combien de contours faut-il garder ?

On fait varier le pourcentage de pixels gardés (1, 2, 5, 10, 20, 50 %),
on reconstruit l'image à chaque fois, et on mesure l'erreur relative.
À chaque pourcentage, on compare aussi avec une SVD qui a le même budget
de bits (comptage entropique, comme à l'étape 5).

Pour aller vite, on calcule la reconstruction avec le gradient conjugué
de scipy plutôt qu'avec notre descente de gradient. Le script
etape1_demarrage.py montre que les deux arrivent à la même solution
(erreur 0,244 dans les deux cas). Seule la vitesse change.

Lancement :
    python code/etape2_pourcentage.py
    python code/etape2_pourcentage.py --image images/portrait.png --nom portrait
    python code/etape2_pourcentage.py --image images/montagne.webp --largeur 192 --nom montagne
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compression import methode_contours, svd_meme_budget
from contours import (charger_image, erreur_relative, extraire_contours, figure,
                      operateur_gradient, reconstruire)


POURCENTAGES = [1, 2, 5, 10, 20, 50]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default=None, help="chemin d'une image (défaut : Grace Hopper)")
    parser.add_argument("--largeur", type=int, default=128)
    parser.add_argument("--nom", default="", help="suffixe des figures, ex. portrait -> etape2_images_portrait.png")
    args = parser.parse_args()
    suffixe = f"_{args.nom}" if args.nom else ""

    img = charger_image(args.image, args.largeur)
    h, w = img.shape
    n = h * w
    D = operateur_gradient(h, w)
    moyenne = img.mean()

    resultats = []
    print(f"Image : {h} x {w} pixels\n")
    print(f"{'%':>4} | {'pixels':>6} | {'bpp contours':>12} | {'err contours':>12} | "
          f"{'rang SVD':>8} | {'bpp SVD':>7} | {'err SVD':>7}")
    print("-" * 62)
    for p in POURCENTAGES:
        g, masque = extraire_contours(img, D, p)
        u = reconstruire(D, g, moyenne, n).reshape(h, w)
        err_c = erreur_relative(u, img)

        # SVD au même budget de bits que les contours (comptage entropique, étape 5).
        budget = methode_contours(img, D, p)[2]["entropique"]
        k, img_svd, err_s, bits_svd = svd_meme_budget(img, budget)

        resultats.append(dict(p=p, masque=masque.reshape(h, w), u=u, err_c=err_c,
                              k=k, svd=img_svd, err_s=err_s, bpp=budget / n))
        print(f"{p:>4} | {masque.sum():>6} | {budget / n:>8.2f} | {err_c:>12.3f} | "
              f"{k:>8} | {bits_svd / n:>8.2f} | {err_s:>7.3f}")

    # --- Figure 1 : les images -------------------------------------------------
    fig, axes = plt.subplots(3, len(POURCENTAGES), figsize=(2.6 * len(POURCENTAGES), 9.5))
    for j, r in enumerate(resultats):
        axes[0, j].imshow(r["masque"], cmap="gray")
        axes[0, j].set_title(f"{r['p']} % de contours")
        axes[1, j].imshow(np.clip(r["u"], 0, 1), cmap="gray", vmin=0, vmax=1)
        axes[1, j].set_title(f"contours : {r['err_c']:.3f}")
        axes[2, j].imshow(np.clip(r["svd"], 0, 1), cmap="gray", vmin=0, vmax=1)
        axes[2, j].set_title(f"SVD rang {r['k']} : {r['err_s']:.3f}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Ligne 1 : contours gardés   |   ligne 2 : reconstruction   |   "
                 "ligne 3 : SVD au même budget de bits")
    fig.tight_layout()
    fig.savefig(figure(f"etape2_images{suffixe}.png"), dpi=110, bbox_inches="tight")

    # --- Figure 2 : erreur en fonction du pourcentage --------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ps = [r["p"] for r in resultats]
    ax.plot(ps, [r["err_c"] for r in resultats], "o-", label="reconstruction par contours")
    ax.plot(ps, [r["err_s"] for r in resultats], "s--", label="SVD au même stockage")
    ax.set_xscale("log")
    ax.set_xticks(ps)
    ax.set_xticklabels([f"{p} %" for p in ps])
    ax.set_xlabel("pourcentage de pixels gardés comme contours")
    ax.set_ylabel("erreur relative ||u - image|| / ||image||")
    ax.set_title("Combien de contours faut-il garder ?")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure(f"etape2_erreur{suffixe}.png"), dpi=120, bbox_inches="tight")
    print(f"\nFigures enregistrées dans figures/ : etape2_images{suffixe}.png, etape2_erreur{suffixe}.png")


if __name__ == "__main__":
    main()
