"""
Étape 7 : et si on oubliait l'intensité des contours ?

À l'étape 5, les valeurs (gx, gy) coûtent 5 fois plus que la position des
contours. A-t-on vraiment besoin d'autant de précision ? On compare :
  - complet   : position + gx et gy sur 8 bits chacun ;
  - direction : position + sens du contour (8 directions, donc 3 bits au plus).
                Tous les contours ont alors la même intensité c ;
  - position  : position seule. On ne sait plus de quel côté est le clair, donc
                on met la même flèche (vers le bas à droite) partout.

Pour « direction » et « position », l'intensité commune c est un seul nombre.
La reconstruction dépend linéairement de c : u = moyenne + c * v. On prend donc
le c qui donne la plus petite erreur (moindres carrés), calculé une fois
sur l'image d'origine puis stocké.

Contrôle : « complet ajusté » multiplie aussi les vraies valeurs par le meilleur c.
Sans lui, « direction » serait avantagée par ce réglage.

On fait ensuite varier la précision de gx et gy, de 8 à 2 bits. Pour être juste, la
SVD a droit au même choix : on garde sa meilleure précision à chaque budget.

Lancement (depuis le dossier projet/) :
    python code/etape7_sans_intensite.py
    python code/etape7_sans_intensite.py --image mon_dessin.png    # ajoute une image
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compression import (BITS_REEL, entropie_masque_conditionnelle, entropie_totale,
                         meilleure_sous_budget, methode_svd, quantifier)
from contours import (DOSSIER_IMAGES, charger_image, erreur_relative, extraire_contours,
                      figure, operateur_gradient, reconstruire)
from etape6_types_images import image_formes, image_posterisee

POURCENTAGE = 10
POURCENTAGES = [2, 5, 10, 20, 30]
PRECISIONS = [2, 3, 4, 5, 6, 8]
NB_DIRECTIONS = 8
VARIANTES = ["position", "direction", "complet", "complet ajusté"]


def courbe_svd(img):
    """Tous les points (bits, erreur) de la SVD, pour chaque rang et chaque précision."""
    points = []
    for k in range(1, 70):
        for b in PRECISIONS:
            _, err, bits = methode_svd(img, k, b)
            points.append((bits["entropique"], err))
    return points


def intensite_commune(img, D, gx, gy):
    """Reconstruit à partir de c * (gx, gy), en choisissant le meilleur c."""
    v = reconstruire(D, np.concatenate([gx, gy]), 0.0, img.size)
    ecart = img.ravel() - img.mean()
    c = (v @ ecart) / (v @ v)
    return (img.mean() + c * v).reshape(img.shape)


def comparer(img, p, precision=8):
    """Renvoie {variante: (reconstruction, erreur, bits)} pour p % de contours."""
    n = img.size
    D = operateur_gradient(*img.shape)
    g, masque = extraire_contours(img, D, p)
    gx, gy = g[:n], g[n:]
    bits_position = entropie_masque_conditionnelle(masque.reshape(img.shape))
    resultats = {}

    # Complet : gx et gy quantifiés
    echelle = np.abs(g).max()
    gxq, sx = quantifier(gx, precision, echelle)
    gyq, sy = quantifier(gy, precision, echelle)
    u = reconstruire(D, np.concatenate([gxq, gyq]), img.mean(), n).reshape(img.shape)
    bits_valeurs = entropie_totale(np.concatenate([sx[masque], sy[masque]]))
    resultats["complet"] = (u, bits_position + bits_valeurs + 2 * BITS_REEL)

    # Contrôle : les mêmes valeurs, multipliées par le meilleur c
    u = intensite_commune(img, D, gxq, gyq)
    resultats["complet ajusté"] = (u, resultats["complet"][1] + BITS_REEL)

    # Direction : l'angle, arrondi à 8 directions
    secteur = np.round(np.arctan2(gy, gx) / (2 * np.pi / NB_DIRECTIONS)).astype(int) % NB_DIRECTIONS
    angle = secteur * 2 * np.pi / NB_DIRECTIONS
    u = intensite_commune(img, D, np.cos(angle) * masque, np.sin(angle) * masque)
    resultats["direction"] = (u, bits_position + entropie_totale(secteur[masque]) + 2 * BITS_REEL)

    # Position : la même flèche partout
    fleche = masque / np.sqrt(2)
    resultats["position"] = (intensite_commune(img, D, fleche, fleche), bits_position + 2 * BITS_REEL)

    return {nom: (u, erreur_relative(u, img), bits) for nom, (u, bits) in resultats.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", action="append", default=[],
                        help="image supplémentaire à tester (option répétable)")
    args = parser.parse_args()

    grace = charger_image()
    portrait = charger_image(DOSSIER_IMAGES / "portrait.png")
    images = [("Grace Hopper", grace), ("portrait", portrait),
              ("montagne", charger_image(DOSSIER_IMAGES / "montagne.webp", 192)),
              ("formes (logo)", image_formes()), ("portrait 4 gris", image_posterisee(portrait, 4))]
    images += [(chemin.split("/")[-1], charger_image(chemin)) for chemin in args.image]

    # --- 1. Que perd-on en oubliant l'intensité, puis la direction ? -----------
    print(f"{POURCENTAGE} % de contours : erreur (bits par pixel)\n")
    print(f"{'image':>16} | {'image grise':>11} | {'position':>13} | {'direction':>13} | {'complet':>13} | {'complet ajusté':>14}")
    print("-" * 97)
    lignes = []
    for nom, img in images:
        r = comparer(img, POURCENTAGE)
        grise = erreur_relative(np.full_like(img, img.mean()), img)
        lignes.append((nom, img, r))
        print(f"{nom:>16} | {grise:>11.3f} | " + " | ".join(
            f"{r[v][1]:.3f} ({r[v][2] / img.size:.2f})" for v in VARIANTES))

    # --- 2. Selon le pourcentage, face à la SVD -------------------------------
    points_svd = courbe_svd(grace)
    print("\nGrace Hopper, « direction » face à « complet » et à la SVD au même budget que « direction » :")
    courbes = {"direction": [], "complet": []}
    for p in POURCENTAGES:
        r = comparer(grace, p)
        for v in courbes:
            courbes[v].append((r[v][2] / grace.size, r[v][1]))
        e_svd = meilleure_sous_budget(points_svd, r["direction"][2])
        print(f"{p:>4} % : direction {r['direction'][1]:.3f} ({r['direction'][2] / grace.size:.2f} bpp) | "
              f"SVD {e_svd:.3f} | complet {r['complet'][1]:.3f}, ajusté {r['complet ajusté'][1]:.3f} "
              f"({r['complet'][2] / grace.size:.2f} bpp)")

    # --- 3. Combien de bits faut-il pour gx et gy ? ----------------------------
    precision = {}
    for nom, img in images[:3]:
        svd = points_svd if nom == "Grace Hopper" else courbe_svd(img)
        print(f"\n{nom}, précision de gx et gy :")
        for p in [10, 20]:
            for b in PRECISIONS:
                _, err, bits = comparer(img, p, b)["complet"]
                precision.setdefault((nom, p), []).append((bits / img.size, err))
                print(f"  {p} % de contours, {b} bits : erreur {err:.3f}, {bits / img.size:.2f} bpp "
                      f"(SVD au même budget : {meilleure_sous_budget(svd, bits):.3f})")

    # --- Figures -----------------------------------------------------------------
    fig, axes = plt.subplots(len(lignes), 5, figsize=(13.5, 2.9 * len(lignes)))
    for ligne, (nom, img, r) in zip(axes, lignes):
        vues = [(img, nom)] + [(r[v][0], f"{v} : {r[v][1]:.3f}\n({r[v][2] / img.size:.2f} bpp)")
                               for v in VARIANTES]
        for ax, (im, titre) in zip(ligne, vues):
            ax.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_title(titre, fontsize=10)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(figure("etape7_images.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    budgets = np.linspace(0.15, 5, 100)
    ax.plot(budgets, [meilleure_sous_budget(points_svd, b * grace.size) for b in budgets],
            color="gray", label="SVD (meilleure précision à chaque budget)")
    ax.plot(*zip(*courbes["complet"]), "o-", label="contours, valeurs sur 8 bits (2 à 30 %)")
    ax.plot(*zip(*courbes["direction"]), "s-", label="contours, direction seule (2 à 30 %)")
    for p in [10, 20]:
        ax.plot(*zip(*precision["Grace Hopper", p]), "^:", label=f"contours {p} %, valeurs de 2 à 8 bits")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("bits par pixel (comptage entropique)")
    ax.set_ylabel("erreur relative")
    ax.set_title("Grace Hopper : quelle précision pour les contours ?")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure("etape7_precision.png"), dpi=120, bbox_inches="tight")
    print("\nFigures enregistrées dans figures/ : etape7_images.png, etape7_precision.png")


if __name__ == "__main__":
    main()
