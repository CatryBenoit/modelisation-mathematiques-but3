"""
Étape 5 : contours ou SVD ? Refaire le calcul du stockage, en bits.

Jusqu'ici on comptait 3 nombres par pixel de contour (position, gx, gy),
comme si chacun prenait autant de place. C'est discutable :
  - la position : il suffit d'un masque de 1 bit par pixel (0 ou 1), et ce
    masque se compresse, car les contours sont des courbes (un pixel de
    contour a souvent un voisin de contour). On mesure son entropie (TP2) ;
  - les valeurs gx, gy : 8 bits suffisent largement (quantification).
Pour être juste, on traite la SVD pareil : ses facteurs sont aussi
quantifiés sur 8 bits. Et on ajoute une référence réelle : JPEG.

Deux façons de compter :
  - « simple »     : masque = 1 bit par pixel, chaque valeur = 8 bits ;
  - « entropique » : la limite de Shannon (TP2), ce qu'un bon codeur
                     pourrait atteindre : entropie du masque sachant ses
                     voisins + entropie des valeurs quantifiées.

On mesure tout en bits par pixel (bpp). L'image brute coûte 8 bpp.

Lancement :
    python code/etape5_stockage.py
    python code/etape5_stockage.py --image images/portrait.png --nom portrait
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compression import (methode_contours, methode_jpeg, methode_svd,
                         meilleure_sous_budget, taille_png)
from contours import charger_image, figure, operateur_gradient

POURCENTAGES = [1, 2, 5, 10, 15, 20, 30, 40]


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", default=None)
    parser.add_argument("--largeur", type=int, default=128)
    parser.add_argument("--nom", default="")
    args = parser.parse_args()
    suffixe = f"_{args.nom}" if args.nom else ""

    img = charger_image(args.image, args.largeur)
    h, w = img.shape
    n = h * w
    D = operateur_gradient(h, w)
    bpp = lambda bits: bits / n

    # --- Contours ------------------------------------------------------------
    contours = []
    print(f"Image : {h} x {w} = {n} pixels (brute : 8 bpp, PNG sans perte : "
          f"{bpp(taille_png(img)):.2f} bpp)\n")
    print("Coût de la POSITION des contours (bits par pixel de l'image) :")
    print(f"{'%':>4} | {'masque brut':>11} | {'entropie H(p)':>13} | "
          f"{'H sachant voisins':>17} | {'zlib (réel)':>11}")
    for p in POURCENTAGES:
        u, err, bits, det = methode_contours(img, D, p)
        contours.append(dict(p=p, u=u, err=err, bits=bits, det=det))
        print(f"{p:>4} | {bpp(det['masque_brut']):>11.3f} | {bpp(det['masque_H']):>13.3f} | "
              f"{bpp(det['masque_Hcond']):>17.3f} | {bpp(det['masque_zlib']):>11.3f}")
    print("\nCoût des VALEURS gx, gy (8 bits chacune) :")
    for c in contours:
        d = c["det"]
        print(f"{c['p']:>4} % : simple {bpp(d['valeurs_simple']):.3f} bpp, "
              f"entropique {bpp(d['valeurs_H']):.3f} bpp "
              f"({d['valeurs_H'] / d['valeurs_simple'] * 8:.1f} bits par valeur au lieu de 8)")

    # --- SVD et JPEG ---------------------------------------------------------
    svd = []
    for k in list(range(1, 20)) + list(range(20, min(h, w), 5)):
        approx, err, bits = methode_svd(img, k)
        svd.append(dict(k=k, approx=approx, err=err, bits=bits))
    jpeg = []
    for q in [1, 3, 5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95]:
        dec, err, bits = methode_jpeg(img, q)
        jpeg.append(dict(q=q, img=dec, err=err, bits=bits))

    # --- À budget égal, qui gagne ? -------------------------------------------
    for mode in ["naif", "simple", "entropique"]:
        print(f"\nÀ budget égal, comptage « {mode} » (erreur relative, plus petit = mieux) :")
        print(f"{'%':>4} | {'budget':>9} | {'contours':>8} | {'SVD':>6} | {'JPEG':>6} | gagnant")
        for c in contours:
            budget = c["bits"][mode]
            e_svd = meilleure_sous_budget([(s["bits"][mode], s["err"]) for s in svd], budget)
            e_jpg = meilleure_sous_budget([(j["bits"], j["err"]) for j in jpeg], budget)
            cands = {"contours": c["err"], "SVD": e_svd, "JPEG": e_jpg}
            gagnant = min((v, k) for k, v in cands.items() if v is not None)[1]
            fmt = lambda e: f"{e:>6.3f}" if e is not None else f"{'—':>6}"
            print(f"{c['p']:>4} | {bpp(budget):>5.2f} bpp | {c['err']:>8.3f} | {fmt(e_svd)} | "
                  f"{fmt(e_jpg)} | {gagnant}")

    # --- Figure 1 : courbes débit / erreur -----------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, mode in zip(axes, ["simple", "entropique"]):
        ax.plot([bpp(c["bits"][mode]) for c in contours], [c["err"] for c in contours],
                "o-", label="contours")
        for c in contours:
            ax.annotate(f"{c['p']}%", (bpp(c["bits"][mode]), c["err"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.plot([bpp(s["bits"][mode]) for s in svd], [s["err"] for s in svd], "s-",
                markersize=3, label="SVD")
        ax.plot([bpp(j["bits"]) for j in jpeg], [j["err"] for j in jpeg], "^-",
                markersize=4, label="JPEG (fichier réel)")
        ax.axvline(8, color="gray", ls=":", lw=1)
        ax.set_xlim(0, 6)
        ax.set_xlabel("bits par pixel (l'image brute coûte 8)")
        ax.set_title(f"comptage « {mode} »")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("erreur relative")
    axes[0].set_ylim(0, 0.6)
    fig.suptitle("Pour un même nombre de bits, quelle méthode reconstruit le mieux ?")
    fig.tight_layout()
    fig.savefig(figure(f"etape5_debit_erreur{suffixe}.png"), dpi=120, bbox_inches="tight")

    # --- Figure 2 : les trois méthodes au même budget ---------------------------
    ref = next(c for c in contours if c["p"] == 10)
    budget = ref["bits"]["entropique"]
    s_best = min((s for s in svd if s["bits"]["entropique"] <= budget), key=lambda s: s["err"])
    j_ok = [j for j in jpeg if j["bits"] <= budget]
    vues = [(img, "image d'origine (8 bpp)"),
            (ref["u"], f"contours 10 %\n{bpp(budget):.2f} bpp, erreur {ref['err']:.3f}"),
            (s_best["approx"], f"SVD rang {s_best['k']}\n"
                               f"{bpp(s_best['bits']['entropique']):.2f} bpp, erreur {s_best['err']:.3f}")]
    if j_ok:
        j_best = min(j_ok, key=lambda j: j["err"])
        vues.append((j_best["img"], f"JPEG qualité {j_best['q']}\n"
                                    f"{bpp(j_best['bits']):.2f} bpp, erreur {j_best['err']:.3f}"))
    fig, axes = plt.subplots(1, len(vues), figsize=(3.6 * len(vues), 4.6))
    for ax, (im, titre) in zip(axes, vues):
        ax.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(titre)
        ax.axis("off")
    fig.suptitle("Même budget (comptage entropique)", y=1.02)
    fig.tight_layout()
    fig.savefig(figure(f"etape5_meme_budget{suffixe}.png"), dpi=120, bbox_inches="tight")
    print(f"\nFigures enregistrées dans figures/ : etape5_debit_erreur{suffixe}.png, etape5_meme_budget{suffixe}.png")


if __name__ == "__main__":
    main()
