"""
Étape 8 : la règle de l'étape 6 marche-t-elle sur de vraies images ?

À l'étape 6, les images favorables aux contours étaient fabriquées exprès. On en
a tiré une règle : les contours battent la SVD quand la concentration (la part de
||∇u||² portée par les pixels gardés) dépasse environ 90 %.

Ici on la teste sur trois images qu'elle n'a jamais vues : un vrai logo, un dessin
au crayon et une photo. Le seuil est fixé d'avance et n'est pas ajusté ensuite.

Pour chaque image, à budget de bits égal (celui des contours) :
  1. on prédit le gagnant avec la concentration seule ;
  2. on mesure les erreurs des contours, de la SVD et de JPEG.
La SVD choisit sa meilleure précision (leçon de l'étape 7) ; les contours restent
sur 8 bits. La comparaison est donc plutôt sévère pour les contours.

On recommence avec plusieurs pourcentages de contours et plusieurs tailles d'image.

Lancement (depuis le dossier projet/) :
    python code/etape8_images_reelles.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dctn

from compression import methode_contours, methode_jpeg, methode_svd
from contours import DOSSIER_IMAGES, charger_image, figure, operateur_gradient
from etape6_types_images import concentration

SEUIL = 0.90                       # fixé à l'étape 6
IMAGES = [("logo IUT", "logo_iut.png"), ("dessin oiseau", "oiseau.png"),
          ("photo perroquet", "perroquet.png")]
POURCENTAGES = [2, 5, 10, 15, 20, 30]
TAILLES = [64, 128, 256]
PRECISIONS = [3, 4, 5, 6, 8]
QUALITES = [1, 3, 5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 85, 90, 93, 95, 97, 98, 99, 100]


def essais_svd(img, rang_max=100):
    """Toutes les SVD tronquées utiles : liste de (bits, erreur, image, rang)."""
    essais = []
    for k in list(range(1, 30)) + list(range(30, min(*img.shape, rang_max) + 1, 5)):
        for b in PRECISIONS:
            u, err, bits = methode_svd(img, k, b)
            essais.append((bits["entropique"], err, u, k))
    return essais


def essais_jpeg(img):
    essais = []
    for q in QUALITES:
        u, err, bits = methode_jpeg(img, q)
        essais.append((bits, err, u, q))
    return essais


def meilleur(essais, budget):
    """L'essai de plus petite erreur qui tient dans le budget (None s'il n'y en a pas)."""
    possibles = [e for e in essais if e[0] <= budget]
    return min(possibles, key=lambda e: e[1]) if possibles else None


def part_variations_lentes(ecart, limite=0.05):
    """Part de l'énergie de l'erreur portée par les fréquences les plus basses.

    La DCT décompose l'image en cosinus, qui sont les vecteurs propres de DᵀD
    (étape 4). Les fréquences basses y ont les plus petites valeurs propres.
    """
    energie = dctn(ecart, norm="ortho") ** 2
    i, j = np.indices(ecart.shape)
    lentes = np.hypot(i / ecart.shape[0], j / ecart.shape[1]) < limite
    return energie[lentes].sum() / energie.sum(), lentes.mean()


def mesurer(img, p, svd, jpeg):
    D = operateur_gradient(*img.shape)
    conc, gardes = concentration(img, D, p)
    u, err, bits, _ = methode_contours(img, D, p)
    budget = bits["entropique"]
    return dict(p=p, conc=conc, gardes=gardes, u=u, err=err, bpp=budget / img.size,
                svd=meilleur(svd, budget), jpeg=meilleur(jpeg, budget))


def afficher(nom, r):
    """Affiche une ligne et renvoie True si la prédiction est juste."""
    prevu = "contours" if r["conc"] > SEUIL else "SVD"
    mesure = "contours" if r["svd"] is None or r["err"] < r["svd"][1] else "SVD"
    err = lambda e: f"{e[1]:.3f}" if e else "  —  "
    print(f"{nom:>22} | {r['p']:>3} % | {100 * r['conc']:>5.1f} % | {r['bpp']:>4.2f} | {r['err']:.3f} | "
          f"{err(r['svd'])} | {err(r['jpeg'])} | {prevu:>8} | {mesure:>8} | "
          f"{'juste' if prevu == mesure else 'FAUX'}")
    return prevu == mesure


def entete(titre):
    print(f"\n{titre}\n{'image':>22} | {'p':>5} | {'conc.':>7} | {'bpp':>4} | {'cont.':>5} | {'SVD':>5} | "
          f"{'JPEG':>5} | {'prévu':>8} | {'mesuré':>8} |")
    print("-" * 100)


def main():
    justes = []
    resultats = {}
    entete("1. Largeur 128 pixels, selon le pourcentage de contours")
    for nom, fichier in IMAGES:
        img = charger_image(DOSSIER_IMAGES / fichier, 128)
        svd, jpeg = essais_svd(img), essais_jpeg(img)
        resultats[nom] = (img, [mesurer(img, p, svd, jpeg) for p in POURCENTAGES])
        justes += [afficher(nom, r) for r in resultats[nom][1]]
    print(f"\nPrédictions justes : {sum(justes)} sur {len(justes)}")

    entete("2. Avec 10 % de contours, selon la largeur de l'image")
    for nom, fichier in IMAGES:
        for largeur in TAILLES:
            img = charger_image(DOSSIER_IMAGES / fichier, largeur)
            afficher(f"{nom} {largeur}px", mesurer(img, 10, essais_svd(img), essais_jpeg(img)))

    print("\n3. Où se trouve l'erreur des contours sur le perroquet ?")
    img, mesures = resultats["photo perroquet"]
    for r in mesures:
        part, coefs = part_variations_lentes(r["u"] - img)
        print(f"  {r['p']:>2} % de contours : {100 * part:.0f} % de l'erreur dans les "
              f"{100 * coefs:.2f} % de fréquences les plus basses")

    # --- Figure 1 : les images à 10 % de contours -------------------------------
    fig, axes = plt.subplots(len(IMAGES), 4, figsize=(11, 4.2 * len(IMAGES)))
    for ligne, (nom, (img, mesures)) in zip(axes, resultats.items()):
        r = next(m for m in mesures if m["p"] == 10)
        vues = [(img, f"{nom}\n(concentration {100 * r['conc']:.0f} %)"),
                (r["u"], f"contours : {r['err']:.3f}\n({r['bpp']:.2f} bpp)")]
        for methode, essai in [("SVD rang", r["svd"]), ("JPEG q", r["jpeg"])]:
            vues.append((essai[2], f"{methode} {essai[3]} : {essai[1]:.3f}") if essai
                        else (None, f"{methode.split()[0]} : hors budget"))
        for ax, (im, titre) in zip(ligne, vues):
            if im is not None:
                ax.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_title(titre, fontsize=10)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(figure("etape8_images.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2 : la règle est-elle respectée ? ---------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    for nom, (_, mesures) in resultats.items():
        pts = [(100 * r["conc"], r["svd"][1] / r["err"], r["p"]) for r in mesures if r["svd"]]
        ax.plot([x for x, _, _ in pts], [y for _, y, _ in pts], "o-", label=nom)
        for x, y, p in pts:
            ax.annotate(f"{p} %", (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.axhline(1, color="gray", ls="--", lw=1)
    ax.axvline(100 * SEUIL, color="gray", ls=":", lw=1, label="seuil fixé à l'étape 6")
    ax.set_yscale("log")
    ax.set_xlabel("concentration : % de ||∇u||² porté par les pixels gardés")
    ax.set_ylabel("erreur SVD / erreur contours\n(> 1 : les contours gagnent)")
    ax.set_title("La règle de l'étape 6 face à de vraies images")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure("etape8_regle.png"), dpi=120, bbox_inches="tight")
    print("\nFigures enregistrées dans figures/ : etape8_images.png, etape8_regle.png")


if __name__ == "__main__":
    main()
