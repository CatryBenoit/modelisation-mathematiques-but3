"""
Étape 6 : quelles images se reconstruisent bien à partir de leurs contours ?

Hypothèse tirée de l'étape 5 : les contours battent la SVD quand l'image
est faite de zones unies séparées par des bords nets. Entre deux contours,
notre reconstruction ne sait faire qu'une zone sans variation (le gradient
y vaut 0), donc tout dégradé ou toute texture est perdu.

Pour tester ça, on compare des images de natures différentes :
  - des images fabriquées : formes géométriques (un « logo »), du texte,
    le portrait réduit à 4 niveaux de gris (effet « dessin animé »),
    un dégradé doux, du bruit ;
  - les trois photos des étapes précédentes.

On mesure pour chacune une « concentration des contours » : la part de
l'énergie du gradient ||∇u||² qui se trouve dans les pixels gardés
(environ 10 % des pixels).
Si elle vaut 100 %, on ne jette rien d'utile en ne gardant que les contours.

Lancement :
    python code/etape6_types_images.py
    python code/etape6_types_images.py --image mon_logo.png      # ajoute ta propre image
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compression import (meilleure_sous_budget, methode_contours, methode_jpeg,
                         methode_svd)
from contours import (DOSSIER_IMAGES, charger_image, extraire_contours, figure,
                      operateur_gradient)


POURCENTAGE = 10
POLICE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ---------------------------------------------------------------------------
# Images fabriquées
# ---------------------------------------------------------------------------
def image_formes(taille=128):
    """Un « logo » : des formes unies, sans anticrénelage (bords parfaitement nets)."""
    im = Image.new("L", (taille, taille), 220)
    d = ImageDraw.Draw(im)
    d.ellipse([10, 12, 70, 72], fill=70)
    d.rectangle([60, 50, 118, 100], fill=150)
    d.polygon([(15, 118), (50, 80), (85, 118)], fill=20)
    d.ellipse([85, 10, 115, 40], fill=120)
    return np.asarray(im, dtype=float) / 255


def image_texte(largeur=192, hauteur=128):
    """Du texte noir sur fond blanc, avec anticrénelage (comme un scan propre)."""
    im = Image.new("L", (largeur, hauteur), 245)
    d = ImageDraw.Draw(im)
    try:
        police = ImageFont.truetype(POLICE, 20)
    except OSError:
        police = ImageFont.load_default()
    for i, ligne in enumerate(["Projet de", "maths S5 :", "contours", "et SVD"]):
        d.text((8, 6 + 29 * i), ligne, fill=15, font=police)
    return np.asarray(im, dtype=float) / 255


def image_posterisee(img, niveaux=4):
    """Réduit l'image à quelques niveaux de gris : effet « dessin animé »."""
    return np.round(img * (niveaux - 1)) / (niveaux - 1)


def image_degrade(taille=128):
    """Un dégradé doux : aucun contour net, tout est variation lente."""
    y, x = np.mgrid[0:taille, 0:taille] / taille
    return 0.2 + 0.3 * x + 0.3 * y + 0.1 * np.sin(6 * x) * np.cos(4 * y)


def image_bruit(taille=128):
    return np.random.default_rng(0).random((taille, taille))


# ---------------------------------------------------------------------------
def concentration(img, D, p):
    """Part de ||∇u||² portée par les pixels que l'on garde comme contours.

    On utilise le même masque que la reconstruction. Attention : quand
    beaucoup de pixels ont exactement le même gradient (image à quelques
    niveaux de gris), le seuil en garde plus que p %.
    """
    n = img.size
    G = D @ img.ravel()
    e = G[:n] ** 2 + G[n:] ** 2
    total = e.sum()
    if total == 0:
        return 1.0, 0.0
    _, masque = extraire_contours(img, D, p)
    return e[masque].sum() / total, 100 * masque.mean()


def evaluer(nom, img):
    h, w = img.shape
    n = h * w
    D = operateur_gradient(h, w)
    u, err_c, bits, _ = methode_contours(img, D, POURCENTAGE)
    budget = bits["entropique"]
    ks = list(range(1, 20)) + list(range(20, min(h, w), 5))
    svd = [(k, *methode_svd(img, k)) for k in ks]
    svd_ok = [s for s in svd if s[3]["entropique"] <= budget]
    k_best, svd_img, err_s, _ = min(svd_ok, key=lambda s: s[2]) if svd_ok else (None, None, None, None)
    jpeg = [(q, *methode_jpeg(img, q)) for q in [1, 3, 5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95]]
    jpeg_ok = [j for j in jpeg if j[3] <= budget]
    q_best, jpeg_img, err_j, _ = min(jpeg_ok, key=lambda j: j[2]) if jpeg_ok else (None, None, None, None)
    G = D @ img.ravel()
    non_nuls = 100 * np.mean(np.sqrt(G[:n] ** 2 + G[n:] ** 2) > 0)
    conc, gardes = concentration(img, D, POURCENTAGE)
    return dict(nom=nom, img=img, u=u, err_c=err_c, bpp=budget / n,
                k=k_best, svd=svd_img, err_s=err_s, q=q_best, jpeg=jpeg_img, err_j=err_j,
                conc=conc, gardes=gardes, non_nuls=non_nuls)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", action="append", default=[],
                        help="image supplémentaire à tester (option répétable)")
    args = parser.parse_args()

    portrait = charger_image(DOSSIER_IMAGES / "portrait.png", 128)
    images = [
        ("formes (logo)", image_formes()),
        ("texte", image_texte()),
        ("portrait 4 gris", image_posterisee(portrait, 4)),
        ("Grace Hopper", charger_image(None, 128)),
        ("portrait", portrait),
        ("montagne", charger_image(DOSSIER_IMAGES / "montagne.webp", 192)),
        ("dégradé doux", image_degrade()),
        ("bruit", image_bruit()),
    ]
    for chemin in args.image:
        images.append((str(chemin).split("/")[-1], charger_image(chemin, 128)))

    print(f"Budget = celui des contours à {POURCENTAGE} % (comptage entropique de l'étape 5)\n")
    print(f"{'image':>16} | {'∇u≠0':>5} | {'gardés':>6} | {'concentration':>13} | {'budget':>8} | "
          f"{'contours':>8} | {'SVD':>6} | {'JPEG':>6} | contours vs SVD")
    print("-" * 105)
    resultats = []
    for nom, img in images:
        r = evaluer(nom, img)
        resultats.append(r)
        fmt = lambda e: f"{e:>6.3f}" if e is not None else f"{'—':>6}"
        if r["err_s"] is None:
            verdict = "contours (SVD hors budget)"
        else:
            ratio = r["err_s"] / max(r["err_c"], 1e-12)
            verdict = (f"contours ×{ratio:.1f} meilleurs" if ratio > 1
                       else f"SVD ×{1 / ratio:.1f} meilleure")
        print(f"{nom:>16} | {r['non_nuls']:>4.0f}% | {r['gardes']:>5.0f}% | {100 * r['conc']:>12.0f}% | "
              f"{r['bpp']:>4.2f} bpp | {r['err_c']:>8.3f} | {fmt(r['err_s'])} | {fmt(r['err_j'])} | "
              f"{verdict}")

    # --- Figure 1 : les images côte à côte -------------------------------------
    fig, axes = plt.subplots(len(resultats), 4, figsize=(11, 2.7 * len(resultats)))
    for i, r in enumerate(resultats):
        vues = [(r["img"], f"{r['nom']}\n(concentration {100 * r['conc']:.0f} %)"),
                (r["u"], f"contours : {r['err_c']:.3f}\n({r['bpp']:.2f} bpp)"),
                (r["svd"], f"SVD rang {r['k']} : {r['err_s']:.3f}" if r["svd"] is not None
                 else "SVD : hors budget"),
                (r["jpeg"], f"JPEG q{r['q']} : {r['err_j']:.3f}" if r["jpeg"] is not None
                 else "JPEG : hors budget")]
        for ax, (im, titre) in zip(axes[i], vues):
            if im is not None:
                ax.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1)
            ax.set_title(titre, fontsize=9)
            ax.axis("off")
    fig.suptitle("Même budget de bits pour les trois méthodes", y=1.0)
    fig.tight_layout()
    fig.savefig(figure("etape6_galerie.png"), dpi=100, bbox_inches="tight")

    # --- Figure 2 : la concentration explique-t-elle le gagnant ? ---------------
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r in resultats:
        if r["err_s"] is None:
            continue
        ratio = r["err_s"] / max(r["err_c"], 1e-12)
        ax.scatter(100 * r["conc"], ratio, s=40)
        decalage = (-80, -14) if r["nom"].startswith("formes") else (6, 3)
        ax.annotate(r["nom"], (100 * r["conc"], ratio), textcoords="offset points",
                    xytext=decalage, fontsize=9)
    ax.axhline(1, color="gray", ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("concentration : % de ||∇u||² porté par les pixels gardés")
    ax.set_ylabel("erreur SVD / erreur contours\n(> 1 : les contours gagnent)")
    ax.set_title("Les contours gagnent quand l'image est « faite de bords »")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(figure("etape6_concentration.png"), dpi=120, bbox_inches="tight")
    print("\nFigures enregistrées dans figures/ : etape6_galerie.png, etape6_concentration.png")


if __name__ == "__main__":
    main()
