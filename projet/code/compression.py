"""
Mesurer le coût de stockage, en bits, de trois méthodes de compression :
reconstruction par contours, SVD tronquée et JPEG.

Utilisé par etape5_stockage.py et etape6_types_images.py.

Lien avec les TP
----------------
  - entropie_totale, entropie_masque_conditionnelle : entropie de Shannon
    et modèle de Markov (le contexte rend un symbole plus prévisible) (TP2)
  - methode_svd : SVD tronquée (TP1)
  - methode_contours : la reconstruction du projet (TP3)
"""

import io
import zlib

import numpy as np
from PIL import Image

from contours import erreur_relative, extraire_contours, reconstruire

BITS_VALEUR = 8      # quantification des valeurs (contours et SVD)
BITS_REEL = 32       # un nombre « à part » (moyenne, échelle) : 32 bits


# ---------------------------------------------------------------------------
# Outils de Shannon (TP2)
# ---------------------------------------------------------------------------
def entropie_totale(symboles):
    """Nombre de bits minimal pour coder ces symboles un par un (entropie × nombre)."""
    _, comptes = np.unique(symboles, return_counts=True)
    p = comptes / comptes.sum()
    return -(comptes * np.log2(p)).sum()


def entropie_masque_conditionnelle(masque):
    """Bits pour coder le masque, chaque pixel étant prédit par son voisin
    de gauche et son voisin du haut (4 contextes possibles).

    C'est l'idée du modèle de Markov du TP2 : le contexte rend le symbole
    suivant plus prévisible, donc moins coûteux.
    """
    m = masque.astype(int)
    gauche = np.zeros_like(m)
    gauche[:, 1:] = m[:, :-1]
    haut = np.zeros_like(m)
    haut[1:, :] = m[:-1, :]
    contexte = 2 * gauche + haut
    total = 0.0
    for c in range(4):
        sel = m[contexte == c]
        if sel.size:
            total += entropie_totale(sel)
    return total


def quantifier(x, bits, echelle):
    """Arrondit x sur 2^bits niveaux entre -echelle et +echelle. Renvoie (valeurs, symboles)."""
    pas = 2 * echelle / (2**bits - 1)
    sym = np.clip(np.round(x / pas), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1).astype(int)
    return sym * pas, sym


# ---------------------------------------------------------------------------
# Les trois méthodes
# ---------------------------------------------------------------------------
def methode_contours(img, D, p):
    h, w = img.shape
    n = h * w
    g, masque = extraire_contours(img, D, p)
    gx, gy = g[:n][masque], g[n:][masque]
    echelle = max(np.abs(gx).max(), np.abs(gy).max())
    gxq, sx = quantifier(gx, BITS_VALEUR, echelle)
    gyq, sy = quantifier(gy, BITS_VALEUR, echelle)
    gq = np.zeros(2 * n)
    gq[:n][masque] = gxq
    gq[n:][masque] = gyq
    u = reconstruire(D, gq, img.mean(), n).reshape(h, w)
    m = int(masque.sum())

    M = masque.reshape(h, w)
    bits = dict(
        naif=3 * m * 64 + 64,  # l'ancien calcul : 3 nombres de 64 bits par pixel
        simple=n + 2 * m * BITS_VALEUR + 2 * BITS_REEL,
        entropique=entropie_masque_conditionnelle(M) + entropie_totale(np.concatenate([sx, sy]))
                   + 2 * BITS_REEL,
    )
    details = dict(
        masque_brut=n,
        masque_H=n * entropie_binaire(m / n),
        masque_Hcond=entropie_masque_conditionnelle(M),
        masque_zlib=8 * len(zlib.compress(np.packbits(M).tobytes(), 9)),
        valeurs_simple=2 * m * BITS_VALEUR,
        valeurs_H=entropie_totale(np.concatenate([sx, sy])),
    )
    return u, erreur_relative(u, img), bits, details


def entropie_binaire(p):
    if p in (0, 1):
        return 0.0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def methode_svd(img, k, precision=BITS_VALEUR):
    h, w = img.shape
    U, s, Vt = np.linalg.svd(img, full_matrices=False)
    A = U[:, :k] * s[:k]   # h × k
    B = Vt[:k, :]          # k × w
    # Chaque colonne de A et chaque ligne de B est quantifiée avec sa propre échelle.
    Aq = np.empty_like(A)
    Bq = np.empty_like(B)
    symboles = []
    for j in range(k):
        Aq[:, j], sa = quantifier(A[:, j], precision, np.abs(A[:, j]).max())
        Bq[j, :], sb = quantifier(B[j, :], precision, np.abs(B[j, :]).max())
        symboles += [sa, sb]
    approx = Aq @ Bq
    bits = dict(
        naif=k * (h + w + 1) * 64,
        simple=k * (h + w) * precision + 2 * k * BITS_REEL,
        entropique=entropie_totale(np.concatenate(symboles)) + 2 * k * BITS_REEL,
    )
    return approx, erreur_relative(approx, img), bits


def methode_jpeg(img, qualite):
    tampon = io.BytesIO()
    Image.fromarray(np.round(img * 255).astype(np.uint8)).save(
        tampon, format="JPEG", quality=qualite, optimize=True)
    octets = tampon.getvalue()
    decode = np.asarray(Image.open(io.BytesIO(octets)), dtype=float) / 255
    return decode, erreur_relative(decode, img), 8 * len(octets)


def taille_png(img):
    tampon = io.BytesIO()
    Image.fromarray(np.round(img * 255).astype(np.uint8)).save(tampon, format="PNG", optimize=True)
    return 8 * len(tampon.getvalue())


def svd_meme_budget(img, budget, precision=BITS_VALEUR):
    """Plus grand rang de SVD dont le coût (comptage entropique) tient dans `budget` bits.

    Renvoie (k, approximation, erreur relative, bits). Si même le rang 1 dépasse le
    budget, renvoie le rang 1 (son coût est alors supérieur au budget).
    """
    meilleur = None
    for k in range(1, min(img.shape) + 1):
        approx, err, bits = methode_svd(img, k, precision)
        if bits["entropique"] > budget:
            break  # le coût croît avec le rang
        meilleur = (k, approx, err, bits["entropique"])
    if meilleur is None:
        approx, err, bits = methode_svd(img, 1, precision)
        meilleur = (1, approx, err, bits["entropique"])
    return meilleur


def meilleure_sous_budget(points, budget):
    """Plus petite erreur parmi les points (bits, erreur) qui tiennent dans le budget."""
    ok = [e for b, e in points if b <= budget]
    return min(ok) if ok else None
