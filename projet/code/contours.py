"""
Bibliothèque du projet : toutes les fonctions mathématiques de base.

Les scripts etape1_... à etape6_... importent ce fichier. Il ne se lance
pas tout seul.

Le problème
-----------
On garde d'une image u seulement ses contours g (son gradient, mis à 0
hors des p % de pixels où il est le plus fort), puis on cherche l'image
qui minimise
        f(u) = 1/2 * || D u - g ||²
où D est l'opérateur gradient (différences finies).

Lien avec les TP
----------------
  - operateur_gradient, extraire_contours : différences finies (TP3)
  - f, grad_f, verifier_gradient, descente : descente de gradient (TP3)
  - puissance_iteree : plus grande valeur propre, quotient de Rayleigh (TP1)
  - svd_tronquee : approximation de rang k (TP1)
  - valeurs_propres_exactes : spectre exact de DᵀD (seuil du pas, TP3)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # on enregistre les figures dans des fichiers
import matplotlib.cbook as cbook
import numpy as np
import scipy.sparse as sp
from PIL import Image
from scipy.sparse.linalg import cg

# ---------------------------------------------------------------------------
# 0. Dossiers du projet
# ---------------------------------------------------------------------------
RACINE = Path(__file__).resolve().parent.parent
DOSSIER_IMAGES = RACINE / "images"
DOSSIER_FIGURES = RACINE / "figures"


def figure(nom):
    """Chemin où enregistrer une figure : figures/<nom>."""
    DOSSIER_FIGURES.mkdir(exist_ok=True)
    return DOSSIER_FIGURES / nom


# ---------------------------------------------------------------------------
# 1. Charger l'image
# ---------------------------------------------------------------------------
def charger_image(chemin=None, largeur=128):
    """Image en niveaux de gris, valeurs dans [0, 1], redimensionnée."""
    if chemin is None:
        chemin = cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)
    img = Image.open(chemin)
    if "A" in img.getbands():
        # Fond transparent (logos) : on pose l'image sur du blanc. Sinon les pixels
        # transparents, souvent codés en noir, se confondent avec les formes noires.
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
    img = img.convert("L")
    hauteur = round(img.height * largeur / img.width)
    img = img.resize((largeur, hauteur), Image.LANCZOS)
    return np.asarray(img, dtype=float) / 255.0


# ---------------------------------------------------------------------------
# 2. L'opérateur gradient D (différences finies avant)
# ---------------------------------------------------------------------------
def difference_1d(n):
    """Matrice n×n : (Dv)[i] = v[i+1] - v[i], et 0 sur le dernier pixel."""
    D = sp.diags([-np.ones(n), np.ones(n - 1)], [0, 1], shape=(n, n), format="lil")
    D[n - 1, n - 1] = 0.0  # pas de voisin après le bord : dérivée nulle
    return D.tocsr()


def operateur_gradient(h, w):
    """D : image aplatie (h*w) -> [gx ; gy] (2*h*w).

    Les pixels sont rangés ligne par ligne : indice = i*w + j.
    gx = dérivée selon les colonnes (horizontale), gy = selon les lignes.
    """
    Dx = sp.kron(sp.identity(h), difference_1d(w))
    Dy = sp.kron(difference_1d(h), sp.identity(w))
    return sp.vstack([Dx, Dy]).tocsr()


# ---------------------------------------------------------------------------
# 3. Garder seulement les contours
# ---------------------------------------------------------------------------
def extraire_contours(u, D, pourcentage):
    """Garde les `pourcentage` % de pixels au gradient le plus fort.

    Renvoie g (gradient mis à 0 hors des contours) et le masque des pixels gardés.
    """
    n = u.size
    G = D @ u.ravel()
    gx, gy = G[:n], G[n:]
    norme = np.sqrt(gx**2 + gy**2)
    nb_gardes = max(1, int(round(n * pourcentage / 100)))
    seuil = np.sort(norme)[-nb_gardes]
    # « norme > 0 » : sur un dessin aux zones unies, il peut y avoir moins de
    # p % de pixels de contour. Sans ça, le seuil vaudrait 0 et on garderait
    # tous les pixels, y compris ceux où il ne se passe rien.
    masque = (norme >= seuil) & (norme > 0)
    g = np.concatenate([gx * masque, gy * masque])
    return g, masque


# ---------------------------------------------------------------------------
# 4. La fonction à minimiser et son gradient
# ---------------------------------------------------------------------------
def f(u, D, g):
    r = D @ u - g
    return 0.5 * r @ r


def grad_f(u, D, g):
    return D.T @ (D @ u - g)


def verifier_gradient(D, g, n, rng):
    """Compare grad_f à une différence finie centrée (comme au TP3)."""
    u = rng.random(n)
    d = rng.standard_normal(n)
    eps = 1e-4
    approx = (f(u + eps * d, D, g) - f(u - eps * d, D, g)) / (2 * eps)
    exact = grad_f(u, D, g) @ d
    return abs(approx - exact) / abs(exact)


# ---------------------------------------------------------------------------
# 5. Puissance itérée : plus grande valeur propre L de DᵀD (TP1)
# ---------------------------------------------------------------------------
def puissance_iteree(D, n, iterations=500, rng=None):
    rng = rng or np.random.default_rng(0)
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iterations):
        w = D.T @ (D @ v)
        lam = v @ w  # quotient de Rayleigh
        v = w / np.linalg.norm(w)
    return lam


# ---------------------------------------------------------------------------
# 6. Descente de gradient
# ---------------------------------------------------------------------------
def descente(D, g, u0, pas, iterations, u_ref=None):
    """u <- u - pas * grad_f(u). Renvoie u et l'historique des erreurs.

    erreurs[t] = ||u_t - u_ref|| / ||u_ref||  (si u_ref est donné).
    Remarque : grad_f est toujours de moyenne nulle (les constantes sont
    dans le noyau de D), donc la moyenne de u ne bouge jamais. C'est pour
    ça qu'on stocke la luminosité moyenne à part et qu'on part de là.
    """
    u = u0.copy()
    erreurs = []
    for _ in range(iterations):
        u = u - pas * grad_f(u, D, g)
        if u_ref is not None:
            erreurs.append(np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref))
        if not np.all(np.isfinite(u)) or np.abs(u).max() > 1e200:
            break  # ça a divergé, inutile de continuer
    return u, np.array(erreurs)


def erreur_relative(approx, vraie):
    return np.linalg.norm(approx - vraie) / np.linalg.norm(vraie)


# ---------------------------------------------------------------------------
# 7. SVD tronquée (TP1)
# ---------------------------------------------------------------------------
def svd_tronquee(img, k):
    U, s, Vt = np.linalg.svd(img, full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]


# ---------------------------------------------------------------------------
# 8. Solution exacte par gradient conjugué (scipy)
# ---------------------------------------------------------------------------
def reconstruire(D, g, moyenne, n):
    """Minimise 1/2 ||D u - g||² avec la moyenne imposée (gradient conjugué)."""
    A = D.T @ D
    b = D.T @ g
    u0 = np.full(n, moyenne)
    try:  # scipy >= 1.12 : « rtol », versions plus anciennes : « tol »
        u, _ = cg(A, b, x0=u0, rtol=1e-10, maxiter=5000)
    except TypeError:
        u, _ = cg(A, b, x0=u0, tol=1e-10, maxiter=5000)
    return u + (moyenne - u.mean())


# ---------------------------------------------------------------------------
# 9. Valeurs propres exactes de DᵀD
# ---------------------------------------------------------------------------
def valeurs_propres_exactes(h, w):
    """Valeurs propres de DᵀD, connues exactement pour nos différences finies.

    En 1D, DᵀD est la matrice tridiagonale du « laplacien de Neumann » ;
    ses valeurs propres sont 4 sin²(pi k / (2n)), k = 0..n-1.
    En 2D, les valeurs propres sont les sommes lambda_ligne + lambda_colonne.
    """
    ly = 4 * np.sin(np.pi * np.arange(h) / (2 * h)) ** 2
    lx = 4 * np.sin(np.pi * np.arange(w) / (2 * w)) ** 2
    lam_max = ly[-1] + lx[-1]
    mu = min(ly[1], lx[1])  # plus petite valeur propre non nulle
    return lam_max, mu
