# Modélisations mathématiques (BUT3)

Ce dépôt contient deux parties séparées :

- **[`tp/`](tp/)** : les solutions des trois TP du module ;
- **[`projet/`](projet/)** : le projet personnel, « Reconstruire une image à partir de ses
  seuls contours ».

**Auteur :** *(à compléter : nom, groupe, et les autres membres s'il y en a)*

## Le projet

Si on ne garde d'une image que ses contours, peut-on retrouver l'image entière ? Et pour
quelles images est-ce une bonne façon de la stocker, comparée à la SVD ?

Tout est expliqué dans [`projet/README.md`](projet/README.md) : le principe, les résultats
et les limites. Pour le lancer :

```bash
cd projet
pip install -r requirements.txt
python code/etape1_demarrage.py
```

## Les TP

| TP | Solutions | QCM |
|---|---|---|
| TP1. Ce qu'une matrice sait faire | [notebook](tp/TP1_matrice_svd.ipynb) | [QCM](tp/QCM1_matrice_svd.ipynb) |
| TP2. La marche aléatoire | [notebook](tp/TP2_marche_aleatoire.ipynb) | [QCM](tp/QCM2_marche_aleatoire.ipynb) |
| TP3. Dériver, descendre, diverger | [notebook](tp/TP3_gradient_bifurcation.ipynb) | [QCM](tp/QCM3_gradient_bifurcation.ipynb) |

Les notebooks s'ouvrent avec Jupyter ou VS Code. La comparaison avec networkx, dans le TP2,
demande `pip install networkx scipy`. Les énoncés viennent du
[cours de Christophe Guyeux](https://cours.gclab.fr/modelisation/) (licence CC BY-NC-SA 4.0).

## Usage de l'IA

Le code du projet et les notebooks des TP ont été écrits avec l'aide de Claude (Anthropic).
Le détail, avec ce qui a été vérifié à la main, est dans
[`projet/README.md`](projet/README.md#utilisation-de-lia).
