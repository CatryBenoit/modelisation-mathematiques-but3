# Reconstruire une image à partir de ses seuls contours

> **Question :** si on ne garde d'une image que ses contours (l'endroit où l'intensité
> change, et de combien), peut-on retrouver l'image entière ? Et pour quelles images
> est-ce une bonne façon de la stocker, comparée à la SVD ?

Le projet relie trois TP du module :

| Outil | TP | Rôle dans le projet |
|---|---|---|
| Différences finies | TP3 | calculer le gradient de l'image, donc ses contours |
| Descente de gradient, seuil du pas 2/L, conditionnement | TP3 | reconstruire l'image |
| Puissance itérée, SVD | TP1 | trouver L ; méthode de compression à battre |
| Entropie, modèle de Markov | TP2 | mesurer honnêtement le coût de stockage |

## Principe

1. On calcule le gradient de l'image `D u` par différences finies avant.
2. On ne garde que les p % de pixels où ce gradient est le plus fort : leur position
   et leurs deux dérivées (gx, gy). On garde aussi la luminosité moyenne.
3. On reconstruit l'image `u` qui minimise
   `f(u) = 1/2 ||D u - g||²`,
   où `g` contient les contours gardés et vaut 0 partout ailleurs. Le gradient est
   `∇f(u) = Dᵀ(D u - g)` et la matrice `DᵀD` est le laplacien discret.
4. On compare, à nombre de bits égal, avec la SVD tronquée et avec JPEG.

**Pourquoi stocker la moyenne à part ?** Les images constantes sont dans le noyau de
`D` : ajouter une constante à `u` ne change pas `D u`. Les contours ne disent donc rien
de la luminosité moyenne. Comme `∇f` est toujours de moyenne nulle, la descente ne
modifie jamais la moyenne : on part d'une image grise à la bonne moyenne, et elle reste
juste.

## Organisation du projet

```
projet/
├── README.md
├── requirements.txt
├── code/
│   ├── contours.py              bibliothèque : toutes les fonctions mathématiques de base
│   ├── compression.py           mesure du coût en bits : contours, SVD, JPEG
│   ├── etape1_demarrage.py      le principe sur une image
│   ├── etape2_pourcentage.py    combien de contours faut-il garder ?
│   ├── etape3_pas.py            le seuil du pas 2/L
│   ├── etape4_conditionnement.py  pourquoi la descente est lente
│   ├── etape5_stockage.py       contours ou SVD, compté en bits
│   ├── etape6_types_images.py   quelles images marchent ?
│   ├── etape7_sans_intensite.py  position, direction, intensité : que faut-il garder ?
│   └── etape8_images_reelles.py  la règle de l'étape 6 sur de vraies images
├── images/                      les images d'entrée
└── figures/                     toutes les figures produites par les scripts
```

`contours.py` et `compression.py` ne se lancent pas : ce sont des bibliothèques que les
scripts d'étape importent. Chaque `etapeN_….py` est une expérience indépendante : il
affiche ses résultats dans le terminal et enregistre ses figures dans `figures/`.

| Fonction (dans `contours.py`) | Ce qu'elle fait | TP |
|---|---|---|
| `operateur_gradient` | construit la matrice creuse D des différences finies avant | TP3 |
| `extraire_contours` | garde les p % de pixels où ‖∇u‖ est le plus fort | TP3 |
| `f`, `grad_f` | la fonction à minimiser et son gradient Dᵀ(Du − g) | TP3 |
| `verifier_gradient` | compare `grad_f` à une différence finie centrée | TP3 |
| `puissance_iteree` | estime L = λ_max(DᵀD) par quotient de Rayleigh | TP1 |
| `descente` | la descente de gradient u ← u − η∇f(u) | TP3 |
| `reconstruire` | la solution exacte, par gradient conjugué (scipy) | — |
| `svd_tronquee` | l'approximation de rang k | TP1 |
| `valeurs_propres_exactes` | le spectre exact de DᵀD : 4 sin²(πk/2n) | TP1 / TP3 |

| Fonction (dans `compression.py`) | Ce qu'elle fait | TP |
|---|---|---|
| `entropie_totale` | nombre minimal de bits pour coder une suite de symboles | TP2 |
| `entropie_masque_conditionnelle` | entropie du masque sachant les voisins (modèle de Markov) | TP2 |
| `quantifier` | arrondit des valeurs sur 2^bits niveaux | — |
| `methode_contours`, `methode_svd`, `methode_jpeg` | reconstruisent l'image et comptent les bits | TP1 / TP2 / TP3 |

## Lancer le projet

Toutes les commandes se lancent depuis le dossier `projet/`.

```bash
pip install -r requirements.txt
python code/etape1_demarrage.py          # le principe sur une image (≈ 30 s)
python code/etape2_pourcentage.py        # combien de contours garder ? (≈ 8 s)
python code/etape3_pas.py                # le seuil du pas (≈ 30 s)
python code/etape4_conditionnement.py    # le conditionnement (≈ 1 min)
python code/etape5_stockage.py           # le coût de stockage en bits (≈ 8 s)
python code/etape6_types_images.py       # quelles images marchent ? (≈ 22 s)
python code/etape7_sans_intensite.py     # peut-on oublier l'intensité ? (≈ 1 min)
python code/etape8_images_reelles.py     # la règle sur de vraies images (≈ 1 min 30)
```

Chaque script accepte `--image chemin` pour tester une autre image. Les étapes 2, 3 et 5
acceptent aussi `--nom xxx`, qui ajoute un suffixe aux figures pour ne pas écraser les
précédentes. Exemple :

```bash
python code/etape2_pourcentage.py --image images/portrait.png --nom portrait
python code/etape5_stockage.py --image images/montagne.webp --largeur 192 --nom montagne
```

Testé avec Python 3.12, numpy 1.26, scipy 1.11, matplotlib 3.6, Pillow 10.2.
Les images sont réduites à 128 pixels de large (192 pour la montagne) pour que les
calculs restent rapides.

## Résultats

### 0. Vérifications de base (`etape1_demarrage.py`)

- Le gradient de `f` calculé à la main est comparé à une différence finie centrée :
  écart relatif de 1e-9, donc correct.
- Sur Grace Hopper (150 × 128, 10 % de contours), la descente de gradient (20 000
  itérations) et le gradient conjugué de scipy ont la même erreur par rapport à
  l'image d'origine (0,244). Pas la même reconstruction pour autant : après 20 000
  itérations, la descente est encore à 3 % de la solution exacte.

![reconstructions](figures/etape1_reconstructions.png)

### 1. Combien de contours faut-il garder ? (`etape2_pourcentage.py`)

| % de contours gardés | 1 % | 2 % | 5 % | 10 % | 20 % | 50 % |
|---|---|---|---|---|---|---|
| Erreur, Grace Hopper | 0,558 | 0,529 | 0,421 | 0,244 | 0,097 | 0,035 |

![étape 2](figures/etape2_images.png)

- L'erreur baisse peu jusqu'à 5 %, puis chute entre 5 et 20 %. Tant que les contours
  sont des points isolés, ils ne ferment aucune zone : la couleur « fuit », et la veste
  ne devient pas noire. Une zone ne se remplit correctement que quand son contour est
  fermé.
- Le seuil garde les plus forts contrastes, pas ce qui compte pour reconnaître
  quelqu'un : à 1 %, on garde les étoiles du drapeau, et le visage n'apparaît qu'à 10 %.
- Sur le portrait, dont le fond est flou, on reconnaît la personne dès 5 % : il n'y a
  presque aucun contour dans le fond, donc tout le « budget » va au visage.

**Piège de mesure :** l'erreur relative dépend de la luminosité de l'image. Une image
grise uniforme a déjà une erreur de 0,66 pour Grace Hopper, mais seulement de 0,34
pour la montagne, qui est très claire à cause de la neige. Rapportée à cette image
grise, l'erreur à 10 % vaut 0,37 pour Grace Hopper et 0,70 pour la montagne. La
montagne est donc bien plus mal reconstruite, alors que les erreurs brutes se
ressemblent (0,244 et 0,239).

### 2. Le seuil du pas (`etape3_pas.py`)

À chaque itération, l'erreur `e = u - u*` est multipliée par `I - η DᵀD`. Dans la
direction d'un vecteur propre de valeur propre λ, elle est donc multipliée par
`(1 - ηλ)`. Il y a divergence si `η > 2/λ_max`.

Pour nos différences finies, les valeurs propres de `DᵀD` sont connues exactement :
`4 sin²(πk/2h) + 4 sin²(πl/2w)`. On trouve λ_max = 7,99896.

| Pas | Facteur théorique \|1 − ηλ_max\| | Facteur mesuré | Résultat |
|---|---|---|---|
| 0,5/L | 0,50 | 0,9999 | converge |
| 1/L | 0,001 | 0,9999 | converge |
| 1,9/L | 0,90 | 0,9999 | converge, en oscillant |
| 2/L | 1,0022 | — | converge pendant 2000 itérations, puis diverge |
| 2,01/L | 1,0122 | 1,0122 | diverge |
| 2,05/L | 1,0523 | 1,0522 | diverge |
| 2,5/L | 1,5028 | 1,5012 | diverge |

![étape 3](figures/etape3_pas.png)

- Quand ça diverge, le facteur mesuré est exactement le facteur théorique.
- **Le cas 2/L est un piège.** La puissance itérée calcule un quotient de Rayleigh,
  toujours inférieur ou égal à λ_max : avec 500 itérations, elle donne L = 7,990 au
  lieu de 7,999. Le pas 2/L est donc légèrement au-dessus du vrai seuil. La divergence
  est si lente (facteur 1,0022) qu'elle n'apparaît qu'après 2000 itérations : l'erreur
  vaut 0,24 à l'itération 2000, puis 35 000 à l'itération 8000. Il faut garder une
  marge, par exemple 1,9/L.
- La divergence prend la forme d'un damier qui change de signe à chaque itération
  (cos(e₂₀₀, e₂₀₁) = −1), car le vecteur propre de λ_max est un damier et que
  `1 − ηλ_max < −1`.

![damier](figures/etape3_damier.png)

### 3. Le conditionnement (`etape4_conditionnement.py`)

Quand ça converge, le facteur mesuré vaut 0,9999 quel que soit le pas. La vitesse est
fixée par la plus petite valeur propre non nulle μ ≈ π²/n², où n est le plus grand côté
de l'image. Le nombre d'itérations varie donc comme 1/μ ∝ n².

| Taille | Conditionnement | Descente (mesuré) | Descente (théorie) | Gradient conjugué |
|---|---|---|---|---|
| 28 × 24 | 634 | 950 | 1 262 | 51 |
| 75 × 64 | 4 558 | 7 520 | 9 565 | 138 |
| 150 × 128 | 18 236 | 30 990 | 39 234 | 278 |
| 450 × 384 | 164 139 | (trop long) | 359 668 | 865 |

Le tableau donne le nombre d'itérations pour arriver à 1 % de la solution exacte.

En échelle log-log, on mesure les pentes suivantes :

| Quantité | Pente mesurée | Théorie |
|---|---|---|
| Conditionnement | 2,00 | 2 |
| Itérations de la descente | 2,12 | 2 |
| Itérations du gradient conjugué | 1,05 | 1, car √conditionnement ∝ n |

![étape 4](figures/etape4_iterations.png)

**Intuition :** `DᵀD` est le laplacien. À chaque itération, un pixel ne « voit » que ses
4 voisins, donc l'information part des contours et avance d'un pixel à la fois, comme
de la chaleur qui diffuse. Pour traverser une zone de taille n, il faut de l'ordre de n²
itérations. On le voit sur la figure : les petites zones (le col, la cravate) sont
remplies dès l'itération 100, les grandes (la veste) seulement vers l'itération 10 000.

![remplissage](figures/etape4_remplissage.png)

### 4. Le coût de stockage, en bits (`etape5_stockage.py`)

Au départ, on comptait 3 nombres de 64 bits par pixel de contour. À 10 % de contours,
ça fait 19,2 bits par pixel (bpp), alors que l'image brute en coûte 8. Ce calcul était
très défavorable aux contours, donc on recompte.

**La position des contours** (Grace Hopper, 10 %) :

| Codage | bpp |
|---|---|
| masque de 0 et de 1 | 1,00 |
| entropie H(p), chaque pixel indépendant | 0,47 |
| entropie sachant le voisin de gauche et le voisin du haut (Markov, TP2) | **0,28** |
| zlib (vrai compresseur) | 0,43 |

Comme les contours forment des courbes, connaître les voisins rend chaque pixel plus
prévisible.

**Les valeurs gx et gy** sont quantifiées sur 8 bits : elles coûtent 1,49 bpp, soit 5 fois
plus que la position.

**Résultat à budget égal** (comptage entropique) : avec l'ancien calcul, la SVD gagnait
toujours. Avec le nouveau, les contours la battent sur Grace Hopper à partir de 15 %,
mais ni sur le portrait, ni sur la montagne. JPEG reste nettement devant partout.

Cette comparaison garde 8 bits par valeur pour les deux méthodes. Le résultat 6 montre que
ce choix compte beaucoup, et nuance cette conclusion.

![étape 5](figures/etape5_debit_erreur.png)

### 5. Quelles images se reconstruisent bien ? (`etape6_types_images.py`)

On compare, à budget égal (celui des contours à 10 %), des images fabriquées et les
trois photos. La **concentration** est la part de l'énergie du gradient ‖∇u‖² portée
par les pixels gardés.

| Image | Concentration | Contours | SVD | JPEG |
|---|---|---|---|---|
| Logo (formes unies) | 100 % | **0,002** | 0,194 | 0,067 |
| Portrait réduit à 4 gris | 100 % | **0,002** | 0,237 | 0,141 |
| Texte | 99 % | 0,031 | 0,058 | **0,016** |
| Grace Hopper | 84 % | 0,244 | 0,183 | **0,057** |
| Portrait | 76 % | 0,235 | 0,123 | **0,049** |
| Montagne | 55 % | 0,240 | 0,100 | **0,049** |
| Dégradé doux | 25 % | 0,218 | 0,004 | **0,003** |
| Bruit | 30 % | 0,490 | 0,395 | **0,313** |

![galerie](figures/etape6_galerie.png)
![concentration](figures/etape6_concentration.png)

- **Les contours gagnent quand l'image est faite de zones unies séparées par des bords
  nets.** Ils battent alors même JPEG, qui fait des halos autour des bords nets. Entre
  deux contours, notre modèle ne sait faire qu'une zone sans variation, puisque le
  gradient y vaut 0 : c'est exactement ce qu'est un logo.
- **Le portrait réduit à 4 gris est la meilleure démonstration** : c'est la même photo
  que le portrait, mais le gagnant s'inverse complètement (contours 0,002 contre 0,235).
  Ce n'est pas le sujet de l'image qui compte, c'est sa structure.
- **Sur le dégradé, c'est l'inverse.** Il n'y a aucun bord, donc les contours ne donnent
  qu'un gris plat, alors que la SVD est presque parfaite (l'image est presque de rang 1).
- **Le bruit est incompressible pour toutes les méthodes** (Shannon, TP2).

### 6. Peut-on oublier l'intensité des contours ? (`etape7_sans_intensite.py`)

Les valeurs gx et gy coûtent cher. On retire donc l'information petit à petit, avec 10 % de
contours :
- **complet** : gx et gy sur 8 bits ;
- **direction** : seulement le sens du contour (8 directions), avec la même intensité partout ;
- **position** : seulement l'endroit. On ne sait plus de quel côté est le clair.

| Image | Image grise | Position | Direction | Complet |
|---|---|---|---|---|
| Grace Hopper | 0,658 | 0,658 (0,28 bpp) | **0,232 (0,57 bpp)** | 0,244 (1,78 bpp) |
| Portrait | 0,580 | 0,563 (0,29 bpp) | 0,255 (0,59 bpp) | 0,235 (1,72 bpp) |
| Montagne | 0,343 | 0,342 (0,42 bpp) | **0,226 (0,68 bpp)** | 0,240 (1,91 bpp) |
| Logo | 0,405 | 0,403 (0,12 bpp) | 0,161 (0,22 bpp) | **0,002 (0,35 bpp)** |
| Portrait 4 gris | 0,640 | 0,622 (0,60 bpp) | 0,125 (1,23 bpp) | **0,002 (1,40 bpp)** |

![étape 7](figures/etape7_images.png)

- **La position seule ne donne rien** : à peine mieux qu'une image grise. Sans savoir de quel
  côté est le clair, on ne peut pas remplir les zones.
- **La direction suffit presque sur les photos**, pour environ 3 fois moins de bits. À 10 %,
  l'erreur vient surtout des contours jetés, pas de la précision de ceux qu'on garde.
- **Sur le logo, l'intensité est indispensable** : tous les contours sont gardés, donc
  l'intensité est la seule information qui manque.
- **Avec la direction seule, garder plus de contours finit par dégrader l'image** : sur Grace
  Hopper, l'erreur passe de 0,232 à 10 % de contours à 0,312 à 30 %. Les contours faibles
  qu'on ajoute reçoivent la même intensité que les forts.

**Contrôle :** l'intensité commune est choisie pour minimiser l'erreur, ce qui avantage
« direction ». En donnant le même réglage à « complet », on obtient 0,238 pour Grace Hopper
et 0,233 pour la montagne. « Direction » reste devant, mais de très peu.

**Quelle précision pour gx et gy ?** Avec 20 % de contours, face à une SVD qui choisit elle
aussi sa meilleure précision (Grace Hopper) :

| Précision | Bits par pixel | Contours | SVD au même budget |
|---|---|---|---|
| 2 bits | 0,78 | 0,274 | **0,216** |
| 3 bits | 1,23 | **0,122** | 0,170 |
| 4 bits | 1,64 | **0,104** | 0,138 |
| 5 bits | 2,05 | **0,098** | 0,116 |
| 8 bits | 3,22 | 0,097 | **0,079** |

![précision](figures/etape7_precision.png)

- **8 bits, c'est du gaspillage** : avec 5 bits, l'erreur est la même et on économise un tiers
  du stockage.
- **Cela corrige le résultat 4.** Face à une SVD bien réglée, les contours sur 8 bits perdent,
  même sur Grace Hopper. Ils gagnent avec 3 à 5 bits par valeur. Sur le portrait et la
  montagne, la SVD gagne à toutes les précisions testées.

### 7. La règle marche-t-elle sur de vraies images ? (`etape8_images_reelles.py`)

Au résultat 5, les images favorables aux contours étaient fabriquées exprès. On en avait tiré
une règle : les contours battent la SVD quand la concentration dépasse environ 90 %. On la
teste sur trois images qu'elle n'a jamais vues, **sans changer le seuil**. La SVD choisit ici
sa meilleure précision, et l'image fait 128 pixels de large.

| Image (10 % de contours) | Concentration | Prévu | Contours | SVD | JPEG |
|---|---|---|---|---|---|
| Logo de l'IUT | 97 % | contours | 0,092 | 0,117 | **0,033** |
| Dessin d'oiseau | 100 % | contours | 0,007 | 0,036 | **0,001** |
| Photo de perroquet | 80 % | SVD | 0,250 | 0,056 | **0,024** |

![étape 8](figures/etape8_images.png)

- **Entre contours et SVD, la règle prédit bien le gagnant** : 16 fois sur 18, en faisant
  varier le pourcentage de contours de 2 à 30 %. Ces 18 essais ne viennent que de 3 images,
  donc ils ne sont pas indépendants.
- **Elle se trompe deux fois, sur le perroquet**, à 20 et 30 % de contours. La concentration
  atteint 96 %, mais la SVD reste presque 6 fois meilleure.
- **Pourquoi ?** 93 à 97 % de l'erreur se trouve alors dans les 0,23 % de fréquences les plus basses :
  c'est le fond flou. Un dégradé lent a un gradient minuscule en chaque pixel, donc il ne pèse
  presque rien dans la concentration. Mais additionné sur toute l'image, il fait une grande
  différence de luminosité. Ce sont les directions de petite valeur propre de DᵀD, celles qui
  ralentissaient déjà la descente (résultat 3).
- **Une concentration élevée ne suffit donc pas** : il faut aussi que l'image n'ait pas de
  grand dégradé lent.
- **Face à JPEG, c'est plus serré que sur les images fabriquées.** JPEG gagne toujours sur le
  dessin et la photo. Sur le logo, il gagne jusqu'à 10 % de contours, puis les contours passent
  devant à 15 % (0,014 contre 0,019) et 20 % (0,006 contre 0,014), avant une égalité à 30 %.
  Le logo fabriqué du résultat 5 avait des bords parfaitement nets. Le vrai a des bords lissés : 36 % de ses pixels ont un gradient non
  nul, contre 4 % pour le logo fabriqué.
- **La taille compte.** Pour le logo à 10 % de contours, l'erreur passe de 0,217 (64 pixels) à
  0,008 (256 pixels), juste devant JPEG (0,010). Plus l'image est grande, plus les bords
  occupent une petite part des pixels.

![règle](figures/etape8_regle.png)

**Un piège rencontré :** le fond du logo est transparent, et ses pixels transparents sont codés
en noir. Sans précaution, le disque noir se confond avec le fond, sans aucun message d'erreur.
`charger_image` pose maintenant ces images sur un fond blanc.

## Conclusion

Reconstruire une image à partir de ses contours fonctionne, et les mathématiques du
cours expliquent ce qu'on observe :
- le seuil du pas est prédit par λ_max, jusqu'au facteur de divergence ;
- la lenteur de la descente vient du conditionnement, qui croît en n² ;
- le coût de stockage se mesure avec l'entropie.

Ce n'est pas une bonne méthode de compression pour les photos : la SVD et surtout JPEG
font mieux, sauf sur Grace Hopper, où les contours battent la SVD si on règle bien la
précision des valeurs.

En revanche, elle bat nettement la SVD sur les images faites de zones unies ou de traits
(logo, dessin, image à quelques niveaux de gris), à condition de garder assez de contours.
Elle bat aussi JPEG sur les images fabriquées à zones unies, et parfois sur le vrai logo, mais
pas sur le dessin.

La concentration de l'énergie du gradient dans les contours prédit bien le gagnant entre
contours et SVD, sauf quand l'image contient un grand dégradé lent.

## Limites et regard critique

- **L'erreur relative ne dit pas tout.** Sur Grace Hopper, la SVD a une erreur plus
  faible (0,183 contre 0,244, au même budget de bits), mais à l'œil la reconstruction par contours paraît plus
  propre, avec des bords nets et sans rayures. Nous n'avons pas utilisé de mesure
  perceptive (comme le SSIM).
- **L'erreur relative dépend de la luminosité** (voir le résultat 1). Elle ne permet pas
  de comparer directement des images différentes.
- **La descente de gradient est trop lente en pratique.** Pour les grosses expériences,
  nous avons utilisé le gradient conjugué de scipy, qui arrive à la même solution. La
  descente n'a pas été lancée au-delà de 128 pixels de large : il faudrait environ
  360 000 itérations pour 384 pixels.
- **Le comptage « entropique » est une borne théorique**, pas un vrai fichier. JPEG, lui,
  est un vrai fichier, en-tête compris, ce qui le désavantage sur des images aussi
  petites.
- **Les réglages peuvent changer le gagnant** (résultat 6). La précision a été étudiée à 10 et
  20 % de contours, sur les trois photos seulement. On pourrait aussi prédire les valeurs le
  long du contour au lieu de les coder une par une.
- **Le seuil des « p % » n'est pas exact** quand beaucoup de pixels ont le même gradient
  (image à quelques niveaux de gris) : on en garde alors plus que p %. Le budget de bits
  tient compte de ce qui est vraiment gardé.
- **La règle des 90 % repose sur peu d'images** : 8 pour la trouver, 3 pour la tester. Il en
  faudrait beaucoup plus pour fixer le seuil avec confiance.
- **Seulement des images en niveaux de gris et de petite taille.**

## Utilisation de l'IA

Le code de ce projet a été écrit avec l'aide de Claude (Anthropic) : le script de départ
et les scripts des étapes 2 à 8. L'IA a aussi proposé une première version du plan des étapes,
que j'ai beaucoup modifiée, et une première interprétation des résultats.

**Ce que j'ai fait et vérifié moi-même :** la réalisation du plan du projet, la vérification du code et des résultats, et l'interprétation des résultats, avec l'aide de Claude.

## Sources des images

Ces images sont utilisées uniquement dans un cadre éducatif, pour ce projet. Les droits restent
à leurs auteurs.

- Grace Hopper : image d'exemple fournie avec matplotlib (`grace_hopper.jpg`).
- Portrait : *(à compléter : d'où vient la photo)*.
- Montagne : *(à compléter : photographe et lien ; une signature est visible en bas à
  droite de l'image)*.
- Logo : [IUT Nord Franche-Comté](https://www.iut-nfc.univ-fcomte.fr/).
- Oiseau : dessin tiré de « [Comment dessiner un oiseau, avec David
  Sibley](https://www.courrierinternational.com/stories/tuto-comment-dessiner-un-oiseau-avec-david-sibley_207397_1) »,
  Courrier international / The New York Times. *(à compléter : vérifier le nom de
  l'auteur du dessin dans l'article)*
- Perroquet : photo de kuritafsheen77, [Magnific (anciennement
  Freepik)](https://www.magnific.com/fr/photos-gratuite/vue-cote-aras-ecarlate-vue-pres-tete-ara-ecarlate_27271706.htm).
