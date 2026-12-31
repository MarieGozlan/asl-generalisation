# Protocole expérimental

Ce document donne les détails qui ne tiennent pas dans le [rapport](../rapport/rapport_cvpr.pdf) : ce qui est mesuré,
sur quelles images, avec quels réglages, et quelles données ont servi à faire chaque choix.

**Question.** Un modèle qui reconnaît les 24 lettres statiques de l'alphabet ASL sur une base garde-t-il ses
performances sur d'autres personnes et d'autres conditions de prise de vue ? Quelles approches améliorent cette
généralisation ?

## 1. Bases

`python -m asl.bases` ramène chaque base au format `data/std/<base>/<LETTRE>/<personne>__<fichier>`. On ne garde que les
**24 lettres statiques** : J et Z (qui demandent un mouvement) et les classes propres à certaines bases (*space*, *del*,
*nothing*, chiffres) sont écartées.

| Base | Nom dans le code | Images utilisées | Usage |
|---|---|---|---|
| ASL Alphabet | `asl_alphabet` | 1 000 par lettre | entraînement, validation, test par blocs |
| ASL Alphabet Test | `asl_alphabet_test` | 720 (30 par lettre) | test ; l'archive contient chaque image en double, une copie est retirée (MD5) |
| ASL-HG | `asl_hg` | 12 000 (500 par lettre), 10 personnes | test ; nouvelles personnes (LOSO) |
| Sign Language MNIST | `sign_mnist` | 7 172, partie test de la base | test, cas limite (28 × 28, niveaux de gris) |
| Synthetic ASL Alphabet | `synthetic_asl_train`, `synthetic_asl_test` | 21 600 et 2 400 | entraînement et validation multi-domaines |
| ASL Letters (Roboflow) | `asl_letters_valid`, `asl_letters_test` | 132 et 520 | validation et test multi-domaines, recadrées sur la main annotée (+ 15 %) |

Dans la partie multi-domaines, ASL-HG et Sign MNIST n'ont pas été limitées au même nombre d'images pour tous les
modèles ; le nombre exact est dans la colonne `n` de [`protocoles.csv`](../resultats/fusion_v3/protocoles.csv).

## 2. Trois niveaux d'évaluation

| Niveau | Ce qui change entre entraînement et test | Mise en œuvre |
|---|---|---|
| même base | rien (même personne, même décor) | ASL Alphabet, découpage aléatoire ou par blocs |
| nouvelle personne | la personne | ASL-HG, une personne en test à tour de rôle (LOSO) |
| autre base | la personne, le fond, la caméra, l'éclairage, le cadrage | entraînement sur ASL Alphabet, test sur les autres bases |

**Découpage par blocs** (`--split block`). Pour chaque lettre, les images sont triées par numéro, donc par ordre de prise
de vue, puis coupées en trois blocs contigus (70 / 15 / 15 %) séparés par 2 % d'images écartées. Avec 1 000 images par
lettre : 16 128 images d'entraînement, 3 456 de validation et 3 456 de test. Le découpage aléatoire (`--split random`)
sert seulement à montrer l'effet des quasi-doublons.

**Nouvelles personnes** (`--split subject --loso`). Chacune des 10 personnes passe une fois en test ; une autre sert de
validation, les 8 dernières d'entraînement.

**Multi-domaines** (`--manifest`). ASL Alphabet et Synthetic ASL Alphabet sont tirées à hauteur de 55 et 45 %. Le
manifeste écarte les images communes à deux bases (MD5) et les quasi-doublons (empreinte *dHash* de 64 bits, distance de
Hamming ≤ 4).

## 3. Quelles données ont servi à choisir quoi

| Choix | Fait sur |
|---|---|
| époque retenue, arrêt anticipé | validation : bloc de validation d'ASL Alphabet, ou personne de validation (LOSO) |
| époque retenue, multi-domaines | moyenne des F1 macro sur 2 400 images de synthèse et 132 photos de Roboflow (validation) |
| étapes et ordre de la cascade de détection | validation d'ASL Alphabet et partie entraînement de Sign MNIST |
| réglages du modèle à points clés | fixés avant l'étude des hyperparamètres (section 8), qui ne les change pas |
| règle de combinaison image + points clés (½, ½) | fixée à l'avance |
| poids α = 0,35 de l'hybride | validation multi-domaines (les deux mêmes jeux) |

Les bases de test ne servent à aucun de ces choix. Les techniques de régularisation sont comparées directement sur les
bases de test : les conclusions portent sur ces comparaisons, pas sur un modèle « vainqueur » choisi après coup.

## 4. Réglages d'entraînement

| | Image (entière ou recadrée) | Points clés | Multi-domaines |
|---|---|---|---|
| Modèle | ResNet-18 pré-entraîné (ImageNet), réseau entier ajusté | MLP 63 → 256 → 256 → 24, BatchNorm | voir [`runs_v3_fusion.sh`](../scripts/runs_v3_fusion.sh) |
| Optimiseur | AdamW, décroissance des poids 10⁻⁴ | idem | idem |
| Taux d'apprentissage | *one-cycle*, maximum 10⁻³ | *one-cycle*, maximum 3·10⁻³ | deux phases : 10⁻³ puis 10⁻⁴ (DINOv2 : 5·10⁻⁴ puis 5·10⁻⁵) |
| Taille des lots | 64 | 256 | 64 |
| Époques, arrêt anticipé | 5 (8 avec augmentation ou label smoothing), patience 3 | 80, patience 15 | 8 (2 + 6), patience 3 |
| Dropout | 0,2 | 0,2 (0,3 pour les points enrichis) | 0,2 |
| Label smoothing | 0 (0,1 en variante) | 0 | 0,05 avec les deux phases, 0 sinon |
| Entrée | complétée en carré, 224 × 224, normalisation ImageNet | 21 points centrés sur le poignet, divisés par la taille de la main | comme les images |

**Augmentations** (tirées à nouveau à chaque époque) :
- *légère* : recadrage aléatoire (80 à 100 % de la surface), rotation de ± 15° ;
- *forte* : en plus, luminosité et contraste (facteur de 0,5 à 1,5), saturation (0,6 à 1,4), teinte (± 0,05), niveaux de
  gris (15 % des images), flou gaussien (30 %, σ de 0,1 à 3) et effacement d'un rectangle (30 %, 2 à 15 % de la surface) ;
- *points clés* : rotation de ± 0,25 rad, échelle de 0,9 à 1,1, bruit gaussien d'écart-type 0,02.

Pas de retournement horizontal dans la première partie : il changerait une main droite en main gauche. La partie
multi-domaines l'utilise, avec un contrôle sans retournement.

## 5. Cascade de détection

MediaPipe est relancé jusqu'au premier succès, dans cet ordre ([`keypoints.py`](../src/asl/keypoints.py)) :

| Étape | Correction gamma | Marge ajoutée | Seuil de confiance |
|---|---|---|---|
| 1 | aucune | 0 | 0,3 |
| 2 | adaptée à l'image | 0 | 0,3 |
| 3 | 0,4 | 0 | 0,3 |
| 4 | aucune | 75 % | 0,3 |
| 5 | 0,4 | 50 % | 0,1 |
| 6 | aucune | 50 % | 0,1 |
| 7 | 0,4 | 0 | 0,1 |
| 8 | adaptée à l'image | 0 | 0,1 |

Le détecteur « simple » s'arrête à l'étape 1. La partie multi-domaines l'utilise.

## 6. Robustesse

Huit dégradations, sur le modèle d'ImageNet-C (Hendrycks et Dietterich, 2019), à cinq niveaux
([`corruptions.py`](../src/asl/corruptions.py)). La dégradation dépend de l'image et du niveau, pas du hasard
d'exécution : tous les modèles voient exactement les mêmes images dégradées. En mode points clés, la main est
**re-détectée** sur l'image dégradée.

| Dégradation | Niveau 1 | Niveau 3 | Niveau 5 |
|---|---|---|---|
| Flou gaussien (rayon, image de 200 pixels) | 0,6 | 2 | 4,5 |
| Flou de bougé (longueur en pixels, image de 200 pixels) | 3 | 10 | 22 |
| Sous-exposition (luminosité restante) | 60 % | 32 % | 14 % |
| Bruit gaussien (écart-type, sur 255) | 10 | 28 | 59 |
| Recadrage (part de chaque côté conservée) | 90 % | 70 % | 50 % |
| Occultation (surface masquée) | 5 % | 18 % | 38 % |
| Basse résolution (plus grand côté) | 64 px | 32 px | 16 px |
| Compression JPEG (qualité) | 30 | 12 | 5 |

- Une seule base d'entraînement : 480 images d'ASL-HG, niveau 3.
- Multi-domaines : 520 photos de Roboflow, niveaux 1, 3 et 5.

## 7. Mesures

- **Accuracy** et **F1 macro** sur toutes les images de test. En mode points clés, une image sans main détectée compte
  comme une erreur ; l'accuracy sur les seules images détectées est aussi enregistrée.
- Comparaisons principales : **3 graines** (initialisation, ordre des exemples), moyenne et écart-type. Le jeu de test
  par blocs est le même pour toutes les graines.
- Une seule graine : augmentation légère, Mixup, CutMix, référence à 8 époques, LOSO et partie multi-domaines. Une
  différence de moins de 3 points n'y est pas significative.
- Combinaisons ([`combine.py`](../src/asl/combine.py)) : les deux modèles sont comparés sur les mêmes images, avec le
  nombre de photos gagnées et perdues et la valeur p du test exact de McNemar.
- Latence : médiane sur 100 passages d'une image, sans compter MediaPipe.

## 8. Hyperparamètres du modèle à points clés

[`etude_mlp.py`](../scripts/etude_mlp.py) change un seul réglage à la fois autour de la référence (en gras), avec
3 graines par configuration : 28 configurations, 84 entraînements, à partir des seuls points clés (ni images ni GPU).
Les trois réglages qui gagnent le plus sur une base jamais vue sont ensuite réentraînés, avec la référence, sur 10
nouvelles graines (40 entraînements) : choisis parmi 27, ils pourraient devoir leur avance au hasard.

| Réglage | Valeurs |
|---|---|
| Taux d'apprentissage maximal | 3·10⁻⁴, 10⁻³, **3·10⁻³**, 10⁻², 3·10⁻² |
| Taille des lots | 32, 64, **256**, 1 024 |
| Neurones par couche cachée | 32, 64, **256**, 1 024 |
| Couches cachées | 0 (classifieur linéaire), 1, **2**, 4 |
| Dropout | 0, **0,2**, 0,5 |
| Décroissance des poids (*weight decay*) | 0, **10⁻⁴**, 10⁻², 1 |
| Label smoothing | **0**, 0,1, 0,2 |
| Évolution du taux d'apprentissage | ***one-cycle***, constante, demi-cosinus, par paliers, cyclique |
| BatchNorm | **avec**, sans |
| Augmentation des points | **sans**, avec |
| Arrêt anticipé | **après 15 époques sans progrès**, sans (80 époques) |

- Chaque configuration est comparée à la référence par un test de Dunnett, qui tient compte du nombre de comparaisons.
- La corrélation de rang de Spearman entre la validation et chaque jeu de test dit si la validation, faite sur la
  base d'entraînement, classe les réglages dans le même ordre que les bases jamais vues.

## 9. Où sont les expériences

| Section du rapport | Script | Résultats |
|---|---|---|
| 4.1 à 4.3, une seule base d'entraînement | [`runs_v3_local.sh`](../scripts/runs_v3_local.sh) puis [`synthese_v3.py`](../scripts/synthese_v3.py) | [`v3_generalisation/`](../resultats/v3_generalisation/) |
| 4.1 et 4.2, étude préliminaire (découpage aléatoire, hyperparamètres du modèle image) | [notebook Colab](../notebooks/projet_asl_colab.ipynb), sections 1 à 4 | [`v1/`](../resultats/v1/) et [`fusion_v2/`](../resultats/fusion_v2/) |
| 4.2, hyperparamètres du modèle à points clés | [`etude_mlp.py`](../scripts/etude_mlp.py) | [`etude_mlp/`](../resultats/etude_mlp/) |
| 4.4, multi-domaines | [`runs_v3_fusion.sh`](../scripts/runs_v3_fusion.sh) | [`fusion_v3/`](../resultats/fusion_v3/) |

## 10. Limites

- Une seule personne dans la base d'entraînement de la première partie ; dans ASL Alphabet Test, Sign MNIST et
  Roboflow, les personnes ne sont pas identifiées.
- Changer de base change plusieurs facteurs à la fois (personne, fond, résolution) : la chute ne s'attribue pas à une
  seule cause.
- Les dégradations artificielles ne remplacent pas de vraies photos difficiles.
- L'alphabet statique seulement : ni J, ni Z, ni mots.
