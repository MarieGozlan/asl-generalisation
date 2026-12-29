# Protocole expérimental

> Ce document décrit le plan expérimental complet. Ce qui a effectivement été lancé en V3 (bases, configurations,
> résultats) est résumé dans le [README](../README.md) et dans [`resultats/v3_generalisation/`](../resultats/v3_generalisation/).

Question étudiée : **un modèle qui reconnaît les 24 lettres statiques de l'alphabet ASL sur une base garde-t-il
ses performances sur d'autres personnes, d'autres fonds, d'autres conditions de prise de vue ? Et quelles
approches améliorent cette robustesse ?**

Toutes les expériences se lancent depuis `notebooks/projet_asl_colab.ipynb` ; chaque section ci-dessous
correspond à une section du notebook. Les résultats bruts sont dans `runs/<expérience>/results.json`, les
tableaux et figures de synthèse dans `runs/_synthese/`.

---

## 0. Données

### Bases utilisées

| Base | Source | Contenu | Personnes |
|---|---|---|---|
| ASL Alphabet | Kaggle `grassknoted/asl-alphabet` | 87 000 images 200×200, 29 classes | non documenté |
| ASL Alphabet Test | Kaggle `danrasband/asl-alphabet-test` | 870 images (30 par classe) | non documenté |
| Sign Language MNIST | Kaggle `datamunge/sign-language-mnist` | 34 627 images 28×28 en niveaux de gris, générées à partir de 1 704 photos | plusieurs, non identifiées |
| Massey | Barczak et al., 2011 | 2 425 images | 5 |
| Static Hand Gesture ASL | Pinto et al., 2019, IEEE DataPort | alphabet statique, 400×400 | 8 |
| ASL-HG | Mendeley Data | 36 000 images (A–Z, 0–9) | ~10, identifiant à vérifier |

### Format commun

`python -m asl.bases` ramène chaque base au format `data/std/<base>/<LETTRE>/<personne>__<fichier>`.
On ne garde que les **24 lettres statiques** : J et Z (qui demandent un mouvement), ainsi que les classes
propres à certaines bases (*space*, *del*, *nothing*, chiffres) sont écartées, pour que toutes les bases aient
exactement les mêmes classes.

> **À vérifier sur les vraies données.** Les règles de lecture des bases téléchargées à la main (lettre et
> personne dans le nom de fichier) ont été écrites d'après leur documentation, sans les fichiers. Le rapport
> affiché par `prepare` (images par lettre, liste des personnes) doit être cohérent avec la description de la
> base ; sinon, `inspect` montre des noms de fichiers et `prepare --label-regex/--person-regex` permet d'adapter.

---

## 1. Baseline et robustesse

**Modèles.** ResNet-18 (11,2 M paramètres) et MobileNetV3-Large, pré-entraînés sur ImageNet. La dernière
couche est remplacée par une couche à 24 sorties (précédée d'un dropout de 0,2) et **tout le réseau est
ajusté** (fine-tuning complet).

**Entraînement.** Entropie croisée, AdamW (décroissance des poids 10⁻⁴), taux d'apprentissage maximal 10⁻³
avec un schéma *one-cycle*, batch de 64, images 224×224 normalisées avec les statistiques d'ImageNet,
5 epochs au plus, arrêt anticipé après 3 epochs sans progrès en validation. On garde les poids du meilleur
epoch **en validation** ; le test n'est utilisé qu'une fois, à la fin. Pas d'augmentation à cette étape.

**Découpages** (70 / 15 / 15 %, lettre par lettre) :
- `random` : tirage aléatoire, comme dans la plupart des notebooks Kaggle ;
- `block` : images triées par numéro, blocs contigus (début → train, milieu → validation, fin → test) avec une
  marge de 2 % écartée entre les blocs. Si les photos sont prises en rafale, deux images voisines quasi
  identiques ne peuvent plus être l'une en train, l'autre en test.

**Robustesse.** Le test est dégradé artificiellement, sur le modèle d'ImageNet-C (Hendrycks & Dietterich,
2019) : flou, flou de bougé, sous-exposition, bruit, recadrage (main en partie coupée), occultation, basse
résolution, compression JPEG ; niveaux 1, 3 et 5 (`python -m asl.analysis degradations` montre chaque
niveau). La dégradation dépend de l'image et du niveau, pas du hasard d'exécution : tous les modèles sont
évalués sur exactement les mêmes images dégradées.

**Métriques.** Accuracy, F1 macro (chaque lettre compte autant), matrice de confusion normalisée par ligne,
lettres les plus confondues.

**À commenter.**
1. L'écart entre `random` et `block` : que dit-il sur la base ?
2. ResNet-18 contre MobileNetV3 : l'écart de précision justifie-t-il l'écart de coût ?
3. Quelles dégradations font le plus mal ? Les dégradations artificielles reflètent-elles des difficultés
   réelles (à confronter à l'étape 2) ?

---

## 2. Généralisation

Trois niveaux de difficulté croissante :

| Protocole | Ce qui change entre entraînement et test | Dans les résultats |
|---|---|---|
| même base, découpage aléatoire ou par blocs | rien (mêmes personnes, mêmes conditions) | `meme_base_aleatoire`, `meme_base_blocs` |
| même base, **nouvelles personnes** | la personne | `meme_base_nouvelles_personnes` |
| **autre base** | la personne, le fond, la caméra, l'éclairage, le cadrage | `autre_base` |

- **2a. D'une base à l'autre** : entraînement sur chaque base, test sur toutes les autres → matrice
  `matrice_inter_bases_*.png`.
- **2b. Une base mise de côté** : entraînement sur toutes les bases sauf une, test sur celle-ci. On limite à
  1 000 images par lettre et par base pour que la plus grande base ne domine pas.
- **2c. Une personne mise de côté** (*leave-one-subject-out*) : dans les bases où la personne est connue,
  chaque personne passe une fois en test (une autre sert de validation) ; on rapporte moyenne et écart-type.
  Avec si peu de personnes, un seul découpage dépendrait trop de qui tombe en test.

**À commenter.** L'écart « même base → nouvelles personnes » mesure l'effet de la personne ; l'écart
« nouvelles personnes → autre base » celui des conditions de prise de vue. Plus de diversité à
l'entraînement (2b) réduit-il la chute ?

> Limite : changer de base change plusieurs choses à la fois (personnes, fond, résolution — Sign Language
> MNIST est en 28×28 niveaux de gris). La chute ne s'attribue pas à une seule cause.

---

## 3. Approches : image entière, recadrée, points clés

MediaPipe Hand Landmarker détecte la main et renvoie 21 points (poignet et 4 articulations par doigt).
Trois entrées sont comparées, **sur les mêmes images** (1 000 par lettre d'ASL Alphabet en entraînement,
500 par lettre au plus pour l'évaluation) :

- `image` : ResNet-18 sur l'image entière ;
- `crop` : ResNet-18 sur l'image recadrée autour de la main (boîte des 21 points + 25 % de marge ;
  image entière si la main n'est pas détectée) ;
- `keypoints` : perceptron multicouche (63 → 256 → 256 → 24, BatchNorm, dropout 0,3) sur les coordonnées
  **centrées sur le poignet et divisées par la taille de la main**. On ne supprime pas la rotation : en ASL,
  l'orientation distingue certaines lettres (H horizontal / U vertical, P et Q pointés vers le bas).

En mode points clés, une image sans main détectée compte comme une erreur (`accuracy`) ; l'accuracy sur les
seules images détectées est aussi donnée (`accuracy_mains_detectees`), ainsi que le **taux de détection**.
Pour la robustesse, la main est **re-détectée sur l'image dégradée** : une dégradation peut faire échouer
la détection, ce qui fait partie du résultat.

**À commenter.** Les points clés généralisent-ils mieux d'une base à l'autre ? À quel prix (images où la
main n'est pas détectée, lettres proches comme M/N ou A/E/S/T, que le squelette distingue mal) ?

---

## 4. Augmentation, régularisation, hyperparamètres

Même cadre que `e3_image`, en ne changeant **qu'un réglage à la fois** :
- augmentation `light` (recadrage aléatoire, rotation ±15°) et `strong` (+ couleurs, niveaux de gris, flou,
  effacement aléatoire). Jamais de retournement horizontal : il changerait une main droite en main gauche ;
- *transfer learning* (seule la dernière couche entraînée, `--freeze`) contre fine-tuning complet ;
- dropout 0,5 ; *label smoothing* 0,1 ; taux d'apprentissage 3·10⁻⁴ et 3·10⁻³ ; 10 epochs.

Puis la meilleure combinaison, entraînée sur plusieurs bases (comparable à 2b).

**À commenter.** Quels réglages améliorent la généralisation (autres bases) et pas seulement le score sur la
même base ? L'augmentation `strong` aide-t-elle contre les dégradations qu'elle imite (flou, couleurs) et
contre celles qu'elle n'imite pas (occultation, basse résolution) ?

---

## 5. Analyse

- `python -m asl.summarize` : tableaux et figures de synthèse ;
- `python -m asl.analysis erreurs` : galerie d'images mal classées ;
- `python -m asl.analysis chute` : rappel par lettre, même base contre autre base ;
- `python -m asl.analysis comparer` : plusieurs expériences lettre par lettre sur le même jeu.

**Plus tard** : une base de test faite avec nos propres mains, dont des photos volontairement difficiles
(floues, sombres, fonds chargés). Rangez les photos dans un dossier par lettre, nommez-les
`<prénom>_<condition>_<numéro>.jpg`, puis :

```
python -m asl.bases prepare nos_photos --raw <dossier> --person-regex "^(?P<person>[a-z]+)_"
python -m asl.evaluate --run runs/<expérience> --bases nos_photos
```

---

## Limites à mentionner

- Peu de personnes différentes dans la plupart des bases, et nombre de personnes non documenté pour la plus
  grande (ASL Alphabet) ;
- seulement l'alphabet statique (24 lettres), pas de mots ni de mouvement ;
- les dégradations artificielles ne remplacent pas de vraies photos difficiles ;
- un seul tirage aléatoire par configuration (sauf LOSO) : les petits écarts entre configurations ne sont pas
  forcément significatifs.
