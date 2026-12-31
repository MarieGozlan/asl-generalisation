#!/usr/bin/env bash
# Runs de la partie multi-domaines du rapport (section 4.4), une graine, prévus pour un GPU (Colab T4).
# Les réglages sont ceux enregistrés avec les résultats (resultats/fusion_v3/protocoles.csv).
# Résultats dans runs/, synthèse : PYTHONPATH=src python -m asl.summarize --runs runs
#
# Prérequis : bases préparées (python -m asl.bases ..., voir README) :
#   asl_alphabet, synthetic_asl_train          entraînement (55 % réel, 45 % synthétique)
#   synthetic_asl_test, asl_letters_valid      validation : choix de l'époque et du poids alpha de l'hybride
#   asl_letters_test, asl_hg, sign_mnist       test
#
# Un run déjà terminé (results.json présent) est sauté : le script peut être relancé après une coupure.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
OUT=${OUT:-runs}
PY=${PYTHON:-python}
MANIFEST=${MANIFEST:-data/dataset_manifest.csv}
VALIDATION="synthetic_asl_test asl_letters_valid"
mkdir -p "$OUT"
[[ -f $MANIFEST ]] || $PY -m asl.bases manifest --out "$MANIFEST" --real-ratio 0.55

lancer () {
  local nom=$1; shift
  [[ -f $OUT/$nom/results.json ]] && return
  echo "$(date +%H:%M) $nom"
  $PY -m asl.run --name "$nom" --out-dir "$OUT" --manifest "$MANIFEST" --selection-metric score_50_50 "$@" \
      > "$OUT/$nom.log" 2>&1 || echo "  ÉCHEC, voir $OUT/$nom.log"
}

# Réseaux sur images : augmentation forte, 1 000 images par lettre. Avec --two-phase-finetune, le label
# smoothing vaut 0,05 par défaut ; sans, il est nul.
IMAGE="--augment strong --max-per-class 1000"
DEUX_PHASES="$IMAGE --two-phase-finetune --epochs 8"
lancer f_custom_cnn         --arch custom_cnn         $IMAGE --hflip --epochs 10
lancer f_mobilenetv3        --arch mobilenet_v3_large $DEUX_PHASES --hflip
lancer f_resnet18           --arch resnet18           $DEUX_PHASES --hflip
lancer f_effnet_b0          --arch efficientnet_b0    $DEUX_PHASES --hflip
lancer f_effnet_real_only   --arch efficientnet_b0    $DEUX_PHASES --hflip --train-domains asl_alphabet
lancer f_effnet_no_hflip    --arch efficientnet_b0    $DEUX_PHASES
lancer v3_dinov2_vits14_mlp --arch dinov2_vits14_mlp  $IMAGE --hflip --epochs 8 --freeze
lancer v3_dinov2_vits14_2p  --arch dinov2_vits14      $DEUX_PHASES --hflip --lr 5e-4
lancer v3_convnext_tiny     --arch convnext_tiny      $DEUX_PHASES --hflip

# Points clés enrichis (92 nombres) : détecteur simple, sans la cascade
for b in asl_alphabet synthetic_asl_train synthetic_asl_test asl_letters_valid asl_letters_test asl_hg sign_mnist; do
  $PY -m asl.keypoints extract "$b" --detector simple
done
lancer v3_keypoints_angles --input keypoints --kp-features enrichi --detector simple --augment light --dropout 0.3

# Robustesse sur Roboflow (8 dégradations, niveaux 1, 3 et 5), puis prédictions sur les bases de validation
for r in v3_dinov2_vits14_2p v3_convnext_tiny v3_keypoints_angles; do
  grep -q '"robustesse"' "$OUT/$r/results.json" || $PY -m asl.evaluate --run "$OUT/$r" --bases asl_letters_test \
      --corruptions all --severities 1 3 5 > "$OUT/robustesse_$r.log" 2>&1
done
for r in v3_convnext_tiny v3_keypoints_angles; do
  $PY -m asl.evaluate --run "$OUT/$r" --bases $VALIDATION
done

# Hybride : le poids alpha des points clés maximise la moyenne des F1 macro sur les deux bases de validation
$PY -m asl.combine --image "$OUT/v3_convnext_tiny" --keypoints "$OUT/v3_keypoints_angles" \
    --calibrer $VALIDATION --out "$OUT/v3_hybride_convnext_kp"
