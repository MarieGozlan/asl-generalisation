#!/usr/bin/env bash
# Runs de la partie « une seule base d'entraînement » du rapport (sections 4.1 à 4.3), lancés en local
# (Mac M-series, MPS) les 28 et 29/12/2026. Compter 25 à 40 minutes par modèle image, moins d'une par MLP.
# Résultats dans data/runs_local/, synthèse : PYTHONPATH=src python scripts/synthese_v3.py
#
# Prérequis : bases préparées (python -m asl.bases ...) et points clés extraits avec la cascade :
#   for b in asl_alphabet asl_alphabet_test sign_mnist asl_hg; do
#     python -m asl.keypoints extract $b --max-per-class 1000 --detector cascade; done
#
# Un run déjà terminé (results.json présent) est sauté : le script peut être relancé après une coupure.
# Pour l'arrêter proprement avant le run suivant : touch data/runs_local/STOP
cd "$(dirname "$0")/.."
export PYTHONPATH=src
OUT=data/runs_local
PY=${PYTHON:-python}
# Entraînement : 1 000 images par lettre d'ASL Alphabet, découpage par blocs (validation et test = autres blocs).
# Tests : ASL Alphabet Test (720 images), ASL-HG (500 par lettre, 10 personnes), Sign MNIST (7 172 images).
mkdir -p $OUT
COMMUN=(--train asl_alphabet --max-per-class 1000 --eval asl_alphabet_test sign_mnist asl_hg
        --eval-max-per-class 500 --workers 4 --out-dir $OUT)

lancer () {
  local nom=$1; shift
  [[ -f $OUT/STOP ]] && exit 0
  [[ -f $OUT/$nom/results.json ]] && return
  echo "$(date +%H:%M) $nom"
  $PY -m asl.run --name $nom "${COMMUN[@]}" "$@" > $OUT/$nom.log 2>&1 || echo "  ÉCHEC, voir $OUT/$nom.log"
}

for s in 0 1 2; do
  # Points clés MediaPipe (cascade de détection) + MLP, sans et avec augmentation des points
  lancer kp_cascadeF_s$s     --input keypoints --detector cascade --seed $s
  lancer kp_cascadeF_aug_s$s --input keypoints --detector cascade --augment light --seed $s
  # Référence : ResNet-18 pré-entraîné ImageNet, fine-tuning complet, sans augmentation (5 époques)
  # (la graine 0 s'appelle img_s0 dans nos résultats)
  lancer e3_image_s$s        --input image --seed $s
  # Augmentation forte (8 époques)
  lancer e4_aug_strong_s$s   --input image --augment strong --epochs 8 --seed $s
  # Image recadrée sur la main (boîte de la cascade), sans et avec augmentation forte
  lancer e3_crop_s$s         --input crop --detector cascade --seed $s
  lancer e4_crop_strong_s$s  --input crop --detector cascade --augment strong --epochs 8 --seed $s
  # Label smoothing 0,1 (8 époques), seul puis avec l'augmentation forte
  lancer e4_label_smooth_s$s --input image --label-smoothing 0.1 --epochs 8 --seed $s
  lancer e4_strong_ls_s$s    --input image --augment strong --label-smoothing 0.1 --epochs 8 --seed $s
  # Augmentation forte + fine-tuning en deux phases (dernière couche seule 2 époques, puis tout le réseau)
  lancer e4_strong_2phase_s$s --input image --augment strong --two-phase-finetune --label-smoothing 0 --epochs 8 --seed $s
done

# Techniques testées avec une seule graine
lancer e3_image_8ep_s0     --input image --epochs 8 --seed 0
lancer e4_aug_light_s0     --input image --augment light --epochs 8 --seed 0
lancer e4_strong_mixup_s0  --input image --augment strong --mix mixup  --epochs 8 --seed 0
lancer e4_strong_cutmix_s0 --input image --augment strong --mix cutmix --epochs 8 --seed 0

# Nouvelles personnes : chaque personne d'ASL-HG passe une fois en test (leave-one-subject-out), points clés
loso () {
  local nom=$1; shift
  [[ -f $OUT/$nom/loso_summary.json ]] && return
  $PY -m asl.run --name $nom --train asl_hg --max-per-class 500 --input keypoints --detector cascade \
      --split subject --loso --out-dir $OUT "$@" > $OUT/$nom.log 2>&1 || echo "  ÉCHEC, voir $OUT/$nom.log"
}
loso loso_kp_asl_hg
loso loso_kp_aug_asl_hg --augment light

# Robustesse sur ASL-HG : 8 dégradations au niveau 3, sur les modèles déjà entraînés
for r in {e3_image,e4_aug_strong,e4_label_smooth,e4_strong_ls}_s{0,1,2}; do
  [[ -d $OUT/$r ]] || continue
  grep -q '"robustesse"' $OUT/$r/results.json || $PY -m asl.evaluate --run $OUT/$r --bases asl_hg \
      --max-per-class 500 --corruptions all --severities 3 --corruption-max-images 480 > $OUT/robustesse_$r.log 2>&1
done

# Combinaison image + points clés (graines moyennées de chaque côté) ; règle « moyenne » fixée à l'avance
KP=($OUT/kp_cascadeF_s{0,1,2})
KPAUG=($OUT/kp_cascadeF_aug_s{0,1,2})
$PY -m asl.combine --image $OUT/e3_image_s{0,1,2}        --keypoints "${KP[@]}" --out $OUT/_combinaison_cascadeF
$PY -m asl.combine --image $OUT/e4_aug_strong_s{0,1,2}   --keypoints "${KP[@]}" --out $OUT/_combinaison_aug_strong_kp
$PY -m asl.combine --image $OUT/e4_aug_strong_s{0,1,2}   --keypoints "${KPAUG[@]}" --out $OUT/_combinaison_aug_strong_kpaug
$PY -m asl.combine --image $OUT/e4_crop_strong_s{0,1,2}  --keypoints "${KP[@]}" --out $OUT/_combinaison_crop_strong_kp
$PY -m asl.combine --image $OUT/e4_label_smooth_s{0,1,2} --keypoints "${KP[@]}" --out $OUT/_combinaison_label_smooth_kp
$PY -m asl.combine --image $OUT/e4_strong_ls_s{0,1,2}    --keypoints "${KP[@]}" --out $OUT/_combinaison_strong_ls_kp
