#!/usr/bin/env bash
# Test de bout en bout sur de fausses bases (sans GPU, sans téléchargement) : environ 3 minutes.
#   bash tests/smoke_test.sh
# Variables possibles : PYTHON (interpréteur), JOBS (étapes en parallèle, 4 par défaut), GARDER=1 (garder les fichiers).
# Le journal d'une étape qui échoue est affiché.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
JOBS=${JOBS:-4}
T=$(mktemp -d)
R="$T/runs"
export ASL_DATA="$T/data" PYTHONPATH=src PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1
mkdir -p "$T/logs" "$R"

etape () {  # etape <nom> <commande>
  local nom=$1 debut=$SECONDS; shift
  if "$@" > "$T/logs/$nom.log" 2>&1; then echo "  ok     $nom ($((SECONDS - debut)) s)"
  else echo "  ÉCHEC  $nom"; tail -15 "$T/logs/$nom.log"; touch "$T/echec"; fi
}
lancer () { while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 0.2; done; etape "$@" & }
attendre () { wait; if [[ -e $T/echec ]]; then echo "Échec, journaux dans $T/logs"; exit 1; fi; }

echo "Bases"
etape fausses_bases $PY tests/make_fake_bases.py "$T/raw"
for b in asl_alphabet asl_alphabet_test sign_mnist ieee_static massey asl_hg; do
  lancer "base_$b" $PY -m asl.bases prepare "$b" --raw "$T/raw/$b"
done
for b in synthetic_asl_train synthetic_asl_test; do
  lancer "base_$b" $PY -m asl.bases prepare "$b" --raw "$T/raw/synthetic_asl"
done
for b in asl_letters_valid asl_letters_test; do
  lancer "base_$b" $PY -m asl.bases prepare "$b" --raw "$T/raw/asl_letters"
done
attendre
lancer points_cles $PY tests/make_fake_bases.py points "$T/data/std" "$T/data/keypoints"
lancer manifeste $PY -m asl.bases manifest --out "$T/manifeste.csv" \
    --bases asl_alphabet synthetic_asl_train synthetic_asl_test asl_letters_valid asl_letters_test
attendre

echo "Entraînements"
IMG="--no-pretrained --img-size 64 --batch-size 32 --arch mobilenet_v3_small --out-dir $R --epochs 2 --workers 0 --no-latency"
KP="--input keypoints --train asl_alphabet --out-dir $R --workers 0 --no-latency"
VAL="synthetic_asl_test asl_letters_valid"
lancer image $PY -m asl.run --name image $IMG --train asl_alphabet --eval sign_mnist massey $VAL \
    --corruptions all --severities 1 5 --corruption-max-images 50
lancer mixup $PY -m asl.run --name mix_s0 $IMG --train asl_alphabet --eval massey --mix mixup --seed 0
lancer cutmix $PY -m asl.run --name mix_s1 $IMG --train asl_alphabet --eval massey --mix cutmix --seed 1
lancer multi_domaines $PY -m asl.run --name multi_domaines $IMG --manifest "$T/manifeste.csv" --augment strong --hflip \
    --two-phase-finetune --selection-metric score_50_50
lancer recadrage $PY -m asl.run --name recadrage $IMG --input crop --train asl_alphabet sign_mnist --eval ieee_static
lancer nouvelles_personnes $PY -m asl.run --name loso $IMG --epochs 1 --train massey --split subject --loso
lancer points $PY -m asl.run --name points $KP --eval sign_mnist massey $VAL --epochs 5 --suivi
lancer points_enrichis $PY -m asl.run --name points_enrichis $KP --kp-features enrichi --augment light --eval massey \
    --epochs 3 --scheduler cyclic --mlp-layers 1 --mlp-hidden 64 --no-mlp-batchnorm
lancer points_degrades $PY tests/fake_detector_run.py --name points_degrades $KP --epochs 2 --eval massey \
    --corruptions all --severities 3 --corruption-max-images 20
attendre

echo "Évaluations et synthèses"
lancer evaluer_image $PY -m asl.evaluate --run "$R/image" --bases ieee_static
lancer evaluer_points $PY -m asl.evaluate --run "$R/points_enrichis" --bases ieee_static
lancer ensemble $PY -m asl.ensemble --runs "$R/mix_s0" "$R/mix_s1" --out "$R/_ensemble"
lancer combinaison $PY -m asl.combine --image "$R/image" --keypoints "$R/points" --out "$R/_combinaison"
lancer hybride $PY -m asl.combine --image "$R/image" --keypoints "$R/points" --calibrer $VAL --out "$R/hybride"
lancer etude_mlp $PY scripts/etude_mlp.py --runs "$T/etude" --out "$T/etude_res" --figures "$T/etude_res" \
    --graines 2 --confirmer 2 --epochs 1 --jobs 2
lancer figure_bases $PY scripts/figure_bases.py --out "$T/bases.jpg"
lancer figure_robustesse $PY scripts/figure_robustesse.py --out "$T/robustesse.pdf"
attendre
lancer synthese $PY -m asl.summarize --runs "$R"
lancer erreurs $PY -m asl.analysis erreurs --run "$R/image" --set "massey/toute_la_base"
lancer chute $PY -m asl.analysis chute --run "$R/image" --de "asl_alphabet/test" --vers "massey/toute_la_base"
lancer comparer $PY -m asl.analysis comparer --runs "$R/image" "$R/points" "$R/hybride" --set "massey/toute_la_base"
lancer gradcam $PY -m asl.analysis gradcam --run "$R/image" --set "massey/toute_la_base" -n 4
attendre
if [[ -n ${GARDER:-} ]]; then echo "Tout fonctionne (${SECONDS} s), fichiers dans $T"
else rm -rf "$T"; echo "Tout fonctionne (${SECONDS} s)"; fi
