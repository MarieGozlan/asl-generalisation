#!/usr/bin/env bash
# Test de bout en bout sur de fausses bases (sans GPU, sans téléchargement) : ~3 minutes.
#   bash tests/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
export ASL_DATA="$T/data" PYTHONPATH=src
python tests/make_fake_bases.py "$T/raw" > /dev/null
for b in asl_alphabet asl_alphabet_test sign_mnist ieee_static massey asl_hg; do
  python -m asl.bases prepare "$b" --raw "$T/raw/$b" | head -1
done
python -c "import sys; sys.path.insert(0, 'tests'); from make_fake_bases import fake_keypoints; fake_keypoints('$T/data/std', '$T/data/keypoints')" > /dev/null
C="--no-pretrained --img-size 64 --batch-size 32 --arch mobilenet_v3_small --out-dir $T/runs --epochs 2 --workers 0"
python -m asl.run --name img $C --train asl_alphabet --eval sign_mnist massey --corruptions all --severities 1 5 --corruption-max-images 50 | grep -E "TEST|AUTRE"
for s in 0 1; do python -m asl.run --name mix_s$s $C --train asl_alphabet --eval massey --mix mixup --seed $s | grep -E "TEST|AUTRE"; done
python -m asl.ensemble --runs "$T/runs/mix_s0" "$T/runs/mix_s1" --out "$T/runs/_ens" | tail -2
python -m asl.run --name kp --input keypoints --train asl_alphabet --eval massey --out-dir $T/runs --epochs 5 | grep -E "TEST|AUTRE"
python -m asl.combine --image "$T/runs/img" --keypoints "$T/runs/kp" | tail -2
python -m asl.run --name kp92 --input keypoints --kp-features enrichi --augment light --train asl_alphabet --eval massey --out-dir $T/runs --epochs 3 | grep -E "TEST|AUTRE"
python -m asl.evaluate --run "$T/runs/kp92" --bases ieee_static | tail -1
python -m asl.run --name crop --input crop $C --train asl_alphabet sign_mnist --eval ieee_static | grep -E "TEST|AUTRE"
python -m asl.run --name loso $C --train massey --split subject --loso | grep LOSO
python -m asl.evaluate --run "$T/runs/img" --bases ieee_static | tail -1
python -m asl.summarize --runs "$T/runs" | tail -3
python -m asl.analysis erreurs --run "$T/runs/img" --set "massey/toute_la_base"
echo "OK — tout fonctionne ($T)"
