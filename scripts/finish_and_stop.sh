#!/bin/bash
# Waits for the experiments to end (success, error, or 3 hours), saves the files,
# and then ALWAYS terminates the Colab session so it stops using compute units.
cd "$(dirname "$0")/.." || exit 1
export SSL_CERT_FILE="$(python3 -m certifi)"
SESSION=lipfd
DRIVE=/content/drive/MyDrive/lipfd

for _ in $(seq 1 1080); do          # 1080 x 10 s = 3 hours at most
    grep -q "ALL DONE" logs/eval.log && break
    pgrep -f "colab exec -s $SESSION" > /dev/null || break
    sleep 10
done
if grep -q "ALL DONE" logs/eval.log; then echo "experiments finished"; else echo "experiments did NOT finish, see logs/eval.log"; fi

mkdir -p results
for v in baseline cropfix audio_swap audio_blank audio_shift blur_7 blur_13 blur_21 \
         noise_0.001 noise_0.005 noise_0.05 pixel_2 pixel_4 pixel_6 normfix; do
    colab download -s $SESSION "$DRIVE/results/scores_$v.csv" "results/scores_$v.csv" < /dev/null > /dev/null 2>&1 \
        && echo "downloaded $v" || echo "not available: $v"
done

# keep the scripts and notes on Drive for later use
for f in scripts/setup_colab.py scripts/lipfd_eval.py code/validate.py CHANGELOG_FIXES.md; do
    colab upload -s $SESSION "$f" "$DRIVE/code/$(basename "$f")" < /dev/null > /dev/null 2>&1 \
        && echo "saved to Drive: $f" || echo "could not save to Drive: $f"
done

colab stop -s $SESSION < /dev/null
colab sessions < /dev/null
colab usage < /dev/null
