#!/usr/bin/env bash
# Trains all configs on the NEW clean dataset (folder docker_context/ = clean_dataset).
# Run from the handoff folder (where docker-compose.yml is):
#   nohup bash run_all_v2.sh > run_all_v2.log 2>&1 &
# A failed run does not stop the next ones. Check run_all_v2.log.
C="docker compose run --rm -T -w /workspace/docker_context kleberaupe-train python ../train.py"
CL="--train_csv splits/train.csv --val_csv splits/val.csv --test_csv splits/test.csv --img_size 512 --batch_size 8"
RO="--train_csv splits_realonly/train.csv --val_csv splits_realonly/val.csv --test_csv splits_realonly/test.csv --img_size 512 --batch_size 8"

run() { echo "=== START $1 $(date) ==="; shift; "$@"; echo "=== END exit=$? $(date) ==="; }

run realonly   $C $RO --model deeplabv3plus --encoder resnet34 --epochs 40 --output_dir ../output_v2/deeplabv3plus_realonly
run boosted    $C $CL --model deeplabv3plus --encoder resnet34 --epochs 20 --real_boost 1.0 --output_dir ../output_v2/deeplabv3plus_boosted
run boosted2x  $C $CL --model deeplabv3plus --encoder resnet34 --epochs 20 --real_boost 2.0 --output_dir ../output_v2/deeplabv3plus_boosted2x
run boosted3x  $C $CL --model deeplabv3plus --encoder resnet34 --epochs 20 --real_boost 3.0 --output_dir ../output_v2/deeplabv3plus_boosted3x
run mobilenet  $C $CL --model deeplabv3plus --encoder mobilenet_v2 --epochs 20 --real_boost 1.0 --output_dir ../output_v2/deeplabv3plus_mobilenet
run segformer  $C $CL --model segformer --epochs 20 --output_dir ../output_v2/segformer_full
run unet2x     $C $CL --model unet --encoder resnet34 --epochs 20 --real_boost 2.0 --output_dir ../output_v2/unet_boosted2x
run 100ep      $C $CL --model deeplabv3plus --encoder resnet34 --epochs 100 --real_boost 2.0 --output_dir ../output_v2/deeplabv3plus_100ep
run 40ep       $C $CL --model deeplabv3plus --encoder resnet34 --epochs 40  --real_boost 2.0 --output_dir ../output_v2/deeplabv3plus_40ep
echo "ALL DONE $(date)"
