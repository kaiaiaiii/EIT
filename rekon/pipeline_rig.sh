#!/bin/bash
# rig adaptation: wait for data -> tune classical lambda (sim) -> fine-tune the four networks -> evaluate
cd /nishome/kai/Documents/02_EIT/rekon
until grep -qE "300/300|Traceback" logs/data_rig_test.log 2>/dev/null; do sleep 60; done
OMP_NUM_THREADS=3 nohup .venv/bin/python tune_rig.py > logs/tune_rig.log 2>&1 &
until grep -qE "best val MSE|Traceback" logs/train_convnet.log; do sleep 60; done
COMMON="--data data/rig_train --rig --exp-masks data/exp/dataset1.npz --gain-noise 0.015 --snr-min 30 --snr-max 50 --lr 5e-4 --warm 1 --threads 4 --workers 2"
.venv/bin/python train.py --model tss --init runs/tss/best.pt --epochs 15 --out runs/rig_tss $COMMON > logs/train_rig_tss.log 2>&1 &
.venv/bin/python train.py --model convnet --init runs/convnet/best.pt --epochs 20 --out runs/rig_convnet $COMMON > logs/train_rig_convnet.log 2>&1 &
wait
.venv/bin/python train.py --model fno --init runs/fno/best.pt --epochs 8 --out runs/rig_fno $COMMON > logs/train_rig_fno.log 2>&1 &
.venv/bin/python train.py --model unet --lam 3e-4 --init runs/unet/best.pt --epochs 8 --out runs/rig_unet $COMMON > logs/train_rig_unet.log 2>&1 &
wait
echo done > logs/pipeline_rig.done
