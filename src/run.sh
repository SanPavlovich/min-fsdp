#!/usr/bin/env bash
# export NCCL_DEBUG=TRACE

OMP_NUM_THREADS="1" CUDA_VISIBLE_DEVICES="0,1" \
    torchrun \
    --local-ranks-filter 0 \
    --nproc-per-node 2 \
    train.py \
        --fsdp minfsdp \
        --model 1b \
        --seq-len 1024 \
        --run-name "reduce_scatter_async" \
        \
        --param-dtype bfloat16 \
        --reduce-dtype bfloat16