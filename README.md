# min-fsdp

Минималистичная реализация Fully Sharded Data Parallel (FSDP) на чистом PyTorch.

## 📂 структура проекта:
```text
min-fsdp/
├── src/               # исходный код
│   ├── fsdp.py       # реализация fsdp
│   ├── train.py      # применение fsdp и цикл обучения 
│   └── run.sh         # скрипт с запуском обучения
├── snapshots/         # снэпшоты памяти во время обучения
├── traces/            # трейсы во время обучения
├── .gitignore         # Файлы, игнорируемые Git
├── README.md          # Описание проекта
├── uv.lock            # Зависимости
└── pyproject.toml     # Зависимости
```

## ✅ возможности:

- Щардирование параметров модели с использованием DTensor и правильным распределением по устройствам
- Соответсвие эталонной реализации FSDP2 по значениям функций потерь и норм градиентов
- Корректное управление памятью:
    - Освобождение разшардированных параметров после forward/backward
    - Освобождение разшардированных градиентов после редукции
- Реализация implicit forward prefetcing
    - использование отдельного torch.cuda.stream для all-gather операций
- Реализация explicit backward prefetcing
    - использование отдельного torch.cuda.stream для reduce-scatter операций
    - реализация метода _prefetch_unshard


# 🚀 запуск обучения:

скачиваем файлы токенайзера и датасет:

```bash
mkdir -p c4_test && curl https://raw.githubusercontent.com/pytorch/torchtitan/refs/heads/main/tests/assets/c4_test/data.json --output c4_test/data.json
mkdir -p tokenizer \
  && curl https://raw.githubusercontent.com/pytorch/torchtitan/refs/heads/main/tests/assets/tokenizer/tokenizer.json --output tokenizer/tokenizer.json \
  && curl https://raw.githubusercontent.com/pytorch/torchtitan/refs/heads/main/tests/assets/tokenizer/tokenizer_config.json --output tokenizer/tokenizer_config.json
```

запускаем обучение:

```bash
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
```

# 🔍 трейсинг min-fsdp:


## implicit forward prefetching:

Наблюдаем перекрытие all-gather операций для следующего слоя внутри FSDPModule с forward'ом текущего слоя.

![alt text](./images/implicit_forward_prefetching.png)

---

## explicit backward prefetching:

Наблюдаем перекрытие all-gather операций для предыдущего слоя внутри FSDPModule с forward'ом текущего слоя.

Операция reduce-scatter вынесена в отдельный стрим, но не перекрывается с all-gather из-за нехватки ресурсов GPU, поэтому выполняется сразу после all-gather. 

![alt text](./images/explicit_backward_prefetching.png)


# 🤔 loss

## minfsdp:

- param-dtype  float32
- reduce-dtype float32

```
2026-03-05 19:15:49,058 - __main__ - INFO - step:  1  loss: 0.01159182  grad_norm: 0.00968184
2026-03-05 19:15:50,331 - __main__ - INFO - step:  2  loss: 0.00650299  grad_norm: 0.00925870
2026-03-05 19:15:51,698 - __main__ - INFO - step:  3  loss: 0.01269257  grad_norm: 0.17918597
2026-03-05 19:15:55,448 - __main__ - INFO - step:  4  loss: 0.00537972  grad_norm: 0.01268556
2026-03-05 19:15:56,830 - __main__ - INFO - step:  5  loss: 0.00426935  grad_norm: 0.00624754
```


## fsdp2:

- param-dtype  float32
- reduce-dtype float32

```
2026-03-05 19:14:52,542 - __main__ - INFO - step:  1  loss: 0.01159182  grad_norm: 0.00968183
2026-03-05 19:14:53,689 - __main__ - INFO - step:  2  loss: 0.00650299  grad_norm: 0.00925870
2026-03-05 19:14:54,847 - __main__ - INFO - step:  3  loss: 0.01269307  grad_norm: 0.17915544
2026-03-05 19:14:58,630 - __main__ - INFO - step:  4  loss: 0.00537972  grad_norm: 0.01268526
2026-03-05 19:14:59,890 - __main__ - INFO - step:  5  loss: 0.00426937  grad_norm: 0.00624690
```

## minfsdp:

- param-dtype  bfloat16
- reduce-dtype bfloat16

```
2026-03-04 19:08:49,092 - __main__ - INFO - step:  1  loss: 0.01159143  grad_norm: 0.00968163
2026-03-04 19:08:49,886 - __main__ - INFO - step:  2  loss: 0.00650358  grad_norm: 0.00926174
2026-03-04 19:08:50,692 - __main__ - INFO - step:  3  loss: 0.01265059  grad_norm: 0.18040101
2026-03-04 19:08:54,136 - __main__ - INFO - step:  4  loss: 0.00537755  grad_norm: 0.01260586
2026-03-04 19:08:55,041 - __main__ - INFO - step:  5  loss: 0.00426766  grad_norm: 0.00624730
```

## fsdp2:

- param-dtype  bfloat16
- reduce-dtype bfloat16

```
2026-03-05 19:12:39,357 - __main__ - INFO - step:  1  loss: 0.01159137  grad_norm: 0.00968046
2026-03-05 19:12:40,011 - __main__ - INFO - step:  2  loss: 0.00650305  grad_norm: 0.00924582
2026-03-05 19:12:40,619 - __main__ - INFO - step:  3  loss: 0.01286106  grad_norm: 0.16872932
2026-03-05 19:12:43,572 - __main__ - INFO - step:  4  loss: 0.00539578  grad_norm: 0.01263143
2026-03-05 19:12:44,252 - __main__ - INFO - step:  5  loss: 0.00428868  grad_norm: 0.00611629
```
