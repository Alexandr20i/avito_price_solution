# Avito Buyer Max Price Extraction

Извлечение максимальной цены покупателя из диалогов Авито (exact string match, Macro-F1 по 4 вертикалям: `Goods`, `Transport`, `Realty`, `Services`).

На строгом 5x5 repeated nested CV по `val.csv` (3621 диалог) калиброванный ансамбль из 6 моделей показывает **Macro-F1 = 0.9231 +/- 0.0021** (`0.9220 +/- 0.0026` с байесовской регуляризацией порогов) против `0.8028` у стартового `baseline3.py`. Подробный разбор решения и абляции лежат в [REPORT.md](REPORT.md).

## Структура проекта

```text
.
├── answer.csv                  # Готовый сабмит (3349 строк, UTF-8)
├── REPORT.md                   # Технический отчет по решению и метрикам
├── pyproject.toml              # Конфигурация пакета, ruff и pytest
├── requirements.txt            # Зависимости (CPU и GPU)
├── src/avito_price/
│   ├── data.py                 # Загрузка CSV, нормализация \uXXXX, маппинг спанов
│   ├── metrics.py              # Macro-F1, подбор порогов, стратифицированный бутстрэп
│   ├── io.py                   # Чтение/запись предсказаний и сидирование
│   ├── features.py             # Парсер числовых цен и цен продавца
│   ├── lexical.py              # Regex v2 + TF-IDF LogisticRegression
│   ├── span_model.py           # Biaffine Marginalized Span-NLL энкодер
│   ├── llm_lora.py             # Qwen2.5 LoRA + точный log-likelihood реранк кандидатов
│   ├── ensemble.py             # Диалоговая калибровка, выпуклый симплекс и сборка answer.csv
│   └── verify.py               # Валидация формата и распределений answer.csv
├── scripts/
│   ├── run_ensemble.py         # Воспроизводит answer.csv из runs/ на CPU (~50 с)
│   ├── train_span.py           # Обучение спан-энкодера (GPU)
│   ├── train_llm.py            # Обучение Qwen2.5 LoRA + реранк (GPU)
│   ├── train_lexical.py        # Обучение TF-IDF v2 (CPU)
│   └── verify_answer.py        # Проверка answer.csv
├── tests/
│   └── test_pipeline.py        # Юнит-тесты нормализации, метрик, калибровки и сабмита
└── runs/                       # Сохраненные предсказания 6 моделей и сводка ансамбля
```

## Быстрый старт (воспроизведение `answer.csv` на CPU)

Положите `train.csv`, `val.csv`, `test.csv` в каталог `data/`, установите базовые зависимости и запустите сборку ансамбля:

```bash
pip install -r requirements.txt
python scripts/run_ensemble.py --data-dir data --runs-dir runs --out-csv answer.csv
python scripts/verify_answer.py --answer-csv answer.csv --test-csv data/test.csv --val-csv data/val.csv
pytest -q
```

## Обучение базовых моделей с нуля (GPU)

```bash
# 1. Лексическая модель (CPU)
python scripts/train_lexical.py --data-dir data --out-dir runs/tfidf_v2

# 2. Спан-энкодеры (NVIDIA L4 / RTX A5000)
python scripts/train_span.py --model-name ai-forever/ruRoberta-large --tag ruroberta_large --epochs 5 --batch-size 16 --grad-accum 2 --lr 2e-5
python scripts/train_span.py --model-name ai-forever/ruBert-large --tag rubert_large --epochs 4 --batch-size 16 --grad-accum 2 --lr 2e-5
python scripts/train_span.py --model-name BAAI/bge-m3 --tag bge_m3 --max-len 1024 --stride 256 --epochs 4 --batch-size 8 --grad-accum 4 --lr 1.5e-5 --grad-ckpt

# 3. Генеративные LLM с LoRA + реранк топ-4 кандидатов от энкодеров
python scripts/train_llm.py --model-name Qwen/Qwen2.5-7B-Instruct --tag qwen25_7b --no-4bit --epochs 1 --batch-size 4 --grad-accum 8 --lr 1.5e-4 --val-extra-cands runs/encoder_candidates_val.json.gz --test-extra-cands runs/encoder_candidates_test.json.gz
python scripts/train_llm.py --model-name Qwen/Qwen2.5-3B-Instruct --tag qwen25_3b --no-4bit --epochs 1 --batch-size 8 --grad-accum 4 --lr 1.8e-4 --val-extra-cands runs/encoder_candidates_val.json.gz --test-extra-cands runs/encoder_candidates_test.json.gz
```
