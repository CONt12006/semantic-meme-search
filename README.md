# semantic-meme-search

Семантический поиск мемов на основе векторного поиска.

## Данные

Датасет [ImgFlip575K](https://github.com/schesa/ImgFlip575K_Dataset): 575 948 мемов, 99 шаблонов.

```bash
git clone --depth 1 https://github.com/schesa/ImgFlip575K_Dataset.git
pip install -r requirements.txt
python scripts/download_memes.py --dataset ImgFlip575K_Dataset --out data
```

Скрипт можно останавливать и запускать заново: уже скачанные файлы пропускаются.

Результат в `data/`:
- `images/<шаблон>/<id>.jpg` — картинки мемов
- `templates/<шаблон>.jpg` — пустые шаблоны
- `metadata.jsonl` — подписи, автор, просмотры, голоса, путь к картинке
- `templates.jsonl` — описания шаблонов
- `failed.tsv` — ссылки, которые не скачались

## Очистка данных

```bash
python scripts/prepare_data.py --data data
```

- убирает 5 103 мема, чьи картинки удалены с imgflip;
- чистит подписи (unicode, кавычки, пробелы, пустые блоки) и склеивает их в поле `text`;
- убирает 7 306 дублей (тот же шаблон и тот же текст), оставляя копию с наибольшим числом голосов.

Итог: **563 539 мемов, 99 шаблонов**. Файлы в `data/`: `memes.parquet`, `templates.parquet`, `cleaning_report.json`.

## EDA

[`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb): распределение по шаблонам, длина подписей, популярность, динамика шаблонов во времени, картинки, обоснование стратифицированной выборки для валидации. Графики сохраняются в `reports/figures/`.

```bash
MEMES_DATA=/path/to/data jupyter lab notebooks/01_eda.ipynb
```

## Валидационный набор

1. Стратифицированная по шаблонам выборка из 2010 мемов (dev 1006, test 1004):

   ```bash
   python scripts/make_val_sample.py --data data
   ```

   Берутся только мемы с английской подписью длиной 3–60 слов. Результат: `eval/memes_sample.jsonl`.

2. Запросы к ним генерирует Claude, по три на мем: `situation` (описание ситуации своими словами), `keywords` (2–5 слов), `template` (с названием шаблона). Нужен ключ Anthropic API.

   ```bash
   python scripts/generate_queries.py --limit 40   # пробный запуск
   python scripts/generate_queries.py
   ```

   Результат: `eval/queries.jsonl` и `eval/qrels.tsv`. Для каждого запроса записано `overlap` — доля его слов, совпадающих с подписью.

3. Метрики: `src/memesearch/metrics.py` — Recall@k, MRR@k, nDCG@k (в среднем и по типам запросов), задержка p50/p95/p99 и QPS.

```bash
pip install -e .
pytest
```
