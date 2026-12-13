# semantic-meme-search

Семантический поиск мемов на основе векторного поиска.

## Установка

Нужен Python 3.10+ и git.

**Linux / macOS**

```bash
git clone https://github.com/CONt12006/semantic-meme-search.git
cd semantic-meme-search
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/CONt12006/semantic-meme-search.git
cd semantic-meme-search
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### Где данные

Картинки (~34 ГБ) в git не хранятся. Папка с данными ищется автоматически:

1. переменная окружения `MEMES_DATA`;
2. `semantic-meme-search/data` на внешнем диске с меткой `FLASH128` (Linux `/media/<user>/`, `/run/media/<user>/`, macOS `/Volumes/`, Windows `D:`–`Z:`);
3. `data/` в репозитории.

Если данные лежат в другом месте:

```bash
export MEMES_DATA=/path/to/semantic-meme-search/data          # Linux / macOS
$env:MEMES_DATA = "E:\semantic-meme-search\data"             # Windows PowerShell
```

### Проверка

```bash
python scripts/check_setup.py
```

Проверяет пакеты, находит данные, читает `memes.parquet`, открывает случайные картинки и запускает тесты.

## Данные

Датасет [ImgFlip575K](https://github.com/schesa/ImgFlip575K_Dataset): 575 948 мемов, 99 шаблонов.

```bash
git clone --depth 1 https://github.com/schesa/ImgFlip575K_Dataset.git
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
python scripts/prepare_data.py
```

- убирает 5 103 мема, чьи картинки удалены с imgflip;
- чистит подписи (unicode, кавычки, пробелы, пустые блоки) и склеивает их в поле `text`;
- убирает 7 306 дублей (тот же шаблон и тот же текст), оставляя копию с наибольшим числом голосов.

Итог: **563 539 мемов, 99 шаблонов**. Файлы в `data/`: `memes.parquet`, `templates.parquet`, `cleaning_report.json`.

## EDA

[`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb): распределение по шаблонам, длина подписей, популярность, динамика шаблонов во времени, картинки, обоснование стратифицированной выборки для валидации. Графики сохраняются в `reports/figures/`.

```bash
jupyter lab notebooks/01_eda.ipynb
```

## Валидационный набор

1. Стратифицированная по шаблонам выборка из 2010 мемов (dev 1006, test 1004):

   ```bash
   python scripts/make_val_sample.py
   ```

   Берутся только мемы с английской подписью длиной 3–60 слов. Результат: `eval/memes_sample.jsonl`.

2. Метрики: `src/memesearch/metrics.py` — Recall@k, MRR@k, nDCG@k (в среднем и по типам запросов), задержка p50/p95/p99 и QPS.

```bash
pytest
```
