# Semantic Meme Search

### Поиск мемов по смыслу, а не по точным словам


<div align="center">

<img src="reports/figures/examples.png" alt="Примеры мемов из ImgFlip575K" width="820">

Опиши ситуацию своими словами, например «when the deadline is tomorrow and i haven't started»,<br>
и система найдёт подходящие мемы среди 575 948 записей ImgFlip575K. Подпись мема может не содержать ни одного слова из запроса.

<br>

<img src="https://img.shields.io/badge/ImgFlip575K-575_948_мемов-E67E22?style=for-the-badge" alt="ImgFlip575K">

<br><br>

<img src="https://img.shields.io/badge/шаблоны-99-orange?style=flat-square" alt="templates">
<img src="https://img.shields.io/badge/nDCG@10-0.69-2EA44F?style=flat-square" alt="nDCG@10">
<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/PyTorch-2.6-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/sentence--transformers-MiniLM-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="sentence-transformers">
<img src="https://img.shields.io/badge/NumPy-BM25_·_IVF_·_int8-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy">
<img src="https://img.shields.io/badge/Telegram-бот-26A5E4?style=flat-square&logo=telegram&logoColor=white" alt="Telegram">

</div>

---

## Как работает поиск

Telegram-бот принимает запросы на английском и присылает четыре мема на выбор. Например, по запросу `printer not working` он находит мем о сломанном офисном принтере с подписью `stopped working`.

Для каждого мема из [ImgFlip575K](https://github.com/schesa/ImgFlip575K_Dataset) заранее кодируем название шаблона и подпись с помощью MiniLM. При поиске сравниваем вектор запроса со всеми векторами мемов по косинусному сходству.

## Результаты

Из 40 запросов 20 использовали для настройки, а на остальных 20 сравнили методы. Для каждого запроса объединили первые 10 результатов каждого метода и убрали повторы. За несколько этапов получили 2 157 пар «запрос и мем».

Codex составил запросы и оценил мемы по подписи и названию шаблона. Точное совпадение получало 2 балла, частичное — 1, другой смысл — 0. Независимой проверки людьми не было.

| Метод | nDCG@10 | MAP@1000 | MRR@1000 |
|---|---:|---:|---:|
| BM25 | 0.5124 | 0.3496 | 0.8750 |
| MiniLM | 0.6869 | 0.4623 | **1.0000** |
| BM25 + MiniLM | 0.6750 | **0.5650** | 0.9750 |
| Гибрид с IVF | 0.6640 | 0.5440 | 0.9750 |
| MiniLM + cross-encoder | **0.6983** | 0.4660 | 0.9417 |

**Для бота выбрали MiniLM.** Первый мем точно соответствовал запросу в 15 случаях из 20, в остальных 5 совпадение было частичным. После пересортировки первых 20 кандидатов с помощью cross-encoder точных попаданий на первом месте стало 14. Прирост nDCG@10 статистически не подтвердился (p = 0.7029).

## Запуск

Для Linux и macOS нужны Git и Python 3.12. Первый запуск скачает исходные данные и модели. Поиск работает на CPU, скачивать все картинки не нужно.

```bash
git clone https://github.com/CONt12006/semantic-meme-search.git
cd semantic-meme-search
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-full.txt
python scripts/reproduce_full.py && python scripts/reproduce_extra.py --base experiments/full_reproduced
```

Первый скрипт строит индексы, второй пересчитывает таблицу на расширенной разметке. Результат появится в `experiments/extra_reproduced/table.md`. Для воспроизведения зафиксирован seed `20260605`.

**Веб-демо** использует гибрид BM25 и MiniLM с IVF. Запусти сервер и открой [localhost:8080](http://127.0.0.1:8080).

```bash
PYTHONPATH=src python scripts/demo.py --experiment experiments/full_reproduced
```

**Telegram-бот** по умолчанию использует точный поиск MiniLM. Укажи токен от [BotFather](https://t.me/BotFather) в переменной `BOT_TOKEN` в файле `.env`. В чате команда `/mode` переключает поиск между MiniLM, BM25 и гибридом.

```bash
PYTHONPATH=src python scripts/tg_bot.py
```

## Подробности

- [Запросы и правила разметки](eval)
- [Формулы, абляции, скорость IVF и разбор пяти ошибок](reports/search_report.md)
- [Сравнение методов на 2 157 парах и проверка значимости](reports/extra_experiments.md)
- [Сжатие векторов в NumPy](experiments/2026-12-14_compression/table.md)
