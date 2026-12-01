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
