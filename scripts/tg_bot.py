"""Telegram demo of the meme search.

    PYTHONPATH=src python scripts/tg_bot.py            # run the bot, token from .env (BOT_TOKEN=...)
    PYTHONPATH=src python scripts/tg_bot.py --check    # no Telegram: run test queries and check pictures
    PYTHONPATH=src python scripts/tg_bot.py --proxy socks5h://127.0.0.1:12334   # Telegram through a local VPN proxy
"""
import argparse
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from memesearch.engine import MODES, Engine
from memesearch.paths import data_dir
from memesearch.tgbot import Bot, caption, read_setting, read_token

CHECK_QUERIES = ['when the code works on the first try', 'pretending to understand the lecture', 'one does not simply skip breakfast']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path('data/full'), help='corpus.jsonl and embeddings from the full run')
    p.add_argument('--images', type=Path, help='downloaded images/<Template>/<id>.jpg, used before imgflip links')
    p.add_argument('--int8', action='store_true', help='int8 vectors: 4x less memory, slower search')
    p.add_argument('--device', default='cpu')
    p.add_argument('--check', action='store_true', help='run test queries without Telegram')
    p.add_argument('--proxy', help='proxy for Telegram, e.g. socks5h://127.0.0.1:12334 (VPN client); '
                                   "'none' for direct; default: TG_PROXY from .env, else system settings")
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    proxy = args.proxy or read_setting('TG_PROXY', root)
    images = args.images
    if images is None:
        try:
            candidate = data_dir() / 'images'
            images = candidate if candidate.exists() else None
        except Exception:
            images = None
    os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')
    with threadpool_limits(limits=4):
        engine = Engine(args.data, device=args.device, int8=args.int8)
        print(f'loaded {len(engine.docs):,} memes in {engine.load_seconds:.0f} s; local images: {images or "none, using imgflip links"}', flush=True)
        if args.check:
            bot = Bot(engine, 'check', images=images, proxy=proxy)
            engine.bm25_ready.wait()
            for mode in MODES:
                for q in CHECK_QUERIES:
                    docs, ms = engine.search(q, mode)
                    chosen, _ = bot.pick(docs, 0)
                    print(f'\n[{mode}] {q}  ({ms:.0f} ms, pictures ok {len(chosen)}/4)')
                    for rank, doc in chosen:
                        print('  ' + caption(doc, rank).replace('\n', ' — ') + f"  {doc['url']}")
            return
        Bot(engine, read_token(root), images=images, proxy=proxy).run()


if __name__ == '__main__':
    main()
