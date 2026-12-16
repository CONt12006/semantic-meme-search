"""Telegram demo bot: a text message is a search query, the answer is an album of memes.

Talks to the Bot API directly with long polling, so it runs on a laptop without a public address.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from memesearch.engine import MODES

PER_PAGE = 4
MODE_INFO = {
    'dense': 'нейросеть MiniLM и точный поиск по векторам: лучший nDCG@10 в наших тестах',
    'bm25': 'BM25 по подписи и названию шаблона: поиск по словам, базовый метод',
    'hybrid': 'BM25 + MiniLM, объединённые через RRF',
}
HELP = ('Привет! Опиши ситуацию, напиши пару слов или название шаблона, и я найду мемы.\n'
        'Мемы в базе на английском, поэтому и запрос пиши по-английски.\n\n'
        'Например:\n'
        '• when the code works on the first try\n'
        '• pretending to understand the lecture\n'
        '• one does not simply skip breakfast\n\n'
        '/mode — переключить поиск: dense, bm25 или hybrid\n'
        'База: 575 948 мемов из ImgFlip575K, 99 шаблонов.')
NOT_ENGLISH = ('Пока я понимаю только английские запросы: и модель, и мемы в базе англоязычные.\n'
               'Попробуй так же по-английски, например: monday morning at work')


def is_cyrillic(text):
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and sum('\u0400' <= ch <= '\u04ff' for ch in letters) / len(letters) > 0.5


def read_setting(name, root=Path('.')):
    """A setting from the environment or from a .env file next to the project; None if absent or empty."""
    value = os.environ.get(name)
    env = Path(root) / '.env'
    if not value and env.exists():
        for line in env.read_text().splitlines():
            key, _, raw = line.partition('=')
            if key.strip() == name:
                value = raw.split(' #')[0].strip().strip('"\'')
    return value or None


def read_token(root=Path('.')):
    token = read_setting('BOT_TOKEN', root)
    if not token:
        raise SystemExit('BOT_TOKEN is not set: put BOT_TOKEN=... into .env or the environment')
    return token


def proxy_settings(proxy):
    """requests proxies for an explicit proxy URL; 'none' means a direct connection; None keeps system settings."""
    if proxy is None:
        return None
    if proxy.lower() in ('none', 'direct', 'off'):
        return {'http': None, 'https': None, 'no_proxy': '*'}
    return {'http': proxy, 'https': proxy}


def caption(doc, rank):
    text = f"{rank}. {doc['template_name']}\n{doc['text']}"
    return text if len(text) <= 1000 else text[:997] + '...'


class Bot:
    def __init__(self, engine, token, session=None, api='https://api.telegram.org', images=None, log=print, proxy=None):
        self.engine = engine
        self.proxy = proxy
        self.proxies = proxy_settings(proxy)
        self.base = f'{api}/bot{token}'
        self.http = session or requests.Session()
        self.images = Path(images) if images else None
        self.log = log
        self.chats = {}
        self.alive = {}

    def call(self, method, files=None, **params):
        if files:
            data = {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in params.items()}
            response = self.http.post(f'{self.base}/{method}', data=data, files=files, timeout=60, proxies=self.proxies)
        else:
            response = self.http.post(f'{self.base}/{method}', json=params, timeout=60, proxies=self.proxies)
        body = response.json()
        if not body.get('ok'):
            raise RuntimeError(f"{method}: {body.get('description')}")
        return body['result']

    def local(self, doc):
        if self.images:
            path = self.images / doc['template'] / f"{doc['id']}.jpg"
            if path.exists():
                return path
        return None

    def url_alive(self, doc):
        if doc['id'] not in self.alive:
            try:
                r = self.http.head(doc['url'], timeout=5, allow_redirects=True, proxies=self.proxies)
                self.alive[doc['id']] = r.status_code == 200 and r.headers.get('Content-Type', 'image').startswith('image')
            except requests.RequestException:
                self.alive[doc['id']] = False
        return self.alive[doc['id']]

    def pick(self, docs, start, n=PER_PAGE):
        """Next n memes from position start whose picture is available; returns (chosen, next position)."""
        chosen, pos = [], start
        with ThreadPoolExecutor(8) as pool:
            while len(chosen) < n and pos < len(docs):
                batch = docs[pos:pos + 2 * n]
                ok = list(pool.map(lambda d: self.local(d) is not None or self.url_alive(d), batch))
                for offset, (doc, good) in enumerate(zip(batch, ok)):
                    if good:
                        chosen.append((pos + offset + 1, doc))
                        if len(chosen) == n:
                            pos += offset + 1
                            break
                else:
                    pos += len(batch)
        return chosen, pos

    def send_album(self, chat, chosen):
        media, files = [], {}
        for rank, doc in chosen:
            path = self.local(doc)
            if path:
                files[doc['id']] = (path.name, path.read_bytes(), 'image/jpeg')
                source = f"attach://{doc['id']}"
            else:
                source = doc['url']
            media.append({'type': 'photo', 'media': source, 'caption': caption(doc, rank)})
        try:
            if len(media) == 1:
                one = media[0]
                if files:
                    self.call('sendPhoto', files={'photo': next(iter(files.values()))}, chat_id=chat, caption=one['caption'])
                else:
                    self.call('sendPhoto', chat_id=chat, photo=one['media'], caption=one['caption'])
            else:
                self.call('sendMediaGroup', files=files or None, chat_id=chat, media=media)
            return
        except RuntimeError as error:
            self.log(f'album failed, sending one by one: {error}')
        for item, (rank, doc) in zip(media, chosen):
            try:
                path = self.local(doc)
                if path:
                    self.call('sendPhoto', files={'photo': (path.name, path.read_bytes(), 'image/jpeg')},
                              chat_id=chat, caption=item['caption'])
                else:
                    self.call('sendPhoto', chat_id=chat, photo=doc['url'], caption=item['caption'])
            except RuntimeError:
                self.call('sendMessage', chat_id=chat, text=item['caption'] + '\n' + doc['url'])

    def more_button(self, chat):
        state = self.chats[chat]
        return {'inline_keyboard': [[{'text': 'Ещё', 'callback_data': 'more'}]]} if state['pos'] < len(state['docs']) else None

    def show_page(self, chat):
        state = self.chats[chat]
        first = state['pos'] == 0
        chosen, state['pos'] = self.pick(state['docs'], state['pos'])
        if not chosen:
            text = 'Ничего не нашлось, попробуй другие слова.' if first else 'По этому запросу больше ничего не нашлось.'
            self.call('sendMessage', chat_id=chat, text=text)
            return
        self.send_album(chat, chosen)
        note = f"режим: {state['mode']} · {state['ms']:.0f} мс · результаты {chosen[0][0]}–{chosen[-1][0]}"
        markup = self.more_button(chat)
        self.call('sendMessage', chat_id=chat, text=note, **({'reply_markup': markup} if markup else {}))

    def query(self, chat, text):
        state = self.chats.setdefault(chat, {'mode': 'dense'})
        if is_cyrillic(text):
            self.call('sendMessage', chat_id=chat, text=NOT_ENGLISH)
            return
        mode = state['mode']
        if not self.engine.available(mode):
            self.call('sendMessage', chat_id=chat, text='Индекс BM25 ещё загружается, пока ищу через dense.')
            mode = 'dense'
        self.call('sendChatAction', chat_id=chat, action='upload_photo')
        docs, ms = self.engine.search(text, mode)
        state.update(docs=docs, pos=0, ms=ms)
        self.log(f'query mode={mode} ms={ms:.0f} results={len(docs)}')
        self.show_page(chat)

    def mode_keyboard(self):
        return {'inline_keyboard': [[{'text': m, 'callback_data': f'mode:{m}'} for m in MODES]]}

    def handle(self, update):
        if 'callback_query' in update:
            cb = update['callback_query']
            chat = cb['message']['chat']['id']
            self.call('answerCallbackQuery', callback_query_id=cb['id'])
            data = cb.get('data', '')
            if data == 'more' and 'docs' in self.chats.get(chat, {}):
                self.show_page(chat)
            elif data.startswith('mode:') and data[5:] in MODES:
                self.set_mode(chat, data[5:])
            return
        message = update.get('message') or {}
        text = (message.get('text') or '').strip()
        if not text:
            return
        chat = message['chat']['id']
        command, _, rest = text.partition(' ')
        command = command.split('@')[0].lower()
        if command in ('/start', '/help'):
            self.call('sendMessage', chat_id=chat, text=HELP)
        elif command == '/mode':
            if rest.strip() in MODES:
                self.set_mode(chat, rest.strip())
            else:
                current = self.chats.get(chat, {}).get('mode', 'dense')
                self.call('sendMessage', chat_id=chat, text=f'Сейчас режим: {current}. Выбери:', reply_markup=self.mode_keyboard())
        elif command.startswith('/'):
            self.call('sendMessage', chat_id=chat, text=HELP)
        else:
            self.query(chat, text[:300])

    def set_mode(self, chat, mode):
        self.chats.setdefault(chat, {})['mode'] = mode
        self.call('sendMessage', chat_id=chat, text=f'Режим: {mode} — {MODE_INFO[mode]}')

    def run(self, poll_timeout=30, once=False):
        route = self.proxy or 'system settings (HTTPS_PROXY if set)'
        try:
            me = self.call('getMe')
        except requests.RequestException as error:
            raise SystemExit(f'cannot reach Telegram via {route}: {type(error).__name__}. '
                             'Is the VPN on? Set TG_PROXY in .env, e.g. socks5h://127.0.0.1:12334') from None
        self.call('setMyCommands', commands=[{'command': 'start', 'description': 'как искать'},
                                             {'command': 'mode', 'description': 'режим поиска: dense, bm25 или hybrid'}])
        self.log(f"bot @{me.get('username')} is running via {route}, Ctrl+C to stop")
        offset = None
        while True:
            try:
                updates = self.call('getUpdates', timeout=poll_timeout, offset=offset,
                                    allowed_updates=['message', 'callback_query'])
            except (requests.RequestException, RuntimeError, ValueError) as error:
                self.log(f'polling error: {error}')
                time.sleep(3)
                continue
            for update in updates:
                offset = update['update_id'] + 1
                try:
                    self.handle(update)
                except Exception as error:  # one bad update must not stop the demo
                    self.log(f'update {update["update_id"]} failed: {error!r}')
            if once and not updates:
                return
