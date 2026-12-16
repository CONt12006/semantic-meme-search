import json
import threading

from memesearch.engine import unique
from memesearch.tgbot import NOT_ENGLISH, Bot, caption, is_cyrillic, proxy_settings, read_setting, read_token

DOCS = [{'id': f'm{i}', 'template': 'Success-Kid', 'template_name': 'Success Kid',
         'text': f'CAPTION {i}', 'url': f'https://i.imgflip.com/m{i}.jpg'} for i in range(12)]


class Response:
    def __init__(self, body=None, status=200):
        self.body, self.status_code, self.headers = body, status, {'Content-Type': 'image/jpeg'}

    def json(self):
        return self.body


class FakeTelegram:
    """Records Bot API calls; picture links in `dead` answer 404."""

    def __init__(self, dead=(), fail_album=False):
        self.calls, self.dead, self.fail_album = [], set(dead), fail_album

    def post(self, url, json=None, data=None, files=None, timeout=None, proxies=None):
        self.proxies = proxies
        method = url.rsplit('/', 1)[1]
        self.calls.append((method, json if json is not None else data, files))
        if method == 'sendMediaGroup' and self.fail_album:
            return Response({'ok': False, 'description': 'wrong file identifier'})
        return Response({'ok': True, 'result': {'username': 'demo'} if method == 'getMe' else []})

    def head(self, url, timeout=None, allow_redirects=None, proxies=None):
        return Response(status=404 if url in self.dead else 200)

    def sent(self, method):
        return [params for name, params, _ in self.calls if name == method]


class FakeEngine:
    def __init__(self):
        self.bm25_ready = threading.Event()
        self.queries = []

    def available(self, mode):
        return mode == 'dense' or self.bm25_ready.is_set()

    def search(self, query, mode='dense', k=60):
        self.queries.append((query, mode))
        return DOCS, 12.0


def message(text, chat=7, update=1):
    return {'update_id': update, 'message': {'chat': {'id': chat}, 'text': text}}


def test_query_sends_album_of_four_and_more_button():
    tg = FakeTelegram()
    bot = Bot(FakeEngine(), 'T', session=tg, log=lambda *a: None)
    bot.handle(message('when the code works'))
    album = tg.sent('sendMediaGroup')[0]
    assert [m['media'] for m in album['media']] == [d['url'] for d in DOCS[:4]]
    assert album['media'][0]['caption'] == '1. Success Kid\nCAPTION 0'
    note = tg.sent('sendMessage')[-1]
    assert note['reply_markup']['inline_keyboard'][0][0]['callback_data'] == 'more'


def test_dead_links_are_skipped_and_more_continues():
    tg = FakeTelegram(dead={DOCS[1]['url'], DOCS[2]['url']})
    bot = Bot(FakeEngine(), 'T', session=tg, log=lambda *a: None)
    bot.handle(message('q'))
    first = [m['media'] for m in tg.sent('sendMediaGroup')[0]['media']]
    assert first == [DOCS[i]['url'] for i in (0, 3, 4, 5)]
    bot.handle({'update_id': 2, 'callback_query': {'id': 'c', 'data': 'more', 'message': {'chat': {'id': 7}}}})
    second = [m['media'] for m in tg.sent('sendMediaGroup')[1]['media']]
    assert second == [DOCS[i]['url'] for i in (6, 7, 8, 9)]
    assert tg.sent('sendMediaGroup')[1]['media'][0]['caption'].startswith('7. ')


def test_failed_album_falls_back_to_single_photos():
    tg = FakeTelegram(fail_album=True)
    bot = Bot(FakeEngine(), 'T', session=tg, log=lambda *a: None)
    bot.handle(message('q'))
    assert len(tg.sent('sendPhoto')) == 4


def test_mode_switch_and_bm25_not_ready_falls_back_to_dense():
    tg, engine = FakeTelegram(), FakeEngine()
    bot = Bot(engine, 'T', session=tg, log=lambda *a: None)
    bot.handle(message('/mode bm25'))
    bot.handle(message('q', update=2))
    assert engine.queries[-1] == ('q', 'dense')
    engine.bm25_ready.set()
    bot.handle(message('q2', update=3))
    assert engine.queries[-1] == ('q2', 'bm25')
    bot.handle(message('/mode', update=4))
    assert 'reply_markup' in tg.sent('sendMessage')[-1]


def test_local_images_are_uploaded(tmp_path):
    folder = tmp_path / 'Success-Kid'
    folder.mkdir()
    (folder / 'm0.jpg').write_bytes(b'jpeg')
    tg = FakeTelegram(dead={d['url'] for d in DOCS})
    bot = Bot(FakeEngine(), 'T', session=tg, images=tmp_path, log=lambda *a: None)
    bot.handle(message('q'))
    method, params, files = [c for c in tg.calls if c[0] == 'sendPhoto'][0]
    assert 'photo' in files and params['caption'].startswith('1. ')


def test_helpers(tmp_path, monkeypatch):
    monkeypatch.delenv('BOT_TOKEN', raising=False)
    (tmp_path / '.env').write_text('# demo\nBOT_TOKEN="123:abc"\n')
    assert read_token(tmp_path) == '123:abc'
    assert len(caption({'template_name': 'T', 'text': 'x' * 2000}, 1)) == 1000
    docs = DOCS[:2] + [dict(DOCS[0], id='dup', text='caption 0'), dict(DOCS[0], id='empty', text='')]
    assert [d['id'] for d in unique(docs, range(4))] == ['m0', 'm1']


def test_proxy_is_passed_to_every_call(tmp_path, monkeypatch):
    tg = FakeTelegram()
    bot = Bot(FakeEngine(), 'T', session=tg, log=lambda *a: None, proxy='socks5h://127.0.0.1:12334')
    bot.handle(message('q'))
    assert tg.proxies == {'http': 'socks5h://127.0.0.1:12334', 'https': 'socks5h://127.0.0.1:12334'}
    assert proxy_settings(None) is None
    assert proxy_settings('none')['https'] is None
    monkeypatch.delenv('TG_PROXY', raising=False)
    (tmp_path / '.env').write_text('BOT_TOKEN=1\nTG_PROXY=socks5h://127.0.0.1:1080  # vpn\n')
    assert read_setting('TG_PROXY', tmp_path) == 'socks5h://127.0.0.1:1080'
    (tmp_path / '.env').write_text('TG_PROXY=\n')
    assert read_setting('TG_PROXY', tmp_path) is None


def test_russian_query_gets_hint_instead_of_noise():
    tg, engine = FakeTelegram(), FakeEngine()
    bot = Bot(engine, 'T', session=tg, log=lambda *a: None)
    bot.handle(message('понедельник утро'))
    assert engine.queries == [] and tg.sent('sendMessage')[-1]['text'] == NOT_ENGLISH
    assert is_cyrillic('кот') and not is_cyrillic('Y U NO ок') and not is_cyrillic('123')
