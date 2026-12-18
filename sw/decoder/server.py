"""③ 캐시 + 파이프라인 + HTTP 서버 + CLI.

python server.py                      서버 (0.0.0.0:8000), POST /melody (JPEG 본문) -> audio/wav
                                      화면: http://localhost:8000 (찍힌 사진·상태·곡 재생)
python server.py --play               위와 같고, 화면 대신 서버가 노트북 스피커로 직접 재생
python server.py PHOTO.jpg [OUT.wav]  사진 한 장 디코드
python server.py --calibrate DIR      DIR/<카드이름>/*.jpg 로 CACHE_MAX_DIST 등 눈금 점검
python server.py --selfcheck          합성 사진으로 자체 검사
"""
import itertools
import json
import os
import random
import re
import sys
import threading
import time
import zlib
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import card
import music

# ---- knobs ----
CACHE_MAX_DIST = 8.0  # 축소 이미지(Lab) 평균 차이가 이 값 이하면 같은 명함 (--calibrate로 정함)
HOST, PORT = "0.0.0.0", 8000
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(HERE, "cache.json")
INBOX = os.path.join(HERE, "photos", "inbox")
PITCH_RANGE = (40, 108)
ROTATE_180 = True  # 장치의 카메라가 거꾸로 달려 있음. 바로 달면 False
PLAY = False  # --play
LATEST = {"stamp": ""}  # 화면(front.html)에 보여줄 마지막 요청과 진행 상황
LOCK = threading.Lock()

def trace(**kw):
    global LATEST
    LATEST = {**LATEST, **kw}  # 통째로 바꿔 끼움: 화면 스레드가 읽는 중에도 안전


def now_ms():
    return round(time.time() * 1000)


def stage(name):
    trace(stage=name, stage_at=now_ms())


def mark(name, ms):
    trace(ms={**LATEST.get("ms", {}), name: ms})


try:
    import ai
    ai.on_progress = lambda total, costs: trace(ai={"total": total, "costs": costs})
except Exception as e:  # ai.py 없거나 깨져도 폴백으로 동작
    ai = None
    print("ai not loaded:", repr(e))


class CardNotFound(Exception):
    pass


def upright(jpeg_bytes):
    """ROTATE_180이면 사진을 180도 돌림. 사진이 아니면 그대로."""
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR) if jpeg_bytes else None
    if not ROTATE_180 or img is None:
        return jpeg_bytes
    return cv2.imencode(".jpg", cv2.rotate(img, cv2.ROTATE_180), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def load_cache():
    if not os.path.exists(CACHE_PATH):
        return []
    with open(CACHE_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_cache(entries):
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False)


def card_dist(a, b):
    return float(np.abs(np.float32(a) - np.float32(b)).mean())


def find_cached(entries, thumb):
    best = min(entries, key=lambda e: card_dist(e["thumb"], thumb), default=None)
    return best if best and card_dist(best["thumb"], thumb) <= CACHE_MAX_DIST else None


def norm_melody(m):
    return [[(None if p is None else int(p), float(ln)) for p, ln in bar] for bar in m]


def valid_melody(m, sk):
    try:
        m = norm_melody(m)
        return (len(m) == sk["bars"]
                and all(abs(sum(ln for _, ln in bar) - music.BAR_BEATS[sk["meter"]]) < 1e-9 and
                        all(ln > 0 and (p is None or PITCH_RANGE[0] <= p <= PITCH_RANGE[1]) for p, ln in bar)
                        for bar in m))
    except Exception:
        return False


def make_melody(sk, seed):
    """ai.generate 시도 → 실패/None/검증 실패면 fallback. (melody, source)"""
    if ai is not None:
        try:
            m = ai.generate(sk, seed)
            if m is not None and valid_melody(m, sk):
                return norm_melody(m), "ai"
        except Exception as e:
            print("ai.generate failed:", repr(e))
    return music.fallback_melody(sk, seed), "fallback"


def analyze(jpeg_bytes):
    """사진 -> (features, rectify ms, features ms). 캐시를 안 씀."""
    t0 = time.perf_counter()
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not an image")
    c = card.rectify(img)
    if c is None:
        raise CardNotFound("card not found")
    if LATEST.get("status") == "working":  # 해독기가 실제로 본 카드 (펴진 모습)
        with open(os.path.join(INBOX, LATEST["stamp"] + ".card.jpg"), "wb") as f:
            f.write(cv2.imencode(".jpg", c)[1].tobytes())
        trace(has_card=True)
    t1 = time.perf_counter()
    feat = card.features(c)
    return feat, (t1 - t0) * 1000, (time.perf_counter() - t1) * 1000


def decode(jpeg_bytes):
    stage("rectify")
    feat, ms_rect, ms_feat = analyze(jpeg_bytes)
    mark("rectify", round(ms_rect))
    mark("features", round(ms_feat))
    trace(grid=feat["grid"], features={k: feat[k] for k in ("bright", "sat", "warm", "ink", "n_colors", "dominant")})
    stage("cache")
    t = time.perf_counter()
    entries = load_cache()
    hit = find_cached(entries, feat["thumb"])
    ms_cache = (time.perf_counter() - t) * 1000
    mark("cache", round(ms_cache, 1))
    trace(cache_hit=bool(hit))
    stage("melody")
    t = time.perf_counter()
    if hit:
        sk, melody, source, cid = hit["skeleton"], norm_melody(hit["melody"]), hit["source"], hit["id"]
    else:
        sk = music.skeleton(feat)
        # valence/arousal(연속값)은 사진마다 조금씩 달라서 빼고, 단계로 나눈 값만으로 시드를 만듦
        seed = zlib.crc32(json.dumps({k: v for k, v in sk.items() if k not in ("valence", "arousal")},
                                     sort_keys=True).encode())
        trace(skeleton=sk)
        melody, source = make_melody(sk, seed)
        cid = f"card{len(entries) + 1:03d}"
        entries.append({"id": cid, "thumb": feat["thumb"], "grid": feat["grid"], "skeleton": sk, "melody": melody,
                        "source": source, "created": datetime.now().isoformat(timespec="seconds")})
        save_cache(entries)
    ms_gen = (time.perf_counter() - t) * 1000
    mark("melody", round(ms_gen))
    trace(card_id=cid, source=source, skeleton=sk, melody=melody)
    stage("render")
    t = time.perf_counter()
    notes = music.to_notes(sk, melody) + music.ornament(sk, melody, random.Random())
    wav = music.render(notes)
    ms_render = (time.perf_counter() - t) * 1000
    mark("render", round(ms_render))
    info = {"id": cid, "cache_hit": bool(hit), "source": source, "skeleton": sk, "melody": melody,
            "grid": feat["grid"],
            "ms": {"rectify": round(ms_rect), "features": round(ms_feat), "cache": round(ms_cache, 1),
                   "melody": round(ms_gen), "render": round(ms_render)}}
    return wav, info


def calibrate(root):
    """root/<카드>/*.jpg. 캐시 없이 카드 거리와 뼈대 재현성을 계산해 출력, 결과 dict 반환."""
    cards = {}
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            with open(os.path.join(d, fn), "rb") as f:
                try:
                    feat, _, _ = analyze(f.read())
                except Exception as e:
                    print(f"skip {name}/{fn}: {e!r}")
                    continue
            sk = music.skeleton(feat)
            cards.setdefault(name, []).append((feat["thumb"], (sk["mode"], sk["bpm"], tuple(sk["height"]))))
    within = [card_dist(a[0], b[0]) for ps in cards.values() for a, b in itertools.combinations(ps, 2)]
    between = [card_dist(a[0], b[0]) for (_, p), (_, q) in itertools.combinations(cards.items(), 2)
               for a in p for b in q]
    max_in = max(within, default=0)
    min_bt = min(between, default=None)
    res = {"max_within": max_in, "min_between": min_bt, "suggest": None, "repro": {}}
    print(f"max dist within same card: {max_in:.1f}")
    print(f"min dist between cards:    {min_bt if min_bt is None else round(min_bt, 1)}")
    if min_bt is None:
        print("only one card: cannot suggest CACHE_MAX_DIST")
    elif max_in < min_bt:
        res["suggest"] = round((max_in + min_bt) / 2, 1)
        print(f"suggested CACHE_MAX_DIST = {res['suggest']} (current {CACHE_MAX_DIST})")
    else:
        print(f"WARNING: ranges overlap ({max_in:.1f} >= {min_bt:.1f}); fix lighting/rectify first")
    for name, ps in cards.items():
        n = Counter(p[1] for p in ps).most_common(1)[0][1]
        res["repro"][name] = n / len(ps)
        print(f"  {name}: {len(ps)} photos, same (mode,bpm,height) fraction {n / len(ps):.2f}")
    return res


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, ctype="text/plain; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            with open(os.path.join(HERE, "front.html"), "rb") as f:
                return self.reply(200, f.read(), "text/html; charset=utf-8")
        if self.path == "/latest":
            state = dict(LATEST, server_plays=PLAY, now=now_ms())
            return self.reply(200, json.dumps(state, default=float), "application/json")
        m = re.fullmatch(r"/inbox/([0-9-]+(?:\.card)?\.(jpg|wav))", self.path)  # 이 모양만 허용 (다른 파일 접근 차단)
        if m and os.path.isfile(os.path.join(INBOX, m[1])):
            with open(os.path.join(INBOX, m[1]), "rb") as f:
                return self.reply(200, f.read(), "image/jpeg" if m[2] == "jpg" else "audio/wav")
        self.reply(404, "not found")

    def do_POST(self):
        if self.path != "/melody":
            return self.reply(404, "not found")
        received, t = now_ms(), time.perf_counter()
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        timing = {"upload": round((time.perf_counter() - t) * 1000)}
        capture = self.headers.get("X-Capture-Ms", "")  # 장치가 버튼을 누른 뒤 보내기까지 걸린 시간
        if capture.isdigit():
            timing["capture"] = int(capture)
        with LOCK:  # 캐시 파일을 동시에 쓰지 않게 한 장씩
            code, wav = self.process(data, received, timing)
        self.reply(code, wav, "audio/wav" if code == 200 else "text/plain; charset=utf-8")

    def process(self, data, received, timing):
        global LATEST
        t0 = time.perf_counter()
        os.makedirs(INBOX, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = os.path.join(INBOX, stamp)
        for i in itertools.count(1):  # 같은 초에 여러 장이면 -1, -2 ...
            if not os.path.exists(base + ".jpg"):
                break
            base = os.path.join(INBOX, f"{stamp}-{i}")
        data = upright(data)  # 저장, 화면, 해독 모두 바로 선 사진을 씀
        with open(base + ".jpg", "wb") as f:
            f.write(data)
        stamp = os.path.basename(base)
        LATEST = {"stamp": stamp, "status": "working", "received": received, "ms": timing, "bytes": len(data)}
        try:
            wav, info = decode(data)
            code, msg = 200, f"{info['id']} hit={info['cache_hit']} src={info['source']} {info['ms']}"
        except CardNotFound:
            wav, info, code, msg = b"card not found", {"error": "card not found"}, 422, "card not found"
        except Exception as e:
            wav, info, code, msg = repr(e).encode(), {"error": repr(e)}, 500, f"ERROR {e!r}"
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False)
        print(f"{datetime.now():%H:%M:%S} {self.client_address[0]} {code} {msg} total={(time.perf_counter() - t0) * 1000:.0f}ms",
              flush=True)
        mark("server", round((time.perf_counter() - t0) * 1000))
        if code == 200:
            with open(base + ".wav", "wb") as f:
                f.write(wav)
            if PLAY:  # 장치에 스피커가 없을 때 노트북에서 소리 냄. 전송을 기다리지 않게 먼저 재생
                import winsound
                winsound.PlaySound(base + ".wav", winsound.SND_FILENAME | winsound.SND_ASYNC)
                mark("play", max(0, now_ms() - received - timing["upload"] - LATEST["ms"]["server"]))
        else:
            trace(error=info["error"])
        trace(status={200: "ok", 422: "nocard"}.get(code, "error"), stage="done")
        return code, wav

    def log_message(self, *a):  # 기본 로그 끔 (위에서 한 줄 찍음)
        pass


def selfcheck():
    import tempfile
    import urllib.error
    import urllib.request
    global CACHE_PATH, INBOX, ROTATE_180
    ROTATE_180 = True
    corner = np.zeros((40, 60, 3), np.uint8)
    corner[:10, :10] = 255  # 왼쪽 위 흰 점은 돌리면 오른쪽 아래로
    turned = cv2.imdecode(np.frombuffer(upright(cv2.imencode(".jpg", corner)[1].tobytes()), np.uint8), 1)
    assert turned[35, 55, 0] > 200 and turned[5, 5, 0] < 50, "rotate"
    ROTATE_180 = False  # 아래 합성 사진은 이미 바로 서 있음
    with tempfile.TemporaryDirectory() as tmp:
        CACHE_PATH = os.path.join(tmp, "cache.json")
        INBOX = os.path.join(tmp, "inbox")
        jpgs = {}
        for kind in "AB":
            os.makedirs(os.path.join(tmp, "cards", kind))
            for i, (variant, bright) in enumerate(((0, 1.0), (1, 0.8), (0, 0.9))):
                ok, buf = cv2.imencode(".jpg", card.synth_photo(card.synth_card(kind), variant, bright, seed=i))
                jpgs[kind, i] = buf.tobytes()
                with open(os.path.join(tmp, "cards", kind, f"{i}.jpg"), "wb") as f:
                    f.write(jpgs[kind, i])
        res = calibrate(os.path.join(tmp, "cards"))
        assert res["suggest"] is not None and res["max_within"] <= CACHE_MAX_DIST < res["min_between"], res
        assert all(v == 1.0 for v in res["repro"].values()), res
        wav1, i1 = decode(jpgs["A", 0])
        wav2, i2 = decode(jpgs["A", 1])
        assert not i1["cache_hit"] and i2["cache_hit"] and i1["id"] == i2["id"]
        assert i1["skeleton"] == i2["skeleton"] and i1["melody"] == i2["melody"]
        assert wav1[:4] == b"RIFF" and len(load_cache()) == 1
        if i1["source"] == "ai":  # AI 진행률이 후보 수만큼 기록됨
            assert len(LATEST["ai"]["costs"]) == ai.N_BEST, LATEST.get("ai")
        _, i3 = decode(jpgs["B", 0])
        assert not i3["cache_hit"] and len(load_cache()) == 2
        # 일부러 깨진 melody는 fallback으로 가야 함
        assert not valid_melody([[(60, 1.0)]] * 8, i1["skeleton"])
        try:
            decode(cv2.imencode(".jpg", np.full((480, 640, 3), 30, np.uint8))[1].tobytes())
            raise AssertionError("expected CardNotFound")
        except CardNotFound:
            pass
        # HTTP: 장치가 보내고 화면이 읽는 흐름, inbox 밖 파일은 404
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{httpd.server_port}"
        req = urllib.request.Request(url + "/melody", data=jpgs["A", 0], headers={"X-Capture-Ms": "123"})
        sent = urllib.request.urlopen(req).read()
        state = json.load(urllib.request.urlopen(url + "/latest"))
        assert state["status"] == "ok" and state["cache_hit"] and state["ms"]["capture"] == 123, state
        assert {"upload", "rectify", "cache", "melody", "render", "server"} <= set(state["ms"]), state["ms"]
        assert urllib.request.urlopen(f"{url}/inbox/{state['stamp']}.card.jpg").read()[:2] == b"\xff\xd8"
        assert urllib.request.urlopen(f"{url}/inbox/{state['stamp']}.wav").read() == sent
        assert b"/latest" in urllib.request.urlopen(url + "/").read()
        for bad in ("/inbox/../cache.json", "/cache.json"):
            try:
                urllib.request.urlopen(url + bad)
                raise AssertionError("expected 404 " + bad)
            except urllib.error.HTTPError as e:
                assert e.code == 404
        httpd.shutdown()
        httpd.server_close()
    print("source:", i1["source"], "ms:", i1["ms"])
    print("server.py OK")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--play"]
    PLAY = "--play" in sys.argv
    if args[:1] == ["--selfcheck"]:
        selfcheck()
    elif args[:1] == ["--calibrate"]:
        calibrate(args[1])
    elif args:
        with open(args[0], "rb") as f:
            wav, info = decode(f.read())
        if len(args) > 1:
            with open(args[1], "wb") as f:
                f.write(wav)
        print(json.dumps({k: v for k, v in info.items() if k != "melody"}, ensure_ascii=False, indent=1))
    else:
        if ai is not None:  # 첫 생성이 느려서 미리 한 번 돌려둠 (시연 첫 카드 응답 시간)
            make_melody(music.skeleton({"bright": .5, "warm": .5, "sat": .5, "ink": .2, "n_colors": 1,
                                        "dominant": "red", "col_height": [.5] * 8, "col_ink": [.1] * 8}), 0)
        print(f"serving on {HOST}:{PORT} (ai={'on' if ai else 'OFF - fallback only'})")
        print(f"화면: http://localhost:{PORT}")
        ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()  # 브라우저가 열려 있어도 장치 요청이 안 막히게
