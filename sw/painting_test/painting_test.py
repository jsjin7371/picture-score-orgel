"""명화 시험: 명화 → 명함 카드 → 가상 사진 10장 → 해독기 전체 흐름 → report/index.html (그림 + 곡 + 결과 한 화면).

python -I painting_test.py     paintings/ 에 없는 그림은 위키미디어 공용(Wikimedia Commons)에서 받음
"""
import base64
import html
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "decoder"))
import card, music, server  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
N_PHOTOS = 10
SRC = os.path.join(HERE, "paintings")
OUT = os.path.join(HERE, "report")
UA = {"User-Agent": "orgel-painting-test/0.1 (student project)"}


def imread(path):  # cv2.imread/imwrite는 한글 경로를 못 씀
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def imwrite(path, img, params=()):
    with open(path, "wb") as f:
        f.write(cv2.imencode(".jpg", img, list(params))[1].tobytes())

PAINTINGS = [  # (키, 표시 이름, 공용 파일 이름, 이번에 추가?)
    ("jatte", "그랑드자트 섬의 일요일 오후 — 쇠라", "A_Sunday_on_La_Grande_Jatte,_Georges_Seurat,_1884.jpg", 0),
    ("pearl", "진주 귀걸이를 한 소녀 — 페르메이르", "1665_Girl_with_a_Pearl_Earring.jpg", 0),
    ("impression", "인상, 해돋이 — 모네", "Monet_-_Impression,_Sunrise.jpg", 0),
    ("monalisa", "모나리자 — 다빈치", "Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg", 0),
    ("sunflowers", "해바라기 — 고흐", "Vincent_Willem_van_Gogh_127.jpg", 0),
    ("wave", "가나가와 해변의 큰 파도 — 호쿠사이", "Tsunami_by_hokusai_19th_century.jpg", 0),
    ("kiss", "키스 — 클림트", "The_Kiss_-_Gustav_Klimt_-_Google_Cultural_Institute.jpg", 0),
    ("nightwatch", "야경 — 렘브란트", "La_ronda_de_noche,_por_Rembrandt_van_Rijn.jpg", 0),
    ("scream", "절규 — 뭉크", "Edvard_Munch,_1893,_The_Scream,_oil,_tempera_and_pastel_on_cardboard,_91_x_73_cm,"
                          "_National_Gallery_of_Norway.jpg", 0),
    ("starry", "별이 빛나는 밤 — 고흐", "Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg", 0),
    ("wanderer", "안개 바다 위의 방랑자 — 프리드리히", "Caspar_David_Friedrich_-_Wanderer_above_the_Sea_of_Fog.jpeg", 0),
    ("galette", "물랭 드 라 갈레트의 무도회 — 르누아르",
     "Renoir,_Pierre-Auguste_-_Dance_at_Le_Moulin_de_la_Galette,_1876.jpg", 1),
    ("parasol", "양산을 든 여인 — 모네",
     "Claude_Monet_-_Woman_with_a_Parasol_-_Madame_Monet_and_Her_Son_-_Google_Art_Project.jpg", 1),
    ("cafe", "밤의 카페 테라스 — 고흐", "Van_Gogh_-_Terrace_of_a_Café_at_Night_(Place_du_Forum)_1888.jpg", 1),
    ("almond", "꽃 피는 아몬드 나무 — 고흐", "Vincent_van_Gogh_-_Almond_blossom_-_Google_Art_Project.jpg", 1),
    ("venus", "비너스의 탄생 — 보티첼리",
     "Sandro_Botticelli_-_La_nascita_di_Venere_-_Google_Art_Project_-_edited.jpg", 1),
    ("poppy", "양귀비 들판 — 모네", "Claude_Monet_-_Poppy_Field_-_Google_Art_Project.jpg", 1),
    ("kandinsky", "구성 8 — 칸딘스키", "Vassily_Kandinsky,_1923_-_Composition_8,_huile_sur_toile,"
                                    "_140_cm_x_201_cm,_Musée_Guggenheim,_New_York.jpg", 1),
    ("mondrian", "빨강, 파랑, 노랑의 구성 — 몬드리안",
     "Piet_Mondriaan,_1930_-_Mondrian_Composition_II_in_Red,_Blue,_and_Yellow.jpg", 1),
    ("tahiti", "타히티의 여인들 — 고갱", "Paul_Gauguin_056.jpg", 1),
    ("waterlily", "수련 연못 위의 다리 — 모네", "Bridge_over_a_Pond_of_Water_Lilies_MET_DT1854.jpg", 1),
    ("swing", "그네 — 프라고나르", "The_Swing_(P430).jpg", 1),
    ("hunters", "눈 속의 사냥꾼 — 브뤼헐",
     "Pieter_Bruegel_the_Elder_-_Hunters_in_the_Snow_(Winter)_-_Google_Art_Project.jpg", 1),
    ("whistler", "휘슬러의 어머니 — 휘슬러", "Whistlers_Mother_high_res.jpg", 1),
    ("temeraire", "전함 테메레르 — 터너", "The_Fighting_Temeraire,_JMW_Turner,_National_Gallery.jpg", 1),
    ("saturn", "아들을 잡아먹는 사투르누스 — 고야", "Francisco_de_Goya,_Saturno_devorando_a_su_hijo_(1819-1823).jpg", 1),
    ("isle", "죽음의 섬 — 뵈클린", "Arnold_Böcklin_-_Die_Toteninsel_I_(Basel,_Kunstmuseum).jpg", 1),
    ("medusa", "메두사호의 뗏목 — 제리코",
     "JEAN_LOUIS_THÉODORE_GÉRICAULT_-_La_Balsa_de_la_Medusa_(Museo_del_Louvre,_1818-19).jpg", 1),
    ("crows", "까마귀가 나는 밀밭 — 고흐", "Korenveld_met_kraaien_-_s0149V1962_-_Van_Gogh_Museum.jpg", 1),
    ("angelus", "만종 — 밀레", "JEAN-FRANÇOIS_MILLET_-_El_Ángelus_(Museo_de_Orsay,_1857-1859._Óleo_sobre_lienzo,"
                             "_55.5_x_66_cm).jpg", 1),
    ("matthew", "성 마태오의 소명 — 카라바조", "Caravaggio_—_The_Calling_of_Saint_Matthew.jpg", 1),
    ("hare", "어린 산토끼 — 뒤러", "Albrecht_Dürer_-_Hare,_1502_-_Google_Art_Project.jpg", 1),
    ("vitruvian", "비트루비우스적 인간 — 다빈치", "Da_Vinci_Vitruve_Luc_Viatour.jpg", 1),
    ("redfuji", "개풍쾌청 (붉은 후지) — 호쿠사이",
     "「富嶽三十六景_凱風快晴」-South_Wind,_Clear_Sky_(Gaifū_kaisei),_also_known_as_Red_Fuji,_from_the_series"
     "_Thirty-six_Views_of_Mount_Fuji_(Fugaku_sanjūrokkei)_MET_DP141062.jpg", 1),
    ("shower", "아타케 다리의 소나기 — 히로시게", "Utagawa_Hiroshige_-_Evening_Shower_at_Atake_and_the_Great_Bridge.jpg", 1),
    ("inwang", "인왕제색도 — 정선", "Inwangjesaekdo.jpg", 1),
    ("ssireum", "씨름 — 김홍도", "Danwon-Ssireum.jpg", 1),
]


def fetch_missing():
    """없는 그림만 받음. 받은 파일은 디코드→다시 저장해서 이미지 데이터만 남김."""
    os.makedirs(SRC, exist_ok=True)
    todo = [p for p in PAINTINGS if not os.path.exists(os.path.join(SRC, p[0] + ".jpg"))]
    for i in range(0, len(todo), 40):
        chunk = todo[i:i + 40]
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url", "iiurlwidth": 960,
            "titles": "|".join("File:" + p[2] for p in chunk)})
        pages = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30))["query"]["pages"]
        thumb = {p["title"].replace(" ", "_")[5:]: p["imageinfo"][0]["thumburl"] for p in pages.values() if "imageinfo" in p}
        for key, _, fname, _ in chunk:
            u = thumb.get(fname.replace(" ", "_"))
            if u is None:
                print("not on commons:", fname)
                continue
            data = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print("not an image:", key)
                continue
            imwrite(os.path.join(SRC, key + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print("got", key, img.shape[1], "x", img.shape[0])
            time.sleep(0.5)


def make_card(painting):
    """흰 명함 + 검은 테두리 안에 그림을 꽉 채워 넣음 (가운데를 가로로 잘라냄)."""
    img = np.full((500, 900, 3), 255, np.uint8)
    cv2.rectangle(img, (40, 40), (860, 460), (0, 0, 0), 8)
    x0, y0, x1, y1 = 74, 74, 826, 426
    w, h = x1 - x0, y1 - y0
    ph, pw = painting.shape[:2]
    s = max(w / pw, h / ph)
    p = cv2.resize(painting, (round(pw * s), round(ph * s)), interpolation=cv2.INTER_AREA)
    oy, ox = (p.shape[0] - h) // 2, (p.shape[1] - w) // 2
    img[y0:y1, x0:x1] = p[oy:oy + h, ox:ox + w]
    return img


def photo(c, rng):
    """카드가 슬롯 안에서 조금 틀어지고, 밝기·조명 색·초점·잡음이 매번 다른 가상 사진."""
    q = (np.float32(card.QUADS[0]) + rng.uniform(-25, 25, (4, 2))).astype(np.float32)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [900, 0], [900, 500], [0, 500]]), q)
    warped = cv2.warpPerspective(c, M, (1280, 960))
    mask = cv2.warpPerspective(np.full((500, 900), 255, np.uint8), M, (1280, 960)) > 127
    out = np.where(mask[..., None], warped, np.uint8([28, 30, 26])).astype(np.float32)
    out *= rng.uniform(0.85, 1.1) * rng.uniform(0.95, 1.05, 3)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.2))
    out += rng.normal(0, 5, out.shape)
    return cv2.imencode(".jpg", np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def run():
    items = [p for p in PAINTINGS if os.path.exists(os.path.join(SRC, p[0] + ".jpg"))]
    keys = [p[0] for p in items]
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(os.path.join(OUT, "img"))
    os.makedirs(os.path.join(OUT, "wav"))
    photos = {}
    for key in keys:
        img = imread(os.path.join(SRC, key + ".jpg"))
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        c = make_card(img)
        photos[key] = [photo(c, rng) for _ in range(N_PHOTOS)]
        s = 220 / img.shape[0]
        imwrite(os.path.join(OUT, "img", key + ".jpg"), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
        seen = card.rectify(cv2.imdecode(np.frombuffer(photos[key][0], np.uint8), cv2.IMREAD_COLOR))
        if seen is not None:  # 해독기가 실제로 보는 카드 (첫 번째 사진을 편 것)
            imwrite(os.path.join(OUT, "img", key + "_card.jpg"), seen)

    # 같은 카드 찾기 거리 (캐시 없이)
    thumbs, owner = [], []
    for key in keys:
        for jpg in photos[key]:
            try:
                thumbs.append(server.analyze(jpg)[0]["thumb"])
                owner.append(key)
            except server.CardNotFound:
                pass
    T, owner = np.float32(thumbs), np.array(owner)
    dist = {k: {"within": 0.0, "nearest": None, "between": 1e9} for k in keys}
    for i in range(len(T)):
        d = np.abs(T - T[i]).mean(1)
        k = owner[i]
        same = owner == k
        dist[k]["within"] = max(dist[k]["within"], float(d[same].max()))
        j = np.where(same, np.inf, d).argmin()
        if d[j] < dist[k]["between"]:
            dist[k]["between"], dist[k]["nearest"] = float(d[j]), str(owner[j])

    # 캐시 포함 전체 흐름: 1장째를 모두 넣은 뒤 2장째 … (다른 그림과 헷갈리는지 확인)
    server.CACHE_PATH = os.path.join(tempfile.mkdtemp(), "cache.json")
    ids, first, ms_new, ms_hit = {k: [] for k in keys}, {}, [], []
    for i in range(N_PHOTOS):
        for key in keys:
            t = time.perf_counter()
            try:
                wav, info = server.decode(photos[key][i])
            except server.CardNotFound:
                ids[key].append("NOT FOUND")
                continue
            (ms_hit if info["cache_hit"] else ms_new).append((time.perf_counter() - t) * 1000)
            ids[key].append(info["id"])
            if i == 0:
                with open(os.path.join(OUT, "wav", key + ".wav"), "wb") as f:
                    f.write(wav)
                first[key] = (info, server.analyze(photos[key][0])[0])

    rows = []
    for key, name, _, new in items:
        if key not in first:
            rows.append(dict(key=key, name=name, new=new, missing=True))
            continue
        info, feat = first[key]
        v = ids[key]
        rows.append(dict(key=key, name=name, new=new, missing=False, sk=info["skeleton"], src=info["source"],
                         feat=feat, same=sum(x == v[0] for x in v), n=len(v), **dist[key]))
    collide = len(first) - len({first[k][0]["id"] for k in first})
    summary = dict(n=len(rows), new=sum(r["new"] for r in rows), collide=collide,
                   within=max(r["within"] for r in rows if not r["missing"]),
                   between=min(r["between"] for r in rows if not r["missing"]),
                   ms_new=float(np.mean(ms_new)) if ms_new else 0, ms_hit=float(np.mean(ms_hit)) if ms_hit else 0)
    write_html(rows, summary)
    return rows, summary


SPEED = ["느림", "보통", "빠름"]
SWATCH = {"red": "#d33", "yellow": "#e8c400", "green": "#2a2", "blue": "#26c", "purple": "#93c", "black": "#222"}
COLOR_KO = {"red": "빨강", "yellow": "노랑", "green": "초록", "blue": "파랑", "purple": "보라", "black": "검정"}


def bar(x, th=None):
    mark = f'<i style="left:{th * 100:.0f}%"></i>' if th is not None else ""
    return f'<span class="meter"><b style="width:{min(1, x) * 100:.0f}%"></b>{mark}</span> {x:.2f}'


def write_html(rows, s):
    ok = [r for r in rows if not r["missing"]]
    ok.sort(key=lambda r: -r["sk"]["valence"])
    names = {r["key"]: r["name"].split(" — ")[0] for r in rows}
    n_major = sum(r["sk"]["mode"] == "major" for r in ok)
    speeds = [sum(music.BPM[r["sk"]["mode"]][r["sk"]["meter"]].index(r["sk"]["bpm"]) == i for r in ok) for i in range(3)]
    all_ok = sum(r["same"] == r["n"] == N_PHOTOS for r in ok)
    cards = []
    for r in ok:
        sk, f = r["sk"], r["feat"]
        lvl = music.BPM[sk["mode"]][sk["meter"]].index(sk["bpm"])
        heights = "".join(f'<b style="height:{4 + 5 * h}px"></b>' for h in sk["height"])
        img_card = (f'<img class="card" src="img/{r["key"]}_card.jpg">'
                    if os.path.exists(os.path.join(OUT, "img", r["key"] + "_card.jpg")) else "")
        warn = "" if r["same"] == r["n"] == N_PHOTOS else " warn"
        cards.append(f"""
<div class="row">
  <img class="orig" src="img/{r['key']}.jpg" title="원본">{img_card}
  <div class="info">
    <div class="name">{html.escape(r['name'])}{' <span class="new">이번에 추가</span>' if r['new'] else ''}</div>
    <div class="key {sk['mode']}">{sk['tonic']} {'장조' if sk['mode'] == 'major' else '단조'} · {SPEED[lvl]} {sk['bpm']}BPM</div>
    <audio controls preload="none" src="wav/{r['key']}.wav"></audio>
    <table>
      <tr><td>밝음</td><td>{bar(sk['valence'], music.VALENCE_TH)}</td>
          <td>명도 {f['bright']:.2f} · 채도 {f['sat']:.2f} · 따뜻한 색 {f['warm']:.2f}</td></tr>
      <tr><td>활기</td><td>{bar(sk['arousal'])}</td><td>칠한 비율 {f['ink']:.2f}</td></tr>
      <tr><td>색</td><td><span class="sw" style="background:{SWATCH[f['dominant']]}"></span>
          {COLOR_KO[f['dominant']]} (으뜸음 {sk['tonic']})</td><td>쓰인 색 {f['n_colors']}개 · 화음 {' '.join(sk['chords'])}</td></tr>
      <tr><td>높이</td><td><span class="hb">{heights}</span></td><td>음 개수 {' '.join(map(str, sk['density']))} · {'AI' if r['src'] == 'ai' else '폴백'} 선율</td></tr>
      <tr class="{warn}"><td>인식</td><td>{r['same']}/{r['n']}장 같은 카드</td>
          <td>같은 그림 사진끼리 최대 {r['within']:.1f} · 가장 가까운 다른 그림 {html.escape(names[r['nearest']])} {r['between']:.1f}</td></tr>
    </table>
  </div>
</div>""")
    page = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>명화 시험 — 그림과 곡</title>
<style>
body{{font-family:"Malgun Gothic",sans-serif;margin:24px auto;max-width:1180px;color:#222;background:#fafafa}}
h1{{font-size:22px;margin:0 0 6px}} .sum{{background:#fff;border:1px solid #ddd;padding:10px 14px;line-height:1.7;font-size:14px}}
.row{{display:flex;gap:14px;align-items:flex-start;background:#fff;border:1px solid #ddd;padding:12px;margin:12px 0}}
.orig{{width:200px;height:160px;object-fit:contain;flex:none}} .card{{width:288px;border:1px solid #ccc}}
.info{{flex:1;font-size:13px}} .name{{font-size:16px;font-weight:bold}} .new{{background:#ffe9a8;font-size:11px;padding:1px 6px;border-radius:8px}}
.key{{font-size:20px;margin:4px 0}} .major{{color:#c25b00}} .minor{{color:#2c4a9a}}
audio{{width:100%;height:32px;margin:4px 0}} table{{border-collapse:collapse}} td{{padding:2px 10px 2px 0;color:#444}}
.meter{{display:inline-block;position:relative;width:110px;height:9px;background:#e6e6e6;vertical-align:middle}}
.meter b{{display:block;height:100%;background:#888}} .meter i{{position:absolute;top:-3px;width:2px;height:15px;background:#c00}}
.sw{{display:inline-block;width:12px;height:12px;vertical-align:middle;border:1px solid #999}}
.hb{{display:inline-flex;align-items:flex-end;gap:2px;height:26px}} .hb b{{width:8px;background:#5a7}}
td:first-child{{white-space:nowrap}} .warn td{{color:#c00;font-weight:bold}} button{{font-size:14px;padding:4px 12px;margin-top:8px}}
@media (max-width:700px){{body{{margin:8px}} .row{{flex-wrap:wrap;gap:8px;padding:8px}} .orig{{width:calc(40% - 4px);height:auto}} .card{{width:calc(60% - 4px)}} .info{{flex-basis:100%}}}}
</style></head><body>
<h1>명화 시험 — 그림과 곡</h1>
<div class="sum">
그림 <b>{s['n']}점</b> (이번에 추가 {s['new']}점) · 장조 {n_major} / 단조 {s['n'] - n_major} · 빠르기 느림 {speeds[0]} / 보통 {speeds[1]} / 빠름 {speeds[2]}<br>
같은 카드 인식: {all_ok}/{s['n']}점이 사진 {N_PHOTOS}장 모두 같은 카드 · 다른 그림을 같은 카드로 착각 <b>{s['collide']}건</b><br>
카드 거리: 같은 그림 사진끼리 최대 <b>{s['within']:.1f}</b>, 다른 그림끼리 최소 <b>{s['between']:.1f}</b> (기준 CACHE_MAX_DIST = {server.CACHE_MAX_DIST}) ·
응답: 처음 본 카드 {s['ms_new'] / 1000:.2f}초, 같은 카드 다시 {s['ms_hit'] / 1000:.2f}초<br>
<small>밝은 순서로 정렬. 빨간 선 = 장조 기준({music.VALENCE_TH}). 왼쪽 = 원본, 오른쪽 = 해독기가 실제로 본 카드
(명함 비율에 맞춰 가운데를 가로로 잘라 넣고 가상 사진으로 찍은 뒤 편 것). 곡의 장식(반주·꾸밈음)은 재생할 때마다 조금씩 다름.</small><br>
<button id="all">▶ 위에서부터 차례로 듣기</button>
</div>
{''.join(cards)}
<script>
const A=[...document.querySelectorAll('audio')];
A.forEach((a,i)=>{{a.onplay=()=>{{A.forEach(b=>{{if(b!==a)b.pause()}});a.closest('.row').scrollIntoView({{behavior:'smooth',block:'center'}})}};
  a.onended=()=>{{if(window.chain&&A[i+1])A[i+1].play()}}}});
document.getElementById('all').onclick=()=>{{window.chain=true;A[0].play()}};
</script></body></html>"""
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    # 공유용 한 파일: 그림·소리를 HTML 안에 넣음 (카톡 등으로 파일 하나만 보내도 됨)
    mime = {".jpg": "image/jpeg", ".wav": "audio/wav"}

    def inline(m):
        with open(os.path.join(OUT, m[1]), "rb") as f:
            return f'src="data:{mime[os.path.splitext(m[1])[1]]};base64,{base64.b64encode(f.read()).decode()}"'
    with open(os.path.join(OUT, "명화시험_공유용.html"), "w", encoding="utf-8") as f:
        f.write(re.sub(r'src="((?:img|wav)/[^"]+)"', inline, page))


def write_compare(rows):
    """compare.html: 그림마다 민요(report_folk) / 클래식(report) 곡을 나란히. report/index.html과 같은 순서(밝은 순)."""
    folk = {}
    for blk in open(os.path.join(HERE, "report_folk", "index.html"), encoding="utf-8").read().split('<div class="row">')[1:]:
        m = re.search(r'class="key (major|minor)">.*?src="wav/(\w+)\.wav".*?밝음.*?</span> ([\d.]+)</td>', blk, re.S)
        folk[m[2]] = (m[1], m[3])
    ko = {"major": "장조", "minor": "단조"}
    tr, missing = [], 0
    for r in sorted((r for r in rows if not r["missing"]), key=lambda r: -r["sk"]["valence"]):
        k, sk = r["key"], r["sk"]
        files = [f"report/img/{k}.jpg", f"report_folk/wav/{k}.wav", f"report/wav/{k}.wav"]
        missing += sum(not os.path.exists(os.path.join(HERE, f)) for f in files) + (k not in folk)
        fm, fv = folk.get(k, ("?", "?"))
        tr.append(f"<tr><td><img src='{files[0]}' height=110></td><td>{html.escape(r['name'])}</td>"
                  f"<td class={fm}>{ko.get(fm, fm)}<br>밝음 {fv}<br><audio controls preload=none src='{files[1]}'></audio></td>"
                  f"<td class={sk['mode']}>{ko[sk['mode']]}<br>밝음 {sk['valence']:.2f}<br><audio controls preload=none src='{files[2]}'></audio></td></tr>")
    with open(os.path.join(HERE, "compare.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset=utf-8><title>민요 vs 클래식</title><style>body{font:14px sans-serif;margin:20px}"
                "td,th{padding:6px 10px;border-bottom:1px solid #ddd;text-align:left}.major{background:#fff8e0}.minor{background:#e8eefc}</style>"
                "<h2>명화 시험: 민요 모델 vs 클래식 모델</h2><table><tr><th>그림<th>제목<th>민요 (11-18)<th>클래식 (11-20)"
                + "".join(tr) + "</table>")
    print(f"compare.html: {len(tr)} rows, missing files {missing}")


if __name__ == "__main__":
    fetch_missing()
    rows, s = run()
    write_compare(rows)
    for r in sorted((r for r in rows if not r["missing"]), key=lambda r: -r["sk"]["valence"]):
        sk = r["sk"]
        print(f"{r['key']:11} {sk['tonic']:2} {sk['mode']:5} {sk['bpm']:>3} val={sk['valence']:.2f} aro={sk['arousal']:.2f} "
              f"{r['feat']['dominant']:6} h={sk['height']} same={r['same']}/{r['n']} within={r['within']:.1f} "
              f"near={r['nearest']}:{r['between']:.1f} {r['src']}")
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})
    print([r["key"] for r in rows if r["missing"]], "card not found")
    print("report:", os.path.join(OUT, "index.html"))
