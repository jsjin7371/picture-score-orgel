"""DCML Distant Listening Corpus -> 8마디 창 (train.py --data classical 이 씀).

  python prep_classical.py      창 만들기 + 조 변환 검증(assert) + 통계
load_windows_classical() -> (windows, Counter)
  window = (piece_id, mode, meter, bars, chords)   bars = [[(rel|None, Fraction 박), ...]] x8, chords = [로마숫자] x8
데이터: DLC (CC BY-NC-SA 4.0, DCMLab). 멜로디 = 1번 단(staff 1)의 스카이라인(onset마다 제일 높은 음).
"""
import re
import sys
from bisect import bisect_left, bisect_right
import urllib.request
import zipfile
from collections import Counter
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import pandas as pd

import ai
from music import BAR_BEATS, CHORDS, MODES, key_corr

DLC_ZIP = Path(r"C:\Users\jsjin\orgel_data\dlc_zip\dlc.zip")
DLC_URL = "https://github.com/DCMLab/distant_listening_corpus/releases/latest/download/distant_listening_corpus.zip"
MIN_NOTE = Fr(1, 4)  # 이보다 짧은 음은 앞 음에 합침
WIN, HOP = 8, 4
# (원래 박자) -> (우리 박자, 4분음표 배율).  3/8은 길이 x2 해서 3/4로
METER_MAP = {"3/4": ("3/4", 1), "3/8": ("3/4", 2), "4/4": ("4/4", 1), "2/2": ("4/4", 1), "6/8": ("6/8", 1)}
MAJOR_DEG, MINOR_DEG = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)  # 로마숫자 음계: 장 / 자연단음계
LETTER = dict(c=0, d=2, e=4, f=5, g=7, a=9, b=11)
ROMAN = {"i": 0, "ii": 1, "iii": 2, "iv": 3, "v": 4, "vi": 5, "vii": 6}


# ---------- 조 ----------
def local_tonic_pc(globalkey, localkey):
    """DCML globalkey ('Eb', 'f#') + localkey 로마숫자 ('V', 'bVI', 'III') -> 지역 으뜸음 pitch class. 모르면 None."""
    g = re.fullmatch(r"([A-Ga-g])([#b]*)", globalkey)
    m = re.fullmatch(r"([#b]*)([ivIV]+)", localkey)
    if not g or not m or m[2].lower() not in ROMAN:
        return None
    base = LETTER[g[1].lower()] + g[2].count("#") - g[2].count("b")
    deg = (MAJOR_DEG, MINOR_DEG)[g[1].islower()][ROMAN[m[2].lower()]]
    return (base + deg + m[1].count("#") - m[1].count("b")) % 12


# ---------- 코드 라벨 ----------
DIM = ("o", "o7", "%7")
ODD = ("Ger", "It", "Fr", "+", "+7", "+M7")


def label_chord(numeral, ctype, relroot, mode):
    """DCML 라벨 -> CHORDS[mode]의 화음 이름. 간단히 안 대응되면 None (-> 템플릿)."""
    if not isinstance(numeral, str) or isinstance(relroot, str) or ctype in ODD:
        return None
    if mode == "major":
        if numeral in ("I", "ii", "iii", "IV", "V", "vi"):
            return numeral
        return "V" if numeral == "vii" and ctype in DIM else None
    if numeral in ("i", "iv", "V", "III", "VI", "VII"):
        return numeral
    if numeral == "ii" and ctype in DIM:
        return "ii°"
    return "V" if numeral == "#vii" else None


def around(rows, mc):
    """mc 순 정렬된 rows -> (mc 마디 안의 행들, 그 앞 마지막 행 [0~1개])"""
    i = bisect_left(rows, mc, key=lambda r: r[0])
    j = bisect_right(rows, mc, key=lambda r: r[0])
    return rows[i:j], rows[max(0, i - 1):i]


def bar_label(rows, mc, bar_len):
    """rows = 이 곡의 [(mc, onset Fraction(온음표), numeral, ctype, relroot)] 정렬됨. 마디를 제일 오래 덮는 라벨."""
    cover, cur = {}, None
    inside, prev = around(rows, mc)  # prev = 마디 앞에서 이어지는 라벨
    seq = ([(Fr(0), prev[0])] if prev and (not inside or inside[0][1] > 0) else []) + [(r[1], r) for r in inside]
    for i, (t, r) in enumerate(seq):
        end = seq[i + 1][0] if i + 1 < len(seq) else bar_len
        cover[r[2:]] = cover.get(r[2:], 0) + (end - t)
        if cur is None or cover[r[2:]] > cover[cur]:
            cur = r[2:]
    return cur


# ---------- 선율 (한 마디) ----------
def skyline_bar(notes, bar_qb, scale):
    """notes = 1번 단 [(onset_qb Fraction, dur_qb Fraction, midi)] (이 마디, 꾸밈음 뺌). -> [(midi|None, 길이)] 또는 None"""
    # 같은 마디 안 붙임줄 이어붙이기
    notes = sorted(notes)
    out, open_ = [], {}
    for t, d, p in notes:
        j = open_.get(p)
        if j is not None and out[j][0] + out[j][1] == t:
            out[j][1] += d
        else:
            open_[p] = len(out)
            out.append([t, d, p])
    # 스카이라인: onset마다 최고음. 이미 울리는 더 높은 음(안쪽 성부 onset)이면 건너뜀
    top = {}
    for t, d, p in out:
        if t not in top or p > top[t][2]:
            top[t] = (t, d, p)
    ev = []
    for t in sorted(top):
        held = [p for s, d, p in out if s < t < s + d]
        if not held or top[t][2] >= max(held):
            ev.append(top[t])
    segs, pos = [], Fr(0)
    for i, (t, d, p) in enumerate(ev):
        nxt = ev[i + 1][0] if i + 1 < len(ev) else bar_qb
        end = min(t + d, nxt, bar_qb)
        if t > pos:
            segs.append([None, t - pos])
        segs.append([p, end - t])
        pos = end
    if pos < bar_qb:
        segs.append([None, bar_qb - pos])
    segs = [[p, d * scale] for p, d in segs]
    good = []
    for p, d in segs:  # MIN_NOTE보다 짧으면 앞 토막에 합침 (첫 토막이면 마디 버림)
        if d < MIN_NOTE and good:
            good[-1][1] += d
        elif d < MIN_NOTE:
            return None
        else:
            good.append([p, d])
    return [(p, d) for p, d in good]


def pre_good(bar):
    return (bar is not None and len(bar) <= 16 and all(d in ai.DURS for _, d in bar)
            and any(p is not None for p, _ in bar))


# ---------- 창 ----------
def load_tables():
    if not DLC_ZIP.exists():
        DLC_ZIP.parent.mkdir(parents=True, exist_ok=True)
        print("downloading DLC ->", DLC_ZIP, file=sys.stderr)
        urllib.request.urlretrieve(DLC_URL, DLC_ZIP)
    z = zipfile.ZipFile(DLC_ZIP)
    rd = lambda n, cols: pd.read_csv(z.open(f"distant_listening_corpus.{n}.tsv"), sep="\t", usecols=cols, low_memory=False)
    notes = rd("notes", ["corpus", "piece", "mc", "mc_onset", "duration_qb", "staff", "midi", "gracenote"])
    meas = rd("measures", ["corpus", "piece", "mc", "timesig", "act_dur", "volta"])
    harm = rd("expanded", ["corpus", "piece", "mc", "mc_onset", "globalkey", "localkey", "localkey_is_minor",
                           "numeral", "chord_type", "relativeroot"])
    notes = notes[notes.gracenote.isna()].drop(columns="gracenote")
    cache = {s: Fr(s) for s in set(notes.mc_onset) | set(harm.mc_onset.dropna())}
    notes["on"] = notes.mc_onset.map(cache)
    harm["on"] = harm.mc_onset.map(cache)
    return notes, meas, harm


def load_windows_classical(min_same=7, return_info=False):
    """8마디 중 min_same마디 이상이 한 지역 조(나머지는 다른/섞인 조 마디, 8이면 엄격). 창 시작 간격 >= HOP."""
    from train import good  # 순환 import 피하려고 여기서

    notes, meas, harm = load_tables()
    nby = dict(tuple(notes.groupby(["corpus", "piece"])))
    hby = dict(tuple(harm.sort_values(["mc", "on"]).groupby(["corpus", "piece"])))
    wins, info, st = [], [], Counter()
    for (corp, piece), m in meas.groupby(["corpus", "piece"]):
        key = (corp, piece)
        if key not in nby or key not in hby:
            continue
        h = hby[key]
        pid = f"{corp}/{piece}"
        chrows = [(r.mc, r.on, r.numeral, r.chord_type, r.relativeroot) for r in h.itertuples() if isinstance(r.numeral, str) and r.numeral != "@none"]
        keyrows = [(r.mc, r.on, r.globalkey, r.localkey, int(r.localkey_is_minor)) for r in h.itertuples()
                   if isinstance(r.localkey, str) and r.localkey_is_minor == r.localkey_is_minor]
        n1 = nby[key]
        mel_by_mc = {mc: [(r.on * 4, Fr(r.duration_qb).limit_denominator(12), int(r.midi)) for r in g.itertuples()]
                     for mc, g in n1[n1.staff == 1].groupby("mc")}
        tex = dict(tuple(n1.groupby("mc")))
        # 마디마다 (mc, 박자, 배율, 박자 Fraction, 조, 멜로디, volta, 조가 하나뿐인가) 또는 None
        bars = []
        for r in m.sort_values("mc").itertuples():
            ts = r.timesig
            bar = None
            st["bars_all"] += 1
            if ts in METER_MAP and Fr(r.act_dur) == Fr(ts):
                meter, scale = METER_MAP[ts]
                first, prev = around(keyrows, r.mc)
                ks = [(k[2], k[3], k[4]) for k in first]
                if prev and (not first or first[0][1] > 0):
                    ks.insert(0, (prev[0][2], prev[0][3], prev[0][4]))
                if ks:
                    st["bars_full_keyed"] += 1
                    mel = skyline_bar([(t, d, p) for t, d, p in mel_by_mc.get(r.mc, [])], Fr(ts) * 4, scale)
                    if pre_good(mel):
                        st["bars_melody_ok"] += 1
                        bar = (r.mc, meter, scale, Fr(ts), ks[0], mel, r.volta, len(set(ks)) == 1)
            bars.append(bar)
        # 박자가 같고 마디 번호가 이어지는 묶음
        runs, run = [], []
        for b in bars + [None]:
            if b is not None and run and b[1] == run[-1][1] and b[0] == run[-1][0] + 1 and not (b[6] >= 2):
                run.append(b)
                continue
            if len(run) >= WIN:
                runs.append(run)
            run = [b] if b is not None else []
        for run in runs:
            nxt = 0
            for s in range(len(run) - WIN + 1):
                w = run[s:s + WIN]
                if s < nxt:
                    continue
                (k0, cnt), = Counter(b[4] for b in w if b[7]).most_common(1) or [(None, 0)]
                if cnt < min_same:
                    continue
                gk, lk, is_min = k0
                tpc = local_tonic_pc(gk, lk)
                if tpc is None:
                    st["bad_localkey"] += 1
                    continue
                mode = "minor" if is_min else "major"
                allp = [(p, float(d)) for b in w for p, d in b[5] if p is not None]
                mean = sum(p * d for p, d in allp) / sum(d for _, d in allp)
                top = tpc + 12 * int((mean - 3 - tpc) // 12)  # 평균 rel이 [3,15)
                rel = [[(None if p is None else p - top, d) for p, d in b[5]] for b in w]
                meter = w[0][1]
                if not all(good(b, meter) for b in rel):
                    st["window_range_fail"] += 1
                    continue
                ch = []
                for b in w:
                    lab = bar_label(chrows, b[0], b[3]) if b[7] and b[4] == k0 else None  # 다른 조 마디의 라벨은 못 씀
                    c = label_chord(*lab, mode) if lab else None
                    if c in CHORDS[mode]:
                        st["chord_label"] += 1
                    else:
                        g = tex[b[0]]
                        c = ai.chord_of([((int(p) - top) % 12, float(d) * b[2]) for p, d in zip(g.midi, g.duration_qb)], mode)
                        st["chord_template"] += 1
                    ch.append(c)
                wins.append((pid, mode, meter, rel, ch))
                info.append((gk, lk))
                st[f"windows {meter} {mode}"] += 1
                st["bars_off_key"] += WIN - cnt
                nxt = s + HOP
    return (wins, st, info) if return_info else (wins, st)


# ---------- 통계 + 검증 ----------
def lead_share(wins):
    """단조 선율에서 으뜸 위 반음 11(이끈음)과 10(b7) 비율 (길이 가중)."""
    t = Counter()
    for _, mode, _, bars, _ in wins:
        if mode == "minor":
            for b in bars:
                for p, d in b:
                    if p is not None:
                        t["all"] += d
                        t[p % 12] += d
    return float(t[11] / t["all"]), float(t[10] / t["all"])


def main():
    assert local_tonic_pc("c", "III") == 3 and local_tonic_pc("C", "V") == 7  # c단조의 III = Eb, C장조의 V = G
    assert local_tonic_pc("Eb", "V") == 10 and local_tonic_pc("a", "VI") == 5 and local_tonic_pc("c", "VII") == 10
    assert local_tonic_pc("C", "bVI") == 8 and local_tonic_pc("f#", "III") == 9 and local_tonic_pc("bb", "i") == 10
    assert local_tonic_pc("c", "v") == 7 and local_tonic_pc("C", "vi") == 9 and local_tonic_pc("C", "i") == 0
    strict, _ = load_windows_classical(min_same=8)
    print(f'strict (8/8 bars one key): {len(strict)} windows')
    wins, st, info = load_windows_classical(min_same=7, return_info=True)
    for k in sorted(st):
        print(k, st[k])
    print(f"windows total {len(wins)}  pieces {len({w[0] for w in wins})}")
    print("%-5s %7s %7s" % ("meter", "major", "minor"))
    for m in BAR_BEATS:
        print("%-5s %7d %7d" % (m, st[f"windows {m} major"], st[f"windows {m} minor"]))
    nch = st["chord_label"] + st["chord_template"]
    print(f"chords from DCML labels {st['chord_label'] / nch:.1%}, template {st['chord_template'] / nch:.1%}")
    lt, b7 = lead_share(wins)
    print(f"classical minor melodies: leading tone {lt:.1%}, b7 {b7:.1%} of duration")
    import train
    fw, _ = train.load_windows(train.HERE / "data" / "raw" / "data_v2.txt")
    flt, fb7 = lead_share([w + ([],) for w in fw])
    print(f"folk minor melodies:      leading tone {flt:.1%}, b7 {fb7:.1%}")
    # 데이터로 조 변환 검증: 선율의 KK 상관이 '의도한 으뜸(rel 0)'에서 반음 위/아래(규칙을 잘못 읽으면 나오는 값)보다 높은 창 비율
    ok, n = Counter(), Counter()
    for (pid, mode, meter, bars, ch), (gk, lk) in zip(wins, info):
        h = np.zeros(12)
        for b in bars:
            for p, d in b:
                if p is not None:
                    h[p % 12] += float(d)
        r = key_corr(h)[MODES.index(mode)]
        for tag in ("all", f"{'min' if gk[0].islower() else 'maj'} {lk}"):
            n[tag] += 1
            ok[tag] += r[0] > max(r[1], r[11])
    print(f"intended tonic beats +-1 semitone tonic in {ok['all'] / n['all']:.1%} of windows")
    for tag, c in n.most_common(14):
        if tag != "all":
            print(f"   global {tag:10s} windows {c:5d}  ok {ok[tag] / c:.0%}")
    assert ok["all"] / n["all"] > 0.8, "local-key conversion looks wrong"
    for tag in ("min III", "min VI", "min VII", "maj V", "maj IV", "min v", "maj vi"):
        if n[tag] >= 30:
            assert ok[tag] / n[tag] > 0.7, tag
    assert lt > 3 * flt
    import random
    r = random.Random(0)
    for meter in BAR_BEATS:
        for mode in ("major", "minor"):
            w = r.choice([w for w in wins if w[2] == meter and w[1] == mode])
            print(f"-- {meter} {mode} {w[0]} chords {w[4]}")
            for b in w[3][:4]:
                print("   " + " ".join("R" if p is None else str(p) + f"({float(d):.2g})" for p, d in b))
    print("prep_classical OK")


if __name__ == "__main__":
    main()
