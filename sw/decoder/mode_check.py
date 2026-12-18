"""장·단조 구분 측정기: '단조 곡이 장조처럼 들린다'를 숫자로 잰다 (테스트 아님, 항상 exit 0).

  python mode_check.py [--wav DIR] [--model DIR]      (decoder/ 안에서, orgel venv)
--model DIR: melody.pt + meta.json 이 든 폴더의 모델로 ai.generate 를 바꿔 끼움 (전/후 비교용).
다른 generate(sk, seed) 함수를 재려면 아래 GENERATORS 에 넣으면 된다.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

import ai
import music

N = 40
from music import MODES, key_corr

MAJOR_Q = {"III", "VI", "VII"}  # 단조에서 장조색을 내는 화음. V는 일부러 뺌: 화성단음계의 딸림화음(이끈음)이라 단조다움을 만든다
DEG = [10, 11, 8, 9, 4]   # b7 / 이끈음 / b6 / 올린6 / 장3도 (앞에 으뜸 3화음 0,3,7 합계가 따로 붙음)
DEG_NAMES = ["0,3,7", "b7", "lead", "b6", "r6", "M3", "other"]


def hist_of(pairs):
    h = np.zeros(12)
    for p, w in pairs:
        h[p % 12] += w
    return h


def key_stats(hist, mode, tonic):
    r = key_corr(hist)
    mi = MODES.index(mode)
    mine = r[mi, tonic]
    others = r.copy()
    others[mi, tonic] = -9
    best = np.unravel_index(others.argmax(), r.shape)
    rel = (1 - mi, (tonic + (3 if mode == "minor" else 9)) % 12)  # 나란한조
    win = mine >= others.max()
    return dict(ok=win, rel=(not win) and tuple(best) == rel, dr=mine - others.max())


def degrees(hist, tonic):
    h = np.roll(hist, -tonic)
    h = h / h.sum()
    out = [h[[0, 3, 7]].sum()] + [h[d] for d in DEG]
    return out + [1 - sum(out)]


def build_skeletons():
    rng = random.Random(2026)
    sks = {m: [] for m in MODES}
    for m in MODES:
        for _ in range(N):
            n = rng.randint(1, 6)
            ch = [None if rng.random() < .15 else rng.random() for _ in range(8)]
            feat = dict(bright=rng.random(), sat=rng.random(), warm=rng.random(), ink=rng.random(), n_colors=n,
                        dominant=rng.choice(list(music.TONIC_BY_COLOR)), col_height=ch,
                        col_ink=[0.0 if c is None else rng.random() * .5 for c in ch])
            sk = music.skeleton(feat)
            lv = music.BPM[sk["mode"]][sk["meter"]].index(sk["bpm"])
            sk["mode"] = m  # 강제. 으뜸음 높이·BPM·화음 진행도 그 조성 것으로 다시
            sk["tonic_midi"] = music.tonic_midi(sk["tonic"], m)
            sk["bpm"] = music.BPM[m][sk["meter"]][lv]
            sk["chords"] = list(music.PROGRESSIONS[m][0 if n <= 2 else 1 if n <= 4 else 2])
            sks[m].append(sk)
    return sks


def measure(sk, mel, rng):
    """한 곡 -> {'mel': 선율만, 'all': 선율+반주+꾸밈음} 각각 (히스토그램, 평균음높이, 마디당 음 수)."""
    notes = music.to_notes(sk, mel) + music.ornament(sk, mel, rng)
    flat = [(p, ln) for bar in mel for p, ln in bar if p is not None]
    mp = [(music.name_to_midi(n["pitch"]), n["len"]) for n in notes]
    view = lambda pairs: (hist_of(pairs), np.mean([p for p, _ in pairs]), len(pairs) / sk["bars"])
    last = [p for p, _ in mel[-1] if p is not None]
    bars_q = [c in MAJOR_Q for c in sk["chords"]]
    q_dur = sum(ln for b, bar in zip(bars_q, mel) if b for p, ln in bar if p is not None)
    ct = ai.chord_tone_share(mel, sk["mode"], sk["chords"], sk["tonic_midi"])
    return dict(mel=view(flat), all=view(mp), ct=ct, final=bool(last) and last[-1] % 12 == sk["tonic_midi"] % 12,
                q_bars=np.mean(bars_q), q_dur=q_dur / sum(ln for _, ln in flat))


def selfcheck():
    c_harm_minor = hist_of([(0, 3), (2, 1), (3, 2), (5, 1), (7, 2), (8, 1), (11, 1)])
    assert key_stats(c_harm_minor, "minor", 0)["ok"], "C harmonic minor must be C minor"
    assert key_stats(c_harm_minor, "major", 0)["dr"] < 0
    c_triad = hist_of([(0, 3), (4, 2), (7, 2), (2, .5), (5, .5), (9, .3), (11, .3)])
    assert key_stats(c_triad, "major", 0)["ok"], "C major triad line must be C major"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav")
    ap.add_argument("--model")
    a = ap.parse_args()
    selfcheck()
    if a.model:  # ai.py 맨 아래 로더와 같은 일
        d = Path(a.model)
        ck = torch.load(d / "melody.pt", map_location="cpu", weights_only=True)
        ai.MODEL = ai.GPT(**ck["cfg"])
        ai.MODEL.load_state_dict(ck["model"])
        ai.MODEL.eval()
        ai.META = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    gens = {"fallback": music.fallback_melody}
    if ai.MODEL is not None:
        gens = {"ai": ai.generate, **gens}
    sks = build_skeletons()
    res = {}  # (src, mode) -> [measure, ...]
    for src, g in gens.items():
        for m in MODES:
            res[src, m] = [measure(sk, g(sk, i), random.Random(1000 + i)) for i, sk in enumerate(sks[m])]
    pc = lambda x: f"{100 * np.mean(x):5.1f}"
    for view, title in (("mel", "MELODY ALONE"), ("all", "MELODY + ACCOMPANIMENT + GRACE")):
        print(f"\n== {title} (n={N}/mode)  key: KK profiles, duration-weighted ==")
        print(f"{'src':9}{'mode':6}{'key=ok%':>8}{'=relat%':>8}{'dr':>7}{'tonic-end%':>11}{'meanMIDI':>9}{'notes/bar':>10}")
        for (src, m), rows in res.items():
            ks = [key_stats(r[view][0], m, sk["tonic_midi"] % 12) for r, sk in zip(rows, sks[m])]
            print(f"{src:9}{m:6}{pc([k['ok'] for k in ks]):>8}{pc([k['rel'] for k in ks]):>8}"
                  f"{np.mean([k['dr'] for k in ks]):7.3f}{pc([r['final'] for r in rows]):>11}"
                  f"{np.mean([r[view][1] for r in rows]):9.1f}{np.mean([r[view][2] for r in rows]):10.1f}")
        print(f"scale-degree share % (rel. tonic): {'src':9}{'mode':6}" + "".join(f"{n:>7}" for n in DEG_NAMES))
        for (src, m), rows in res.items():
            d = np.mean([degrees(r[view][0], sk["tonic_midi"] % 12) for r, sk in zip(rows, sks[m])], axis=0)
            print(f"{'':34}{src:9}{m:6}" + "".join(f"{100 * x:7.1f}" for x in d))
    print("\n== chord-tone share: % of melody duration on integer-beat onsets whose pitch class is a tone of that bar's skeleton chord ==")
    for (src, m), rows in res.items():
        print(f"{src:9}{m:6}{pc([r['ct'] for r in rows]):>8}")
    print("\n== mode contrast (skeleton): mean BPM / tonic MIDI ==")
    for m in MODES:
        print(f"{m:6} BPM {np.mean([sk['bpm'] for sk in sks[m]]):6.1f}   tonic MIDI {np.mean([sk['tonic_midi'] for sk in sks[m]]):5.1f}")
    print("\n== major-colour chords in MINOR skeletons (III,VI,VII; V excluded) ==")
    for src in gens:
        rows = res[src, "minor"]
        print(f"{src:9} bars {pc([r['q_bars'] for r in rows])}%   melody duration over those bars {pc([r['q_dur'] for r in rows])}%")
    if a.wav:
        out = Path(a.wav)
        out.mkdir(parents=True, exist_ok=True)
        src = "ai" if "ai" in gens else "fallback"
        for m in MODES:
            for i, sk in enumerate(sks[m][:3], 1):
                mel = gens[src](sk, i - 1)
                notes = music.to_notes(sk, mel) + music.ornament(sk, mel, random.Random(1000 + i))
                (out / f"{m}_{src}_{i}.wav").write_bytes(music.render(notes))
        print(f"\nwav -> {out} ({src})")


if __name__ == "__main__":
    main()
