"""④ 뼈대, 폴백 선율, ⑥ 장식, ⑦ WAV 합성.

데이터 형식 (기능명세서 5번과 같음)
- skeleton (dict, JSON 저장 가능)
    {"mode": "major"|"minor", "tonic": "D", "tonic_midi": 74, "bpm": 96, "meter": "3/4",
     "bars": 8, "chords": ["I", "vi", ...], "height": [0..4]*8, "density": [0..2]*8,
     "valence": 0.63, "arousal": 0.41}
- melody (마디별 목록): [[(midi 또는 None=쉼표, 길이_4분음표박), ...], ...]  마디마다 길이 합 = BAR_BEATS[meter]
- notes (캐시 저장, WAV 입력): [{"t": 초, "pitch": "D5", "len": 초, "vel": 0~1}, ...]
"""

# ---- 공용 상수 (ai.py, train.py도 이것을 import) ----
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# 4분음표 박 단위 마디 길이
BAR_BEATS = {"3/4": 3, "4/4": 4, "6/8": 3}

# 으뜸음 기준 반음 거리. 화음 이름은 이 표에 있는 것만 씀
CHORDS = {
    "major": {"I": (0, 4, 7), "ii": (2, 5, 9), "iii": (4, 7, 11), "IV": (5, 9, 0),
              "V": (7, 11, 2), "vi": (9, 0, 4)},
    "minor": {"i": (0, 3, 7), "ii°": (2, 5, 8), "III": (3, 7, 10), "iv": (5, 8, 0),
              "V": (7, 11, 2), "VI": (8, 0, 3), "VII": (10, 2, 5)},
}
SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 11)}  # 단조 = 화성단음계 (이끈음 11)


TONIC_LOW = {"major": 66, "minor": 62}  # 으뜸음이 놓이는 12반음 창의 아래끝: 장 F#4~F5, 단 D4~C#5 (단조가 더 낮게)


def tonic_midi(tonic: str, mode: str = "major") -> int:
    lo = TONIC_LOW[mode]
    return lo + (PITCH_NAMES.index(tonic) - lo) % 12


def name_to_midi(name: str) -> int:
    return PITCH_NAMES.index(name[:-1]) + 12 * (int(name[-1]) + 1)


def midi_to_name(m: int) -> str:
    return f"{PITCH_NAMES[m % 12]}{m // 12 - 1}"


# 장·단조 키 판별 (Krumhansl-Kessler). mode_check.py, ai.py(best_of)가 같이 씀
KK = {"major": [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
      "minor": [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]}
MODES = ("major", "minor")


# ================= 여기부터 구현 =================
import io
import random
import wave

import numpy as np

# ---- knobs ----
METER = "3/4"                    # 기본 박자
VALENCE_W = (0.69, 0.22, 0.05)   # 밝기, 채도, 따뜻함 가중치 (Valdez & Mehrabian 1994 + 약한 색상 항)
VALENCE_TH = 0.41                # 이상이면 장조 (명화 25점·마커 시험에서 가장 잘 맞는 값, painting_test)
INK_FULL = 0.4                   # 잉크 비율이 이 값이면 arousal의 잉크 항이 1
AROUSAL_TH = (0.33, 0.66)        # arousal 0/1/2 단계 경계
BPM = {"major": {"3/4": (100, 112, 126), "6/8": (100, 112, 126), "4/4": (128, 144, 160)},   # 장조 밝고 빠르게
       "minor": {"3/4": (76, 84, 96), "6/8": (76, 84, 96), "4/4": (96, 108, 124)}}      # 단조 느리게 (8마디 ≈ 19초)
TONIC_BY_COLOR = {"red": "C", "yellow": "D", "green": "F", "blue": "G", "purple": "A", "black": "E"}
PROGRESSIONS = {
    "major": [["I", "IV", "V", "I", "I", "IV", "V", "I"],
              ["I", "V", "vi", "IV", "I", "IV", "V", "I"],
              ["I", "vi", "ii", "V", "I", "IV", "V", "I"]],
    "minor": [["i", "iv", "V", "i", "i", "iv", "V", "i"],       # 으뜸 중심, V는 이끈음 포함, 장조색 화음은 VI 한 마디까지
              ["i", "VI", "iv", "V", "i", "iv", "V", "i"],
              ["i", "iv", "ii°", "V", "VI", "iv", "V", "i"]],
}
DENSITY_TH = (0.05, 0.15)        # col_ink 기준 밀도 0/1/2 경계
HEIGHT_REL = (1, 6, 9, 12, 17)   # 높이 단계별 으뜸음 대비 목표 반음 (학습 데이터 단계별 평균에 맞춤, model/meta.json)
POOL = {"major": (0, 2, 4, 7, 9), "minor": (0, 2, 3, 5, 7, 8)}  # 폴백 음 후보(+화음음). 단조는 나란한조 5음음계가 아니고, 이끈음은 V 위에서만
RHYTHMS = {  # 밀도별 마디 리듬 후보 (4분음표 박 단위)
    "3/4": [[[3], [2, 1]], [[1, 1, 1], [1.5, .5, 1]], [[.5] * 6, [1, .5, .5, .5, .5]]],
    "4/4": [[[4], [2, 2], [3, 1]], [[1, 1, 1, 1], [1.5, .5, 1, 1]], [[.5] * 8, [1, .5, .5, 1, .5, .5]]],
}
RHYTHMS["6/8"] = RHYTHMS["3/4"]
ACC_PATTERNS = [[0, 1, 2, 1], [0, 2, 1, 2], [0, 1, 2, 0], [0, 2, 1, 0]]  # 반주 분산화음 (화음음 번호)
ACC_VEL, GRACE_VEL, GRACE_LEN = 0.45, 0.5, 0.07
MEL_VEL = {"major": 0.85, "minor": 0.7}      # 선율 세기
GRACE_P = {"major": 0.25, "minor": 0.06}     # 꾸밈음 확률 (단조는 드물게)
BASS_DROP = {"major": 12, "minor": 24}       # 반주 뿌리음이 으뜸음보다 낮은 반음 수 (단조는 한 옥타브 더 아래)
TAU_C5 = 1.2                     # 오르골 C5 울림 시간상수(초). 높을수록 짧아짐
TAIL = 1.0                       # 마지막 음 뒤 여운(초)


def key_corr(hist):
    """12음 히스토그램과 24개 조(2x12, [장/단][으뜸음])의 상관계수."""
    return np.array([[np.corrcoef(hist, np.roll(KK[m], k))[0, 1] for k in range(12)] for m in MODES])


def key_margin(hist, mode, tonic_pc):
    """의도한 조의 상관 - 다른 23개 조 중 최고 상관. 0보다 크면 선율만으로 그 조가 이긴다."""
    r = key_corr(hist)
    mine = r[MODES.index(mode), tonic_pc]
    r[MODES.index(mode), tonic_pc] = -9
    return mine - r.max()


def skeleton(feat):
    wb, ws, ww = VALENCE_W
    valence = wb * feat["bright"] + ws * feat["sat"] + ww * (feat["warm"] - 0.5)
    arousal = 0.5 * feat["sat"] + 0.5 * min(1, feat["ink"] / INK_FULL)
    mode = "major" if valence >= VALENCE_TH else "minor"
    level = sum(arousal >= t for t in AROUSAL_TH)
    n = feat["n_colors"]
    chords = PROGRESSIONS[mode][0 if n <= 2 else 1 if n <= 4 else 2]
    height, density, prev = [], [], 2
    for ch, ci in zip(feat["col_height"], feat["col_ink"]):
        if ch is None:
            height.append(prev)
            density.append(0)
        else:
            prev = max(0, min(4, int(ch * 5)))
            height.append(prev)
            density.append(sum(ci >= t for t in DENSITY_TH))
    density[-1] = 0
    tonic = TONIC_BY_COLOR[feat["dominant"]]
    return {"mode": mode, "tonic": tonic, "tonic_midi": tonic_midi(tonic, mode), "bpm": BPM[mode][METER][level],
            "meter": METER, "bars": 8, "chords": list(chords), "height": height, "density": density,
            "valence": round(valence, 2), "arousal": round(arousal, 2)}


def fallback_melody(sk, seed):
    rng = random.Random(seed)
    tonic, meter, mode = sk["tonic_midi"], sk["meter"], sk["mode"]
    melody = []
    for b in range(sk["bars"]):
        if b == sk["bars"] - 1:
            melody.append([(tonic, float(BAR_BEATS[meter]))])
            break
        target = tonic + HEIGHT_REL[sk["height"][b]]
        chord = {(tonic + o) % 12 for o in CHORDS[mode][sk["chords"][b]]}
        pcs = chord | {(tonic + o) % 12 for o in POOL[mode]}
        pool = [p for p in range(40, 109) if p % 12 in pcs]
        cur = min((p for p in pool if p % 12 in chord), key=lambda p: abs(p - target))
        bar, t = [], 0.0
        for i, ln in enumerate(rng.choice(RHYTHMS[meter][sk["density"][b]])):
            if i:
                k = pool.index(cur)
                step = rng.choice((-1, 1))
                if abs(cur - target) > 5:  # 목표에서 멀면 되돌아옴
                    step = 1 if cur < target else -1
                at = lambda d: pool[max(0, min(len(pool) - 1, k + step * d))]
                cur = at(1)
                if t == int(t) and cur % 12 not in chord and rng.random() < 0.7:  # 박 위는 화음음 선호
                    cur = next((at(d) for d in (1, 2) if at(d) % 12 in chord), cur)
            bar.append((cur, ln))
            t += ln
        melody.append(bar)
    return melody


def _walk(sk, melody):
    """(마디, 시작 초, midi 또는 None, 박 길이)를 차례로."""
    spb = 60 / sk["bpm"]
    t = 0.0
    for b, bar in enumerate(melody):
        for p, ln in bar:
            yield b, t, p, ln
            t += ln * spb


def to_notes(sk, melody, vel=None):
    vel = MEL_VEL[sk["mode"]] if vel is None else vel
    spb = 60 / sk["bpm"]
    return [{"t": round(t, 4), "pitch": midi_to_name(p), "len": round(ln * spb, 4), "vel": vel}
            for _, t, p, ln in _walk(sk, melody) if p is not None]


def ornament(sk, melody, rng):
    spb = 60 / sk["bpm"]
    beats = BAR_BEATS[sk["meter"]]
    out = []
    for b in range(sk["bars"]):
        offs = CHORDS[sk["mode"]][sk["chords"][b]]
        base = sk["tonic_midi"] - BASS_DROP[sk["mode"]]
        tones = [base + o + (12 if o < offs[0] else 0) for o in offs]  # 오름차순 정렬
        t0 = b * beats * spb
        if b == sk["bars"] - 1:  # 마지막 마디는 뿌리음 하나
            out.append({"t": round(t0, 4), "pitch": midi_to_name(tones[0]),
                        "len": round(beats * spb, 4), "vel": ACC_VEL})
            continue
        pat = rng.choice(ACC_PATTERNS)
        for i in range(beats):
            out.append({"t": round(t0 + i * spb, 4), "pitch": midi_to_name(tones[pat[i % 4]]),
                        "len": round(spb * 1.5, 4), "vel": ACC_VEL})
    scale = {(sk["tonic_midi"] + o) % 12 for o in SCALES[sk["mode"]]}
    for b, t, p, ln in _walk(sk, melody):
        if p is not None and ln >= 1 and b < sk["bars"] - 1 and t >= GRACE_LEN and rng.random() < GRACE_P[sk["mode"]]:
            up = next((q for q in (p + 1, p + 2) if q % 12 in scale), p + 2)  # 음계 안의 바로 윗음
            out.append({"t": round(t - GRACE_LEN, 4), "pitch": midi_to_name(up),
                        "len": GRACE_LEN, "vel": GRACE_VEL})
    return out


DRIVE = 1.3  # 음량 키우기: 클수록 크게 들리고 큰 소리가 눌림. 0.01이면 거의 안 키움


def render(notes, sr=16000):
    end = max(n["t"] + n["len"] for n in notes) + TAIL
    buf = np.zeros(int(end * sr))
    for n in notes:
        f = 440 * 2 ** ((name_to_midi(n["pitch"]) - 69) / 12)
        tau = min(3.0, max(0.25, TAU_C5 * (523.25 / f) ** 0.7))
        i0 = int(n["t"] * sr)
        m = min(int(5 * tau * sr), len(buf) - i0)
        if m <= 0:
            continue
        tt = np.arange(m) / sr
        sig = np.zeros(m)
        # (배수, 진폭, 감쇠 배율): 2배음은 빨리, 비정수 배음(5.4)은 약하게
        for mult, amp, fast in ((1, 1.0, 1), (2, 0.4, 2), (5.4, 0.12, 3)):
            if f * mult < 0.45 * sr:
                sig += amp * np.sin(2 * np.pi * f * mult * tt) * np.exp(-tt * fast / tau)
        sig *= np.minimum(1, tt / 0.0025) * n["vel"]
        buf[i0:i0 + m] += sig
    fade = min(len(buf), int(0.5 * sr))
    buf[-fade:] *= np.linspace(1, 0, fade)
    buf /= max(1e-9, np.abs(buf).max())
    buf = 0.98 * np.tanh(DRIVE * buf) / np.tanh(DRIVE)  # 최고점은 그대로 두고 작은 소리를 키움
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((buf * 32767).astype("<i2").tobytes())
    return out.getvalue()


if __name__ == "__main__":
    import os
    feat = {"bright": 0.7, "warm": 0.6, "sat": 0.6, "ink": 0.2, "n_colors": 3, "dominant": "red",
            "col_height": [0.9, 0.7, None, 0.5, 0.3, 0.2, 0.6, 0.8],
            "col_ink": [0.2, 0.1, 0.0, 0.04, 0.3, 0.1, 0.2, 0.2]}
    sk = skeleton(feat)
    print(sk)
    assert sk["mode"] == "major" and sk["tonic"] == "C" and len(sk["height"]) == 8
    assert sk["height"][2] == sk["height"][1] and sk["density"][2] == 0 and sk["density"][7] == 0
    other = skeleton({**feat, "bright": 0.2, "warm": 0.1, "dominant": "blue"})
    assert other != sk and other["mode"] == "minor"
    assert other["bpm"] < sk["bpm"] and all(max(BPM["minor"][m]) < min(BPM["major"][m]) for m in BPM["major"])
    assert all(66 <= tonic_midi(t) <= 77 and 62 <= tonic_midi(t, "minor") <= 73 for t in PITCH_NAMES)
    for mode in MODES:  # 화음 진행: 으뜸으로 시작·끝, V는 장3화음이라 이끈음 허용, 단조의 장조색 마디 <= 1
        for prog in PROGRESSIONS[mode]:
            assert prog[0] == prog[-1] == ("I" if mode == "major" else "i") and "V" in prog and "iii" not in prog
    assert all(sum(c in ("III", "VI", "VII") for c in p) <= 1 for p in PROGRESSIONS["minor"])
    for seed in range(20):  # 단조 폴백: 이끈음(11)은 V 위에서만, 나란한조 으뜸 화음 밖 음 없음
        m = fallback_melody(other, seed)
        for b, bar in enumerate(m[:-1]):
            if other["chords"][b] != "V":
                assert all(p is None or (p - other["tonic_midi"]) % 12 != 11 for p, _ in bar), (seed, b)
        assert m[-1][-1][0] == other["tonic_midi"]
    for meter in ("3/4", "4/4", "6/8"):
        s = {**sk, "meter": meter, "bpm": BPM[sk["mode"]][meter][1]}
        m = fallback_melody(s, 123)
        assert len(m) == 8 and all(sum(l for _, l in bar) == BAR_BEATS[meter] for bar in m), meter
        assert m == fallback_melody(s, 123)
        assert all(p is None or 40 <= p <= 108 for bar in m for p, _ in bar)
    mel = fallback_melody(sk, 123)
    assert mel != fallback_melody(sk, 124)
    notes = to_notes(sk, mel) + ornament(sk, mel, random.Random())
    wav = render(notes)
    with wave.open(io.BytesIO(wav)) as w:
        dur = w.getnframes() / w.getframerate()
    assert 12 <= dur <= 19, dur
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "selfcheck.wav")
    open(path, "wb").write(wav)
    print(f"music.py OK, {len(notes)} notes, {dur:.1f}s -> {path}")
