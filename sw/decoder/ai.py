"""AI 선율 생성: 작은 GPT + 제약 샘플링. train.py가 모델/라벨 함수를 import해서 같이 씀.

generate(sk, seed) -> melody(마디 8개, 각 [(midi|None, 길이_박), ...]) 또는 모델이 없으면 None.
"""
import json
import time
from fractions import Fraction as Fr
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from music import BAR_BEATS, CHORDS, key_margin, midi_to_name

HERE = Path(__file__).parent
TOPK, TEMP, N_BEST = 8, 0.9, 8  # N_BEST 8: 4보다 화음·조성 모두 나음, 처음 본 카드만 +0.5~1초 (11-20 측정)
CHORD_W = 10  # 후보 비용에 더하는 가중치: CHORD_W * (1 - 박 위 음의 화음 구성음 비율). 0 = 끔
KEY_W = 10  # 후보 비용에 더하는 키 불명확도 가중치: miss + KEY_W * (-key_margin)
GEN_REL = (-5, 26)  # 생성 때 허용하는 상대음 범위 (학습 데이터는 -12..30)
REL = range(-12, 31)
DURS = [Fr(1, 4), Fr(1, 3), Fr(1, 2), Fr(2, 3), Fr(3, 4), Fr(1), Fr(3, 2), Fr(2), Fr(3), Fr(4)]
ROMANS = ["I", "ii", "iii", "IV", "V", "vi", "i", "ii°", "III", "iv", "VI", "VII"]
VOCAB = (["PAD", "BOS", "EOS", "BAR", "MODE_major", "MODE_minor"] + [f"METER_{m}" for m in BAR_BEATS]
         + [f"CH_{r}" for r in ROMANS] + [f"H_{i}" for i in range(5)] + [f"D_{i}" for i in range(3)]
         + ["P_REST"] + [f"P_{r}" for r in REL] + [f"DUR_{d}" for d in DURS])
T = {t: i for i, t in enumerate(VOCAB)}


# ---------- 라벨 (마디 = [(rel|None, 길이 Fraction), ...]) ----------
def chord_of(bar, mode):
    best = None
    pref = ["I", "i", "V", "IV", "iv"]  # 동점이면 이 순서
    for r, pcs in CHORDS[mode].items():
        s = sum(d for p, d in bar if p is not None and p % 12 in pcs)
        key = (s, -pref.index(r) if r in pref else -9)
        if best is None or key > best[0]:
            best = (key, r)
    return best[1]


def mean_rel(bar):
    ns = [(p, d) for p, d in bar if p is not None]
    return float(sum(p * d for p, d in ns) / sum(d for _, d in ns)) if ns else None


def level(v, edges):
    return sum(v > e for e in edges)


def bar_levels(bar, meter, meta):
    m = mean_rel(bar)
    return (None if m is None else level(m, meta["height_edges"])), level(len(bar), meta["density_edges"][meter])


# ---------- 모델 (nanoGPT식) ----------
class Block(nn.Module):
    def __init__(s, d, h, p):
        super().__init__()
        s.h, s.p = h, p
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        s.drop = nn.Dropout(p)

    def forward(s, x, past=None):
        B, L, D = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, L, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        if past is None:  # 학습
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=s.p if s.training else 0.0)
        else:  # 추론 (KV 캐시)
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
            S = k.shape[2]
            mask = torch.ones(L, S, dtype=torch.bool).tril(S - L)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + s.drop(s.o(a.transpose(1, 2).reshape(B, L, D)))
        return x + s.drop(s.mlp(s.ln2(x))), (k, v)


class GPT(nn.Module):
    def __init__(s, n_layer=4, d=256, n_head=4, block=320, vocab=len(VOCAB), p=0.1):
        super().__init__()
        s.cfg = dict(n_layer=n_layer, d=d, n_head=n_head, block=block, vocab=vocab, p=p)
        s.wte, s.wpe = nn.Embedding(vocab, d), nn.Embedding(block, d)
        s.blocks = nn.ModuleList(Block(d, n_head, p) for _ in range(n_layer))
        s.ln, s.drop = nn.LayerNorm(d), nn.Dropout(p)
        s.head = nn.Linear(d, vocab, bias=False)
        s.head.weight = s.wte.weight
        s.apply(s._init)

    def _init(s, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def empty_past(s):
        c = s.cfg
        z = torch.zeros(1, c["n_head"], 0, c["d"] // c["n_head"])
        return [(z, z)] * c["n_layer"]

    def forward(s, idx, past=None):
        off = 0 if past is None else past[0][0].shape[2]
        x = s.drop(s.wte(idx) + s.wpe(torch.arange(off, off + idx.shape[1], device=idx.device)))
        new = []
        for i, b in enumerate(s.blocks):
            x, kv = b(x, None if past is None else past[i])
            new.append(kv)
        return s.head(s.ln(x)), new


# ---------- 제약 샘플링 ----------
_PIDS = torch.tensor([T["P_REST"]] + [T[f"P_{r}"] for r in range(GEN_REL[0], GEN_REL[1] + 1)])
_DIDS = torch.tensor([T[f"DUR_{d}"] for d in DURS])
_D12 = [int(d * 12) for d in DURS]  # 12분 단위 정수 (1/4=3, 1/3=4)


@torch.no_grad()
def sample(model, meta, mode, meter, chords, height, density, gen):
    """한 후보. 반환: 마디 8개, 각 [(rel|None, Fraction)]."""
    past = model.empty_past()

    def feed(toks):
        nonlocal past
        lg, past = model(torch.tensor([toks]), past)
        return lg[0, -1]

    def pick(lg, ids):
        v, i = (lg[ids] / TEMP).topk(min(TOPK, len(ids)))
        return int(ids[i[torch.multinomial(F.softmax(v, -1), 1, generator=gen)]])

    pending = [T["BOS"], T[f"MODE_{mode}"], T[f"METER_{meter}"]]
    out = []
    for b in range(8):
        pending += [T["BAR"], T[f"CH_{chords[b]}"], T[f"H_{height[b]}"], T[f"D_{density[b]}"]]
        lg, rem, bar = feed(pending), BAR_BEATS[meter] * 12, []
        while rem > 0:
            p = pick(lg, _PIDS)
            lg = feed([p])
            # 남는 길이가 1,2,5(/12)면 어떤 음길이로도 못 채우므로 그런 선택은 막음
            ok = [i for i, d in enumerate(_D12) if d <= rem and rem - d not in (1, 2, 5)]
            d = pick(lg, _DIDS[ok])
            k = _DIDS.tolist().index(d)
            rem -= _D12[k]
            bar.append((None if p == T["P_REST"] else int(VOCAB[p][2:]), DURS[k]))
            if rem > 0:
                lg = feed([d])
            else:
                pending = [d]
        out.append(bar)
    # 마지막 소리 나는 음 = 으뜸음 (가장 가까운 옥타브). 소리 나는 음이 없으면 첫 음을 으뜸음으로
    i = max((i for i, (p, _) in enumerate(out[-1]) if p is not None), default=0)
    p = out[-1][i][0]
    out[-1][i] = (0 if p is None else round(p / 12) * 12, out[-1][i][1])
    return out


def miss(bars, meter, height, density, meta):
    """요청 레벨과의 차이 합 (작을수록 좋음). 전부 쉼표인 마디는 5."""
    c = 0
    for bar, h, d in zip(bars, height, density):
        lh, ld = bar_levels(bar, meter, meta)
        c += (5 if lh is None else abs(lh - h)) + abs(ld - d)
    return c


def key_cost(bars, mode):
    """선율만의 키 불명확도: -(의도한 조 상관 - 다른 조 최고 상관). 으뜸음 = rel 0."""
    h = np.zeros(12)
    for bar in bars:
        for p, d in bar:
            if p is not None:
                h[p % 12] += float(d)
    return -key_margin(h, mode, 0) if h.any() else 1.0


def chord_tone_share(bars, mode, chords, tonic=0):
    """정수 박에서 시작하는 음 중, 그 마디 화음의 구성음인 길이 비율 (mode_check.py도 씀). 음은 tonic 기준 절대값."""
    ct = tot = 0.0
    for bar, ch in zip(bars, chords):
        pcs = CHORDS[mode][ch]
        t = 0.0
        for p, d in bar:
            if p is not None and round(t * 12) % 12 == 0:
                tot += float(d)
                ct += float(d) * ((p - tonic) % 12 in pcs)
            t += float(d)
    return ct / tot if tot else 1.0


on_progress = None  # (전체 후보 수, 지금까지의 비용 목록). 서버 화면에 진행률을 보여줄 때 씀


def best_of(model, meta, mode, meter, chords, height, density, seed, n=None):
    best = None
    costs = []
    for s in range(seed, seed + (n or N_BEST)):
        bars = sample(model, meta, mode, meter, chords, height, density, torch.Generator().manual_seed(s))
        c = miss(bars, meter, height, density, meta) + KEY_W * key_cost(bars, mode)
        if CHORD_W:
            c += CHORD_W * (1 - chord_tone_share(bars, mode, chords))
        if best is None or c < best[0]:
            best = (c, bars)
        costs.append(float(c))
        if on_progress:
            on_progress(n or N_BEST, list(costs))
    return best[1]


# ---------- 로드 + generate ----------
MODEL = META = None
if (HERE / "model" / "melody.pt").exists() and (HERE / "model" / "meta.json").exists():
    _ck = torch.load(HERE / "model" / "melody.pt", map_location="cpu", weights_only=True)
    MODEL = GPT(**_ck["cfg"])
    MODEL.load_state_dict(_ck["model"])
    MODEL.eval()
    META = json.loads((HERE / "model" / "meta.json").read_text(encoding="utf-8"))


def generate(sk: dict, seed: int):
    if MODEL is None:
        return None
    bars = best_of(MODEL, META, sk["mode"], sk["meter"], sk["chords"], sk["height"], sk["density"], seed)
    # 단조 V 마디: 반주가 V 3화음(이끈음 포함)을 치므로 선율의 b7(rel 10)은 이끈음(11)으로 (대립 관계 방지)
    up = lambda c, p: p + 1 if sk["mode"] == "minor" and c == "V" and p % 12 == 10 else p
    return [[(None if p is None else sk["tonic_midi"] + up(c, p), float(d)) for p, d in bar] for bar, c in zip(bars, sk["chords"])]


if __name__ == "__main__":
    sk = {"mode": "major", "meter": "3/4", "tonic_midi": 74, "chords": ["I", "vi", "IV", "V", "I", "ii", "V", "I"],
          "height": [1, 2, 3, 4, 3, 2, 1, 0], "density": [1, 1, 2, 2, 1, 1, 2, 0]}
    t = time.time()
    m = generate(sk, 7)
    dt = time.time() - t
    if m is None:
        raise SystemExit("model/melody.pt 없음 -> generate() = None")
    assert m == generate(sk, 7), "같은 seed인데 결과가 다름"
    assert len(m) == 8
    for bar in m:
        assert abs(sum(Fr(d).limit_denominator(12) for _, d in bar) - BAR_BEATS[sk["meter"]]) == 0, bar
    mn = {**sk, "mode": "minor", "chords": ["i", "iv", "V", "V", "i", "iv", "V", "i"]}
    for seed in range(12):  # 단조 V 마디에는 b7이 없어야 함
        for bar, c in zip(generate(mn, seed), mn["chords"]):
            assert c != "V" or all(p is None or (p - mn["tonic_midi"]) % 12 != 10 for p, _ in bar), (seed, bar)
    for bar in m:
        print(" ".join(("R" if p is None else midi_to_name(p)) + f"({d:.2f})" for p, d in bar))
    print(f"generate time: {dt:.2f}s (N={N_BEST})")
