"""folk-rnn data_v2 -> 8마디 창(뼈대 라벨 + 음) -> 작은 GPT 학습 + 준수도 평가.

  python train.py [--minutes 40]      학습 + 평가 (기본 --data classical)
  python train.py --eval              저장된 model/로 평가만
  python train.py --data folk         예전 folk 데이터 (data/raw/data_v2.txt, folk-rnn, MIT)
  python train.py --init PATH.pt      이 가중치에서 이어서 학습 (wpe는 크기 맞춰 자름/채움)
classical = prep_classical.py (DCML Distant Listening Corpus, CC BY-NC-SA 4.0). window = (id, mode, meter, bars, chords)
"""
import argparse
import json
import math
import random
import re
import time
from collections import Counter
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import ai
from ai import T, VOCAB, DURS, GPT
from music import BAR_BEATS, SCALES, midi_to_name

HERE = Path(__file__).parent
MODE_OF = {"maj": "major", "mix": "major", "min": "minor", "dor": "minor"}
FLATS = {"maj": "", "mix": "B", "min": "BEA", "dor": "BE"}  # 조표 (C 기준)
STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
ACC = {"^": 1, "_": -1, "=": 0}
TUP = {2: Fr(3, 2), 3: Fr(2, 3), 4: Fr(3, 4)}
NOTE = re.compile(r"^([_^=]?)([A-Ga-gz])([,']*)$")
DUR = re.compile(r"^(\d*)(/\d*)?([<>]?)$")
MAXN = 16  # 마디당 최대 음 수


# ---------- ABC 파싱 ----------
def parse_bars(music, flats):
    """-> 마디 목록, 마디 = [(rel|None, 길이 Fraction)]. 모르는 토큰이면 ValueError."""
    bars, cur, acc = [], [], {}
    fac, left, pend, chord = Fr(1), 0, Fr(1), None
    for tok in music.split():
        m = NOTE.match(tok)
        if tok[0] in "|:":  # |: :| |1 |2 || 전부 그냥 마디선
            bars.append(cur)
            cur, acc = [], {}
        elif tok == "[":
            chord = []
        elif tok == "]" or (m and chord is None):
            if tok == "]":  # 화음 -> 제일 높은 음만
                p, chord = (max(chord) if chord else None), None
            elif m.group(2) == "z":
                p = None
            else:
                p = pitch(m, acc, flats)
            cur.append([p, Fr(1), pend, fac])
            pend = Fr(1)
            if left:
                left -= 1
                fac = fac if left else Fr(1)
        elif m and chord is not None:
            chord.append(pitch(m, acc, flats))
        elif tok[0] == "(" and tok[1:].isdigit():
            left, fac = int(tok[1:]), TUP.get(int(tok[1:]), Fr(1))
        elif DUR.match(tok) and cur:
            g = DUR.match(tok)
            n = int(g[1]) if g[1] else 1
            if g[1] or g[2]:
                cur[-1][1] = Fr(n, int(g[2][1:]) if len(g[2]) > 1 else 2) if g[2] else Fr(n)
            if g[3]:  # > < 짝꿍 박자
                cur[-1][2], pend = (Fr(3, 2), Fr(1, 2)) if g[3] == ">" else (Fr(1, 2), Fr(3, 2))
        else:
            raise ValueError(tok)
    bars.append(cur)
    return [[(p, mult * f * tf / 2) for p, mult, f, tf in b] for b in bars if b]  # 기본 단위 = 8분음표 = 1/2 박


def pitch(m, acc, flats):
    mark, L, octs = m.groups()
    base = 60 + STEP[L.upper()] + (12 if L.islower() else 0) + 12 * octs.count("'") - 12 * octs.count(",")
    if mark:
        acc[base] = ACC[mark]
    return base - 60 + acc.get(base, -1 if L.upper() in flats else 0)


def good(bar, meter):
    return (sum(d for _, d in bar) == BAR_BEATS[meter] and len(bar) <= MAXN
            and all(d in DURS and (p is None or -12 <= p <= 30) for p, d in bar)
            and any(p is not None for p, _ in bar))


def load_windows(path):
    """-> [(tune_id, mode, meter, [8마디])], 통계"""
    wins, st = [], Counter()
    for i, blk in enumerate(Path(path).read_text().split("\n\n")):
        ln = blk.strip().split("\n")
        if len(ln) < 3 or not ln[0].startswith("M:") or not ln[1].startswith("K:C"):
            continue
        meter, key = ln[0][2:], ln[1][3:]
        if meter not in BAR_BEATS or key not in MODE_OF:
            continue
        try:
            bars = parse_bars(ln[2], FLATS[key])
        except ValueError:
            st["bad_tune"] += 1
            continue
        st[f"tunes {meter} {MODE_OF[key]}"] += 1
        run = []
        for b in bars + [None]:  # None = 끝 표시
            if b is not None and good(b, meter):
                run.append(b)
                continue
            for s in range(0, len(run) - 7, 4):
                wins.append((i, MODE_OF[key], meter, run[s:s + 8]))
                st[f"windows {meter} {MODE_OF[key]}"] += 1
            run = []
    return wins, st


# ---------- 라벨 / 토큰 ----------
def make_meta(train_wins):
    hs = [ai.mean_rel(b) for w in train_wins for b in w[3]]
    he = [float(x) for x in np.quantile(hs, [.2, .4, .6, .8])]
    lv = [[h for h in hs if ai.level(h, he) == k] for k in range(5)]
    dens = {m: [len(b) for w in train_wins if w[2] == m for b in w[3]] for m in BAR_BEATS}
    return {"vocab": VOCAB, "height_edges": he, "height_level_mean_rel": [float(np.mean(x)) for x in lv],
            "density_edges": {m: [float(x) for x in np.quantile(v, [1 / 3, 2 / 3])] for m, v in dens.items()}}


def skeleton(win, meta):
    mode, meter, bars = win[1:4]
    hl = [ai.bar_levels(b, meter, meta) for b in bars]
    return dict(mode=mode, meter=meter, chords=win[4] if len(win) > 4 else [ai.chord_of(b, mode) for b in bars],  # 5번째 = 데이터의 화음 라벨
                height=[h for h, _ in hl], density=[d for _, d in hl])


def encode(win, meta):
    sk = skeleton(win, meta)
    t = [T["BOS"], T[f"MODE_{sk['mode']}"], T[f"METER_{sk['meter']}"]]
    for i, bar in enumerate(win[3]):
        t += [T["BAR"], T[f"CH_{sk['chords'][i]}"], T[f"H_{sk['height'][i]}"], T[f"D_{sk['density'][i]}"]]
        for p, d in bar:
            t += [T["P_REST" if p is None else f"P_{p}"], T[f"DUR_{d}"]]
    return t + [T["EOS"]]


def pad(seqs, L):
    a = np.zeros((len(seqs), L), dtype=np.int16)
    for i, s in enumerate(seqs):
        a[i, :len(s)] = s
    return torch.from_numpy(a)


# ---------- 평가 ----------
def evaluate(model, meta, val_wins, per_meter=60):
    rnd = random.Random(1)
    print("\n== 준수도 (1후보 / best-of-4), 마디 단위 일치율 ==")
    for meter in BAR_BEATS:
        ws = [w for w in val_wins if w[2] == meter]
        ws = rnd.sample(ws, min(per_meter, len(ws)))
        for cond in ("real", "random"):
            for n in (1, 4):
                hit = Counter()
                for j, w in enumerate(ws):
                    sk = skeleton(w, meta)
                    if cond == "random":
                        r = random.Random(j)
                        cs = list(ai.CHORDS[sk["mode"]])
                        sk["chords"], sk["height"], sk["density"] = (
                            [r.choice(cs) for _ in range(8)], [r.randrange(5) for _ in range(8)], [r.randrange(3) for _ in range(8)])
                    bars = ai.best_of(model, meta, sk["mode"], meter, sk["chords"], sk["height"], sk["density"], 1000 * j, n)
                    for b, c, h, d in zip(bars, sk["chords"], sk["height"], sk["density"]):
                        lh, ld = ai.bar_levels(b, meter, meta)
                        hit["bars"] += 1
                        hit["height"] += lh == h
                        hit["height+-1"] += lh is not None and abs(lh - h) <= 1
                        hit["density"] += ld == d
                        hit["chord"] += ai.chord_of(b, sk["mode"]) == c
                        for p, _ in b:
                            if p is not None:
                                hit["notes"] += 1
                                hit["scale"] += p % 12 in SCALES[sk["mode"]]
                f = lambda k, tot="bars": hit[k] / hit[tot]
                print(f"{meter} {cond:6s} N={n}: height {f('height'):.2f} (+-1 {f('height+-1'):.2f}) density {f('density'):.2f} "
                      f"chord {f('chord'):.2f} in-scale {f('scale', 'notes'):.3f}  [{len(ws)} skeletons]")
    real = Counter()
    for w in val_wins:
        for b in w[3]:
            for p, _ in b:
                if p is not None:
                    real["n"] += 1
                    real["s"] += p % 12 in SCALES[w[1]]
    print(f"(참고: 실제 val 데이터의 in-scale 비율 {real['s'] / real['n']:.3f})")
    print("\n== 샘플 (tonic D5=74, 실제 val 조건) ==")
    for meter in BAR_BEATS:
        w = next(w for w in val_wins if w[2] == meter)
        sk = skeleton(w, meta)
        bars = ai.best_of(model, meta, sk["mode"], meter, sk["chords"], sk["height"], sk["density"], 5)
        print(f"-- {meter} {sk['mode']} chords={sk['chords']} H={sk['height']} D={sk['density']}")
        for b in bars:
            print("  " + " ".join(("R" if p is None else midi_to_name(74 + p)) + f"({float(d):.2g})" for p, d in b))


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--data", choices=["classical", "folk"], default="classical")
    ap.add_argument("--init", help="이어서 학습할 melody.pt")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=6e-4)
    a = ap.parse_args()
    if a.data == "folk":
        wins, st = load_windows(HERE / "data" / "raw" / "data_v2.txt")
    else:
        import prep_classical
        wins, st = prep_classical.load_windows_classical()
    ids = sorted({w[0] for w in wins})
    random.Random(0).shuffle(ids)
    val_ids = set(ids[:len(ids) // (20 if a.data == "folk" else 10)])
    tr = [w for w in wins if w[0] not in val_ids]
    va = [w for w in wins if w[0] in val_ids]
    for k in sorted(st):
        print(k, st[k])
    print(f"windows train {len(tr)} val {len(va)} (val tunes {len(val_ids)} of {len(ids)})")

    if a.eval:
        ck = torch.load(HERE / "model" / "melody.pt", weights_only=True)
        model = GPT(**ck["cfg"])
        model.load_state_dict(ck["model"])
        model.eval()
        return evaluate(model, json.loads((HERE / "model" / "meta.json").read_text(encoding="utf-8")), va)

    meta = make_meta(tr)
    print("height edges", meta["height_edges"], "level mean rel", meta["height_level_mean_rel"])
    print("density edges", meta["density_edges"])
    seqs = [encode(w, meta) for w in tr]
    vseqs = [encode(w, meta) for w in va]
    L = max(len(s) for s in seqs + vseqs)
    print("max seq len", L)
    meta["stats"] = {k: st[k] for k in st} | {"train_windows": len(tr), "val_windows": len(va), "max_len": L}
    dev = "cuda"
    X, VX = pad(seqs, L).to(dev), pad(vseqs, L).to(dev)
    is_tgt = torch.zeros(len(VOCAB), dtype=torch.bool, device=dev)  # 음/길이 토큰만 손실 계산 (나머지는 추론 때 주어짐)
    for t, i in T.items():
        is_tgt[i] = t.startswith(("P_", "DUR_"))

    def loss_of(x):
        x = x.long()
        lg, _ = model(x[:, :-1])
        y = x[:, 1:]
        return F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), torch.where(is_tgt[y], y, -100).reshape(-1))

    model = GPT(block=L, p=a.dropout).to(dev)
    if a.init:  # 이어서 학습: 위치 임베딩 wpe만 크기가 다를 수 있음
        sd = torch.load(a.init, weights_only=True)["model"]
        wpe = model.wpe.weight.data.clone()
        n = min(len(wpe), len(sd["wpe.weight"]))
        wpe[:n] = sd["wpe.weight"][:n]
        sd["wpe.weight"] = wpe
        model.load_state_dict(sd)
        print("init from", a.init)
    print("params", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    cap, t0, step, best, bad = a.minutes * 60, time.time(), 0, 9.0, 0
    while True:
        frac = (time.time() - t0) / cap
        lr = a.lr * min(1, (step + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1))))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_of(X[torch.randint(len(X), (64,), device=dev)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 500 == 0 or frac >= 1:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vl = float(np.mean([float(loss_of(VX[i:i + 256])) for i in range(0, len(VX), 256)]))
            print(f"step {step} {time.time() - t0:.0f}s lr {lr:.1e} train {float(loss):.3f} val {vl:.3f}", flush=True)
            if vl < best:
                best, bad = vl, 0
                (HERE / "model").mkdir(exist_ok=True)
                torch.save({"model": model.state_dict(), "cfg": model.cfg}, HERE / "model" / "melody.pt")
            else:
                bad += 1
            if frac >= 1 or bad >= 4:  # 시간 끝, 또는 val이 4번 연속 안 좋아짐
                break
    meta["stats"].update(best_val_loss=best, steps=step, train_seconds=time.time() - t0)
    (HERE / "model" / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done: best val {best:.3f}, {step} steps, {time.time() - t0:.0f}s")
    ck = torch.load(HERE / "model" / "melody.pt", weights_only=True)
    model = GPT(**ck["cfg"])
    model.load_state_dict(ck["model"])
    evaluate(model.eval(), meta, va)


if __name__ == "__main__":
    main()
