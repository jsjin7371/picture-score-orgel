"""① 명함 사진 펴기(rectify) + ② 특징 추출(features).

명함: 흰 종이 + 검은 사각 테두리(바깥은 흰 여백), 어두운 무광 배경 위에 놓임.
아래 UPPER_CASE 값은 실제 카메라/조명에 맞춰 조정하는 눈금(knob).
"""
import cv2
import numpy as np

# ---- knobs ----
CARD_W, CARD_H = 450, 250   # 펴진 명함 크기 (90x50mm x 5)
BORDER_PX = 12              # 펴진 뒤 가장자리에서 잘라낼 픽셀(테두리선 제거)
MIN_AREA = 0.10             # 후보 사각형 최소 면적 (이미지 대비)
ADAPTIVE = (51, 10)         # 2차 이진화: (주변 몇 px 평균과 비교, 그보다 얼마나 어두우면 검정)
ASPECT = (1.3, 2.6)         # 후보 사각형 가로/세로 비
RING_BAND = 3               # 테두리선 안쪽 확인 폭(px). 선이 이보다 얇으면 키울 것
PAPER_SAT, PAPER_VAL = 40, 150   # 종이 픽셀 판정 (채도 < , 명도 >)
PAPER_LEVEL = 235           # 화이트밸런스 후 종이 밝기 목표값
WB_BAND = (3, 9)            # 화이트밸런스용 흰 여백: 테두리 바깥 3~9px (펴진 명함 기준, 1mm ≈ 5px)
INK_SAT, INK_VAL = 50, 110  # 잉크 = 채도 > INK_SAT 또는 명도 < INK_VAL (OpenCV 0-255). 70이면 연분홍·연하늘 크레파스를 못 봄
BLACK_VAL = 60              # 이보다 어두우면 색 상관없이 검정
# 색상(H, 0-180) 경계: <20 빨강/주황, <38 노랑, <85 초록, <130 파랑, <165 보라, 그 이상 빨강
HUE_EDGES = (20, 38, 85, 130, 165)
EMPTY_CELL = 0.08           # 칸 잉크 비율이 이보다 작으면 "empty"
EMPTY_COL = 0.01            # 세로 띠 잉크 비율이 이보다 작으면 col_height=None
THUMB, THUMB_BLUR = (32, 18), 3  # 같은 카드 찾기용 축소 이미지 크기, 흐림 정도
COLOR_MIN = 0.03           # n_colors에 셀 색 클래스의 잉크 비중 하한

CLASSES = ["red", "yellow", "green", "blue", "purple", "black"]
ROWS, COLS = 4, 8


def rectify(img_bgr):
    gray = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    best = _find_border(dark)
    if best is None:  # 흐린 사진은 얇은 테두리가 끊김 → 주변 밝기 기준으로 한 번 더
        best = _find_border(cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
                                                  *ADAPTIVE))
    if best is None:
        return None
    p = best.reshape(4, 2).astype(np.float32)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    tl, br, tr, bl = p[s.argmin()], p[s.argmax()], p[d.argmin()], p[d.argmax()]
    if np.linalg.norm(tr - tl) < np.linalg.norm(bl - tl):  # 세로로 놓임 → 90도 돌림
        tl, tr, br, bl = tr, br, bl, tl
    dst = np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), dst)
    card = cv2.warpPerspective(img_bgr, M, (CARD_W, CARD_H))
    b = BORDER_PX
    card = cv2.resize(card[b:CARD_H - b, b:CARD_W - b], (CARD_W, CARD_H))
    # 화이트밸런스: 종이(저채도·고명도) 평균이 중립 회색(PAPER_LEVEL)이 되게.
    # 기준은 테두리 바깥 흰 여백 (그림이 없는 곳). 안쪽 종이로 하면 눈·흰 꽃 같은 그림 색이 섞여 사진마다 달라짐
    m0, m1 = WB_BAND
    T = np.float32([[1, 0, m1], [0, 1, m1], [0, 0, 1]])
    ring = cv2.warpPerspective(img_bgr, T @ M, (CARD_W + 2 * m1, CARD_H + 2 * m1))
    ring[m1 - m0:m1 + CARD_H + m0, m1 - m0:m1 + CARD_W + m0] = 0  # 테두리 안쪽과 가까운 곳은 뺌
    paper = _paper(ring)
    src = ring
    if paper.sum() < 100:  # 바깥 여백이 안 보이면 안쪽 종이로
        paper, src = _paper(card), card
    if paper.sum() > 100:
        gain = PAPER_LEVEL / np.maximum(src[paper].mean(0), 1)
        card = np.clip(card * gain, 0, 255).astype(np.uint8)
    return card


def _find_border(dark):
    """이진화 영상(검은 곳=255)에서 카드의 검은 테두리 네 모서리. 없으면 None."""
    h, w = dark.shape
    cnts, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_AREA * w * h or area <= best_area:
            continue
        ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(ap) != 4 or not cv2.isContourConvex(ap):
            continue
        x, y, bw, bh = cv2.boundingRect(ap)
        if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:  # 어두운 배경 제외
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(ap)
        if not ASPECT[0] <= max(rw, rh) / max(1, min(rw, rh)) <= ASPECT[1]:
            continue
        # 윤곽 안쪽 띠가 검어야 함 (종이 가장자리=구멍 윤곽 제외)
        fill = np.zeros((h, w), np.uint8)
        cv2.fillPoly(fill, [ap], 255)
        k = np.ones((2 * RING_BAND + 1,) * 2, np.uint8)
        band = (fill > 0) & (cv2.erode(fill, k) == 0)
        if (dark[band] > 0).mean() < 0.5:
            continue
        best, best_area = ap, area
    return best


def _paper(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (hsv[..., 1] < PAPER_SAT) & (hsv[..., 2] > PAPER_VAL)


def features(card):
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(int) for i in range(3))
    ink = (s > INK_SAT) | (v < INK_VAL)
    black = ink & ((s <= INK_SAT) | (v < BLACK_VAL))
    hue = np.digitize(h, HUE_EDGES)
    hue[hue == 5] = 0  # 빨강은 0 근처와 165+ 양쪽
    lab = np.where(ink, hue, -1)
    lab[black] = 5
    H, W = lab.shape

    grid = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            cell = lab[r * H // ROWS:(r + 1) * H // ROWS, c * W // COLS:(c + 1) * W // COLS]
            if (cell >= 0).mean() < EMPTY_CELL:
                row.append("empty")
            else:
                row.append(CLASSES[np.bincount(cell[cell >= 0], minlength=6).argmax()])
        grid.append(row)

    col_height, col_ink = [], []
    for c in range(COLS):
        m = ink[:, c * W // COLS:(c + 1) * W // COLS]
        col_ink.append(float(m.mean()))
        col_height.append(None if m.mean() < EMPTY_COL else float(1 - np.nonzero(m)[0].mean() / H))

    counts = np.bincount(lab[lab >= 0], minlength=6)
    colored = lab[(lab >= 0) & (lab < 5)]
    if len(colored):
        warm = float(np.isin(colored, (0, 1)).mean())
        # 밝기 = Lab L(사람이 느끼는 명도). HSV V는 진한 파랑도 1.0이 돼서 안 씀
        bright = float(cv2.cvtColor(card, cv2.COLOR_BGR2LAB)[..., 0][(lab >= 0) & (lab < 5)].mean() / 255)
        sat = float(s[(lab >= 0) & (lab < 5)].mean() / 255)
        dominant = CLASSES[counts[:5].argmax()]
    else:
        warm, bright, sat, dominant = 0.5, 0.5, 0.0, "black"
    n_colors = int((counts[:5] >= COLOR_MIN * max(1, counts.sum())).sum())
    # 같은 카드 찾기용 지문: 흐리게 한 뒤 32×18로 줄인 Lab 이미지 (색 칸처럼 경계에서 뒤집히지 않음)
    thumb = cv2.cvtColor(cv2.resize(cv2.GaussianBlur(card, (0, 0), THUMB_BLUR), THUMB, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2LAB)
    return {"grid": grid, "warm": warm, "bright": bright, "sat": sat, "ink": float(ink.mean()),
            "col_height": col_height, "col_ink": col_ink, "n_colors": n_colors, "dominant": dominant,
            "thumb": thumb.ravel().tolist()}


# ---- 합성 명함 (self-check와 server.py self-check가 같이 씀) ----
QUADS = [  # 명함 네 모서리가 놓일 곳 (1280x960 사진)
    [(250, 200), (1000, 230), (1030, 700), (220, 650)],
    [(300, 250), (1050, 200), (1000, 720), (270, 690)],
]


def synth_card(kind="A"):
    img = np.full((500, 900, 3), 255, np.uint8)
    cv2.rectangle(img, (40, 40), (860, 460), (0, 0, 0), 8)
    if kind == "A":  # 왼쪽 위 빨간 해, 아래 파란 바다
        cv2.circle(img, (110, 100), 40, (0, 0, 255), -1)
        cv2.rectangle(img, (48, 390), (852, 452), (255, 0, 0), -1)
    else:  # 오른쪽 위 노란 해, 왼쪽 아래 초록 언덕, 가운데 보라
        cv2.circle(img, (790, 100), 40, (0, 230, 255), -1)
        cv2.rectangle(img, (48, 300), (400, 452), (0, 160, 0), -1)
        cv2.rectangle(img, (500, 200), (650, 300), (160, 0, 160), -1)
    return img


def synth_photo(card, variant=0, bright=1.0, seed=0):
    bg = np.full((960, 1280, 3), (28, 30, 26), np.uint8)
    ch, cw = card.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]]),
                                    np.float32(QUADS[variant]))
    warped = cv2.warpPerspective(card, M, (1280, 960))
    mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), M, (1280, 960)) > 127
    out = np.where(mask[..., None], warped, bg).astype(np.float32) * bright
    out += np.random.default_rng(seed).normal(0, 5, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    card = synth_card("A")
    grids = []
    for variant, bright in ((0, 1.0), (1, 0.8)):
        r = rectify(synth_photo(card, variant, bright, seed=variant))
        assert r is not None and r.shape == (CARD_H, CARD_W, 3), "card not found"
        f = features(r)
        g = f["grid"]
        assert g[0][0] == "red", g
        assert all(g[3][c] == "blue" for c in range(COLS)), g
        assert g[0][7] == "empty" and g[1][7] == "empty", g
        assert f["n_colors"] == 2 and f["warm"] < 0.5 and f["col_height"][0] is not None, f
        grids.append(g)
        print(variant, "grid:", *[" ".join(x[:2] for x in row) for row in g], sep="\n  ")
    diff = sum(a != b for ra, rb in zip(*grids) for a, b in zip(ra, rb))
    assert diff <= 2, diff
    assert rectify(np.full((960, 1280, 3), 30, np.uint8)) is None
    faint = card.copy()  # 테두리 일부가 흐린 회색 (실제 보드 사진에서 생긴 경우)
    faint[200:300, 36:45] = 170
    assert rectify(synth_photo(faint)) is not None, "faint border not found"
    print("card.py OK, grid diff", diff)
