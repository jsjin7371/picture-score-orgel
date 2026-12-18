# 그림 악보 오르골

> **경기대학교 제18회 창의공학설계 경진대회 장려상** (2026-12-09)

그림 카드를 서랍에 넣고 버튼을 누르면, 장치가 그림을 찍어 분위기에 맞는 곡을 만들어 들려주는 오르골입니다.
그림의 밝기·색은 조성(장조/단조)을, 채도·칠한 양은 빠르기를, 위치는 음높이를 정합니다.

![완성된 장치](docs/img/hero.jpg)

- 소개 영상: https://youtu.be/jknjRvn0IHo
- 발표 자료: [`presentation/발표.pdf`](presentation/발표.pdf) · 영상과 곡 재생이 들어간 HTML 버전 [`presentation/발표.html`](presentation/발표.html) (내려받아 브라우저로 열기, ←/→로 넘김)
- 경진대회 판넬: [`docs/판넬_A1.pdf`](docs/판넬_A1.pdf)

## 동작 방식

![시스템 구조](docs/img/architecture.svg)

1. **촬영**: ESP32-S3 보드(FireBeetle 2)가 서랍 속 카드를 찍어 Wi-Fi로 노트북 해독기에 보냅니다.
2. **카드 읽기** (`sw/decoder/card.py`): 카드 테두리를 찾아 반듯하게 펴고, 밝기·채도·색 분포·칠한 위치를 뽑습니다.

   | 찍힌 사진 | 펴진 카드 |
   |---|---|
   | ![](docs/img/cam_raw.jpg) | ![](docs/img/card_warped.jpg) |

3. **규칙** (`sw/decoder/music.py`): 그림 특징을 곡의 뼈대로 바꿉니다.
   - 밝기·채도 → 장조/단조: Valdez & Mehrabian (1994)의 색-감정 계수를 쓰고, 음악→색 연구(Palmer 외 2013, Whiteford 외 2018)를 감정 매개로 거꾸로 적용
   - 채도·칠한 비율 → 빠르기 3단계
   - 세로 위치 → 마디별 음높이 (Spence 2011, Parise 외 2014)
   - 가로 8칸 → 8마디, 주된 색 → 으뜸음, 색 개수 → 화음 진행
   - 근거와 한계: [`docs/참고문헌.md`](docs/참고문헌.md)
4. **AI 선율** (`sw/decoder/ai.py`): 규칙이 정한 조건으로 작은 GPT(13.0MB)가 후보 8곡을 만들고, 조성 점수(Krumhansl & Kessler 1982)가 가장 높은 곡을 고릅니다.
5. **재생**: 만든 곡을 WAV로 장치에 돌려보내 스피커로 틉니다. 같은 카드는 캐시에서 바로 꺼냅니다.

단계별 처리, 규칙 수치, 모델 구조와 학습, 펌웨어는 [`sw/README.md`](sw/README.md)에 자세히 정리했습니다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `sw/` | 소프트웨어 설명 [`sw/README.md`](sw/README.md) |
| `sw/decoder/` | 해독기 (Python). `server.py` 서버, `card.py` 카드 인식, `music.py` 규칙·합성, `ai.py` 선율 모델, `train.py` 학습 |
| `sw/firmware/` | 장치 펌웨어 (PlatformIO, Arduino). `src/secrets.example.h`를 `secrets.h`로 복사해 Wi-Fi·서버 주소를 채우세요 |
| `hardware/case/` | 케이스 STEP·STL. 100mm 출력판에 맞게 28조각으로 나눔 (`README_KO.txt`) |
| `hardware/circuit/` | 회로도 v4, 부품 목록, 조립 가이드 |
| `docs/` | 기획, 기능명세서, 참고문헌, 판넬 |
| `presentation/` | 수업 최종 발표 자료 |

## 실행

```bash
cd sw/decoder
pip install opencv-python numpy torch
python server.py --selfcheck   # 합성 사진으로 자체 검사
python server.py               # 0.0.0.0:8000, 화면 http://localhost:8000
python server.py PHOTO.jpg out.wav   # 사진 한 장 → 곡
```

학습 데이터는 저장소에 없습니다. `prep_classical.py`가 DCML Distant Listening Corpus를 내려받아 씁니다.

## 팀

2026-2학기 창의공학설계 수업의 6인 팀 작품입니다.

| 이름 | 맡은 일 |
|---|---|
| **장성진** (팀장) | 전체 구조 · AI · 소프트웨어 |
| **양소원** | 3D 설계 · 출력 |
| 김경민 | 3D 설계 |
| **송종현** | 회로 · 납땜 |
| 이선규 | 회로 설계 |
| 강은찬 | 펌웨어 |

굵게 표시한 세 명이 이 저장소의 결과물을 주로 만들었습니다.

## 라이선스

- 코드·설계 파일·문서: [MIT](LICENSE)
- 선율 모델(`sw/decoder/model/melody.pt`)은 [DCML Distant Listening Corpus](https://github.com/DCMLab/distant_listening_corpus) (CC BY-NC-SA 4.0)로 학습했으므로 MIT가 아닌 CC BY-NC-SA 4.0을 따르며, 비상업적 용도로만 쓸 수 있습니다. 이전 버전은 folk-rnn 데이터(MIT)로 학습했습니다.
- 시험에 쓴 명화 이미지는 저장소에 넣지 않았습니다.
