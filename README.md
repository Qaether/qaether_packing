# 반지름 0.5 단위구 충전율별 구성 탐색 (`Code/packing`)

반지름 $r = 0.5$(지름 $d = 1.0$)인 3차원 경질 단위구(hard sphere)를 정육면체 주기 경계(PBC)에서 $\phi = 0.50$부터 점진적으로 압축하며, **재밍(jamming, $\phi \approx 0.64$)**, **전단 진동(cyclic shear) 퍼터베이션에 의한 결정화**, 그리고 **엄격 접촉 T/O-motif 및 준정규 T/O 공동 출현**을 관찰·분석하는 Python 시뮬레이션 프로젝트입니다.

---

## 1. 디렉터리 구성

```text
.
├── README.md                              # 설치 및 실행 안내
├── requirements.txt                       # Python 의존성
├── experiments.md                         # 실험 계획 및 진행 로그
├── Code/
│   └── packing/
│       ├── __init__.py
│       ├── generator.py                   # 단위구 배치 생성기 (무작위 압축, FCC+MC, 이상 FCC)
│       ├── analysis.py                    # g(r), 접촉수 Z, 배향 질서도 Q6, 엄격/준정규 T·O 검출
│       ├── session.py                     # 점진 압축 + 재밍 판정 + 퍼터베이션(전단 진동/MC) 세션
│       ├── viewer.py                      # 3D 인터랙티브 GUI 뷰어 (Tkinter + Matplotlib)
│       ├── sweep.py                       # 0.50–0.74 구간 CLI 기준 스캔
│       ├── compare_saadatfar.py           # 3개 시드 점진 압축 + 전단 진동 12회 비교 실험
│       ├── plot_research_note.py          # 연구노트용 정량 그래프 및 3D 스냅샷 생성기
│       └── saadatfar_comparison_n108.json # 3개 시드(42, 43, 44) 원본 실험 데이터
└── Notes/
    ├── research_note_064_transition.md    # 블로그 게시용 연구노트 초안
    ├── fig1_to_transition.png             # 충전율별 T/O 구조 및 Q6 4패널 그래프
    └── fig2_3d_comparison.png             # seed 43 초기→재밍→결정화 3D 스냅샷
```

---

## 2. 설치 방법

Python **3.10 이상**(macOS GUI 실행 시 **Tk 8.6 이상** 포함 Python 권장, 예: Homebrew Python 3.12)이 필요합니다.

### 방법 A: `uv` 사용 (권장, macOS)

```bash
# 1) 가상환경 생성 (macOS에서 Tk 9.1이 포함된 Homebrew Python 3.12 권장)
uv venv --python /opt/homebrew/bin/python3.12 .venv

# 2) 의존성 설치
uv pip install --python .venv/bin/python -r requirements.txt
```

### 방법 B: 표준 `venv` + `pip` 사용

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **macOS 참고**: macOS 기본 `/usr/bin/python3`에 포함된 Tk 8.5에서는 GUI 창이 비어 보일 수 있습니다. Homebrew Python(`brew install python@3.12 python-tk@3.12`)으로 가상환경을 만들면 정상 작동합니다.

---

## 3. 실행 방법

모든 명령은 프로젝트 루트 디렉터리에서 실행합니다.

### ① 3D 인터랙티브 압축·재밍·퍼터베이션 뷰어

```bash
.venv/bin/python -m Code.packing.viewer
```

- **1. 초기 배치 ($\phi = 0.50$)**: 구 개수($N = 32, 64, 108, 256$)와 시드를 정하고 `초기화`
- **2. 충전율 점진 압축**: `한 단계 압축 (+Δφ)` 또는 `연속 압축 시작`으로 큐브가 줄어들며 공들이 밀려들어가는 과정 관찰 (더 이상 줄어들 수 없으면 재밍 알람 표시)
- **3. 퍼터베이션**: `전단 진동` / `약함` / `보통` / `강함` 중 선택 후 `퍼터베이션 적용` → 다시 압축하여 0.64 돌파 및 결정화 관찰
- **4. 시각화 옵션**: `엄격 T/O (≤1+δ)` / `준정규 T/O (≤1.255)` 전환, T-motif(청록) / O-motif(보라) 표시, Z-단면 슬라이스

### ② 3개 시드 비교 실험 (Saadatfar et al. 2017 대조)

```bash
.venv/bin/python -m Code.packing.compare_saadatfar
```

- $N = 108$, 시드 42·43·44에서 $\phi = 0.50$ 출발 → 재밍 → 전단 진동 12회 반복 실행
- 구간별 집계 표와 기울기 비교를 터미널에 출력하고 `Code/packing/saadatfar_comparison_n108.json`에 저장 (약 1분 소요)

### ③ 연구노트 그래프 및 3D 스냅샷 재생성

```bash
.venv/bin/python -m Code.packing.plot_research_note
```

- `Notes/fig1_to_transition.png`와 `Notes/fig2_3d_comparison.png`를 생성

### ④ (참고) 독립 생성기 0.50–0.74 구간 CLI 스캔

```bash
.venv/bin/python -m Code.packing.sweep -n 108 -s 42 --tol 0.01
```
