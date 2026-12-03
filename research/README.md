# Thaumion 연구 종합 인덱스

Thaumion은 현실 물리학을 기반으로 마법장($\phi$)과 마나($\psi$)라는 새로운 물리적 자유도를 도입하고, 기본 라그랑지안으로부터 실제로 어떤 자연현상과 물리적 제약이 도출되는지 해석적·수치적으로 탐구하는 연구 저장소이다.

후속 연구 계획은 [roadmap.md](roadmap.md)에 정리되어 있다.

---

## 1. 공식 잠정 채택 모형 (모델 A)

2026-12-03 기준, 단일 성분 순수 LHY 양자 안정화의 불성립을 확인한 뒤 미세조정과 다성분 확장 없이 고밀도 포화 및 일반상대론 보존을 만족하는 **모델 A**를 표준 마나 모형으로 잠정 채택했다(대안 D1·D2 보존, 기본 물리 상수 및 최종 이론 구조는 미확정).

자연단위계($\hbar = c = 1$, Heaviside–Lorentz, 계량 부호 $(+,-,-,-)$) 기준 라그랑지안은 다음과 같다.

$$\mathcal{L} = \mathcal{L}_{\text{GR}} + \frac{1}{2}\left(\mathbf{E}^2 - \mathbf{B}^2 + \dot{\phi}^2 - |\nabla\phi|^2 - m_\phi^2 \phi^2\right) + g\,\phi\,\mathbf{E}\cdot\mathbf{B} + |\partial_\mu \psi|^2 - M^2 |\psi|^2 + \frac{\lambda_4}{2}|\psi|^4 - \frac{c_6}{3}|\psi|^6 - \frac{\kappa}{2}\phi^2|\psi|^2$$

- $c_6 \equiv \lambda_6 / \Lambda^2$: 고밀도 6차 반발 유효 결합
- 마법장 기준 매개변수(탐색 표본): $m_\phi = 10^{-5}\text{ eV}$, $|g|m_e = 10^{-5}$ ($|g| \approx 1.95695 \times 10^{-11}\text{ eV}^{-1}$)
- 전역 진공 안정성 필요충분조건: $\xi \equiv \frac{c_6 M^2}{\lambda_{4,\text{phys}}^2} \ge \frac{3}{16}$

---

## 2. 완료된 연구 연대기 및 핵심 결과 (총 8편)

### 2-1. 기초·모형 선정 연구 (6편)

| 단계 | 연구 보고서 | 실험 코드 | 결과 원자료 | 핵심 검증 결론 |
|---|---|---|---|---|
| 0-1 | [axion-em-first-study.md](notes/axion-em-first-study.md) | `experiments/axion_em.py` | `results/axion-em-first-study.json` | 액시온형 결합 $g\phi\mathbf{E}\cdot\mathbf{B}$의 Dedalus 14조건 검증. 횡자기장 혼합 진동(정재파 $99.83\%$, 패킷 $93.83\%$), 전기장 불안정성($0<k^2<g^2E_0^2-m^2$) 및 정전기 안정 조건 $|gE_0|<m$ 도출. |
| 0-2 | [matter-stability-region.md](notes/matter-stability-region.md) | `experiments/matter_stability.py` | `results/matter-stability-region.json` | 정규화 전하 모형($\sigma=0.84075/\sqrt{3}\text{ fm}$, $N=4$)에서 Hardy 충분 안정 상한 $|g|m_e < 0.0101391$ 및 $\text{H}_2$ 중성 해리 결합 여유 $\ge 3.1975\text{ eV}$ 검증. |
| 0-3 | [conversion-scales.md](notes/conversion-scales.md) | `experiments/conversion_scales.py` | `results/conversion-scales.json` | 기준점($m_\phi=10^{-5}\text{ eV}, |g|m_e=10^{-5}$) $2\text{ eV}$ 가시광 진공 전환 규모: 지구 자기장($50\,\mu\text{T}$) 최대 $5.85\times 10^{-5}$, $1/10/100\text{ T}$에서 $L_{50}=81.08 / 8.11 / 0.81\text{ m}$, $\text{H}_2$ 해리 여유 $\ge 3.186\text{ eV}$ 유지. |
| 0-4 | [mana-model-selection.md](notes/mana-model-selection.md) | `experiments/mana_{potential,equilibria,dynamics,model_selection}.py` | `results/mana-model-selection.json` | 모델 A·B·C 및 창발 모델 D 비교(실험 001–009). B는 GR 비앙키 위배·타운스 붕괴, C는 $N_{\max}=12.566$ 초과 시 붕괴, A·D는 포화 액적 안정. 이후 **모델 A 공식 잠정 채택**. |
| 0-5 | [mana-quantum-d-check.md](notes/mana-quantum-d-check.md) | `experiments/mana_quantum_d_check.py` | `results/mana-quantum-d-check.json` | 단일 성분 인력 LHY 1-루프 실수부 상쇄($2.78\times 10^{-17}$, 순허수)로 순수 LHY 안정화 불성립 증명. 대안 D1($\phi$-루프, $|\lambda_4|\le 0.0182\kappa^2$)·D2(2성분 Petrov-LHY, $\eta\le 0.377$) 보존. |
| 0-6 | [model-a-eft-viability.md](notes/model-a-eft-viability.md) | `experiments/model_a_{eft_matching,sextic_viability}.py` | `results/model-a-eft-viability.json` | 정확한 미시–거시 매칭 $b_{\text{eff}}=\frac{c_6}{24M^3}-\frac{\lambda_{4,\text{phys}}^2}{32M^5}$(오차 $1.45\times 10^{-10}$), $2\phi$ 재규격화 중복 제거, $\xi\ge 3/16$ 진공 안정 및 포화 이상 인과율 $0<c_s^2<1$($\to 1/2$) 검증. |

### 2-2. 1차 병렬 연구 — 과제 1·2 (2편, 통합 테스트 31/31 통과)

| 과제 | 연구 보고서 | 코드 패키지 | 원자료 / 시각화 | 핵심 검증 결론 |
|---|---|---|---|---|
| **과제 1** | [task1-model-a-matter-and-storage.md](notes/task1-model-a-matter-and-storage.md) | `experiments/task1/` | `results/task1/summary.json` (CSV 6종) · `results/figures/task1/` (PNG 4종) | 5차원 매개변수 공간·SI 척도 보정(격자 수렴 $\le 0.25\%$, 대표 세트 A–D), 상대론적 EOS($u_{\text{rel}}-P=2V_{\text{rel}}$ 오차 $1.84\times 10^{-16}$), 1D 경계면 BVP(비리얼 잔차 $1.67\times 10^{-13}$), 3D Q-볼/GPP 최소 액적 및 $R_{\text{grav}}\ge 3.80\times 10^{13}\text{ m}$, $T_{\text{evap}}\ll T_{\text{BEC}}$. **부정적 저장 결론**: 결합 에너지($8.43\times 10^{13}\text{ J/kg}$)는 추출 가능 저장 에너지가 아니며, 기존 모델 A의 균일 응집체 단독으로는 고정 $U(1)$ 전하에서 자체 완결 장수명·고용량 가역 충전 상태가 부재함을 증명($U(1)$ 노름 표류 $4.67\times 10^{-15}$). |
| **과제 2** | [task2-medium-em-magic-interaction.md](notes/task2-medium-em-magic-interaction.md) | `experiments/task2/` | `results/task2/summary.json` (CSV 11종) · `results/figures/task2/` (PNG 4종) | $\mu_r(\omega)$ 포함 분산 결합 방정식 및 4성분 Redheffer S-행렬 솔버(진공 기준 오차 $4.91\times 10^{-12}$, 에너지 보존 $\le 9.70\times 10^{-16}$, 운동량 보존 $\le 1.72\times 10^{-15}$). 6종 매질($2\text{ eV}, 10\text{ T}, 8.11\text{ m}$): 진공 $0.500$, 공기 $4.20\times 10^{-10}$, 물 $4.65\times 10^{-16}$, 석영 $2.57\times 10^{-16}$, 구리 $2.23\times 10^{-18}$(단순 진공 공식 17자릿수 이상 파탄), 공명 플라스마($\omega_p=m_\phi$) $0.500$ 회복. $1\text{ m}$ 구리벽 $\phi$ 투과($T_{\phi\phi}=1-5.57\times 10^{-11}$), 40주기 QPM 증폭, 마나 밀도 장벽 도파관(3개 구속 모드, FP 공명 $0.9612$) 및 과밀 플라스마 공명 복원($27.89$배) 규명. |

---

## 3. 저장소 구조

- `research/`: 종합 목차(`README.md`), 연구 로드맵(`roadmap.md`), 한국어 개별 연구 보고서(`notes/*.md`)
- `experiments/`: 기초 연구 스크립트 및 과제별 독립 패키지(`experiments/task1/`, `experiments/task2/`, ...)
- `results/`: 수치 실험 요약 JSON·CSV 원자료 및 영문 시각화 PNG(`results/figures/task*/`)
- `tests/`: 저장소 무결성, 병렬 격리, 물리 보존 법칙 및 재현성 검증 인수·회귀 테스트(`test_*.py`)
- `dedalus/`: 수치 PDE 프레임워크(원본 유지)

---

## 4. 재현 및 검증 명령

저장소 루트(`C:\Users\myoun\code\thaumion`)에서 검증된 Python 가상환경을 사용해 실행한다.

```powershell
# 통합 인수·회귀 테스트 (31종, 경고 0건)
C:/Users/myoun/.codex/tmp/thaumion-matter-venv/Scripts/python.exe -W default -m unittest discover -s tests -p "test_*.py" -v

# 과제 1 전체 재현 (원자료 + PNG 4종 재생성)
C:/Users/myoun/.codex/tmp/thaumion-matter-venv/Scripts/python.exe -W default experiments/task1/run_task1.py

# 과제 2 전체 재현 (원자료 + PNG 4종 재생성)
C:/Users/myoun/.codex/tmp/thaumion-matter-venv/Scripts/python.exe -W default experiments/task2/run_task2.py
```
