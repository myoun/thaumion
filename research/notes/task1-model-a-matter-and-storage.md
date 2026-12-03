# 과제 1 연구 보고서: 모델 A 마나의 물성, 물리 척도 및 에너지 저장 가능성

2026-12-03. 채택된 모델 A + 유사스칼라 마법장 $\phi$ 라그랑지안을 원형 그대로 출발하여, (1) 미시–거시 매개변수 공간과 SI 물리 척도, (2) 상태방정식·1차원 경계면·3차원 응집체 물성, (3) 고정 $U(1)$ 전하에서의 충전/방전 상태 존재성·전이 가능성·방출 경로, (4) 정량적 에너지 저장 상한 및 기존 저장 수단과의 비교를 독립적으로 유도·수치 검증했다.

---

## 0. 라그랑지안 원형, 인식론적 구분 및 기존 기준선 불일치 보고

### 0-1. 채택된 라그랑지안 (변경 없음)
자연단위계($\hbar = c = 1$, Heaviside-Lorentz, 계량 부호 $(+,-,-,-)$)에서 연구 대상 라그랑지안은 다음과 같다.

$$\mathcal{L} = \mathcal{L}_{\text{GR}} + \frac{1}{2}\left(\mathbf{E}^2 - \mathbf{B}^2 + \dot{\phi}^2 - |\nabla\phi|^2 - m_\phi^2 \phi^2\right) + g\,\phi\,\mathbf{E}\cdot\mathbf{B} + |\partial_\mu \psi|^2 - M^2 |\psi|^2 + \frac{\lambda_4}{2}|\psi|^4 - \frac{c_6}{3}|\psi|^6 - \frac{\kappa}{2}\phi^2|\psi|^2$$

여기서 $c_6 \equiv \lambda_6 / \Lambda^2$, $\psi$는 전자기 중성($q_{\text{EM}} = 0$)이며 전역 $U(1)$ 위상 대칭만 가지는 복소 스칼라 마나장이다. 기존 마법장 기준값은 $m_\phi = 10^{-5}\text{ eV}$, $|g| m_e = 10^{-5}$ ($|g| \approx 1.956951 \times 10^{-11}\text{ eV}^{-1}$)이다.

### 0-2. 기존 기준선 교차 검증 및 발견된 주의점·불일치
기존 저장소 결과(`results/model-a-eft-viability.json`, `results/mana-model-selection.json`, `results/mana-quantum-d-check.json`, `results/matter-stability-region.json`)와 대조 검증한 결과는 다음과 같다.

1. **10 T 가시광선(2.0 eV) 90% EM 전환 차단값의 이산 격자 오차 (`mana-model-selection.json` vs 해석 해)**:
   - 기존 `experiments/mana_potential.py`는 200점 로그 격자에서 `P_max < 0.9`인 첫 격자점을 선택해 $\Delta m_{\phi,90\%}^2 = 5.111433 \times 10^{-8}\text{ eV}^2$로 보고했다.
   - $(gB)^2 / ((gB)^2 + (m_{\text{eff}}^2 / (2\omega))^2) = 0.9$의 정확한 해석적 해는 $m_{\text{eff},90\%}^2 = \frac{2\omega g B}{3} = 5.097278 \times 10^{-8}\text{ eV}^2$, 즉 **$\Delta m_{\phi,90\%}^2 = 5.087278 \times 10^{-8}\text{ eV}^2$**이다(기존 보고값과 $0.475\%$ 차이, 원인은 200점 이산 격자 간격). 기존 보고서의 수치는 격자 해상도 근사로 파악되며, 본 보고서는 해석값을 사용한다.
2. **매질 내 마법장 유효 질량 이동의 상대론적 보정 (`mana_potential.py`)**:
   - 균일 응축수 내부의 정확한 질량 이동은 $\Delta m_\phi^2 = \kappa |\psi|^2 = \kappa \rho = \frac{\kappa n}{2\mu_{\text{rel}}}$이며, 비상대론적 극한($\xi \gg 1$)에서만 $\frac{\kappa n}{2M}$으로 환원된다.
3. **무차원 GPP $\tilde{b}=0.2$의 중력-표면 척도 결합 한계 (`mana_equilibria.py`)**:
   - 기존 `mana_equilibria.py`는 $4\pi G = 1$, $\tilde{b} = 0.2$를 고정하여 중력 Jeans 척도와 액적 표면 두께 척도가 강제로 $O(1)$로 묶여 있었다. 실제 물리적 모델 A에서는 $R_{\text{grav}} \gg \delta_{\text{surf}}$로 두 척도가 거대하게 분리되며, 본 연구에서는 최소 안정 액적($R_{\min}$)과 중력 교차 척도($R_{\text{grav}}$)를 독립 도출했다.
4. **기 확인 사항 재검증**:
   - `model-a-eft-viability.json`의 $O(n^3)$ 상대론적 Born 보정 $b_{\text{eff}} = \frac{c_6}{24M^3} - \frac{\lambda_4^2}{32M^5}$ 및 $c_s^2(\rho_{\text{sat}}) = \frac{3}{16\xi}$ 일치, `mana-quantum-d-check.json`의 단일성분 인력 LHY 실수부 상쇄($2.78\times 10^{-17}$) 재확인, `matter-stability-region.json`의 Hardy 인증 상한 $|g|m_e < 0.010139$ 대비 기준점 $10^{-5}$ 안전 여유 재확인. (`mana_equilibria.py`의 딕셔너리 키 `'E_A_N40'`는 실제로는 $N=20.0$ 데이터라는 무해한 라벨 오기도 확인.)

### 0-3. 결론의 인식론적 분류
- **해석적으로 증명된 사실**: 전역 진공 안정성 필요충분조건 $\xi \ge 3/16$, 1차원 상대론적 경계면 킹크 해 $\rho(x) = \rho_{\text{sat}}/(1+e^{2x/\ell_0})$ 및 표면장력 $\sigma_{\text{surf}} = \frac{3\sqrt{3}}{32}\frac{\lambda_4^2}{c_6^{3/2}}$, 열역학 항등식 $u_{\text{rel}}-P=2V_{\text{rel}}$, $K = (u_{\text{rel}}+P)c_s^2$, $U(1)$ Noether 전하 보존, 고정 $Q>0$에서 $u_{\text{rel}}/n$의 단일 극소성 및 $\xi \in [3/16, 1/4)$ 이차 극소의 $Q=0$ 성질, 단일성분 $\kappa>0$에서의 $\phi$ 포획 불가능성.
- **수치적으로 검증된 결과**: 2차원 매개변수 지도 및 2배 격자 수렴(최대 변동 $0.25\% < 1\%$), 1차원 경계면 BVP(비리얼 잔차 $1.67\times 10^{-13}$, 해석해 대비 상대오차 $7.55\times 10^{-11}$, 2배 격자 수렴 $1.88\times 10^{-14}$), 3차원 Q-볼 및 NR GPP 분기(비리얼 잔차 $\le 2.3\times 10^{-7}$ 및 $< 10^{-3}$, 격자 수렴 $< 5\times 10^{-4}$), 3차원 실시간 $U(1)$ 노름 보존($4.67\times 10^{-15} < 10^{-10}$).
- **근사적 추정**: 1-루프 자연성 하한, 선형 집단 진동 진폭 10% 저장 한계, 정적 유한온도 증발/BEC 척도($T_{\text{evap}}, T_{\text{BEC}}$) 및 LHY 핵 보정($\delta_{\text{LHY}}^{\text{core}}$).
- **정적 모형 내 결정 불가능·후속 연구 항목**: $\kappa \neq 0$ 호흡/포논 모드의 비선형 $2\phi$ 복사 감쇠 수명, 다중 액적 병합 동역학, 비평형 유한온도 QFT 상전이 및 열적 평형화 속도.

---

## 1. 연구 1 (R1.1): 물리 척도 보정 및 매개변수 탐색

### 1-1. 매개변수 영역의 논리적 분류 및 격자 수렴
5차원 매개변수 공간 $(M, \lambda_{4,\text{phys}}, \Lambda, \lambda_6, \kappa)$에서 $c_6 = \lambda_6/\Lambda^2 = 1/\Lambda_{\text{eff}}^2$ ($\Lambda_{\text{eff}} \equiv \Lambda/\sqrt{\lambda_6}$)로 묶인다.

- **필요조건 (Necessary)**: 전역 진공 안정성 $\xi \equiv \frac{\lambda_6 M^2}{\lambda_{4,\text{phys}}^2 \Lambda^2} \ge \frac{3}{16}$ 및 트리 수준 $2\to 2$ 유니터리티 $\lambda_{4,\text{phys}} < 8\pi$.
- **충분조건 (Sufficient, 1-루프 EFT 가설 내)**: $\xi \ge 3/16$ (비상대론적 극한 $\xi \ge 10$), $\lambda_{4,\text{phys}} \le \min(\frac{2}{15}\lambda_6, 4\pi)$ (포화 밀도에서 $\rho_{\text{sat}}/\Lambda^2 \le 0.1$), 1-루프 복사 자연성 $\lambda_{4,\text{phys}} \ge \frac{3\lambda_6}{8\pi^2}\frac{M^2}{\Lambda^2}\ln(\Lambda^2/M^2)$, 포탈 안정성 $\frac{|\kappa|^3}{64\pi^2 m_\phi^2} < 0.1 c_6$ 및 $\frac{\kappa^2}{32\pi^2}\ln(\Lambda^2/m_\phi^2) \le \lambda_{4,\text{phys}}$, 그리고 3-척도 접촉 근사 오차 $<5\%$.
- **유한 수치 탐색 부분집합 (Finite Numerical Scan)**: $\lambda_4 \in [10^{-6}, 15]$, $\Lambda/M \in [1.5, 10^4]$, $M \in [10^{-6}, 10^9]\text{ eV}$, $\kappa \in [10^{-20}, 1]$ 로그 격자.

| 탐색 평면 | 격자 해상도 | 2배 세분화 최대 영역 비율 변동 | 수렴 판정 | 주요 영역 비율 (세분화 격자) |
|---|---|---:|---|---|
| $(\lambda_4, \Lambda/M)$ ($\lambda_6=1$) | $200^2 \to 400^2$ | **$0.00250$ ($0.25\%$)** | 통과 ($<1\%$) | 유효 NR $24.85\%$, 유효 Q-볼 $9.99\%$, 거짓 진공 $39.20\%$, 미세조정 $22.62\%$, EFT 붕괴 $2.10\%$, 비섭동 $1.25\%$ |
| $(M, \kappa)$ ($\lambda_4=10^{-2}, \Lambda=10M$) | $160^2 \to 320^2$ | **$0.00147$ ($0.15\%$)** | 통과 ($<1\%$) | 전체 포탈·접촉 유효 영역 중 EM-투명($\Delta m_\phi^2 < 5.09\times 10^{-8}\text{ eV}^2$)과 EM-억제(고밀도) 영역으로 자연 분할 |

$\lambda_6$ 의존성 검증($\Lambda_{\text{eff}} = 10\text{ eV}$ 고정, $\lambda_6 \in \{0.1, 1.0, 4\pi\}$): 거시 물리량($\xi = 100$, $u_{\text{bind}} = 0.02931\text{ J/m}^3$)은 $\Lambda_{\text{eff}}$만 의존해 완전히 불변이며, EFT 수렴 비율 $\rho_{\text{sat}}/\Lambda^2 = \frac{3\lambda_4}{4\lambda_6}$만 각각 $0.075, 0.0075, 5.97\times 10^{-4}$로 변한다.

### 1-2. 고밀도 EFT 차단 척도 및 3-척도 접촉 근사 검증
- **고밀도 EFT 차단**: 포화 밀도에서 $\rho_{\text{sat}}/\Lambda^2 = \frac{3\lambda_4}{4\lambda_6} \le 0.1$을 만족하더라도, 압축 배수 $\rho/\rho_{\text{sat}}$가 $\frac{2\lambda_6}{15\lambda_4}$를 넘으면 $\rho/\Lambda^2 > 0.1$이 되어 EFT 급수 전개가 깨진다(예: $\lambda_4=0.01, \lambda_6=1$에서 $13.33\rho_{\text{sat}}$에서 $\rho/\Lambda^2=0.1$, $133.3\rho_{\text{sat}}$에서 $\rho/\Lambda^2=1.0$). $\lambda_4=0.1$인 Set D에서는 $1.33\rho_{\text{sat}}$에서 이미 $\rho/\Lambda^2=0.1$에 도달한다.
- **3-척도 접촉 근사**: (a) 응집체 반지름 $R$ vs $\lambda_{2\phi} \approx 0.9866\text{ cm}$, (b) 경계면 두께 $\delta_{\text{surf}}$ vs $\lambda_{2\phi}$, (c) 특성 운동량 $q_{\text{char}} = \max(\hbar c/\delta_{\text{surf}}, \sqrt{2M|e_{\text{bind}}|})$ vs $2m_\phi = 2\times 10^{-5}\text{ eV}$ 및 $\Lambda$를 모두 평가했다. $\delta_{\text{surf}} \ll \lambda_{2\phi}$이거나 $q_{\text{char}} \gg 2m_\phi$인 영역(예: Set A, C, D)에서도, $\lambda_{4,\text{phys}}$가 직접 짧은 거리 결합에서 지배되고 포탈 비율 $\frac{\kappa^2}{32\pi^2\lambda_4} \ll 1$이면 2-$\phi$ 비국소 보정 $\delta_{\text{contact}} = \frac{\kappa^2}{32\pi^2\lambda_4}|B_{\text{diff}}|$가 $10^{-12}$ 이하로 억제되어 접촉 근사가 $q_{\text{char}} \ll \Lambda$까지 성립한다. 반대로 2-$\phi$ 루프가 $\lambda_4$의 상당 부분을 차지한다면 $\delta_{\text{surf}} \gg \lambda_{2\phi}$와 $q_{\text{char}} \ll 2m_\phi$가 동시에 필요하다.

### 1-3. 상대론적 vs 비상대론적 비교 및 상충 관계·불가능성 장벽
- **상대론적 vs NR 정량 비교**: $\xi \ge 10$이면 $n_{\text{sat}}$ 오차 $0.95\%$, $|e_{\text{bind}}|$ 오차 $0.47\%$, $b_{\text{eff}}/b_{\text{naive}} = 0.925$이지만, $\xi = 1.0$에서는 $b_{\text{eff}}/b_{\text{naive}} = 0.250$, $n_{\text{sat}}$ 편차 $10.94\%$, $|e_{\text{bind}}|$ 편차 $4.93\%$이며, $\xi = 0.25$에서는 $b_{\text{eff}}/b_{\text{naive}} = -2.0$, $n_{\text{sat}}$ 편차 $100\%$, $|e_{\text{bind}}|$ 편차 $25\%$로 단순 NR 근사가 완전히 붕괴한다.
- **거시 규모 및 에너지 밀도 상충 관계 / 불가능성 장벽**:
  1. **체적 에너지 밀도 상한 벽**: 포화 결합 에너지 밀도는 $u_{\text{bind}} \approx \frac{9 M^4}{64 \lambda_4 \xi^2}$로 $M^4$에 비례한다. EFT 유효 영역 내부에서 1-루프 자연성 하한과 $\xi \ge 10$을 지키면, $M \le 1\text{ eV}$에서는 리튬이온 배터리($2\times 10^9\text{ J/m}^3$)에 도달하는 것이 **불가능**하며(예를 들어 $\xi=100, \lambda_4=0.01, M=1\text{ eV}$에서 $u_{\text{bind}} = 0.0293\text{ J/m}^3$), 공학적 체적 에너지 밀도($\gtrsim 10^9\text{ J/m}^3$)를 얻으려면 $M \gtrsim 0.5\text{–}1\text{ keV}$ 이상이 필요하다.
  2. **EM 전환 양립 vs 고에너지 밀도 상충**: R3 규칙에 따라 90% 전환을 강제하지 않고 분리하면, 고밀도($M \sim \text{keV}$) 영역에서는 $\Delta m_\phi^2 = \kappa \rho_{\text{sat}} \gg 5.09\times 10^{-8}\text{ eV}^2$가 되어 10 T 가시광선 전환이 **강하게 억제되는 물리적 영역**(Set C)과, 극도로 희박하지만 EM 투명성을 유지하는 영역(Set A, B)으로 갈린다.
  3. **최소 크기·중력 한계**: $M \lesssim 10^{-4}\text{ eV}$ ($\xi=100$)에서는 $\delta_{\text{surf}} \gtrsim 10\text{ cm}$가 되어 $1\text{ cm}$ 액적 형성 자체가 불가능하며($R_{\min} \approx 16.1\text{ cm}$), 반대로 초고질량 영역($M \gtrsim 10^8\text{ eV}$)에서는 $R_{\text{GR}}$이 km 이하로 내려가 일반상대론 붕괴 제약을 받는다.

### 1-4. 복수 대표 매개변수 세트 (모두 `core_valid = True`)

| 세트명 (물리 영역) | $M$ [eV] | $\lambda_4$ | $\Lambda$ [eV] | $\kappa$ | $\xi$ | $\rho_{\text{mass}}$ [kg/m³] | $u_{\text{bind}}$ [J/m³] | $\delta_{\text{surf}}$ [m] | $R_{\min}$ [m] | 10 T EM $P_{\max}$ (진단) | $1\text{ m}$ 순 결합 $E_{\text{net,bind}}$ [J] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Set A** (묽은 EM-투명 NR) | $1.0$ | $10^{-2}$ | $10$ | $10^{-8}$ | $100$ | $3.47\times 10^{-16}$ | $2.93\times 10^{-2}$ | $1.00\times 10^{-5}$ | $1.61\times 10^{-5}$ | $0.9975$ (투명) | $0.123$ |
| **Set B** (거시경계 EM-투명) | $10^{-4}$ | $10^{-2}$ | $10^{-3}$ | $10^{-3}$ | $100$ | $3.47\times 10^{-32}$ | $2.93\times 10^{-18}$ | $0.100$ | $0.161$ | $1.0000$ (투명) | $1.14\times 10^{-17}$ |
| **Set C** (고밀도·EM-억제) | $10^{3}$ | $10^{-2}$ | $10^{4}$ | $10^{-6}$ | $100$ | $3.47\times 10^{-4}$ | $2.93\times 10^{10}$ | $1.00\times 10^{-8}$ | $1.61\times 10^{-8}$ | $4.16\times 10^{-14}$ (억제) | $1.23\times 10^{11}$ |
| **Set D** (상대론적 Q-볼) | $1.0$ | $0.1$ | $14.14$ | $10^{-8}$ | $0.5$ | $4.35\times 10^{-15}$ | $103.57$ | $7.08\times 10^{-7}$ | $1.11\times 10^{-6}$ | $0.5093$ (부분억제) | $433.85$ |

*(주: 표의 마지막 열은 표면 에너지 $E_{\text{surf}}$를 뺀 순 결합 에너지 $E_{\text{net,bind}} = E_{\text{bind}} - E_{\text{surf}}$이며, Set B의 $R=1\text{ m}$에서는 벌크 $E_{\text{bind}}=1.228\times 10^{-17}\text{ J}$, $E_{\text{surf}}=8.40\times 10^{-19}\text{ J}$로 순 결합 에너지는 $1.144\times 10^{-17}\text{ J}$이다.)*

*(그림 1: `results/figures/task1/parameter_space_and_em_window.png`, 그림 2: `results/figures/task1/rel_vs_nr_eos_and_scales.png` 참조)*

---

## 2. 연구 2 (R1.2): 모델 A 물질의 상태방정식(EOS) 및 물성

### 2-1. 상대론적 vs 비상대론적 EOS, 체적 탄성률 및 음속
균일 응축수 $\psi = \sqrt{\rho} e^{-i\mu_{\text{rel}} t}$에서 유도한 정확한 상태방정식($\mu_{\text{rel}}^2 = M^2 - \lambda_4\rho + c_6\rho^2$, $n = 2\mu_{\text{rel}}\rho$, $u_{\text{rel}} = \mu_{\text{rel}}^2\rho + V_{\text{rel}}$, $P = \mu_{\text{rel}}^2\rho - V_{\text{rel}}$)은 모든 밀도에서 $u_{\text{rel}} - P = 2V_{\text{rel}}$ (최대 상대오차 $1.84\times 10^{-16}$)을 만족한다.

- **음속과 체적 탄성률 검증**: $T=0$ 열역학 항등식 $du_{\text{rel}}/dn = \mu_{\text{rel}}$, $dP = n\,d\mu_{\text{rel}}$로부터 정확한 상대론적 체적 탄성률은 **$K_{\text{thermo}} = n\frac{\partial P}{\partial n} = (u_{\text{rel}} + P)c_s^2$**이며($u_{\text{rel}}\frac{dP}{du_{\text{rel}}} = u_{\text{rel}}c_s^2$와 상대론적 압력만큼 차이), 유한차분 대조 결과 $c_s^2 = dP/du$와 $K_{\text{thermo}}$ 모두 최대 상대오차 **$1.34\times 10^{-9}$**로 일치했다.
- **인과율**: $\xi > 3/16$이면 포화 밀도 이상($\rho \ge \rho_{\text{sat}}$) 전 구간에서 $0 < c_s^2 < 1$이 보장된다($c_s^2(\rho_{\text{sat}}) = \frac{3}{16\xi}$, 고밀도 극한 $c_s^2(\infty) = 1/2$). 반면 비상대론적 $c_{s,\text{NR}}^2 = K_{\text{NR}}/(Mn)$은 고밀도에서 광속을 초과하므로 고밀도 압력 계산에는 반드시 상대론적 EOS를 사용해야 한다.

### 2-2. 1차원 평면 액체–진공 경계면 BVP, 두께 및 표면장력
정적 1차원 상대론적 장 방정식 $f''(x) = (M^2 - \mu_{\text{sat}}^2)f - \lambda_4 f^3 + c_6 f^5$을 분할 구간 경계치 문제(`solve_bvp`, 평행이동 영모드 제거)로 풀고 해석적 킹크 해 $\rho(x) = \rho_{\text{sat}}/(1+e^{2x/\ell_0})$ ($\ell_0 = \frac{4\sqrt{c_6}}{\sqrt{3}\lambda_4}$) 및 1차원 비리얼 항등식과 검증했다.

| $\xi$ | 프로파일 최대 오차 | 10–90% 두께 $\delta_{\text{surf}}$ | $\sigma_{\text{grand}}$ | $\sigma_{\text{virial}}(|\psi|)$ | $\sigma_{\text{virial}}(\chi)$ | 비리얼 잔차 | 해석값 오차 | NR $b_{\text{eff}}$ BVP 대비 차이 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $0.5$ | $2.11\times 10^{-12}$ | $3.5882$ | $9.1855865$ | $9.1855865$ | $9.1855865$ | $1.67\times 10^{-13}$ | $7.55\times 10^{-11}$ | NR 불가 ($b_{\text{eff}} < 0$) |
| $10.0$ | $2.11\times 10^{-12}$ | $16.0467$ | $0.1026980$ | $0.1026980$ | $0.1026980$ | $1.67\times 10^{-13}$ | $7.55\times 10^{-11}$ | $12.41\%$ |
| $100.0$ | $2.11\times 10^{-12}$ | $50.7443$ | $0.0032476$ | $0.0032476$ | $0.0032476$ | $1.67\times 10^{-13}$ | $7.55\times 10^{-11}$ | $1.14\%$ |

($\xi=10$에서 2배 격자 세분화 $N_x=400\to 800$ 시 표면장력 변동 $1.88\times 10^{-14}$; 추가 검증한 $\xi=10^4$에서도 무차원 스케일링을 통해 비리얼 잔차 $1.67\times 10^{-13}$, 해석해 오차 $7.55\times 10^{-11}$을 유지했다.) 규격화 일관성 검증 결과, 상대론적 장 $|\psi|=f$의 $2\int (f')^2 dx$와 NR 파동함수 규격화 $\chi = \sqrt{2M}\psi$의 $\frac{1}{M}\int (\chi')^2 dx$가 수치적으로 $10^{-13}$ 이내로 일치하며, $\xi \le 10$ 영역에서는 순수 NR GP 방정식(고정 $b_{\text{eff}}$)이 상대론적 경계면 장력과 $12.4\%$ 이상 차이를 보임을 확인했다.

### 2-3. 3차원 Q-볼 및 GPP 솔리톤 분기, 최소 안정 크기 및 중력 교차 척도
- **3차원 상대론적 Q-볼 분기** (Derrick 비리얼 잔차 $\le 2.30\times 10^{-7} < 10^{-3}$):
  - $\xi = 0.5$ (Set D): 최소 입자수 첨점 $\tilde{Q}_{\min} = \lambda_4 Q_{\min} = 261.36$ ($\omega/M = 0.9751$, $\tilde{R}_{90} = 7.726$, $E_{\text{bind}} < 0$ 준안정 영역; 절대 안정 $E < MQ$ 문턱은 $\tilde{Q}_{\text{abs}} \approx 345.8$, $R_{\min} \approx 1.11\times 10^{-6}\text{ m}$, $N_{\min} \approx 3591$, $M_{\min} = 6.37\times 10^{-33}\text{ kg}$).
  - $\xi = 10.0$: 최소 첨점 $\tilde{Q}_{\min} = 1197.24$ ($\omega/M = 0.9988$, $\tilde{R}_{90} = 34.55$).
- **3차원 NR GPP 솔리톤 분기** ($\gamma_G=0, \tilde{b}=0.25$):
  - $N=70$에서 $N_{\text{grid}}=400 \to 800$ 격자 수렴 검증: $\Delta R_{90}/R_{90} = 9.17\times 10^{-6}$, $\Delta E_{\text{tot}}/|E_{\text{tot}}| = 4.84\times 10^{-4}$ (모든 수렴 해 비리얼 잔차 $< 10^{-3}$).
  - 절대 속박 문턱 $E_{\text{tot}} < 0$은 무차원 $N_{\min} = 42.49$에서 발생하며, 정확한 길이 척도 $L_* = \sqrt{3/(2 M a n_{\text{sat,NR}})}$로 SI 환산하면 Set A/B/C 모두 $N_{\min} \approx 4.789\times 10^5$입자이다($R_{\min} = 16.07\,\mu\text{m}, M_{\min} = 8.54\times 10^{-31}\text{ kg}$ [Set A]; $R_{\min} = 0.1607\text{ m}, M_{\min} = 8.54\times 10^{-35}\text{ kg}$ [Set B]; $R_{\min} = 16.07\text{ nm}, M_{\min} = 8.54\times 10^{-28}\text{ kg}$ [Set C]; $\xi=100$ 상대론적 Q-볼 ODE와 $1\%$ 이내 정합).
- **중력 교차 척도**: 균일 구의 중력 자기 에너지 $|E_{\text{grav}}| = \frac{16\pi^2}{15} G\rho_{\text{sat}}^2 R^5$와 벌크 응집 결합 에너지 $\frac{4}{3}\pi R^3 \rho_{\text{sat}} c^2 (|e_{\text{bind}}|/M)$의 균형으로부터 얻은 교차 반지름은 $R_{\text{grav,bulk}} = \sqrt{\frac{5\,c^2 (|e_{\text{bind}}|/M)}{4\pi G \rho_{\text{sat}}}}$이다. 각 세트의 $(R_{\text{grav,bulk}}, M_{\text{grav,bulk}})$는 Set A $(3.80\times 10^{19}\text{ m},\, 8.00\times 10^{43}\text{ kg})$, Set B $(3.80\times 10^{27}\text{ m},\, 8.00\times 10^{51}\text{ kg})$, Set C $(3.80\times 10^{13}\text{ m},\, 8.00\times 10^{37}\text{ kg})$, Set D $(1.43\times 10^{20}\text{ m},\, 6.71\times 10^{46}\text{ kg})$이며(모두 압축 교차 $R_{\text{grav,compress}} > R_{\text{grav,bulk}}$ 및 GR 상한 $R_{\text{GR},0.2} = 3.04\times 10^{14}\text{ m}$ [Set C]보다 작음), cm–km 규모 액적에서는 자기 중력이 완전히 무시된다(기존 `mana_equilibria.py`의 $\tilde{b}=0.2$는 천체 척도와 액적 표면 척도를 동일시한 인위적 무차원화였음이 규명됨).

### 2-4. 밀도 기반 상구조 및 정적 유한온도·다체 한계
- **밀도 상(Phase)**: (i) $0 < n < n_{\text{spinodal}}$: $c_s^2 < 0$ 스피노달 불안정 기체(Jeans 자발 응집), (ii) $n_{\text{spinodal}} < n < n_{\text{sat}}$: $P < 0, c_s^2 > 0$ 인장 준안정 액체, (iii) $n = n_{\text{sat}}$: $P=0$ 자기속박 초유체 액적($T=0$에서 전역 $U(1)$ 자발적 대칭 깨짐에 의한 무간극 골드스톤 포논 $\omega = c_s k$, Landau 임계 속도 $v_L \approx c_s$), (iv) $n > n_{\text{sat}}$: $P > 0$ 외부 구속이 필요한 강성 초유체.
- **정적 유한온도·다체 한계**:
  - 액적 증발 척도 $T_{\text{evap}} \equiv |e_{\text{bind}}|/k_B$는 Set A $10.88\text{ K}$, Set B $1.09\times 10^{-3}\text{ K}$, Set C $1.088\times 10^4\text{ K}$, Set D $2430\text{ K}$이다.
  - 이상 보즈 응축 임계온도 $T_{\text{BEC}}$와의 비율 $T_{\text{BEC}}/T_{\text{evap}}$는 Set A/B/C에서 $4625$, Set D에서 $130.6$으로 항상 $T_{\text{evap}} \ll T_{\text{BEC}}$이다. 즉, 가열 시 초유체 전이 전에 **액적 증발이 먼저 발생**한다.
  - 포화 핵 내부 양자 고갈률은 $1.83\times 10^{-6}$(Set A–C) 및 $2.30\times 10^{-4}$(Set D), LHY 에너지 이동 $\delta_{\text{LHY}}^{\text{core}}$는 각각 $5.85\times 10^{-6}$, $7.36\times 10^{-4}$로 평균장 EOS가 매우 안정적이다.
  - *(동적 한계 분리)*: 유한온도 QFT 상전이 차수, 비평형 증발률 및 포논 점성 열평형화는 정적 EOS만으로 결정할 수 없어 후속 동역학 연구로 분리한다.

*(그림 3: `results/figures/task1/interface_1d_and_3d_droplets.png` 참조)*

---

## 3. 연구 3 (R1.3): 충전 상태와 방전 상태, 전이 가능성 및 방출 경로

### 3-1. 에너지 성분의 엄격한 분리 및 $U(1)$ 보존 검증
- **정지질량 에너지** ($N M c^2$)와 **응집 결합 에너지** ($E_{\text{bind}} = N M c^2 - E_{\text{ground}} > 0$)는 추출 가능한 저장 에너지가 아니다($U(1)$ 보존으로 정지질량은 소멸 불가능하며, 결합 에너지는 자유 입자로 해리할 때 오히려 외부에서 투입해야 하는 에너지 깊이임). 실제 **가역 추출 가능 에너지**는 고정 $Q=N$에서 $\Delta E = E_{\text{charged}}(Q) - E_{\text{ground}}(Q)$뿐이다.
- **3D $U(1)$ 보존 및 호흡 모드 수치 검증**: $N=70$ 3차원 모델 A 액적을 $5\%$ 반경 압축 후 실시간 Crank-Nicolson으로 $t=25$까지 진화한 결과, 최대 $U(1)$ 노름 드리프트 **$4.67\times 10^{-15} < 10^{-10}$**, 에너지 드리프트 $1.03\times 10^{-7}$, 5% 압축 여기 에너지 $\Delta E / |E_{\text{ground}}| = 4.63\%$, 호흡 모드 진동수 $\omega_{\text{breath}} = 3.01$을 확인했다.

### 3-2. 5가지 저장 메커니즘에 대한 독립 검증 요약

| 저장 메커니즘 | 고정 $Q=N$ 충전 상태 존재 | 자체 완결 준안정 극소 | $\phi$ 포탈 충·방전 전이 가능성 | 자발 방출 / 입자 방출 경로 | 종합 판정 |
|---|---|---|---|---|---|
| **(a) 밀도·압축 ($n > n_{\text{sat}}$)** | **예** (고밀도 상태) | **아니오** ($P>0$ 단조 증가) | **불가** (정적 구속 장벽 부재) | 외부 용기 제거 시 즉시 탄성 팽창; $\mu > M$ 시 $\psi$ 입자 증발 | 외부 압력 용기 필수; 자체 배터리 불가 |
| **(b) 집단 진동 (호흡·표면·포논)** | **예** (동역학적 진동) | **아니오** (연속 동적 들뜸) | **제한적** (거시 $\omega_{\text{breath}} \ll m_\phi$로 비공명; 고-$k$ 포논만 가능) | $\kappa \neq 0$ 시 진동하는 $\rho(t)$가 $\phi$ 쌍 복사 방출; 대진폭 시 액적 파편화 | 일시적 동적 저장만 가능; 복사 수명은 정적 계산 불가 |
| **(c) 내부 단일입자 들뜸** | **아니오** | **아니오** | **불가** | 단일 스칼라장이라 불연속 내부 에너지 간극 없음(무간극 포논만 존재); $|e_{\text{bind}}|$ 초과 시 입자 증발 | 모델 A에 부재 |
| **(d) $\phi$–$\psi$ 결합·포획 상태** | **아니오** | **아니오** | **불가** ($\kappa>0$은 척력 장벽; $\kappa<0$은 타키온 폭주) | $\kappa>0$이면 $\phi$가 광속 근처로 탈출; $\kappa<0$이면 임계 밀도 초과 시 타키온 폭발 | 안정한 $\phi$ 포획 저장 상태 부재 |
| **(e) 준안정 상·상전이** ($3/16 \le \xi < 1/4$) | **아니오** (고정 $Q>0$에서) | **아니오** | **불가** | $V_{\text{rel}}$의 이차 극소 $\rho_+$는 $V'(\rho_+)=0 \implies \mu=0 \implies Q=0$ 중성 거짓 진공 거품임 | 고정 $U(1)$ 전하의 충전 상 부재 |

**핵심 부정적 결론**: 기존 모델 A 라그랑지안($U(1)$ 단일 복소 스칼라 + $-\frac{\kappa}{2}\phi^2|\psi|^2$)만으로는 **고정된 $U(1)$ 전하 $Q=N$에서 장수명·고용량·효율적 가역 충·방전이 가능한 자체 완결 충전 상태가 존재하지 않는다**. (예: Set A/C/D에서 $R=1\text{ m}$ 액적의 호흡 에너지 $\hbar\omega_{\text{breath}} \sim 2.7\times 10^{-8}\text{–}3.8\times 10^{-7}\text{ eV}$는 $m_{\phi,\text{eff}} \ge 10^{-5}\text{ eV}$보다 수십~수백만 배 작아 포탈 공명 펌핑도 운동학적으로 차단된다.)

### 3-3. 최소 이론 확장 후보 (제안만 하며 채택하지 않음)
기존 라그랑지안을 변경하지 않으면서 위 저장 한계를 극복하려면 후속 이론 연구에서 아래 최소 확장을 후보로 검토할 수 있다(본 연구에서 확정·채택하지 않음):
1. **2-성분 마나 이중항 $(\psi_1, \psi_2)$**: 질량 간극 $\Delta M$과 약한 혼합을 통해 준안정 내부 들뜸 상태(핵이성질체·원자 준위 유사체) 부여.
2. **암흑 $U(1)'$ 게이지 결합**: 응집체 내부에 양자화된 자속선/영구 초전류를 가두는 자기유체역학적 저장.
3. **외부 기계·전자기 구속 용기**: 압축 마나($n > n_{\text{sat}}, P > 0$)를 가두어 압축 탄성 에너지를 저장하는 외부 압력 용기 설계.

---

## 4. 연구 4 (R1.4): 에너지 저장 능력의 정량 평가

### 4-1. 이론적 상한 vs 접근 가능 vs 가역 추출 가능 용량 (J/kg, J/m³)
결합 에너지와 정지질량을 배제하고, (i) 외부 구속 압축 상한($\rho/\Lambda^2 = 0.1$), (ii) 선형 집단 진동 10% 동적 상한($0.1 E_{\text{bind}}$), (iii) 자체 완결 가역 추출 가능 상한을 분리해 평가했다.

| 대상 (또는 대표 세트) | 자체 완결 가역 추출 [J/kg] | 동적 진동(10%) 상한 [J/kg] | 동적 진동(10%) [J/m³] | 외부 구속 압축 상한 [J/kg] | 외부 구속 압축 [J/m³] | $R=1\text{ m}$ 동적 용량 [J] |
|---|---:|---:|---:|---:|---:|---:|
| **Set A** (1 eV, EM-투명) | $0$ (부재) | $8.43\times 10^{12}$ | $2.93\times 10^{-3}$ | $1.40\times 10^{16}$ | $89.5$ | $0.0123$ |
| **Set B** ($10^{-4}$ eV, EM-투명) | $0$ (부재) | $8.43\times 10^{12}$ | $2.93\times 10^{-19}$ | $1.40\times 10^{16}$ | $8.95\times 10^{-15}$ | $1.14\times 10^{-18}$ |
| **Set C** (1 keV, EM-억제) | $0$ (부재) | $8.43\times 10^{12}$ | $2.93\times 10^{9}$ | $1.40\times 10^{16}$ | $8.95\times 10^{13}$ | $1.23\times 10^{10}$ ($12.3\text{ GJ}$) |
| **Set D** (상대론적 Q-볼) | $0$ (부재) | $1.88\times 10^{15}$ | $10.36$ | $3.84\times 10^{15}$ | $35.7$ | $43.39$ |
| **리튬이온 배터리** | $1.0\times 10^{6}$ | — | $2.0\times 10^{9}$ | — | — | — |
| **탄화수소 연료** | $4.5\times 10^{7}$ | — | $3.5\times 10^{10}$ | — | — | — |
| **SMES / 슈퍼커패시터** | $1.0\times 10^{5}$ | — | $1.0\times 10^{8}$ | — | — | — |
| **우라늄 핵분열** | $8.0\times 10^{13}$ | — | $1.5\times 10^{18}$ | — | — | — |

- **외부 구속 압축 시 입자 증발 주의**: Set A–C에서 $\rho = 2\rho_{\text{sat}}$만 되어도 $\mu_{\text{rel}}/M = 1.0037 > 1$이 되어, **고정 $Q$를 유지하려면 외부 용기가 압력뿐 아니라 입자 탈출도 막아야** 한다. 반면 Set D($\xi=0.5$)는 $\rho/\Lambda^2 = 0.1$ ($1.33\rho_{\text{sat}}$) 경계에서 정확히 $\mu_{\text{rel}}/M = 1.000$에 도달한다.
- **크기 스케일링**: $R \gg R_{\min}$에서는 표면 대 부피 비율 $E_{\text{surf}}/E_{\text{bind}} \propto R^{-1}$이 빠르게 감소해 순수 $R^3$ 부피 스케일링을 따른다(Set C에서는 $R=1\text{ cm}$에서 $1.23\times 10^4\text{ J}$, $R=1\text{ m}$에서 $12.3\text{ GJ}$에 도달하나, 내부 $\phi$ 전환이 억제되어 있고 외부 구속·포탈 커플링 문제가 남는다).
- **정적 모형 기반 수명 결정 불가 범위**: $U(1)$ 보존 덕분에 바닥상태 수명은 $\tau_{\text{passive}} = \infty$이지만, 충전(들뜬) 상태인 호흡·포논 모드의 $\kappa$-매개 $2\phi$ 복사 감쇠 수명, 비선형 모드 결합, 다중 액적 충돌 및 열적 증발 수명은 **정적 EOS만으로 결정 불가능**하며, 3차원 $(\psi, \phi, \mathbf{E}, \mathbf{B})$ 완전 결합 실시간 동역학 시뮬레이션이 필수적이다.

*(그림 4: `results/figures/task1/energy_storage_and_u1_breathing.png` 참조)*

---

## 5. 재현 정보, 산출물 목록 및 후속 과제

- **재현 실행 명령**:
  ```powershell
  C:/Users/myoun/.codex/tmp/thaumion-matter-venv/Scripts/python.exe experiments/task1/run_task1.py
  ```
- **코드 모듈**: `experiments/task1/__init__.py`, `model_a_physics.py`, `parameter_scan.py`, `droplet_and_eos.py`, `energy_storage.py`, `run_task1.py`
- **원자료 (`results/task1/`)**: `summary.json`, `environment.txt`, `representative_sets.csv`, `droplet_size_scaling.csv`, `rel_vs_nr_sweep.csv`, `qball_3d_branch.csv`, `gpp_3d_branch.csv`, `storage_comparison.csv`
- **시각화 (`results/figures/task1/`, 영문 전용·글리프 경고 0건)**: `parameter_space_and_em_window.png`, `rel_vs_nr_eos_and_scales.png`, `interface_1d_and_3d_droplets.png`, `energy_storage_and_u1_breathing.png`
- **미완료 및 후속 연구**: (1) 3차원 완전 결합 $(\psi, \phi, \mathbf{E}, \mathbf{B})$ 실시간 충·방전 및 복사 감쇠 수명 계산, (2) $M \gtrsim \text{keV}$ 고밀도 영역의 비열적 우주론적 생성·은하 헤일로 제약 검증, (3) 3-3절에 제안된 최소 확장 후보(2-성분 이중항 또는 암흑 $U(1)'$)의 정량 타당성 검증.
