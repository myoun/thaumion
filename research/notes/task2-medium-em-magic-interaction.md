# 과제 2 연구 보고서: 실제 분산·흡수 매질에서의 전자기장–마법장 상호작용

**작성일**: 2026-12-03  
**수행 범위**: Thaumion 모델 A 기반 유사스칼라 마법장 $\phi$ ($m_\phi = 10^{-5}\text{ eV}$, $|g| m_e = 10^{-5} \implies |g| \approx 1.95695 \times 10^{-11}\text{ eV}^{-1}$)와 거시적 전자기장의 분산·흡수 매질 내 결합 전파, 6종 매질 비교, 경계면·다층·도파관 거동, 그리고 독립 매개변수화된 마나 배경 유효 질량 변화($\Delta m_{\phi,\text{eff}}^2$) 효과 규명 (과제 1과 완전 독립 수행).

---

## 1. 핵심 요약 및 검증된 주요 결론

1. **단순 진공 광속 치환($c \to c/n$)의 이론적·수치적 파탄**:
   매질 내 전자기장–마법장 전환은 복소 유전율 $\tilde{\varepsilon}_r(\omega)$·투자율 $\mu_r(\omega)$·전도도 $\sigma(\omega)$로부터 직접 유도된 분산 관계 $[\tilde{n}^2(\omega)\omega^2 - k^2][\omega^2 - k^2 - m_{\phi,\text{eff}}^2] = \mu_r(\omega)\omega^2(g B_0)^2$와 **에너지 유속(Poynting/$\phi$ flux) 정규화**를 따라야 한다. 특히 비자기 매질에서 유속 정규화 결합 세기는 진공 대비 $1/\sqrt{n_{\text{EM}}}$로 줄어들고, $n \neq 1$에 의한 위상 불일치 $\Delta k \approx (n - 1)\omega/(\hbar c)$가 진공 질량 불일치 $m_\phi^2/(2\omega)$를 수백만 배 이상 압도한다.
2. **6종 매질 비교 ($\omega = 2.0\text{ eV}, B_0 = 10\text{ T}, L = 8.108\text{ m}$ 기준)**:
   - **진공**: $T_{\gamma\phi} = 0.500000000005$ (`results/conversion-scales.json`과 오차 $4.91 \times 10^{-12}$).
   - **건조 공기 ($1\text{ atm}, 293\text{ K}$)**: $n - 1 = 2.720 \times 10^{-4}$만으로도 결맞음 길이가 $L_{\text{coh}} = 1.140\text{ mm}$로 줄어들어 $T_{\gamma\phi} = 4.203 \times 10^{-10}$으로 급락한다.
   - **액체 물 ($293\text{ K}$) 및 용융 석영 ($\text{SiO}_2$)**: $n \approx 1.337, 1.457$에 의해 $L_{\text{coh}} < 1\,\mu\text{m}$가 되어 단일 균일 구간 전환율이 $T_{\gamma\phi} \sim (2.6\text{--}4.6) \times 10^{-16}$으로 억제된다.
   - **구리 ($\text{Cu}$, 강감쇠 도체)**: Rakić Drude–Lorentz 모형 기준 $2.0\text{ eV}$에서 $\tilde{n} = 0.3609 + 3.4206 i$, 표피 감쇠 길이 $14.4\text{ nm}$이다. 입사광의 $89.35\%$가 표면에서 프레넬 반사되고 $10.65\%$는 표면 수십 nm 이내에서 줄/편극 열로 흡수되며, 실제 전환율은 $T_{\gamma\phi} = 2.226 \times 10^{-18}$이다. 단순 진공 공식($0.5$)은 **17자릿수 이상** 과대평가한다.
   - **충돌 플라스마**: 전자 밀도 $n_e \approx 7.252 \times 10^{10}\text{ cm}^{-3}$ ($\omega_p = m_\phi = 10^{-5}\text{ eV}$)에서 광자–마법장 위상 정합 공명($\Delta k \to 0$)이 달성되어 약한 충돌률($\nu_c/\omega_p = 10^{-3}$)에서도 진공과 동등한 $T_{\gamma\phi} = 0.500000046$까지 회복된다.
3. **경계면, 투과성 및 위상 정합**:
   - **경계면 굴절 및 반사**: 공명 없이 일반 물질 계면을 지날 때 광자는 스넬 법칙($n_{\text{EM}}\sin\theta_\gamma = \text{const}$)과 임계각($\text{SiO}_2\to\text{진공}$ $\theta_c \approx 43.3^\circ$) 전반사(TIR)를 겪지만, $\phi$는 일반 물질에 대해 굴절($n_\phi \approx 1$)이나 TIR을 거의 겪지 않는다.
   - **불투명 물질 투과성**: $1\text{ m}$ 두께 구리 벽($B_0 = 10\text{ T}$)에 대해 광자는 $T_{\gamma\gamma} \sim 5 \times 10^{-36}$으로 완전 차단되지만, $\phi$는 $T_{\phi\phi} = 0.999999999944$로 사실상 무감쇠 투과한다. 따라서 일반 금속·유전체 도파관은 광자는 가두지만 $\phi$는 가두지 못한다.
   - **준위상정합(QPM) 및 불균일 공명 통과**: 공기/석영에 $L_{\text{coh}}$ 주기의 교대 자기장($+B_0/-B_0$)을 $40$주기 적층하면 균일 자기장 대비 각각 $4.29 \times 10^{16}$배, $3.87 \times 10^{20}$배 전환율이 증폭된다. 불균일 플라스마 밀도 구배($L = 20\text{ m}$) 통과에서는 4성분 S-행렬, 2모드 ODE, Landau–Zener 해석 예측이 정합한다(4성분 vs 2모드 ODE 상대차 $5.21 \times 10^{-9}$).
4. **독립 마나 배경($\Delta m_{\phi,\text{eff}}^2$) 효과**:
   - 진공에서 $\Delta m_\phi^2 > 5.087 \times 10^{-8}\text{ eV}^2$이면 $10\text{ T}, 2\text{ eV}$ 전환이 $90\%$ 미만으로 억제되며, $\Delta m_\phi^2 \ge \omega^2 - m_\phi^2$에서는 전파 차단(감쇠 길이 $\hbar c / \sqrt{m_{\text{eff}}^2 - \omega^2}$), $\Delta m_\phi^2 \le -m_\phi^2 = -10^{-10}\text{ eV}^2$에서는 타키온 불안정 영역에 진입한다.
   - 공간적으로 $\Delta m_\phi^2 > 0$인 고밀도 마나 벽은 저에너지 $\phi$ 파동($1\text{ meV}$)에 대해 반발 장벽으로 작동하여 지수적 터널링/반사 및 저밀도 채널 내 **이산 구속 도파관 모드(3개 고유모드, 파브리–페로 공명 투과 $T_{\phi\phi} = 0.9612$)**를 형성한다.
   - 과밀 플라스마($\omega_p = 10^{-3}\text{ eV} \gg m_\phi$)에서 $P = 0.01793$으로 억제되던 전환은 양의 마나 질량 이동 $\Delta m_\phi^2 = \omega_p^2 - m_\phi^2 \approx 9.999 \times 10^{-7}\text{ eV}^2$가 주어지면 **$\omega_p^2 = m_{\phi,\text{eff}}^2$ 공명이 복원되어 $P = 0.50000$ ($27.9$배 회복)**으로 되살아난다.

---

## 2. 1차 원리 유도: 분산·흡수 매질 내 결합 장 방정식 및 보존 법칙

### 2.1 조화 규약, 부호 검증 및 거시적 장 방정식 [해석적 증명]

Heaviside-Lorentz 자연단위($\hbar = c = 1$, 계량 부호 $(+,-,-,-)$)에서 채택된 상호작용 라그랑지안은 다음과 같다.
$$\mathcal{L}_{\text{EM}+\phi} = \frac{1}{2}(\mathbf{E}^2 - \mathbf{B}^2) + \frac{1}{2}(\dot{\phi}^2 - |\nabla\phi|^2 - m_{\phi,\text{eff}}^2\phi^2) + g\,\phi\,\mathbf{E}\cdot\mathbf{B}$$
선형·등방·주파수 분산 거시 매질($\mathbf{D}_{\text{eff}}(\omega) = \tilde{\varepsilon}_r(\omega)\mathbf{E}(\omega)$, $\mathbf{B}(\omega) = \mu_r(\omega)\mathbf{H}(\omega)$, 자유 전류 $\mathbf{J}_{\text{free}} = \sigma\mathbf{E}$는 $\tilde{\varepsilon}_r(\omega) = \varepsilon_r'(\omega) + i\varepsilon_r''(\omega) + i\frac{\sigma(\omega)}{\omega\varepsilon_0}$에 통합)을 도입하고, 전 구간에서 수동(passive) 조화 시간 의존성
$$A(\mathbf{x}, t) = \operatorname{Re}\left[\tilde{A}(\mathbf{x}) e^{-i\omega t}\right] \quad (\omega > 0), \qquad \text{평면파 } e^{i(\mathbf{k}\cdot\mathbf{x} - \omega t)}$$
을 고정한다. 이 규약에서 수동 매질은 $\operatorname{Im}(\tilde{\varepsilon}_r) \ge 0$, $\operatorname{Im}(\mu_r) \ge 0$, $\operatorname{Im}(\tilde{n}^2) \ge 0$ ($\tilde{n}^2 = \tilde{\varepsilon}_r \mu_r$)를 만족하며, $+z$ 방향 감쇠 모드는 $\operatorname{Im}(k_z) \ge 0$을 갖는다.

$\mathcal{L}_{\text{int}} = +g\,\phi\,\mathbf{E}\cdot\mathbf{B}$로부터 오일러–라그랑주 변분을 직접 수행하면 정자기장 배경 $\mathbf{B}_0$ 아래 선형화된 거시 장 방정식은 다음과 같다.
$$\nabla\cdot\mathbf{D}_{\text{eff}} = -g\,\nabla\phi\cdot\mathbf{B}_0, \qquad \nabla\cdot\mathbf{B} = 0$$
$$\nabla\times\mathbf{E} + \partial_t\mathbf{B} = 0, \qquad \nabla\times\mathbf{H} - \partial_t\mathbf{D}_{\text{eff}} = +g\,(\partial_t\phi\,\mathbf{B}_0 + \nabla\phi\times\mathbf{E}_0)$$
$$(\partial_t^2 - \nabla^2 + m_{\phi,\text{eff}}^2)\phi = +g\,\mathbf{E}\cdot\mathbf{B}_0$$

> **기준 문서(`SPEC.md` 155행) 부호 정정 기록**: `SPEC.md` 155행에는 $\nabla\times\mathbf{H} - \partial_t\mathbf{D} = -g(\dots)$로 표기되어 있으나, 동일한 문서 56행 및 기준 코드 `experiments/axion_em.py` 53–54행(`dt(ey) + dx(bz) = -g*pi*by ...`)을 포함해 $\mathcal{L}_{\text{int}} = +g\phi\mathbf{E}\cdot\mathbf{B}$와 가우스 법칙 $\nabla\cdot\mathbf{D} = -g\nabla\phi\cdot\mathbf{B}_0$에 부합하는 정확한 부호는 $+g(\partial_t\phi\,\mathbf{B}_0 + \nabla\phi\times\mathbf{E})$이다. 잘못된 $-g$ 부호를 쓰면 $\mathbf{k}\parallel\mathbf{B}_0$ 종방향 모드의 질량 이동이 $-(gB_0)^2$의 비물리적 타키온 항으로 바뀌며 횡방향 분산식 우변도 음수가 된다. 본 연구에서는 라그랑지안으로부터 직접 검증한 $+g$ 부호를 일관되게 사용했다.

### 2.2 정확한 결합 분산 관계 및 속도 구분 [해석적 증명]

횡방향 정자기장 $\mathbf{B}_0 \perp \mathbf{k}$에 대해 $\mathbf{E} \parallel \mathbf{B}_0$ 편광 성분은 $\partial_t \to -i\omega$, $\nabla \to i\mathbf{k}$ 대입 시 다음 연립 대수식을 만족한다($\mathbf{E}\perp\mathbf{B}_0$ 편광은 완전히 분리됨).
$$(\tilde{n}^2(\omega)\,\omega^2 - k^2) E_\parallel = -\mu_r(\omega)\,\omega^2\,(g B_0)\,\tilde{\phi}, \qquad (\omega^2 - k^2 - m_{\phi,\text{eff}}^2)\tilde{\phi} = -g B_0 E_\parallel$$
두 식을 곱하면 $\mu_r(\omega)$ 인자를 명시적으로 포함한 정확한 분산 관계가 도출된다.
$$\left[\tilde{n}^2(\omega)\,\omega^2 - k^2\right]\left[\omega^2 - k^2 - m_{\phi,\text{eff}}^2\right] = \mu_r(\omega)\,\omega^2\,(g B_0)^2 \qquad (\hbar = c = 1)$$
SI 파수 단위($\text{m}^{-1}$)에서는 $\omega \to \omega/c$, $m_{\phi,\text{eff}} \to m_{\phi,\text{eff}} c/\hbar$, $g B_0 \to g_{\text{nat}} B_{0,\text{nat}}/(\hbar c)$로 환산된다. 여기서 세 가지 물리적 속도는 명확히 구분된다.
- **위상속도**: $v_p(\omega) = \frac{\omega}{\operatorname{Re}(k)}$ (금속 등 $\operatorname{Re}(\tilde{n}) < 1$ 구간에서 $v_p > c$ 가능하나 신호·에너지 전달 속도가 아님).
- **군속도**: $v_g(\omega) = \left(\frac{\partial \operatorname{Re}(k)}{\partial\omega}\right)^{-1}$ (변칙 분산 구간에서는 $v_g > c$ 또는 음수 가능).
- **에너지 속도**: 약·중간 분산 투명 매질에서 브릴루앙(Brillouin) 주기 평균 에너지 밀도
  $$\langle u_{\text{EM}} \rangle = \frac{1}{4}\left[\varepsilon_0 \frac{d(\omega\varepsilon_r')}{d\omega}|\tilde{\mathbf{E}}|^2 + \mu_0 \frac{d(\omega\mu_r')}{d\omega}|\tilde{\mathbf{H}}|^2\right]$$
  로부터 $v_E = S_z / \langle u_{\text{EM}}\rangle$가 정의된다. 반면 **구리·은 같은 강흡수 도체**에서는 $\operatorname{Im}(\tilde{n}) \sim 3.4 \gg \operatorname{Re}(\tilde{n}) \sim 0.36$이므로 양의 정부호 브릴루앙 에너지 밀도가 더 이상 물리적 에너지 저장량으로 성립하지 않으며(`brillouin_valid = False`), 에너지 수지는 Poynting 유속 발산과 매질 흡수 손실 $Q_{\text{abs}}$로만 엄밀히 분해된다.

### 2.3 에너지 유속 정규화 및 4성분 S-행렬 솔버 [해석적 증명 + 수치 검증]

단위 면적당 시간평균 에너지 유속은 포인팅 유속과 스칼라 유속으로 정의된다.
$$S_{\text{EM},z} = \frac{1}{2}\operatorname{Re}(\tilde{\mathbf{E}} \times \tilde{\mathbf{H}}^*)_z, \qquad S_{\phi,z} = -\langle \dot{\phi}\partial_z\phi \rangle = \frac{1}{2}\operatorname{Re}\!\left(i\omega\,\tilde{\phi}\,(\partial_z\tilde{\phi})^*\right)$$
이 유속 기준으로 정규화할 경우, 약반사 전진 2모드 극한에서 유효 라비(Rabi) 결합 행렬 요소는 진공의 $g B_0/2$가 아니라
$$\Omega_{\text{mix}} = \frac{g B_0}{2}\sqrt{\frac{\mu_r \omega^2}{k_\gamma k_\phi}} \approx \frac{g B_0}{2}\sqrt{\frac{\mu_r}{n_{\text{EM}} n_\phi}}$$
가 되어, 굴절률 $n_{\text{EM}} > 1$인 매질에서는 고정 에너지 유속 대비 전기장 진폭 감소($E \propto 1/\sqrt{n_{\text{EM}}}$)에 의해 유효 결합 자체가 약화된다.

강감쇠 도체와 다층 고대비 경계면을 오버플로우 없이 풀기 위해, 본 연구에서는 접선 성분 연속 벡터
$$\mathbf{Y}(z) = \begin{bmatrix} E_\parallel(z) \\ H_\parallel(z) \\ \phi(z) \\ \partial_z\phi(z) \end{bmatrix}, \qquad \frac{d\mathbf{Y}}{dz} = \mathbf{A}(z)\mathbf{Y}(z)$$
에 대해 각 층에서 Citardauq 근의 공식을 적용해 $\Delta k/k \sim 10^{-9}$ 영역의 자릿수 소실을 제거한 해석적 고유모드를 구성하고, $|e^{i k^+ d}| \le 1$, $|e^{-i k^- d}| \le 1$만을 사용하는 **Redheffer 산란행렬(S-matrix)**을 주 솔버로 채택했다(`experiments/task2/coupled_medium_solver.py`).

### 2.4 전체 에너지·운동량 보존 검증 [해석적 증명 + 수치 검증]

정상상태에서 에너지 보존은 임의 층 구간 $[0, L]$에 대해
$$\Delta \langle S_{\text{EM},z} + S_{\phi,z} \rangle + \int_0^L Q_{\text{abs}}(z)\,dz = 0, \qquad Q_{\text{abs}} = \frac{\omega}{2}\left(\operatorname{Im}(\tilde{\varepsilon}_r)|\tilde{\mathbf{E}}|^2 + \operatorname{Im}(\mu_r)|\tilde{\mathbf{H}}|^2\right)$$
이며 입사 유속으로 정규화 시 $R_{\gamma\gamma} + R_{\gamma\phi} + T_{\gamma\gamma} + T_{\gamma\phi} + A_{\text{abs}} = 1$을 만족한다.

운동량 보존은 민코프스키/아브라함 모호성이 없는 진공형 로렌츠 응력-힘 분해를 1차 원리로부터 직접 전개해 확정했다. 파동 총 운동량 유속 텐서 $\mathbf{\Pi}_{\text{wave}} = \mathbf{\Pi}_{\text{vac}}^{\text{EM}} + \mathbf{\Pi}_\phi + \mathbf{\Pi}_{\text{int}}$ (여기서 $\Pi_{\text{int}, ij} = \delta_{ij}(g\phi\,\mathbf{E}\cdot\mathbf{B}_0) - g B_{0,i}\phi E_j$)을 사용하면, 각 층 내부의 매질 체적력 $\mathbf{f}_{\text{medium}} = \langle \rho_{\text{mat}}\mathbf{E} + \mathbf{J}_{\text{mat}}\times\mathbf{B} \rangle$ (해석적 모드 쌍 적분으로 계산), 경계면 속박 전하·전류 표면력 $\mathbf{F}_{\text{surf}} = \langle \sigma_b \overline{\mathbf{E}} + \mathbf{K}_b \times \overline{\mathbf{B}} \rangle$, 그리고 정자기장 불연속 경계의 외부 자석 코일 반작용력 $\mathbf{F}_{\text{magnet}} = -\Delta\langle \mathbf{\Pi}_{\text{int}}\rangle$의 합이 총 운동량 유속 변화와 정확히 상쇄된다.
$$\left(\langle \Pi_{\text{wave}, zj}(L^+) \rangle - \langle \Pi_{\text{wave}, zj}(0^-) \rangle\right) + \sum_{\text{interfaces}} \left(F_{\text{surf}, j} + F_{\text{magnet}, j}\right) + \int_{\text{bulk}} \langle f_{\text{medium}, j} \rangle\,dz = 0$$

### 2.5 기존 진공 기준 자료와의 교차 검증 [수치 검증]

| 검증 항목 | 비교 대상 | 최대 오차 / 잔차 | 허용 기준 | 판정 |
|---|---|---:|---:|---|
| 단위 변환 항등식 (`1 T` vs `1/mu_0`) | `conversion_scales.py` | $9.02 \times 10^{-10}$ (상대) | $< 10^{-8}$ | 통과 |
| 진공 1, 10, 100 T $L_{50}$ 및 $P_{\max}$ | `results/conversion-scales.json` | **$4.91 \times 10^{-12}$** | $< 10^{-11}$ | 통과 |
| 진공 4성분 S-행렬 vs 2모드 DOP853 ODE | 내부 ODE 솔버 | **$7.13 \times 10^{-14}$** | $< 10^{-11}$ | 통과 |
| 1D 주기 박스 시간영역 ($m=g=B_0=1$, $g=0.01, B_0=100$) | `results/axion-em-first-study.json` | **$2.08 \times 10^{-6}$** | $< 10^{-4}$ | 통과 |
| 전 실험 에너지 보존 잔차 (최댓값) | 전 매질·경사각·장벽 | **$9.70 \times 10^{-16}$** | $< 10^{-10}$ | 통과 |
| 전 실험 수직/접선 운동량 보존 잔차 (최댓값) | 전 매질·경사각·장벽 | **$1.72 \times 10^{-15}$** | $< 10^{-8}$ | 통과 |

---

## 3. 6종 매질의 분산·전환 특성 비교

### 3.1 매질 선정 기준 및 문헌 출처

| 매질 키 | 물질 및 상태 | 선정 기준 | 적용 물성 모형 및 출처 |
|---|---|---|---|
| `vacuum` | 진공 | 무손실·무분산 기준선 | $\tilde{\varepsilon}_r = 1, \mu_r = 1$ (`conversion_scales.py`) |
| `air` | 건조 공기 ($1\text{ atm}, 293.15\text{ K}$) | 약분산 대기 환경 ($n-1 \sim 2.7 \times 10^{-4}$) 검증 | Ciddor (1996) *Appl. Opt.* 35, 1566 Sellmeier + Rayleigh 산란·UV $\text{O}_2$ 흡수 |
| `water` | 순수 액체 물 ($\text{H}_2\text{O}, 293.15\text{ K}$) | 가시광 투명창 + Debye/IR 진동 흡수 극성 액체 | Segelstein (1981); Hale & Querry (1973); Pope & Fry (1997); IAPWS |
| `dielectric` | 용융 석영 ($\text{SiO}_2, 293.15\text{ K}$) | 저손실 고체 광학 유전체 기준 매질 | Malitson (1965) *J. Opt. Soc. Am.* 55, 1205 + Kitamura et al. (2007) |
| `conductor` | 구리 ($\text{Cu}, 293.15\text{ K}$) *(은 $\text{Ag}$ 보조비교)* | 고반사·강감쇠 금속(표피 깊이 $\sim 14\text{ nm}$) | Rakić et al. (1998) *Appl. Opt.* 37, 5271 Table 1 Drude–Lorentz; Johnson & Christy (1972) |
| `plasma` | 저온 충돌 Drude 플라스마 | 전자 밀도 가변 및 $\omega_p = m_\phi$ 공명 전환 검증 | Stix (1992); Raffelt & Stodolsky (1988) $\tilde{\varepsilon}_r = 1 - \omega_p^2/[\omega(\omega+i\nu_c)]$ |

### 3.2 대표 조건($\omega = 2.0\text{ eV}, B_0 = 10\text{ T}, L = 8.1079\text{ m}$) 정량 비교 [수치 검증]

| 매질 | $n(\omega)$ | $\kappa_{\text{ext}}(\omega)$ | $v_p/c$ | $v_g/c$ | $L_{\text{coh}}$ | 감쇠 길이 | $R_{\gamma\gamma}$ | $T_{\gamma\gamma}$ | $A_{\text{abs}}$ | $T_{\gamma\phi}$ (실제) | 2모드 ODE 차 ($19 L_{\text{coh}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **진공** | $1.00000$ | $0$ | $1.0000$ | $1.0000$ | $16.22\text{ m}$ | $\infty$ | $2.28\times 10^{-17}$ | $0.50000$ | $0$ | **$0.50000$** | $7.13\times 10^{-14}$ |
| **건조 공기** | $1.00027$ | $8.36\times 10^{-13}$ | $0.99973$ | $0.99972$ | $1.140\text{ mm}$ | $59.0\text{ km}$ | $7.21\times 10^{-8}$ | $0.99986$ | $1.37\times 10^{-4}$ | **$4.203\times 10^{-10}$** | $1.79\times 10^{-21}$ |
| **액체 물** | $1.33703$ | $1.38\times 10^{-8}$ | $0.7479$ | $0.7342$ | $0.920\,\mu\text{m}$ | $3.57\text{ m}$ | $0.02237$ | $0.09912$ | $0.87851$ | **$4.646\times 10^{-16}$** | $8.59\times 10^{-28}$ |
| **용융 석영** | $1.45740$ | $1.48\times 10^{-11}$ | $0.6862$ | $0.6773$ | $0.678\,\mu\text{m}$ | $3.33\text{ km}$ | $0.00299$ | $0.99441$ | $0.00260$ | **$2.570\times 10^{-16}$** | $4.29\times 10^{-28}$ |
| **구리 ($\text{Cu}$)** | $0.36087$ | $3.4206$ | $2.7711$ | $0.7240$ | $0.485\,\mu\text{m}$ | $14.4\text{ nm}$ | $0.89349$ | $5.0\times 10^{-36}$ | $0.10651$ | **$2.226\times 10^{-18}$** | *(브릴루앙·ODE 무효)* |
| **은 ($\text{Ag}$)** | $0.14192$ | $3.7115$ | $7.0462$ | $17.177$ | $0.361\,\mu\text{m}$ | $13.3\text{ nm}$ | $0.96235$ | $2.8\times 10^{-36}$ | $0.03765$ | **$1.670\times 10^{-18}$** | *(브릴루앙·ODE 무효)* |
| **공명 플라스마** | $1.00000$ | $6.25\times 10^{-20}$ | $1.0000$ | $1.0000$ | $16.22\text{ m}$ | $7.89\times 10^{11}\text{ m}$ | $2.28\times 10^{-17}$ | $0.50000$ | $8.4\times 10^{-12}$ | **$0.50000$** | $7.14\times 10^{-14}$ |

*(비고: 위 모든 사례에서 $R_{\gamma\gamma} + R_{\gamma\phi} + T_{\gamma\gamma} + T_{\gamma\phi} + A_{\text{abs}} = 1$이 $10^{-15}$ 이내로 성립하며, 공기·물·석영·플라스마의 $v_E/c$는 $v_g/c$와 $10^{-6}$ 이내로 일치한다.)*

![Six-medium dispersion, B0 scaling, and flux partition](../../results/figures/task2/fig1_six_media_dispersion_and_conversion.png)

### 3.3 도체 내 진공 공식의 파탄과 플라스마 공명 조건 [수치 검증]

- **도체($\text{Cu}, \text{Ag}$)의 이중 차단 메커니즘**: 구리에 $2.0\text{ eV}$ 빛을 입사하면 $89.35\%$가 경계면에서 즉시 반사되고, 진입한 $10.65\%$도 $14.4\text{ nm}$ 깊이 안에서 줄 가열($Q_{\text{abs}}$)로 소멸한다. 또한 $|\tilde{n}^2 - 1| \approx 12.6$의 거대한 복소 임피던스 불일치 때문에 유효 혼합각이 $\sim g B_0 / (\omega |\tilde{n}^2 - 1|) \sim 10^{-9}$로 줄어들어, $100\text{ nm}$ 박막이나 $8.11\text{ m}$ 벌크 모두 전환율이 $T_{\gamma\phi} \approx 2.23 \times 10^{-18}$에 묶인다(정합 포트 내부 벌크 기준에서도 $2.09 \times 10^{-17}$).
- **자기장 세기($B_0 \in [50\,\mu\text{T}, 100\text{ T}]$) 의존성**: 불일치가 지배하는 공기·물·석영·구리에서는 $T_{\gamma\phi} \propto B_0^2$의 2차 스케일링이 $100\text{ T}$까지 그대로 유지된다(예: $100\text{ T}$에서도 공기 $4.28\times 10^{-8}$, 구리 $2.23\times 10^{-16}$). 반면 진공과 공명 플라스마에서는 $B_0 \approx 6.5\text{ mT}$ 이상에서 $g B_0 > m_\phi^2/(2\omega)$가 되어 최대 전환 포락선이 $P_{\max} \to 1$에 도달한다.
- **플라스마 공명 조건 ($\omega_p \approx m_\phi$)**: $\tilde{\varepsilon}_r \approx 1 - \omega_p^2/\omega^2$이므로 $\omega_p = m_\phi = 10^{-5}\text{ eV}$ ($n_e = 7.252 \times 10^{10}\text{ cm}^{-3}$)일 때 $\omega$에 무관하게 $k_\gamma \approx k_\phi$의 광대역 공명이 형성된다. 전자 밀도가 $n_e \gtrsim 10^{14}\text{ cm}^{-3}$ ($\omega_p \gtrsim 3.7 \times 10^{-4}\text{ eV}$)를 넘어가면 $\omega_p^2/(2\omega)$가 $g B_0$를 압도해 전환율이 급락한다.

---

## 4. 경계면, 투과성, 다층·불균일 매질 및 도파관 거동

![Plasma resonance, QPM, and inhomogeneous plasma ramp](../../results/figures/task2/fig2_plasma_resonance_and_qpm.png)
![Oblique interfaces, TIR, boundary stress, and penetration](../../results/figures/task2/fig3_oblique_interfaces_and_penetration.png)

### 4.1 경사 입사 스넬 굴절, 전반사(TIR) 및 경계면 운동량 교환 [수치 검증]

- **스넬 굴절 분리**: 진공 $\to$ 용융 석영($n = 1.4574$) 경계면에 $\theta_1 = 60^\circ$로 입사할 때, 광자는 $\theta_{2,\gamma} = 36.46^\circ$로 꺾이는 반면 $\phi$는 $\theta_{2,\phi} = 60.00^\circ$로 직진한다.
- **TE vs TM 편광 투영**: 면외 자기장 $\mathbf{B}_0 = B_0\hat{y}$에 결합하는 TE 편광은 입사각과 무관하게 $\mathbf{E}\parallel\mathbf{B}_0$를 유지하지만, 면내 자기장 $\mathbf{B}_0 = B_0\hat{x}$에 결합하는 TM 편광은 $\mathbf{E}\cdot\mathbf{B}_0 = E_x B_0$에 의해 유효 결합이 $\cos\theta_\gamma$로 감소하고 브루스터 각($\sim 55.5^\circ$, 진공$\to$석영)에서 광자 반사가 0이 된다.
- **전반사 및 경계면 응력 도약**: 석영 $\to$ 진공 경계면에서는 임계각 $\theta_c = \arcsin(1/1.4574) = 43.32^\circ$ 이상에서 광자가 $100\%$ 전반사($R_{\gamma\gamma}=1$)된다. TE 편광에서는 $\mu_r=1, E_z=0$이므로 경계면 속박 전하/전류 표면력이 $0$인 반면, TM 편광에서는 불연속인 $E_z$에 의해 속박 표면전하 $\sigma_b = \Delta E_z$가 유도되어 임계각 부근에서 입사 운동량 유속의 $2.6$배에 달하는 수직 경계면 응력 도약($\Delta T_{zz}$)과 접선 반사/굴절 운동량 균형($< 10^{-15}$ 잔차)이 발생한다.

### 4.2 불투명 물질 투과성 및 일반 물질 도파관의 한계 [수치 검증]

| 차폐 시나리오 ($2.0\text{ eV}$) | $B_0$ [T] | 광자 투과율 $T_{\gamma\gamma}$ | 마법장 투과율 $T_{\phi\phi}$ | $\phi$ 손실률 ($1 - T_{\phi\phi}$) | $\phi \to \gamma$ 전환 $T_{\phi\gamma}$ |
|---|---:|---:|---:|---:|---:|
| 구리 $1\,\mu\text{m}$ | $0$ | $7.93 \times 10^{-31}$ | **$1.0000000000000000$** | $0$ | $0$ |
| 구리 $1\text{ mm}$ | $50\,\mu\text{T}$ | $3.10 \times 10^{-57}$ | **$1.0000000000000000$** | $0$ | $5.57 \times 10^{-29}$ |
| 구리 $1\text{ mm}$ | $10$ | $4.96 \times 10^{-36}$ | **$0.9999999999999440$** | $5.60 \times 10^{-14}$ | $2.23 \times 10^{-18}$ |
| 구리 $1\text{ m}$ | $10$ | $4.96 \times 10^{-36}$ | **$0.9999999999442906$** | $5.57 \times 10^{-11}$ | $2.23 \times 10^{-18}$ |
| 액체 물 $100\text{ m}$ | $10$ | $6.82 \times 10^{-13}$ | **$0.9999999999999768$** | $2.32 \times 10^{-14}$ | $5.89 \times 10^{-16}$ |

따라서 구리 벽($100\text{ nm}$, $\theta \sim 30^\circ$) 도파관은 광자를 $R_{\gamma\gamma} = 90.66\%$ 반사하며 가두지만, $\phi$에 대해서는 반사율이 $R_{\phi\phi} = 5.73 \times 10^{-35}$에 불과해 **일반 물질 거울·도파관으로는 마법장을 직접 포획·유도할 수 없다.**

### 4.3 주기적 준위상정합(QPM) 및 불균일 플라스마 공명 통과 [수치 검증]

- **주기적 QPM**: 각 층 두께를 $L_{\text{coh}}$에 맞추어 자기장 극성을 $+B_0, -B_0$로 교대 배치하면 위상 반전이 보강 간섭을 일으켜 $T_{\gamma\phi} \propto N^2$로 성장한다. $40$주기($80$층) 적층 시 $B_0 = 10\text{ T}$에서 공기는 $9.12\text{ cm}$ 구간에 $T_{\gamma\phi} = 3.160 \times 10^{-5}$ (균일 자기장 대비 **$4.29 \times 10^{16}$배** 증폭), 용융 석영은 $54.2\,\mu\text{m}$ 구간에 $T_{\gamma\phi} = 7.669 \times 10^{-12}$ (**$3.87 \times 10^{20}$배** 증폭)을 달성했다.
- **불균일 플라스마 구배**: $L = 20\text{ m}$ 구간에서 $\omega_p(z)$가 $0.2\text{ meV} \to 1.5\text{ meV}$로 선형 증가하며 유효 질량 공명($m_{\phi,\text{eff}} = 10^{-3}\text{ eV}$)을 가로지를 때, $B_0 = 15\text{ T}$에서 4성분 S-행렬(100층 vs 200층 이산화 차이 $5.93 \times 10^{-8}$)은 $P = 0.560264241$, 2모드 비균일 ODE는 $P = 0.560264244$로 상대 오차 $5.21 \times 10^{-9}$까지 일치했으며, 무한 구간 점근식인 Landau–Zener 공식($P_{\text{LZ}} = 0.6123$)이 유한 경계 구간과 $8.5\%$ 내로 잘 대응함을 확인했다.

---

## 5. 독립 마나 배경($\Delta m_{\phi,\text{eff}}^2$) 효과

과제 1의 매개변수와 무관하게 마나 포탈이 유도하는 유효 질량 제곱 변화량 $\Delta m_{\phi,\text{eff}}^2 \in [-10^{-9}, +1.0]\text{ eV}^2$를 독립 자유 매개변수로 취급해 분석했다.

![Independent mana background effects](../../results/figures/task2/fig4_mana_background_effects.png)

### 5.1 분산 변화, 전파 차단 및 타키온 문턱 [해석적 증명 + 수치 검증]

1. **진공 전환 억제 및 정밀 기준점 정정**: $10\text{ T}, \omega = 2.0\text{ eV}$에서 전환율이 $90\%$로 떨어지는 정확한 해석적 임계값은 $m_{\text{eff},90\%}^2 = \frac{2\omega g B_0}{3} = 5.097278 \times 10^{-8}\text{ eV}^2$ ($\Delta m_{\phi,90\%}^2 = 5.087278 \times 10^{-8}\text{ eV}^2$)이다(`SPEC.md` 72행 지적과 정확히 일치). $\Delta m_\phi^2$가 $10^{-6}, 10^{-3}, 1.0\text{ eV}^2$로 커질수록 최대 전환율 포락선 $P_{\max}$는 각각 $2.28\times 10^{-2}$ ($L_{\text{ref}}$ 통과율 $1.79\times 10^{-2}$), $2.34\times 10^{-8}$, $2.34\times 10^{-14}$로 억제된다.
2. **차단 및 감쇠 영역 ($\omega < m_{\phi,\text{eff}}$)**: $\Delta m_\phi^2 > \omega^2 - m_\phi^2$ ($2.0\text{ eV}$ 빛 기준 $4.0\text{ eV}^2$, $1\text{ meV}$ 테라헤르츠파 기준 $10^{-6}\text{ eV}^2$)인 고밀도 마나 내부에서는 $k_\phi = i\sqrt{m_{\phi,\text{eff}}^2 - \omega^2}$가 순수 허수가 되어 $\phi$가 전파하지 못하고 소멸장(evanescent wave)으로 지수 감쇠한다.
3. **타키온 불안정 문턱 ($\Delta m_\phi^2 \le -m_\phi^2$)**: 음의 포탈 결합에서 $\Delta m_\phi^2 \le -10^{-10}\text{ eV}^2$가 되면 $m_{\phi,\text{eff}}^2 < 0$이 되어 장파장 영역 $0 \le k < \sqrt{|m_{\phi,\text{eff}}^2|}$에서 시간적 지수 성장률 $\Gamma_{\max} = \sqrt{-m_{\phi,\text{eff}}^2}$를 갖는 타키온 불안정이 발생한다(고정 실수 주파수 $\omega > 0$ 산란만 보면 $k_\phi > \omega$인 실수 파수로 보이지만, 초기치 시간 진동에서는 불안정하다).

### 5.2 마나 밀도 계면 포획(마나 도파관) 및 플라스마–마나 공명 복원 [수치 검증]

- **마나 장벽 반사·터널링 및 구속 도파관**: 일반 물질과 달리 **마나 밀도 차이는 $\phi$에 대한 직접적인 굴절률/퍼텐셜 장벽을 만든다.** $\omega = 1.0\text{ meV}$에서 $\Delta m_\phi^2 = 2\times 10^{-6}\text{ eV}^2$인 마나 벽(감쇠 깊이 $\delta_{\text{evan}} = 0.1973\text{ mm}$)은 두께 $5\delta_{\text{evan}}$ ($0.987\text{ mm}$)에서 $R_{\phi\phi} = 99.982\%$를 반사한다. 이 마나 벽으로 $2\text{ mm}$ 진공(또는 저밀도 마나) 코어를 감싼 대칭 평판 도파관은 정확히 **3개의 이산 구속 도파관 모드**(짝수 $m=0$: $n_{\text{eff},\phi} = 0.9623$, 홀수 $m=1$: $0.8401$, 짝수 $m=2$: $0.5869$)를 지니며, 이중 장벽 공진기 수직 투과에서는 파브리–페로 공명 투과 피크 $T_{\phi\phi} = 0.9612$ (비공명 바닥 $0.00107$)이 확인되었다.
- **플라스마–마나 경쟁에 의한 공명 복원**: 고밀도 플라스마($\omega_p = 10^{-3}\text{ eV} \gg m_\phi$)에서는 마나가 없을 때($\Delta m_\phi^2 = 0$) 위상 불일치로 전환율이 $P = 0.01793$까지 떨어지지만, 양의 마나 질량 이동이 $\omega_p^2 = m_\phi^2 + \Delta m_\phi^2$ ($\Delta m_\phi^2 = 9.999 \times 10^{-7}\text{ eV}^2$)에 도달하면 **진공과 동일한 $P = 0.50000$ ($27.89$배 증폭)**으로 공명이 완전히 복원된다.

---

## 6. 한계, 적용 범위 및 후속 연구 과제

1. **근사의 적용 범위**: 본 보고서의 S-행렬 및 분산 해석은 (i) 선형 약진폭 영역($g\phi \ll 1$), (ii) 평면파 조화 정상상태(시간펄스 분산·쳐핑 및 타키온 비선형 포화 동역학 제외), (iii) 등방 거시 유전율(강자화 플라스마의 Faraday 회전/이방성 텐서 $\tilde{\varepsilon}_{ij}(\omega, \mathbf{B}_0)$ 제외) 범위에서 엄밀히 성립한다.
2. **현재 모형 내 미결정/후속 연구 항목**:
   - $\mathbf{k}\not\perp\mathbf{B}_0$와 $\omega \sim \omega_{ce}$ 사이클로트론 공명이 겹치는 강자화 이방성 플라스마에서의 $6\times 6$ Berreman + $\phi$ 8성분 결합 산란.
   - $\Delta m_\phi^2 < -m_\phi^2$ 타키온 영역 및 펄스 전파에서의 비선형 시간영역 PDE 포화 계산.
   - 나노미터급 얇은 금속 계면에서의 비국소 전자기 응답(spatial dispersion) 보정.

---

## 7. 재현 방법 및 산출물 목록

다음 명령을 저장소 루트(`C:\Users\myoun\code\thaumion`)에서 실행하면 모든 원자료와 시각화가 동일하게 재생성된다.

```powershell
C:/Users/myoun/.codex/tmp/thaumion-matter-venv/Scripts/python.exe experiments/task2/run_task2.py
```

- **구현 코드**: `experiments/task2/__init__.py`, `experiments/task2/media_properties.py`, `experiments/task2/coupled_medium_solver.py`, `experiments/task2/boundaries_and_mana.py`, `experiments/task2/run_task2.py`
- **원자료**: `results/task2/summary.json`, `results/task2/environment.txt`, `results/task2/six_media_comparison.csv`, `results/task2/b_field_scaling.csv`, `results/task2/frequency_dispersion.csv`, `results/task2/plasma_density_resonance.csv`, `results/task2/oblique_refraction.csv`, `results/task2/phi_penetration.csv`, `results/task2/qpm_multilayer.csv`, `results/task2/inhomogeneous_plasma.csv`, `results/task2/mana_dispersion.csv`, `results/task2/mana_barrier_trapping.csv`, `results/task2/plasma_vs_mana.csv`
- **시각화 (영문 전용 레이블, matplotlib 글리프 경고 0건 검증)**:
  - `results/figures/task2/fig1_six_media_dispersion_and_conversion.png`
  - `results/figures/task2/fig2_plasma_resonance_and_qpm.png`
  - `results/figures/task2/fig3_oblique_interfaces_and_penetration.png`
  - `results/figures/task2/fig4_mana_background_effects.png`
