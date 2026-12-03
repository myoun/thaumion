# 모델 A의 미시적 장론과 거시적 유효 물리학 연결

2026-12-03. 잠정 채택한 **모델 A**의 상대론적 미시 라그랑지안과 기존 수치 실험(`mana-model-selection.md`)의 거시적 유효 모형($u_{\text{int}} = -a n^2 + b n^3$) 사이의 정확한 정량 관계를 유도하고, 고밀도 6차 반발 항이 물리적으로 성립하는 매개변수 영역을 검증했다.

---

## 핵심 요약 및 기존 근사와의 불일치 보고

모델 A의 미시적 장론은 일관된 **저에너지 유효장론(EFT)**으로서 넓은 매개변수 영역에서 성립한다. 다만 미시-거시 연결을 엄밀히 수행한 결과, 앞선 단순 치환 근사에서 주의해야 할 **두 가지 정량적 차이(기존 근사 수정 사항)**를 발견했다.

1. **상대론적 3체 보정(Born subtraction) 누락 수정**: 앞선 연구에서 단순히 $|\psi|^2 = n/(2M)$을 대입해 얻은 $b_{\text{naive}} = \frac{c_6}{24 M^3}$는 4차 상호작용의 2차 상대론적 3체 산란 보정($-\frac{\lambda_4^2}{32 M^5}$)을 빠뜨린다. 정확한 $O(n^3)$ 계수는
   $$b_{\text{eff}} = \frac{c_6}{24 M^3} - \frac{\lambda_4^2}{32 M^5} = \frac{c_6}{24 M^3}\left(1 - \frac{3}{4\xi}\right), \qquad \xi \equiv \frac{c_6 M^2}{\lambda_4^2}$$
   이다. 특히 $\xi < 3/4$에서는 $b_{\text{eff}} < 0$으로 바뀌지만, 실제 포화는 전체 상대론적 상태방정식이 담당하므로 $\xi > 3/16$이면 포화 자체가 깨지지는 않는다.
2. **2-$\phi$ 교환 퍼텐셜의 자외 발산과 중복 계산 금지**: 실험 001의 $V_{2\phi}(r) \propto -1/r^3$ 식을 $r \to 0$까지 적분하면 로그 발산하므로, 이를 트리 수준 $\lambda_4$에 그냥 더하면 안 된다. 발산부는 재규격화 상쇄항을 통해 물리적 결합 상수 $\lambda_{4,\text{phys}} = \lambda_4(\mu) + \frac{\kappa^2}{32\pi^2}\ln(\mu^2/m_\phi^2)$ 안으로 흡수되고, 유한한 거리 의존성만 비국소 보정으로 남는다.

---

## 연구 1. 미시적 결합과 거시적 유효 상호작용의 정량적 연결

### 1-1. 미시적 라그랑지안과 정확한 상대론적 상태방정식
모델 A의 마나 부문 라그랑지안은 다음과 같다($c_6 \equiv \lambda_6 / \Lambda^2 > 0$, $\rho \equiv |\psi|^2$).

```text
L_mana = |d_mu psi|^2 - M^2 |psi|^2 + (lambda_4 / 2) |psi|^4 - (c_6 / 3) |psi|^6 - (kappa / 2) phi^2 |psi|^2
```

균일 응축 상태 $\psi = \sqrt{\rho} e^{-i \mu_{\text{rel}} t}$ ($\phi=0$)의 정확한 상대론적 퍼텐셜과 보존 입자수 밀도 $n$, 에너지 밀도 $u_{\text{rel}}$, 압력 $P$는 다음과 같다.

```text
V_rel(rho) = M^2 rho - (lambda_4 / 2) rho^2 + (c_6 / 3) rho^3
mu_rel^2   = dV_rel / drho = M^2 - lambda_4 rho + c_6 rho^2
n          = 2 mu_rel rho
u_rel      = mu_rel^2 rho + V_rel(rho)
P          = mu_rel^2 rho - V_rel(rho) = -(lambda_4 / 2) rho^2 + (2 c_6 / 3) rho^3
```

정지질량 에너지 $M n$을 뺀 비상대론적 초과 에너지 밀도 $u_{\text{NR}}(n) = u_{\text{rel}} - M n$을 저밀도에서 전개하고 Richardson 외삽($\rho = 2\times 10^{-4}, 10^{-4}$)으로 수치 검증한 결과, 해석식과 상대오차 **`1.45e-10`**으로 일치했다($M=1, \lambda_4=10^{-2}, c_6=10^{-2} \implies \xi=100$ 기준 $b_{\text{naive}} = 4.1667\times 10^{-4}$, $b_{\text{eff}} = 4.1354\times 10^{-4}$).

### 1-2. 미시적–거시적 매개변수 대응표

| 거시/물리량 | 정확한 미시적 관계식 | 비상대론적 근사 ($\xi \gg 1$) | 비고 |
|---|---|---|---|
| **거시 인력 계수 $a$** | $a_{\text{phys}} = \frac{\lambda_{4,\text{phys}}}{8 M^2}$ | 동일 | 2-$\phi$ 재규격화 포함 |
| **거시 반발 계수 $b_{\text{eff}}$** | $\frac{c_6}{24 M^3} - \frac{\lambda_{4,\text{phys}}^2}{32 M^5}$ | $\frac{c_6}{24 M^3}$ | $\xi \ge 10$에서 차이 $<7.5\%$ |
| **$s$-파 산란 길이 $a_s$** | $-\frac{\lambda_{4,\text{phys}}}{16\pi M} < 0$ | 동일 | 인력적(음의 산란 길이) |
| **포화 장 제곱 $\rho_{\text{sat}}$** | $\frac{3 \lambda_{4,\text{phys}}}{4 c_6}$ | 동일 | $P(\rho_{\text{sat}}) = 0$ 정확한 해 |
| **포화 입자 밀도 $n_{\text{sat}}$** | $\frac{3 \lambda_{4,\text{phys}} M}{2 c_6}\sqrt{1 - \frac{3}{16\xi}}$ | $\frac{3 \lambda_{4,\text{phys}} M}{2 c_6}$ | $\xi=10$일 때 차이 $0.94\%$ |
| **입자당 결합 에너지 $|e_{\text{bind}}|/M$** | $1 - \sqrt{1 - \frac{3}{16\xi}}$ | $\frac{3}{32\xi}$ | $\xi=10$일 때 차이 $0.47\%$ |

### 1-3. 직접 결합 $\lambda_4$와 2-$\phi$ 교환의 분리 및 접촉 근사 유효 범위
마나 두 입자의 $2\to 2$ 탄성 산란 진폭은 $\mu$ 스케일의 직접 결합 $\lambda_4(\mu)$와 마법장 $\phi$ 두 개를 교환하는 1-루프 $t/u$ 채널 합으로 주어진다. 재규격화 후 운동량 전달 $q$에 대한 산란 진폭은 다음과 같다.

```text
M_rel(q) = 2 * lambda_4,phys + (kappa^2 / (16 pi^2)) * B_diff(q / m_phi)   (t+u 합)
lambda_4,phys = lambda_4(mu) + (kappa^2 / (32 pi^2)) * ln(mu^2 / m_phi^2)
B_diff(x) = 2 - 2*sqrt(1 + 4/x^2)*arcsinh(x/2)  (x -> 0 일 때 -x^2 / 6)
```

실험 001의 좌표공간 퍼텐셜 $V_{2\phi}(r)$에서 $r=0$ 특이점을 뺀 3차원 푸리에 변환을 수치 적분으로 계산해 $B_{\text{diff}}(q/m_\phi)$와 비교한 결과, $q/m_\phi \in [0.1, 5.0]$에서 최대 상대오차 **`1.02e-13`**으로 일치했다.

따라서 접촉 상호작용 $u_{\text{int}} = -a n^2 + b n^3$이 성립하는 **공간적·에너지적 유효 범위**는 다음과 같다.
- **에너지 조건**: 2-$\phi$ 루프 기여가 무시할 만큼 작지 않다면($\kappa^2 / (32\pi^2 \lambda_{4,\text{phys}}) \sim O(1)$), 운동량 전달과 충돌 에너지는 $\phi$ 쌍생성 문턱 아래($q \ll 2 m_\phi = 2 \times 10^{-5}\text{ eV}$, 즉 $E_{\text{cm}} \ll 2 m_\phi$)여야 한다. 반대로 $\lambda_{4,\text{phys}}$가 주로 직접 결합(또는 무거운 매개 입자)에서 오고 $\kappa^2 \ll 32\pi^2 \lambda_{4,\text{phys}}$이면, 접촉 근사는 $\Lambda$ 또는 $M_S$ 척도까지 훨씬 넓은 에너지에서 유지된다.
- **공간 조건**: 비국소 2-$\phi$ 꼬리에 의한 접촉 근사 상대 오차는 거리 $R$에서 $\delta_{\text{contact}}(R) = \frac{\kappa^2}{32\pi^2 \lambda_{4,\text{phys}}}|B_{\text{diff}}(1/(m_\phi R))|$이다.

| 결합 비율 $\kappa^2 / \lambda_{4,\text{phys}}$ | $R = 1\text{ cm}$ 오차 | $R = 2\text{ cm}$ 오차 | $R = 10\text{ cm}$ 오차 |
|---:|---:|---:|---:|
| $0.1$ | $0.015\%$ | $0.0047\%$ | $0.00020\%$ |
| $1.0$ | $0.153\%$ | $0.0470\%$ | $0.00205\%$ |
| $10.0$ | $1.529\%$ | $0.4697\%$ | $0.02047\%$ |

즉 $\lambda_{2\phi} = 0.987\text{ cm}$보다 큰 거시 스케일($R \gtrsim 2\text{ cm}$)에서는 $\kappa^2/\lambda_{4,\text{phys}} \le 10$까지도 접촉 근사 오차가 $0.5\%$ 미만이다.

### 1-4. 포화 핵 내부 양자 보정 안정성
앞선 모델 D 감사에서 확인했듯 균일 인력 배경은 순허수 LHY 보정을 갖지만, **모델 A의 포화 액적 핵 내부($n = n_{\text{sat}}$)**에서는 $u''(n_{\text{sat}}) = +a_{\text{tree}} > 0$이므로 유효 음속이 **실수**이고 LHY 보정도 **실수·미소**하다. 핵 내부 유효 묽음도는 $n_{\text{sat}} a_{\text{core}}^3 = \frac{3\lambda_4^2}{65536\pi^3 \xi}$이며, 1-루프 양자 에너지 보정 비율 $\delta_{\text{LHY}}^{\text{core}}$는 $\lambda_4 = 0.01, \xi = 100$에서 `5.85e-6`, 심지어 $\lambda_4 = 1.0, \xi = 10$에서도 `1.85e-3`($0.18\%$)에 불과하다.

---

## 연구 2. 고밀도 반발 항($|\psi|^6$)의 물리적 타당성

### 2-1. 전역 진공 안정성과 해밀토니안 하한 ($\xi$ 위상 분류)
$V_{\text{rel}}(\rho) = M^2\rho - \frac{\lambda_4}{2}\rho^2 + \frac{c_6}{3}\rho^3$의 대역적 안정성은 무차원 매개변수 $\xi = \frac{c_6 M^2}{\lambda_4^2}$에 의해 엄밀히 세 위상으로 갈린다.

1. **$\xi < 3/16$ (거짓 진공 — 배제)**: $\rho > 0$에 $V_{\text{rel}}(\rho) < 0$인 진공이 생겨 $\psi=0$ 진공이 터널링으로 붕괴한다($\xi=0.12$에서 $\min V_{\text{rel}} = -18.95 < 0$).
2. **$3/16 \le \xi < 1/4$ (전역 안정 + 고밀도 준안정 극소)**: 모든 $\rho \ge 0$에서 $V_{\text{rel}}(\rho) \ge 0$이며 해밀토니안에 하한이 존재한다. 단 $V'_{\text{rel}}$이 음수가 되는 구간이 있어 두 번째 극소점이 존재한다($\xi=0.21$ 확인).
3. **$\xi > 1/4$ (단조 증가 전역 안정)**: $V_{\text{rel}}'(\rho) > 0$이 전역에서 성립하며 $\psi=0$이 유일한 진공이다($\xi = 0.5, 2.0, 100.0$ 모두 확인). **모든 안정 상태가 $U(1)$ 전하를 띤 비위상 솔리톤(Q-볼/마나 액적)으로만 존재할 수 있는 안전 조건**이다.

### 2-2. 인과율($0 < c_s^2 < 1$)과 섭동적 유니터리티
포화 밀도 $\rho \ge \rho_{\text{sat}}$ 이상에서 마나 매질의 정확한 상대론적 음속 제곱은 다음과 같다.

```text
c_s^2(rho) = (rho * V''(rho)) / (2 * V'(rho) + rho * V''(rho))
```

압력-에너지 밀도 유한차분($dP/du$)으로 독립 검증한 결과 해석식과 `1.34e-9` 이내로 일치했다.
- $\xi > 3/16$이면 $\rho \ge \rho_{\text{sat}}$ 전체 구간에서 $0 < c_s^2 < 1$이 보장된다.
- 포화 밀도에서 $c_s^2(\rho_{\text{sat}}) = \frac{3}{16\xi}$($\xi=100$일 때 `0.001875`, $\xi=0.3$일 때 `0.625`)이며, 고밀도 극한 $\rho \to \infty$에서도 빛의 속도를 넘지 않고 **$c_s^2(\infty) = 1/2$**로 수렴한다($\rho = 100\rho_{\text{sat}}$에서 `0.497–0.502`).
- **섭동적 유니터리티와 EFT 차단**: $2\to 2$ 탄성 산란 유니터리티는 $\lambda_4 < 8\pi$(보수적으로 $< 4\pi$), $3\to 3$ 비재규격화 6차 항의 섭동 유니터리티는 $E_{\text{cm}} < 4\pi \Lambda / \sqrt{\lambda_6}$를 요구한다. 또한 EFT 전개 자체의 수렴성($\rho_{\text{sat}} / \Lambda^2 \le 0.1$)을 지키려면 **$\lambda_4 \le \frac{2}{15}\lambda_6$**여야 한다.

### 2-3. 양자 보정에 대한 안정성과 자연성(Naturalness)
고차 $|\psi|^6$ 항은 $3\to 1$-루프 다이어그램을 통해 $\lambda_4$에 로그 양자 보정 $\Delta\lambda_4^{(\text{log})} = \frac{3\lambda_6}{8\pi^2}\frac{M^2}{\Lambda^2}\ln(\Lambda^2/M^2)$을 유도한다(차원정규화 기준; 경질 차단 $\Lambda$를 쓰면 $O(\Lambda^2)$ 이차 발산이 추가되므로 자외 완결 이론의 대칭/역항이 필요). 미세조정 없이 $\Delta\lambda_4^{(\text{log})} \le \lambda_4$를 만족하려면 $\lambda_4$가 아래 하한 이상이어야 한다.

2차원 매개변수 평면($\lambda_4 \in [10^{-6}, 15]$, $\Lambda/M \in [1.5, 10^4]$, $\lambda_6 = 1$, 총 57,600개 격자점)을 분류한 결과는 다음과 같다.
- **유효 비상대론적 EFT ($\xi \ge 10$)**: 14,300점 ($24.8\%$)
- **유효 상대론적 Q-볼 EFT ($3/16 \le \xi < 10$)**: 5,743점 ($10.0\%$)
- **배제 영역**: 거짓 진공($\xi < 3/16$) 22,585점, 1-루프 복사 미세조정 13,046점, EFT 전개 붕괴($\rho_{\text{sat}}/\Lambda^2 > 0.1$) 1,206점, 비섭동($\lambda_4 > 4\pi$) 720점.

즉 모델 A는 좁은 예외점이 아니라 **약 35%의 넓은 2차원 매개변수 영역**에서 일관된 저에너지 EFT로 성립한다.

### 2-4. 재규격화 가능한 무거운 매개 입자 UV 완결 후보
6차 항의 자외 기원이 가능한지 확인하기 위해, 무거운 실수 스칼라 매개 입자 $S$(질량 $M_S \gg M$)를 도입한 4차원 재규격화 가능 퍼텐셜을 검토했다.

```text
V_UV(S, rho) = (M + g_S * S)^2 * rho + (1/2) * M_S^2 * S^2 + (lambda_4,rep / 2) * rho^2
```

이 퍼텐셜은 모든 $(S, \rho)$에서 제곱합으로 주어지므로 **거짓 진공이 원천적으로 불가능**하다($V_{\text{UV}} \ge 0$). 무거운 $S$를 적분 소거하면 저에너지에서 $\lambda_{4,\text{net}} = \frac{4 M^2 g_S^2}{M_S^2} - \lambda_{4,\text{rep}}$, $c_6 = \frac{12 M^2 g_S^4}{M_S^4}$를 유도하며, $M_S = 10M, g_S = 1.0, \lambda_{4,\text{rep}} = 0.036$ ($\xi = 75$) 예시에서 포화 밀도가 $\rho_{\text{sat,UV}} = 2.705$ vs $\rho_{\text{sat,EFT}} = 2.500$($7.6\%$ 차이)로 매끄럽게 연결되고 전역 인과율($\max c_s^2 = 0.274 < 1$)을 만족했다.

---

## 후속 연구 설계 조건 검증 및 물리 척도 제약식

모델 A의 유효 영역 내부 기준점($\lambda_4 = 10^{-2}, \lambda_6 = 1, \Lambda = 10M \implies \xi = 100$)을 실제 SI 단위로 환산해 다섯 가지 설계 조건을 검증했다.

| 마나 입자 질량 $M$ | 차단 척도 $\Lambda$ | 포화 질량 밀도 $\rho_{\text{sat}}$ [kg/m³] | 체적 결합 에너지 밀도 $u_{\text{bind}}$ [J/m³] | 10 T 90% EM 전환 허용 $\kappa_{\max}$ | GR 붕괴 상한 반지름 $R_{\text{GR}}$ [m] |
|---:|---:|---:|---:|---:|---:|
| $1.0\text{ eV}$ | $10\text{ eV}$ | $3.48 \times 10^{-16}$ | $2.93 \times 10^{-2}$ | $6.82 \times 10^{-8}$ | $3.04 \times 10^{20}$ |
| $10^{-3}\text{ eV}$ | $10^{-2}\text{ eV}$ | $3.48 \times 10^{-28}$ | $2.93 \times 10^{-14}$ | $6.82 \times 10^{-2}$ | $3.04 \times 10^{26}$ |
| $10^{-5}\text{ eV}$ | $10^{-4}\text{ eV}$ | $3.48 \times 10^{-36}$ | $2.93 \times 10^{-22}$ | $6.82 \times 10^{2}$ | $3.04 \times 10^{30}$ |

이 표에서 매우 중요한 **설계 조건상의 긴장과 해법**이 드러난다.

1. **질량당 에너지 저장 우위(매우 큼)**: 단위 질량당 결합 에너지 $|e_{\text{bind}}|/M \cdot c^2 \approx \frac{3}{32\xi} c^2$는 $\xi=100$일 때 **`8.43e13 J/kg`**로 리튬이온 배터리($10^6\text{ J/kg}$), 화학 연료($4.5\times 10^7\text{ J/kg}$)를 압도하며 핵분열($8\times 10^{13}\text{ J/kg}$)과 맞먹는다.
2. **부피당 에너지 밀도의 제약**: 그러나 포화 밀도는 $n_{\text{sat}} \propto \lambda_4 M \Lambda^2$에 비례하므로, $M \le 1\text{ eV}$와 $\Lambda = 10M$ 조합에서는 단위 부피당 에너지가 $0.03\text{ J/m}^3$ 이하로 극도로 묽은 구름이 된다. 만약 공학적 저장 장치 수준의 체적 밀도($u_{\text{bind}} \sim 10^7$–$10^{10}\text{ J/m}^3$)를 원한다면, 후속 척도 보정 연구에서 **$M \gtrsim 0.1$–$1\text{ keV}$** 또는 **더 큰 $\Lambda/M$ 비율**을 선택해야 한다(단, $\xi \ge 10$과 자연성 하한을 함께 만족시켜야 함).
3. **일반 물질·EM 전환 양립 제약**: 실험 009의 10 T 가시광선 90% 전환 조건을 지키려면 $\kappa \le \kappa_{\max} = \frac{2 M \Delta m_{\phi,90\%}^2}{n_{\text{sat}}}$($\Delta m_{\phi,90\%}^2 = 5.11 \times 10^{-8}\text{ eV}^2$)이어야 하며, 동시에 $\phi$-루프가 $c_6$를 교란하지 않으려면 $\frac{\kappa^3}{64\pi^2 m_\phi^2} \ll c_6$이 성립해야 한다($M = 1\text{ eV}$ 예시에서 $\Delta c_6^{(\phi)}/c_6 = 5.03 \times 10^{-13}$으로 완전히 안전).

### 후속 물리 척도 보정 연구용 핵심 제약식 요약
자유 매개변수는 **$(M, \lambda_{4,\text{phys}}, \Lambda/\sqrt{\lambda_6}, \kappa)$**의 4개이며, 일관된 비상대론적 모델 A 유효장론은 다음 5개 연립 부등식을 만족하는 영역이다.

1. **진공 안정·비상대론 조건**: $\xi = \frac{\lambda_6 M^2}{\lambda_{4,\text{phys}}^2 \Lambda^2} \ge 10$ (상대론적 Q-볼까지 허용하면 $\ge 3/16$)
2. **EFT 수렴·유니터리티**: $\lambda_{4,\text{phys}} \le \min\!\left(\frac{2}{15}\lambda_6,\, 4\pi\right)$
3. **1-루프 자연성 하한**: $\lambda_{4,\text{phys}} \ge \frac{3\lambda_6}{8\pi^2}\frac{M^2}{\Lambda^2}\ln\!\left(\frac{\Lambda^2}{M^2}\right)$
4. **접촉 근사·재규격화**: $R \gg \lambda_{2\phi} = 0.987\text{ cm}$ 및 $\frac{\kappa^2}{32\pi^2 \lambda_{4,\text{phys}}} \left|B_{\text{diff}}\!\left(\frac{1}{m_\phi R}\right)\right| \ll 1$
5. **기존 EM 전환·$c_6$ 안정성**: $\frac{\kappa n_{\text{sat}}}{2M} < 5.11 \times 10^{-8}\text{ eV}^2$, $\frac{\kappa^3}{64\pi^2 m_\phi^2} \ll \frac{\lambda_6}{\Lambda^2}$

---

## 남은 이론적 한계와 재현 정보

- **남은 한계**: (1) 경질 차단 기준으로 본 4차·2차 질량 보정(계층성 문제)은 무거운 스칼라 $S$ 같은 구체적 UV 완결 모형의 대칭으로 해결해야 함, (2) 높은 마나 질량($M \gtrsim 1\text{ keV}$) 영역에서는 $\psi\psi \to \phi\phi$의 비열적 우주론적 생성·동결(freeze-out)과 은하 헤일로 제약을 별도로 점검해야 함, (3) 3차원 동적 Q-볼·액적 충돌 및 전자기 파동과의 실시간 비선형 상호작용은 아직 미수행.
- **재현 명령 및 원자료**:
  ```powershell
  python experiments/model_a_sextic_viability.py --output /path/to/output
  ```
  원자료 및 그래프: `C:/Users/myoun/.codex/visualizations/2026/12/02/01a23795-e89e-7f61-8523-28f97a031272/model-a-eft-viability` (`results.json`, `environment.txt`, `eft_matching_and_range.png`, `sextic_phases_and_causality.png`, `eft_validity_map.png`).
