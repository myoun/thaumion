# 과제 7A 연구 보고서: 모델 A 마나·반마나 미시 매칭, 2→2 채널 및 혼합 EFT 검증

- 브랜치: feat/task7a-mixed-eft (작업 등급 B)
- 스크립트: experiments/task7a_mixed_eft_matching.py, 인수 테스트: tests/test_task7a_acceptance.py
- 산출물: results/task7a/summary.json, environment.txt, set_audit.csv, results/figures/task7a/*.png (3종)
- 기본 라그랑지안(변경 없음, 자연단위 $\hbar=c=1$, 계량 $(+,-,-,-)$):
  $$\mathcal L=|\partial_\mu\psi|^2-M^2|\psi|^2+\tfrac{\lambda_4}{2}|\psi|^4-\tfrac{c_6}{3}|\psi|^6-\tfrac{\kappa}{2}\phi^2|\psi|^2,\quad c_6=\lambda_6/\Lambda^2,\ \xi=c_6M^2/\lambda_4^2,\ m_\phi=10^{-5}\,\text{eV}.$$
- 매개변수: Set A–D는 results/task1/representative_sets.csv에서 읽기 전용으로 읽었고(task1 파일 무수정), Set E는 스크립트 내부에서 지시서의 값으로 로컬 정의했다. **Set E는 미채택 예비 비교 표본이며 출력 JSON에 status = "preliminary_unadopted"로 기록된다.** 파생값은 assert로 확인했다: $c_6=10^{-18}\,\text{eV}^{-2}$, $\xi=100$, $\rho_{sat}=7.5\times10^7\,\text{eV}^2$, $\rho_{sat}/\Lambda^2=1/12$, $\kappa\rho_{sat}=0.075\,\text{eV}^2$, $z=7.5\times10^{8}$.

## 0. 요약(검증된 사실과 부정적 결과)

1. **2→2 전 채널**: 5개 채널의 트리 진폭을 Wick 쌍 계수($p!\,q!\,r!$)로 유도했고 O(2) 성분 분해로 교차 검증했다. $\psi\psi\to\psi\psi$와 $\psi\bar\psi\to\psi\bar\psi$의 진폭은 모두 $|\mathcal M|=2\lambda_4$이며, $\psi\bar\psi$에서는 $s$·$t$ 채널이 각각 $\lambda_4$를 기여하고 $u$ 채널은 0이다. 상세평형 $\sigma_{\phi\phi\to\psi\bar\psi}/\sigma_{\psi\bar\psi\to\phi\phi}=2(s-4M^2)/(s-4m_\phi^2)$은 Set A–E 각각 400점 격자($s\in[4.01,100]M^2$)에서 **최대 상대오차 8.9e-16**(요구 $<10^{-12}$)로 성립한다.
2. **산란길이**: $a_{++}=-\lambda_4/(16\pi M)$, $a_{+-}=-\lambda_4/(8\pi M)$이 임계 단면적 $\sigma_{++}=8\pi a_{++}^2$, $\sigma_{+-}=4\pi a_{+-}^2$와 상대오차 $<10^{-10}$로 일치한다. **과제 5의 experiments/task5/finite_temperature.py 188행은 $a_s=\lambda_4/(32\pi M)$을 쓰며, 이는 올바른 $a_{++}$의 절반(단면적 1/4)이다.** 파일은 수정하지 않았고 수치·문서로만 기록한다(2절).
3. **O(n^3) 혼합 매칭**: 해석식 $b_{\rm eff}=b_0(1-3/4\xi)$, $b_{\rm mix}=b_0(9-45/8\xi)$는 맞다. 정확한 작용변수 구적법과 다중 고조파 균형법으로 Richardson 외삽한 계수가 $\xi=100,10$ 모두에서 **상대오차 $\le 5.7\times10^{-9}$**(요구 $<10^{-6}$)로 일치했고, 이차 계수 $a$도 $<3\times10^{-11}$로 일치한다. 유리수(분수) 산술의 Lie 정규형으로 $-\lambda_4^2/(32M^5)$와 $-15\lambda_4^2/(64M^5)$를 정확히 재유도했다.
4. **$n_\pm$ 정의**: $n_++n_-$는 Noether 전하가 아니라 두 원형 모드의 정준 작용변수(단열 불변량)이다. 이를 느린 매개변수 변화 시뮬레이션으로 검증했다(3.6절).
5. **부정적 결과 1**: 지시서가 암시하는 "$\xi<21/16$에서 $n_{\rm mix,sat}>n_{\rm crit}$"는 NR 3차 절단의 산물이다. 정확한 상대론적 에너지로는 $\xi=1$까지 $n_{\rm mix,sat}/n_{\rm cross}=0.901\sim0.910$으로 거의 일정하며 역전은 일어나지 않는다(3.7절).
6. **부정적 결과 2 (Set D)**: $\xi=0.5$에서 $b_{\rm eff}/b_0=-0.5$, $B/b_0=-0.125$, $c_{\rm mix}/b_0=-2.75$로 NR 전개의 세 계수가 모두 음수이다. NR에서는 포화가 없지만 정확한 상대론적 단일성분 포화는 존재한다($n_{sat}=23.7\,\text{eV}^3$, $e_{bind}/M=0.209$). Set D에는 NR 매칭식을 쓸 수 없다.
7. **4→2 및 CW**: 트리 교환 진폭은 접촉항에 대해 $-1/(4\xi)$ 및 $-3/(8\xi)$ 비율로 상쇄적으로 기여한다. $\phi$-루프 1-루프 CW의 포화 이동은 Set A–E 모두 $|\Delta\rho_{sat}/\rho_{sat}|\le1.6\times10^{-8}$로 사실상 무시할 수 있다(Set C, E 포함).

## 1. 기준 정의

균일 복소장 $\psi=(x+iy)/\sqrt2$는 $L=\tfrac12(\dot x^2+\dot y^2)-V(\rho)$, $\rho=|\psi|^2$, $V=M^2\rho-\tfrac{\lambda_4}{2}\rho^2+\tfrac{c_6}{3}\rho^3$인 2자유도 계이며 U(1) 대칭 때문에 적분가능하다. 극좌표 $(r,\theta)$에서 전하 $Q=|r^2\dot\theta|$는 보존되고 반경 작용
$$I_r=\frac1\pi\int_{r_1}^{r_2}p_r\,dr,\qquad p_r=\sqrt{2\big(E-V(r^2/2)-Q^2/2r^2\big)}$$
이 단열 불변량이다. 자유 극한($V=M^2\rho$)에서 $\psi=\alpha e^{-iMt}+\bar\beta e^{iMt}$이고 $n_+=2M|\alpha|^2$, $n_-=2M|\beta|^2$이며 $E=M(2I_r+|Q|)$이므로 다음과 같이 정의한다.
$$n_+-n_-=Q,\qquad n_++n_-=N=|Q|+\frac2\pi\int_{r_1}^{r_2}p_r\,dr=2I_r+|Q|,\qquad u(n_+,n_-)=E(N,Q).$$
$Q=0$이면 $r_1=0$이고 $N=I_x=\tfrac2\pi\int_0^{x_0}p\,dx$(실수 진동)이다. 또한 $\omega_+=\partial u/\partial n_+$, $\omega_-=\partial u/\partial n_-$이다. 이 정의는 정지 전하 $Q=n_+-n_-$만으로는 $n_++n_-$를 정할 수 없으며(같은 $Q$에서도 $I_r$가 다르다) 작용변수가 필요함을 뜻한다.

## 2. 항목 1 — 자유입자 2→2 채널

### 2.1 트리 진폭 (Wick 계수)
접촉항 $\mathcal L_{int}=-c\,\psi^p\bar\psi^q\phi^r$의 진폭은 $\mathcal M=-c\,p!\,q!\,r!$이다(입사 입자는 $\psi$가 소멸, 입사 반입자는 $\bar\psi$가 소멸, 출사 입자는 $\bar\psi$가, 출사 반입자는 $\psi$가 생성). $\lambda_4$항은 $c=-\lambda_4/2$, $(p,q)=(2,2)$이므로 $\mathcal M=+2\lambda_4$이고, $\kappa$항은 $c=\kappa/2$, $(1,1,2)$이므로 $|\mathcal M|=\kappa$이다.

| 채널 | $\|\mathcal M\|$ | 비고 |
|---|---|---|
| $\psi\psi\to\psi\psi$ | $2\lambda_4$ | 동일 보손, 최종 상태 대칭 인자 1/2 |
| $\psi\bar\psi\to\psi\bar\psi$ | $2\lambda_4$ | 구별 가능, $s$: $\lambda_4$ + $t$: $\lambda_4$ |
| $\phi\phi\to\psi\bar\psi$ | $\kappa$ | 초기 동일 입자, 최종 구별 가능 |
| $\psi\bar\psi\to\phi\phi$ | $\kappa$ | 최종 동일 $\phi$: 인자 1/2 |
| $\psi\phi\to\psi\phi$ | $\kappa$ | $\sigma=\kappa^2/(16\pi s)$ |

교차 검증: $\psi=(\chi_1+i\chi_2)/\sqrt2$로 쓰면 $\mathcal L_4=(\lambda_4/8)(\chi\cdot\chi)^2$이고 $\mathcal M_{ab,cd}=\lambda_4(\delta_{ab}\delta_{cd}+\delta_{ac}\delta_{bd}+\delta_{ad}\delta_{bc})$이다. 원편광 벡터 $e_\pm=(1,\mp i)/\sqrt2$로 수축하면 $\psi\psi\to\psi\psi$: $s=0$, $t=u=\lambda_4$(합 $2\lambda_4$); $\psi\bar\psi\to\psi\bar\psi$: $s=t=\lambda_4$, $u=0$(합 $2\lambda_4$)이다. 코드가 두 방식(Wick 계수, O(2) 수축)의 일치를 assert한다.

### 2.2 단면적과 상세평형
등방 진폭에서 $\sigma=S_f\,|\mathcal M|^2p_f/(16\pi s\,p_i)$ ($S_f=1/2$는 동일 최종 상태). 각적분은 Gauss–Legendre로 수치 수행했다. $p_\psi^2=s/4-M^2$, $p_\phi^2=s/4-m_\phi^2$이므로
$$\frac{\sigma_{\phi\phi\to\psi\bar\psi}}{\sigma_{\psi\bar\psi\to\phi\phi}}=\frac{1\cdot p_\psi/p_\phi}{\tfrac12\,p_\phi/p_\psi}=\frac{2(s-4M^2)}{s-4m_\phi^2}.$$
인자 2는 최종 상태의 동일 $\phi$ 쌍에 대한 위상공간 1/2에서 온다(초기 상태의 동일성은 플럭스에 영향이 없고 스핀 자유도는 모두 0이다). 수치 결과: Set A–E 각 400점에서 최대 상대오차 $8.9\times10^{-16}$.

### 2.3 산란길이 규격화와 과제 5 불일치
$k\to0$에서 $d\sigma/d\Omega=|\mathcal M|^2/(64\pi^2s)$, $s=4M^2$. 동일 보손은 $d\sigma/d\Omega=|f(\theta)+f(\pi-\theta)|^2=4a^2$이고 $\sigma_{++}=\tfrac12\cdot4\pi\cdot4a^2=8\pi a_{++}^2$이므로 $a_{++}=|\mathcal M|/(32\pi M)=\lambda_4/(16\pi M)$. 구별 가능 입자는 $\sigma_{+-}=4\pi a_{+-}^2$에서 $a_{+-}=|\mathcal M|/(16\pi M)=\lambda_4/(8\pi M)$이다. 수치 임계값: $\sigma_{++}=\lambda_4^2/(32\pi M^2)$, $\sigma_{+-}=\lambda_4^2/(16\pi M^2)$ (상대오차 $<10^{-10}$, 접촉 진폭에서 $\sigma\propto1/s$ 정확히 성립).

**과제 5 불일치**: experiments/task5/finite_temperature.py 188행의 $a_s=\lambda_4/(32\pi M)$는 $|\mathcal M|=\lambda_4$를 가정한 값으로, 올바른 $a_{++}=\lambda_4/(16\pi M)$의 **절반**이며 같은 파일 189행의 $\sigma=8\pi a_s^2$는 올바른 $\sigma_{++}$의 **1/4**이다(Set A–E 모두 비율 정확히 2, 4; summary.json의 item1.task5_mismatch). 결과적으로 task5의 증기 완화시간(vapor_relaxation_s)은 약 4배 길게 계산되었을 가능성이 높다(열적 보정항 $(ka)^2$는 무시 가능). task5 파일은 이 과제 규칙에 따라 수정하지 않았다.

## 3. 항목 2 — 혼합 계의 O(n^3) NR 매칭

### 3.1 해석적 유도
$\psi=\alpha e^{-iMt}+\bar\beta e^{iMt}$이면 $\rho=A+2s\cos(2Mt+\delta)$, $A=|\alpha|^2+|\beta|^2$, $s=|\alpha||\beta|$이다.

- 1차 섭동(4차항): $\langle\rho^2\rangle=A^2+2s^2=(n_+^2+n_-^2+4n_+n_-)/4M^2$이므로 $\delta u=-\tfrac{\lambda_4}{2}\langle\rho^2\rangle=-a(n_+^2+4n_+n_-+n_-^2)$, $a=\lambda_4/8M^2$.
- 1차 섭동(6차항): $\langle\rho^3\rangle=A^3+6As^2$이므로 $\delta u=\tfrac{c_6}{3}\langle\rho^3\rangle=b_0\,[n_+^3+n_-^3+9(n_+^2n_-+n_+n_-^2)]$, $b_0=c_6/24M^3$.
- 2차 섭동(4차항 두 번): 정준 변수 $a_\pm$ ($\psi=(a_++\bar a_-)/\sqrt{2M}$, $H_0=M(|a_+|^2+|a_-|^2)$)에서 Lie 생성함수 $\{H_0,W\}=-H_1^{nr}$을 풀어 $H_2=\tfrac12\langle\{H_1^{nr},W\}\rangle$를 구하면 (스크립트 assert_normal_form이 Fraction 산술로 정확히 계산)
  $$H_2=-\frac{\lambda_4^2}{M^5}\Big[\tfrac1{32}(n_+^3+n_-^3)+\tfrac{15}{64}(n_+^2n_-+n_+n_-^2)\Big].$$
  
합치면 $b_{\rm eff}=b_0(1-\tfrac{3}{4\xi})$ (단일성분: $-\lambda_4^2/32M^5=-\tfrac{3}{4\xi}b_0$), $b_{\rm mix}=9b_0-\tfrac{15\lambda_4^2}{64M^5}=b_0(9-\tfrac{45}{8\xi})$로 지시서의 해석식이 정확히 재현된다.

### 3.2 혼합 페널티, $n_{\rm crit}$, $n_{\rm mix,sat}$
$n_+=(n+m)/2$, $n_-=(n-m)/2$로 쓰면 $n_+^2+4n_+n_-+n_-^2=\tfrac32n^2-\tfrac12m^2$, $n_+^3+n_-^3=\tfrac14(n^3+3nm^2)$, $n_+^2n_-+n_+n_-^2=\tfrac14n(n^2-m^2)$이므로
$$u=-\tfrac32an^2+\tfrac14(b_{\rm eff}+b_{\rm mix})n^3+\Big[\tfrac a2-\tfrac32nB\Big]m^2,\qquad B\equiv b_0\Big(1-\tfrac{9}{16\xi}\Big).$$
(정의: $6B=b_{\rm mix}-3b_{\rm eff}=6b_0(1-9/16\xi)$, 즉 지시서의 혼합 페널티 계수.) 같은 총밀도에서 균일 혼합 대비 단일성분의 에너지 차는 $u_{\rm mix}-u_{\rm single}=-\tfrac12an^2+\tfrac32Bn^3$이며, 스핀 감수율 $\partial^2u/\partial m^2$의 부호 변화와 같은 밀도
$$n_{\rm crit}=\frac{a}{3B}$$
에서 0이 된다(이 차수에서 에너지 교차와 스핀노달이 일치). 단일성분 포화 $n_{\rm sat,NR}=a/(2b_{\rm eff})$, 균일 혼합의 포화(에너지/입자 최소) $n_{\rm mix,sat}=3a/[b_0(10-51/8\xi)]$이므로
$$\frac{n_{\rm crit}}{n_{\rm sat,NR}}=\frac23\,\frac{1-3/4\xi}{1-9/16\xi}\ \ (\to2/3),\qquad\frac{n_{\rm mix,sat}}{n_{\rm crit}}=\frac{9(1-9/16\xi)}{10-51/8\xi}\ \ (\to0.9).$$
NR 해석식은 $\xi=21/16$에서 후자가 1이 되고($\xi<21/16$이면 역전), 계수의 부호는 $\xi=3/4$($b_{\rm eff}$), $9/16$($B$), $51/80$($c_{\rm mix}$)에서 바뀐다(그림 1 오른쪽).

### 3.3 독립 수치 검증 방법
(a) **정확한 작용변수 구적법**: $N(E,Q)$를 240점 Gauss–Legendre로 적분하고 회전점은 brentq로 구한 뒤 $E(N,Q)$를 역산(단일성분은 닫힌 해 $n=2\mu\rho$). (b) **조화 균형법**: $\psi=\sum_kc_ke^{-i(\omega_a+kW)t}$, $W=\omega_a+\omega_b$ (전하 보존으로 격자가 1차원이 된다). 주 진폭 $c_0,c_{-1}$과 두 작용변수 $I_a=2\sum(k+1)\nu_kc_k^2$, $I_b=2\sum k\nu_kc_k^2$를 $n_\pm$에 고정하고 Newton으로 $c_k,\omega_a,W$를 푼다. $n_+=n_-$이면 $\omega_a=\omega_b$이고 $k\leftrightarrow-k-1$ 대칭의 실수 홀수 고조파($\pm1,\pm3,\pm5,\dots$)가 된다. (c) **시간 적분**: DOP853(rtol 1e-13)과 4차 Yoshida 심플렉틱 적분기로 HB 초기조건을 20주기 진행. (d) **Richardson 외삽**: $\Delta(n)/n^2$를 $n_k=n_0\,1.4^{-k}$ ($k=0..7$, 8점)에서 다항 외삽해 $-a_x$와 $K(x)=b_{\rm eff}[1-3x(1-x)]+b_{\rm mix}x(1-x)$ ($x=n_+/n$)를 읽는다. 부동소수점 상쇄는 $u-MN$를 직접 구해 $n^2$로 나눈 뒤 외삽하고 $n_0$를 결합 상수에 맞춰($\xi=100$: 0.1, $\xi=10$: 0.3) 선택해 피했다. 사용 매개변수: $M=1$, $\lambda_4=0.1$, $c_6=\xi\lambda_4^2$.

### 3.4 수치 결과 (상대오차 $|K_{\rm num}/K_{\rm exact}-1|$)

| $\xi$ | $n_+/n_-$ | 구적법 | 조화 균형법 |
|---|---|---|---|
| 100 | ∞ (정확한 EOS) | 4.6e-10 | — |
| 100 | 1 | 2.3e-9 | 1.6e-10 |
| 100 | 2 | 1.6e-9 | 7.0e-10 |
| 100 | 5 | 1.7e-9 | 8.2e-10 |
| 10 | ∞ (정확한 EOS) | 4.2e-9 | — |
| 10 | 1 | 5.7e-11 | 3.2e-9 |
| 10 | 2 | 4.0e-10 | 3.1e-9 |
| 10 | 5 | 1.3e-9 | 5.7e-9 |

$b_{\rm mix}=4K(1/2)-b_{\rm eff}$의 상대오차: $\xi=100$에서 2.6e-9(구적법)/1.8e-10(HB), $\xi=10$에서 6.4e-11/3.5e-9. 모든 값이 요구 기준 $10^{-6}$보다 3자릿수 이상 작고, 이차 계수 $a_x$의 오차도 $<3\times10^{-11}$이다.

추가 확인:
- HB 수렴($\xi=100$, $n=0.05$): 구적법 대비 $u-MN$ 상대오차 $K=1$: $2.6\times10^{-7}\sim7.6\times10^{-7}$ (고조파 $\pm1,\pm3$), $K=2$ 이상: $\sim10^{-12}$ (고조파 $\pm5$까지). $K\ge2$의 $10^{-12}$ 바닥은 절단이 아닌 부동소수점/구적 한계이다. 잔차 $<2\times10^{-17}$.
- 작용변수와 주파수: HB의 $I_a,I_b$는 설정한 $n_+,n_-$와 $10^{-13}$ 이내로 일치하며 Hamilton 관계 $\omega_a=\partial u/\partial n_+$, $\omega_b=\partial u/\partial n_-$는 최대 절대오차 $4\times10^{-10}$로 성립한다(유한차분 한계).
- 시간 적분(20주기): DOP853과 HB 해의 최대 상대편차 $8\times10^{-13}$(비대칭), $9\times10^{-13}$(동량); 에너지 드리프트 $5\times10^{-13}$; Yoshida-4 편차 $3\times10^{-8}$; HB 에너지와 궤적 에너지 상대차 $5\times10^{-14}$.

### 3.5 정확한 상대론 결과와 NR 비교 (그림 1 왼쪽)
$M=1$, $\lambda_4=0.01$에서 정확한 $E(N,Q)$로 구한 값:

| $\xi$ | $n_{\rm sat}^{\rm exact}/n_{\rm sat}^{\rm NR}$ | $n_{\rm cross}^{\rm exact}/n_{\rm crit}^{\rm NR}$ | $n_{\rm mix,sat}^{\rm exact}/n_{\rm cross}^{\rm exact}$ |
|---|---|---|---|
| 1000 | 0.9992 | 0.9993 | 0.9000 |
| 100 | 0.9916 | 0.9934 | 0.9001 |
| 30 | 0.9719 | 0.9780 | 0.9002 |
| 10 | 0.9163 | 0.9344 | 0.9007 |
| 5 | 0.8339 | 0.8697 | 0.9015 |
| 3 | 0.7262 | 0.7851 | 0.9026 |
| 2 | 0.5950 | 0.6820 | 0.9041 |
| 1.5 | 0.4677 | 0.5819 | 0.9059 |
| 1 | 0.2253 | 0.3912 | 0.9102 |

$\xi\ge100$에서 NR 해석식과 정확한 값은 1% 이내이며, $\xi$가 작아질수록 NR이 포화 밀도를 과대평가한다($\xi=10$에서 +9.1%, $\xi=3$에서 +38%, $\xi=1$에서 4.4배).

### 3.6 단열 불변성
$\lambda_4\to1.5\lambda_4$를 5차 부드러운 계단 함수로 20, 40, 80주기에 걸쳐 바꾸고 출력 에너지를 "작용변수 $(n_+,n_-)$ 보존" 예측 $E(N,Q;1.5\lambda_4)$와 비교했다. 에너지 변화량 대비 상대오차는 $3.8\times10^{-7}$, $1.4\times10^{-7}$, $4.6\times10^{-8}$로 느릴수록 감소한다. 에너지 보존 가정은 오차 1(변화량 전체)이고 Noether 전하 $Q$는 $10^{-9}$ 이내로 보존된다. 즉 $N=n_++n_-$는 작용변수로 정의해야 하며 $Q$만으로는 결정되지 않는다. 감소율은 램프 길이의 약 $-1.5$제곱으로 이상적인 고차 수렴보다 느리다(경계 근처 미분의 불연속과 모드 간 근공명 영향으로 추정되나 원인 분리는 하지 않았다).

### 3.7 Set D와 NR 붕괴 지점
- NR 계수 부호 변화: $\xi=3/4$($b_{\rm eff}$), $9/16$($B$), $51/80$($c_{\rm mix}$). Set D($\xi=0.5$, $M=1$, $\lambda_4=0.1$, $c_6=0.005$)에서는 $b_{\rm eff}/b_0=-0.5$, $B/b_0=-0.125$, $c_{\rm mix}/b_0=-2.75$.
- 정확한 단일성분 포화는 $\xi=0.3$까지 존재한다(예: $\xi=0.5$에서 $n_{\rm sat}=23.7$, $e_{\rm bind}/M=0.209$). 트리 NR 값 $n=2M\rho_{\rm sat}=30$과 약 27% 차이가 난다. 따라서 Set D의 포화 구조는 NR 전개의 연장이 아니라 상대론 EOS로 다뤄야 한다.
- **부정적 결과**: NR 식은 $\xi<21/16$에서 $n_{\rm mix,sat}>n_{\rm crit}$ 역전을 예측하지만 정확한 상대론 계산에서는 $\xi=1$에서도 $n_{\rm mix,sat}/n_{\rm cross}=0.910<1$이다(그림 1의 사각형). 즉 이 역전은 물리적이지 않다. 또 $n_{\rm cross}$는 NR 해석식과 $\xi\ge100$에서만 1% 이내로 일치한다.

## 4. 항목 3 — 4→2 채널과 Set A–E 감사

### 4.1 4→2 트리 진폭
6점 접촉항은 $\mathcal M_{\rm c}=-12c_6$ ($3!\,3!=36$ 쌍, $c=c_6/3$). 2차 교환항은 두 개의 $2i\lambda_4$ 정점과 전파자 $i/(q^2-M^2)$이며 6개 외부 다리를 (3+3)으로 나누는 분할 중 한 쪽이 ($\psi$ 2, $\bar\psi$ 1) 장 다리를 갖는 9개 분할이 기여한다.
$$\mathcal M_{4\to2}=-\Big[12c_6+\frac{4\lambda_4^2}{M^2}\sum_{9}\frac{M^2}{q^2-M^2}\Big].$$
초기 4개를 정지, 최종 입자를 $E=2M$, $p=\sqrt3M$로 둔 문턱 운동학에서 9항(첫 반응: $+1/8$이 4개, $-1/4$가 5개; 둘째 반응: $+1/8$이 3개, $-1/4$가 6개)의 합은 $\psi\psi\bar\psi\bar\psi\to\psi\bar\psi$에서 $-3/4$, $\psi\psi\psi\bar\psi\to\psi\psi$에서 $-9/8$이다(분모는 0이 되지 않음을 assert). 따라서
$$\frac{\mathcal M_{\rm exch}}{\mathcal M_{\rm contact}}=-\frac{1}{4\xi}\ \ (\psi\psi\bar\psi\bar\psi\to\psi\bar\psi),\qquad -\frac{3}{8\xi}\ \ (\psi\psi\psi\bar\psi\to\psi\psi),$$
즉 상대 기여는 $\sim1/\xi$이고 접촉항과 상쇄적이다(Set A–C, E: $-0.25\%$, $-0.375\%$; Set D: $-50\%$, $-75\%$).

### 4.2 반응률 척도 (근사)
포화상 $n=2M\rho_{sat}$, 균등 혼합 $n_\pm=n/2$에서 입자당 소실률(반응 1회가 2개 양자 소멸):
$\Gamma_{4\to2}=2\Gamma_V/n$, $\Gamma_V=\tfrac{n_+^2}{2}\tfrac{n_-^2}{2}|\mathcal M|^2\Phi_2/(2M)^4$ ($\Phi_2=\sqrt3/16\pi$; 두 번째 반응은 $n_+^3n_-/6$과 동일 최종 상태 인자 1/2). 쌍소멸은 $\sigma v(\psi\bar\psi\to\phi\phi)=\kappa^2\beta_\phi/(64\pi M^2)$로 $\Gamma_{\rm ann}=n_-\sigma v$. 스피노달은 NR 에너지 범함수의 스핀 고유값 $\lambda_s=n(a-3Bn)$에서 $\Gamma_{\rm spin}=\max(-\lambda_s,0)$ (최대 성장률). **이 값들은 문턱 정지 운동학, 비결맞음, Bose 증폭 무시의 규모 추정이며 정밀 예측이 아니다.** $\xi<10$인 Set D의 $\Gamma_{\rm spin}=0$은 NR 식이 무효이기 때문이며 안정하다는 뜻이 아니다.

| Set | status | $\xi$ | $n$ [eV³] | $\Gamma_{4\to2}$ [1/s] | $\Gamma_{\rm ann}$ 비결맞음 [1/s] | $\Gamma_{\rm spin}$ [1/s] |
|---|---|---|---|---|---|---|
| A | adopted | 100 | 1.5 | 6.6e9 | 5.7e-4 | 1.4e12 |
| B | adopted | 100 | 1.5e-12 | 6.6e5 | 5.6e2 | 1.4e8 |
| C | adopted | 100 | 1.5e9 | 6.6e12 | 5.7e3 | 1.4e15 |
| D | adopted | 0.5 | 30 | 2.7e12 (NR 무효) | 1.1e-2 | 0 (NR 무효) |
| E | preliminary_unadopted | 100 | 1.5e8 | 6.6e1 | 5.5e2 | 1.4e12 |

$\xi=100$ 세트에서 $\Gamma_{4\to2}/\Gamma_{\rm spin}=4.7\times10^{-3}$으로 세트에 무관하다($\xi$만의 함수). 반면 $\Gamma_{4\to2}/\Gamma_{\rm ann}$은 $\kappa^2$에 강하게 의존한다(Set A $1.2\times10^{13}$, B $1.2\times10^{3}$, C $1.2\times10^{9}$, E 0.12). 결맞은 응축체에서는 $\phi$ 모드의 매개 공명(Mathieu) 성장률 척도 $\kappa\rho/(4M)$(A: 2.8e6/s, B: 2.8e7/s, C: 2.8e11/s, E: 2.8e13/s)가 비결맞음 값보다 훨씬 크므로, 쌍소멸 경쟁 판정은 이 두 척도 사이에서 불확실하다(Set A, C는 4→2가, Set B, E는 공명 척도가 더 크다). NR이 유효한 세트(A, B, C, E)에서는 스피노달 성장이 4→2보다 항상 빠르며, 이는 $\xi$로 정해지는 구조적 결과이다.

### 4.3 $\phi$-루프 1-루프 Coleman–Weinberg 감사
$V_{\rm CW}(\rho)=\tfrac{m_\phi^4}{64\pi^2}g(z)$, $z=\kappa\rho/m_\phi^2$, $g=(1+z)^2\ln(1+z)-z-\tfrac32z^2$는 $V(0)=V'(0)=V''(0)=0$ 재규격화 조건에 해당한다($g\simeq z^3/3$). $\overline{\rm MS}$($\mu=m_\phi$)와의 차이는 $-2m_\phi^2\kappa\rho/(64\pi^2)$로 $\rho$에 선형인 항(=$M^2$ 이동)뿐이며 $z^2$ 계수는 $\mu=m_\phi$에서 일치한다. 다른 $\mu$는 $\ln(m_\phi^2/\mu^2)z^2$ 형태로 $\lambda_4$를 이동시키는 항을 더한다. 포화점은 $f(\rho)=[u_{int}(\rho)+V_{\rm CW}(\rho)]/\rho$의 극소로 정의하고(트리: $\rho_{sat}=3\lambda_4/4c_6$, $u_{bind}=3\lambda_4^2\rho_{sat}/16c_6$) 1차 섭동 $\Delta\rho=-h'(\rho_0)/f_0''$, $\Delta u_{int}=e_0\Delta\rho+V_{\rm CW}(\rho_0)$로 계산했으며 직접 최소화 값과 비교했다(Set B: 상대 차이 $4\times10^{-8}$).

| Set | $z$ | $\|V_{\rm CW}(\rho_{sat})\|/u_{bind}$ | $\Delta\rho_{sat}/\rho_{sat}$ | $\Delta u_{bind}/u_{bind}$ | $\kappa^2/\lambda_4$ |
|---|---|---|---|---|---|
| A | 75 | 1.9e-16 | -1.2e-16 | -3.1e-16 | 1e-14 |
| B | 0.075 | 1.6e-8 | -1.5e-8 | -3.1e-8 | 1e-4 |
| C | 7.5e9 | 1.3e-11 | -7.0e-12 | -2.0e-11 | 1e-10 |
| D | 1500 | 3.7e-17 | -2.2e-17 | -5.8e-17 | 1e-15 |
| E (preliminary_unadopted) | 7.5e8 | 1.2e-9 | -6.3e-10 | -1.8e-9 | 1e-8 |

원인: $V_{\rm CW}''=\kappa^2\ln(1+z)/(32\pi^2)$이므로 루프는 $\lambda_4\to\lambda_4-\kappa^2\ln(1+z)/(32\pi^2)$로 재정규화하며, 상대 크기는 $\kappa^2\ln(1+z)/(32\pi^2\lambda_4)$ ($\Delta\rho/\rho$와 같은 크기: Set E $6.5\times10^{-10}$ vs $6.3\times10^{-10}$). $z\gg1$이라는 사실은 로그 증폭($\ln z\approx20$)만 주며 $\kappa^2/\lambda_4\le10^{-4}$가 압도적으로 작아 Set C와 E의 포화 구조를 전혀 교란하지 않는다. Set B에서 가장 크지만($\sim10^{-8}$) 여전히 무시할 수 있다. Set A, D의 $10^{-16}\sim10^{-17}$는 배정밀도 분해능 한계 근처이므로 직접 최소화 대신 해석식 값만 보고한다. 이차 발산에 의한 $\delta M^2=\kappa\Lambda^2/(32\pi^2)$는 $\delta M^2/M^2$로 Set E 2.8e-3이 가장 크고($\le$ 3.2e-4 나머지) EFT 자연성은 문제되지 않는다.

한계: (i) $\phi$-루프만 감사했고 $\psi$-루프(LHY)와 열 효과는 포함하지 않았다. (ii) 혼합 계에서는 $\rho$가 $2M$으로 진동하므로 $V_{\rm CW}(\rho)$를 시간 평균 밀도로 평가한 것은 근사이다. (iii) 위 결과는 해당 매개변수 표본에 한정된다(고 $\kappa$ 영역은 감사하지 않음).

## 5. 근사의 경계와 한계 정리

- NR 해석식은 $\xi\gtrsim10$에서 포화 밀도 9% 이내, $\xi\ge100$에서 1% 이내로 신뢰할 수 있다(정확한 $n_{\rm sat}$ 비교). $\xi<3/4$에서는 NR 포화 자체가 없다.
- HB와 구적법의 최종 일치는 $10^{-12}$ 수준이며 이는 배정밀도 한계이다. Richardson 외삽 정확도($\le5.7\times10^{-9}$)는 8점 다항 외삽의 반올림 오차에 의해 제한된다.
- 4→2와 쌍소멸/스피노달 비교는 규모 추정이다. 특히 결맞은 응축체의 Bose 증폭, 모드 공명, 유한 온도는 포함하지 않았다.
- 과제 5 산란 규격화 불일치(2배 길이, 4배 단면적)는 문서화만 했고 수정하지 않았다.
- Set E는 미채택 예비 표본(preliminary_unadopted)이며 어떤 결론도 Set E 단독 근거로 확정하지 않았다.

## 6. 생성 파일

- experiments/task7a_mixed_eft_matching.py, tests/test_task7a_acceptance.py
- results/task7a/summary.json, environment.txt, set_audit.csv
- results/figures/task7a/mixed_eft_phase_ratios_vs_xi.png, harmonic_balance_o_n3_matching.png, cw_1loop_audit_sets_a_to_e.png
- reports/task7a-mixed-eft-matching.md (이 문서)

## 7. 검증 명령 실제 출력

경로는 작업 디렉터리 상대로 줄여 적었다(venv 인터프리터를 python으로 표기).

### 7.1 python -W default experiments/task7a_mixed_eft_matching.py (종료 코드 0)

```text
task7a: all assertions passed
max rel error of cubic coefficient K (quad, hb): {'quad': 2.3236100821222294e-09, 'hb': 5.653131296412539e-09}
detailed balance max rel error: 8.881784197001252e-16
Set A [adopted_task1] xi=100 z=75 |Vcw|/ub=1.858e-16 drho/rho=-1.217e-16 G42=6.588e+09/s Gann=5.667e-04/s Gspin=1.400e+12/s
Set B [adopted_task1] xi=100 z=0.075 |Vcw|/ub=1.554e-08 drho/rho=-1.540e-08 G42=6.588e+05/s Gann=5.637e+02/s Gspin=1.400e+08/s
Set C [adopted_task1] xi=100 z=7.5e+09 |Vcw|/ub=1.345e-11 drho/rho=-7.041e-12 G42=6.588e+12/s Gann=5.667e+03/s Gspin=1.400e+15/s
Set D [adopted_task1] xi=0.5 z=1500 |Vcw|/ub=3.687e-17 drho/rho=-2.158e-17 G42=2.692e+12/s Gann=1.133e-02/s Gspin=0.000e+00/s
Set E [preliminary_unadopted] xi=100 z=7.5e+08 |Vcw|/ub=1.199e-09 drho/rho=-6.312e-10 G42=6.588e+01/s Gann=5.451e+02/s Gspin=1.400e+12/s
```

### 7.2 python -W default -m unittest tests/test_task7a_acceptance.py -v (종료 코드 0)

```text
test_environment_and_csv_exist (TestTask7aArtifacts.test_environment_and_csv_exist) ... ok
test_figure_labels_are_english_ascii (TestTask7aArtifacts.test_figure_labels_are_english_ascii) ... ok
test_figures_are_valid_pngs_with_no_glyph_warnings (TestTask7aArtifacts.test_figures_are_valid_pngs_with_no_glyph_warnings) ... ok
test_report_hygiene (TestTask7aArtifacts.test_report_hygiene) ... ok
test_summary_has_no_absolute_paths (TestTask7aArtifacts.test_summary_has_no_absolute_paths) ... ok
test_detailed_balance_and_scattering_lengths_live (TestTask7aItem1.test_detailed_balance_and_scattering_lengths_live) ... ok
test_summary_records_task5_mismatch_and_channels (TestTask7aItem1.test_summary_records_task5_mismatch_and_channels) ... ok
test_adiabatic_invariance_improves_with_slower_ramp (TestTask7aItem2.test_adiabatic_invariance_improves_with_slower_ramp) ... ok
test_equal_mixture_is_real_odd_harmonic_series (TestTask7aItem2.test_equal_mixture_is_real_odd_harmonic_series) ... ok
test_exact_lie_normal_form (TestTask7aItem2.test_exact_lie_normal_form) ... ok
test_integrators_agree_with_harmonic_balance (TestTask7aItem2.test_integrators_agree_with_harmonic_balance) ... ok
test_live_harmonic_balance_vs_quadrature_and_hamilton_relation (TestTask7aItem2.test_live_harmonic_balance_vs_quadrature_and_hamilton_relation) ... ok
test_richardson_coefficients_in_summary (TestTask7aItem2.test_richardson_coefficients_in_summary) ... ok
test_set_d_nr_breakdown_and_negative_result (TestTask7aItem2.test_set_d_nr_breakdown_and_negative_result) ... ok
test_cw_audit_covers_all_sets_and_is_perturbative (TestTask7aItem3.test_cw_audit_covers_all_sets_and_is_perturbative) ... ok
test_cw_shape_function_matches_series_and_closed_form (TestTask7aItem3.test_cw_shape_function_matches_series_and_closed_form) ... ok
test_exchange_sums_and_ratio_scaling (TestTask7aItem3.test_exchange_sums_and_ratio_scaling) ... ok
test_set_e_is_preliminary_and_derived_values (TestTask7aItem3.test_set_e_is_preliminary_and_derived_values) ... ok
test_existing_files_unmodified (TestTask7aRepositoryIntegrity.test_existing_files_unmodified) ... ok
test_forbidden_files_absent (TestTask7aRepositoryIntegrity.test_forbidden_files_absent) ... ok
test_task1_sets_read_only_values (TestTask7aRepositoryIntegrity.test_task1_sets_read_only_values) ... ok

----------------------------------------------------------------------
Ran 21 tests in 0.254s

OK
```

### 7.3 git status -uall --short

```text
M README.md
 M dedalus/extras/flow_tools.py
 M examples/evp_shell_rotating_convection/rotating_convection.py
?? experiments/task7a_mixed_eft_matching.py
?? reports/task7a-mixed-eft-matching.md
?? results/figures/task7a/cw_1loop_audit_sets_a_to_e.png
?? results/figures/task7a/harmonic_balance_o_n3_matching.png
?? results/figures/task7a/mixed_eft_phase_ratios_vs_xi.png
?? results/task7a/environment.txt
?? results/task7a/set_audit.csv
?? results/task7a/summary.json
?? tests/test_task7a_acceptance.py
```

앞의 3개 수정 항목(README.md, dedalus/extras/flow_tools.py, examples/evp_shell_rotating_convection/rotating_convection.py)은 이 작업 시작 시점부터 이미 수정되어 있던 파일이며 이 과제에서 건드리지 않았다. 그 외는 모두 이 과제의 허용 산출물(untracked)이다.
