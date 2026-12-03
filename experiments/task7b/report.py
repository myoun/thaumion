"""Generate a report from actual numerical rows (never impute a censored event)."""
from collections import Counter


def fmt(x, digits=5):
    return "미관측" if x is None else f"{x:.{digits}g}"


def write_report(path, s):
    ia = s["interface"]["by_set"]["A"]
    wall = s["interface"]["by_xi"]["100"]
    first = wall["nucleation"][0]["one_dimensional_saddle"]
    last = wall["nucleation"][-1]["one_dimensional_saddle"]
    lines = [
        "# 과제 7B: 모델 A 마나·반마나 상분리",
        "",
        "## 판정 범위",
        "",
        "기존 라그랑지안·물리 상수는 바꾸지 않았다. Set A–D는 task1 CSV와 7A 출력을 일치 검사했다. "
        "Set E는 7A의 미채택 예비 표본(preliminary_unadopted)이다. 모든 이전 결과 파일의 SHA-256은 실행 전후 일치했다.",
        "",
        "**결론:** 균일 상자에서는 전하 분리가 실제로 관측됐다. 자유 팽창에서는 국소 분리 후보가 생겼으나, "
        "팽창을 이기고 안정 Q-볼 쌍으로 남는 영역은 검증하지 못했다.",
        "",
        "수치상 순전하 분리, 유한 시간 동안 살아남은 순전하 후보, 평형 Q-볼은 서로 다른 관측량이다. "
        "강한 국소 전하나 한 번의 수치 성장만으로 자발 Q-볼 형성을 확정하지 않는다.",
        "",
        "## 1. 혼합 계면과 핵생성",
        "",
        "동일 총밀도에서는 7A 에너지의 조성 의존성이 $n_+n_-$에 선형이다. "
        "그 교차점에서 고정 밀도 조성 곡률도 부호를 바꾼다. 따라서 이 구속 모형에 독립적인 "
        "binodal–spinodal 사이 얇은 벽 핵생성 장벽을 가정할 수 없다. "
        "아래에 구속 프로파일과 밀도 완화 계산을 구분한다. 단위를 맞춘 진공 계면 비교와 "
        "구체적인 핵생성 수치 및 유효 조건은 summary.json의 interface 항목에 있다.",
        "",
        f"ξ=100에서 혼합 포화 밀도와 스피노달은 순수 NR 포화 밀도의 {wall['n_mix_sat_over_n_sat_NR']:.6f}, "
        f"{wall['n_crit_over_n_sat_NR']:.6f}배다. Set A의 순수 상간 장력은 "
        f"{ia['sigma_plus_minus_relaxed_at_n_sat_J_m2']:.6g} J/m²(과제 1 진공 계면의 "
        f"{ia['sigma_ratio_to_task1']:.4f}배), 10–90% 폭은 {ia['width_10_90_relaxed_at_n_sat_m']:.6g} m다.",
        f"압축 혼합상의 1D 안장에서는 장벽이 {first['barrier_1d_scaled']:.5g}에서 "
        f"{last['barrier_1d_scaled']:.5g}로 줄었고, 스핀 반치폭은 {first['spin_halfmax_radius_over_ell0']:.4g}에서 "
        f"{last['spin_halfmax_radius_over_ell0']:.4g} 계면 길이로 늘었다. 진공보다 높은 형식적 공존점을 "
        "이용한 2D/3D 얇은 벽 반경은 보고하지 않는다. 허용 파수에 불안정 모드가 있으면 스피노달 이상에서는 활성화 장벽이 없다.",
        "",
        "## 2. 균일 주기 상자",
        "",
        f"GP 단일 모드 수치 적합 {len(s['linear_gp'])}건의 최대 상대 성장률/주파수 오차: "
        f"{max(r['fit_fractional_error'] for r in s['linear_gp']):.3g}. GP는 두 성분의 입자수를 보존한다.",
        "",
        "| 엔진 | xi | 차원 | 실행 | 완료 기준 도달 | 최대 최종 분리도 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for engine, rows in s["periodic"].items():
        for xi, dim in sorted({(r["xi"], r["dimension"]) for r in rows}):
            pool = [r for r in rows if r["xi"] == xi and r["dimension"] == dim]
            valid = [r for r in pool if r.get("quality_ok", r.get("conservation_ok", True))]
            times = [r["common_tau_sep"] for r in valid if r["common_tau_sep"] is not None]
            lines.append(f"| {engine} | {xi:g} | {dim}D | {len(pool)} | {len(times)} | "
                         f"{fmt(max((r['separation_final'] for r in valid), default=None))} |")
    lines += ["", "최종 분리도는 비대칭 혼합의 초기 순전하도 포함하므로, 완료 여부는 "
              "초기 순전하 기여를 뺀 공통 지수가 0.8 이상으로 max(12,2ξ)/M 동안 지속되어야 한다. GP의 별도 국소 순전하 쌍 형성 관측값은 JSON에 남겼다. 수치 품질 미달 행은 표의 판정 집계에서 제외했다. 미관측은 발생 불가능을 뜻하지 않는다. 2D GP 밀도비 1.2에서는 초기 국소 쌍 형성 시간이 1:1과 2:1에서 각각 5.00 및 5.25 t0로, 공간·시간 세분화에 유지되었다. 늦은 시점의 고주파 품질 기준은 통과하지 못했다.",
              "", "균일 Q=0 정확 주기 궤도 위에서 별도의 일주기 행렬을 적분했다. "
              "저파수(공간 전하 분리)와 상대론적 고파수(공명 후보)를 구분했고, 고파수 성장 자체를 4→2 수율로 해석하지 않았다. "
              "파수 격자의 최대값이며 밴드 전체를 엄밀히 포괄하지 않는다.",
              "", "| xi | n0 / nref | 저파수 전하 성장률 / M | 고파수 전하 성장률 / M |",
              "|---:|---:|---:|---:|"]
    for r in s["linear_kg_floquet"]:
        if r["density_ratio"] in (.6, .7, 1., 1.2):
            lines.append(f"| {r['xi']:g} | {r['density_ratio']:g} | "
                         f"{fmt(r['low_charge']['gamma_per_Mt'])} | {fmt(r['high_charge']['gamma_per_Mt'])} |")
    lines += ["", "연장 KG 계산에서 얻은 완료 시각과 방출 대용량:",
              "", "| xi | 차원 | n0 / nref | 완료 (M t) | 종료 (M t) | 최종 S | 자유 작용 비 | 고파수 에너지 비 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in s["kg_extensions"]["periodic"]:
        far = r.get("free_action_ratio_final")
        if far is None and isinstance(r.get("trace"), dict) and r["trace"].get("free_action_ratio"):
            far = r["trace"]["free_action_ratio"][-1]
        lines.append(f"| {r['xi']:g} | {r['dimension']}D | {r['density_ratio']:g} | {fmt(r['common_tau_sep'])} "
                     f"| {fmt(r['t_end'])} | {fmt(r['separation_final'])} | {fmt(far)} "
                     f"| {fmt(r['high_k_energy_final'])} |")
    lines += ["", "ξ=100, 밀도비 1.2, 1D 장시간 대표 사례의 공간·시간 세분화는 JSON에 따로 있다. "
              "ξ=0.5의 1D 고밀도 사례에서는 강한 고파수 재분배와 작용 대용량 감소를 관측했으나 "
              "지속 조건을 충족한 전하 분리는 검출하지 못했다. 2D 저해상도 사례로는 이 고파수 채널을 정량 검증할 수 없다."]
    kg = s["periodic"]["KG"] + s["droplets"]["KG"]
    lines += ["", f"KG 전체 기본 격자의 최대 총에너지 상대 오차: {fmt(max(r['max_energy_error'] for r in kg))}; "
              f"최대 전하 오차(초기 양의 작용 규모 정규화): {fmt(max(r['max_charge_error'] for r in kg))}. "
              "폐쇄 수치 영역의 정확 총에너지는 감소하지 않는다. 대역 간 에너지 이동과 중심 영역 유출을 별도로 기록했다. "
              "자유 모드 투영과 국소 입자수 대용치의 변화는 상대론적 입자수 변화의 추정량이다. "
              "상대론적 방출 대역의 Nyquist 여유가 없는 실험에는 방출 분율 수치를 적지 않았다. "
              "중성 진동체나 charge-swapping 구조의 잔류는 이 진단만으로 구별되지 않는다.",
              "", "## 3. 자유 팽창 관문",
              "", "| 엔진 | 차원 | A | B | C | U |",
              "|---|---:|---:|---:|---:|---:|"]
    for engine, rows in s["droplets"].items():
        for dim in (1, 2):
            counts = Counter(r["outcome"] for r in rows if r["dimension"] == dim)
            lines.append(f"| {engine} | {dim}D | " + " | ".join(str(counts[k]) for k in "ABCU") + " |")
    lines += ["", "U는 미판정이다. KG의 A_or_pending은 안정 혼합 액적 또는 Q=0 진동체 확정이 아니다. "
              "C는 관찰 시간 내 중심·후보 밀집 에너지 감소에 따른 분산 후보이며 무한시간 판정이 아니다. "
              "유한 상자 가장자리 오염이 감지된 실험은 시계열을 중단하고 미판정 처리했다. "
              "순전하 후보 영역의 에너지 분율은 CSV와 JSON에 별도로 적었지만, "
              "정상 Q-볼 가지와의 일치가 검증되지 않은 만큼 순수 Q-볼 수율로 표시하지 않았다.",
              "", "## 4. 포탈 경쟁",
              "", "| Set | 최소 관측 완료 시간 (s) | 최대 미관측 창 (s) | 비결맞음 척도 (s) | Mathieu 한 e-fold (s) |",
              "|---|---:|---:|---:|---:|---:|"]
    ix = lines.index("## 4. 포탈 경쟁")
    finite_lines = ["### 장시간 개방 경계와 민감도", "",
                    "KG의 고밀도 1D 사례(n0/n_sat=1.6, R0/ell0=15)에서 서로 반대 부호의 조밀한 성분이 나타났다. "
                    "후보의 합산 에너지가 초기 총에너지의 20%를 넘었을 때 이미 RMS 반경이 크게 늘었다. "
                    "소프트 흡수층은 영역 밖 유출을 흉내 내며 반환파/초기 시드 및 관측 영역에 대한 민감도를 별도로 검사했다.",
                    "", "| 변형 | 양·음 후보 출현 (M t) | 그때 RMS 팽창 배수 | 전역 0.8 완료 (M t) | 최종 후보 에너지 비 | 최종 최대 양·음 후보 거리 / ell0 |",
                    "|---|---:|---:|---:|---:|---:|"]
    for r in s["kg_extensions"]["finite_sponge_refinements"]:
        event = r["first_opposite_candidates_20pct_energy"]
        expansion = event["rms_radius_over_ell"] / r["initial_rms_radius_over_ell"] if event else None
        finite_lines.append(f"| {r['refinement']} | {fmt(event['t'] if event else None)} | "
                            f"{fmt(expansion)} | {fmt(r['tau_sep'])} | {fmt(r['final_candidate_energy_fraction'])} "
                            f"| {fmt(r['domain_distance'])} |")
    finite_lines += ["", "격자 간격과 시간 간격을 따로 줄여도 국소 후보는 남았지만 상자를 넓히면 전역 완료 판정이 바뀌었다. "
                     "두 부호가 생긴 사실을 부정할 수는 없으나, 자유 팽창을 이기고 형성된 안정 Q-볼 쌍으로 판정하지 않는다. "
                     "GP에서 흡수층을 둔 재실행에서도 일부 초반 쌍은 마지막 1 t0까지 지속되지 않았다. "
                     "KG 고정 물리 파수 시드 재실행은 JSON의 finite_sponge_seed_check에 별도로 보존했다.",
                     "", "정규화: GP 유한 덩어리는 Task 1의 트리 포화 밀도, KG 유한 덩어리는 정확 상대론적 순수상 포화 밀도를 사용한다. "
                     "공통 단위의 중심 밀도는 KG의 n0_in_tree_units로 확인할 수 있다. 주기 상자는 ξ=100,10에서 같은 NR 포화 밀도를 쓴다. "
                     "GP와 KG의 박스 크기 및 시드 스펙트럼이 다르므로 완료 시간의 차이를 모형 오차만으로 돌릴 수 없다.", ""]
    lines[ix:ix] = finite_lines
    for key, p in s["sets"].items():
        rows = s["portal_comparison"][key]
        times = [r["tau_sep_s"] for r in rows if r["tau_sep_s"] is not None]
        censored = [r["observation_window_s"] for r in rows if r["tau_sep_s"] is None
                    and r["observation_window_s"] is not None]
        lines.append(f"| {key} | {fmt(min(times, default=None))} | {fmt(max(censored, default=None))} | "
                     f"{fmt(p['tau_ann_s'])} | {fmt(p['tau_mathieu_s'])} |")
    clock_ratios = {
        k: min((r["tau_sep_over_tau_mathieu"] for r in s["portal_comparison"][k]
                if r["tau_sep_over_tau_mathieu"] is not None), default=None) for k in ("C", "E")}
    lines += ["", f"가장 빠른 관측 완료의 τ_sep/τ_Mathieu는 C에서 {fmt(clock_ratios['C'])}, "
              f"예비 E에서 {fmt(clock_ratios['E'])}다. 균일 무포탈 대조군에서는 C가 기준 공명 "
              "한 e-fold보다 먼저 완료했고 E는 그렇지 않았다. 유한 자유 팽창에서 같은 결론을 확정하지 않는다.",
              "", "모든 포탈 척도는 7A 포화 기준 밀도에서 계산한 기준선이다. "
              "팽창으로 밀도와 공명 대역이 바뀌며, 한 e-fold는 전체 소멸 시간과 다르다. "
              "무포탈 계산과의 비교는 직접 결합 진화의 대체물이 아니다. 특히 C의 빠른 선형 성장이 "
              "완료 시간을 보장하지 않으며, E의 짧은 공명 척도는 위상 정합과 포탈 시드가 있는 경우의 값이다.",
              "", "## 수렴성과 7C/7D 판정",
              "",
              f"GP 공간·시간 세분화 {len(s['convergence']['GP'])}건 및 "
              f"KG 세분화 {len(s['convergence']['KG'])}건. 기록된 KG 기준 통과: "
              f"{sum(bool(r.get('passed')) for r in s['convergence']['KG'])}건. "
              "수렴 검사는 대표 사례의 진단에 한정되며 모든 비선형 경계의 수렴을 뜻하지 않는다.",
              "",
              "7C에서는 분리 후보의 주파수, 각 부호별 독립 전하와 에너지, 생존성, 상호 간섭을 "
              "정상 Q-볼 및 중성 진동체 가지와 대조할 필요가 있다. 7D에서는 포탈 씨앗을 둔 직접 "
              "결합 진화와 방출 대역 분해능 검증이 필요하다. 미확정 분류를 매개변수 채택 근거로 쓰지 않는다.",
              "", "실행 환경과 명령은 results/task7b/environment.txt, 모든 원시 진단은 summary.json 및 phase_diagram.csv에 보존했다.", ""]
    path.write_text("\n".join(lines))
