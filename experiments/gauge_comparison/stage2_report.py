"""Build the Korean report from actual stage-II JSON artifacts."""
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]/"results/gauge_comparison"
s=json.loads((ROOT/"summary_stage2.json").read_text())
names=["I U(1)", "II eta=0.25", "II eta=0.5", "II eta=1", "II eta=2"]
f=json.loads((ROOT/"few_body/fragmentation_thresholds.json").read_text())
ft={r["candidate"]:r for r in f["cases"]}

lines=[
"# Thaumion 게이지 후보 비교 II: 중성 복합체",
"",
"**판정:** 3차원 비상대론적 모형에서 모든 대표 후보의 중성 삼체 사이에 비지연 분산 인력이 나온다. "
"동일 질량 5개 후보에서 제약 없는 6체 결합의 수치적 증거를 얻었다. 그러나 분해 문턱의 엄밀한 하한이 충분히 날카롭지 않아, "
"가능한 모든 분해를 막는다는 수학적 증명은 아니다.",
"",
"## 1. 6체 에너지와 모든 분해 경로",
"",
"A₂B₂C₂의 질량중심은 분리했다. 6체 전 변분 계산은 두 ABC로 묶이지 않는 가우시안 상관을 허용하며, "
"같은 종 입자의 교환에 대칭인 공간 바닥 부문을 겨냥했다. 절단된 기저에서 구한 값은 에너지 상한이다. "
"65개 비자명한 종 조성 분할을 열거하고, 전하가 있는 분해 조합과 추가로 해리되는 조각까지 포함했다. "
"하한은 전 분할의 엄밀한 쌍별 운동에너지 분해 하한을 합친 최솟값이다. 최저 문턱의 상한은 수렴 중인 부분계 에너지 상한들로 얻었다.",
"",
"| 후보 | E3 | E6 상한 | 최저 문턱: 하한 | 최저 문턱: 수치 상한 | 분해 여유 추정 | 최근 기저 변화/시드 규모 | 최저 상한 분해 |",
"|---|---:|---:|---:|---:|---:|---:|---|",
]
for name,r in zip(names,s["cases"]):
    lines.append(f"| {name} | {r['trimer_e3']:.6f} | {r['six_energy_upper']:.6f} | "
                 f"{r['threshold_rigorous_lower']:.5f} | {r['threshold_variational_upper']:.6f} | "
                 f"{r['numerical_gap']:.6f} | {r['six_resolution_indicator']:.5f} | "
                 f"{' + '.join(r['threshold_upper_partition'])} |")
lines += [
"",
"분해 여유는 두 변분 **상한**의 차이로, 엄밀한 결합 에너지 하한이 아니다. "
"동일 질량에서는 모든 대표 사례에서 여유 추정치가 최근 6체 기저 증가에 따른 변화보다 크다. "
"그래도 그 차이는 전체 변분 오차의 보장이 아니다. 낮은 엄밀 하한을 만드는 경로는 다섯 후보 모두 전하를 띤 5+1 조합이다. "
"최저 상한을 만드는 경로만으로 실제 최저 문턱을 단정할 수 없다.",
"",
"내부 결합 척도 |E3|와 비교한 분해 여유 추정치:",
]
for name,r in zip(names,s["cases"]):
    lines.append(f"- {name}: {100*r['numerical_gap']/abs(r['trimer_e3']):.1f}%")
lines += [
"",
"내부 결합보다 작은 에너지 척도는 수치상 보인다. 그러나 그 자체가 두 삼체가 온전한 채로 이루는 분자라는 증거는 아니다. "
"독립 시드와 기저 사다리, 질량비 0.25 및 4의 제한된 시범 결과는 원시 JSON에 있다. 질량비가 바뀐 사례는 "
"같은 질량의 해리 문턱을 가져다 쓸 수 없으므로 일반화하지 않았다.",
"",
"## 2. 거리별 상호작용",
"",
"1. **동결한 삼체:** 고립된 L=0 파동함수 두 개를 고정해 직접 쿨롱 평균만 계산했다. "
"단거리 겹침에서는 반발이 나오고 모든 후보에서 얕은 인력 구간이 있었다. "
"영구 쌍극자 및 무추적 사중극자는 회전 대칭상 0이다. 동결 계산에는 유도 분극, 교환, 분산력이 없다.",
"2. **내부가 완화되는 거리 고정 계산:** 표지된 ABC|ABC 질량중심 벡터를 고정하고 상대 운동에너지를 뺀 뒤 "
"네 내부 야코비 벡터를 편이된 상관 가우시안으로 계산했다. 같은 기저에서 복합체 간 퍼텐셜을 끈 값을 기준으로 삼았으며 "
"고립 삼체의 별도 에너지를 뺀 원래 정의도 JSON에 기록했다. 짧은 거리에서는 고정된 라벨 분할의 두 삼체가 서로 겹치거나 재배열할 수 있다.",
"3. **장거리 분산:** 고립 삼체의 L=1 전이에서 비지연 C6를 계산했다. 외부장이 없는 두 중성체에서도 순간 쌍극자 요동이 상관되어 −C6/R⁶ 인력을 준다. "
"짧은 거리에 이 식을 외삽하지 않았다. 장거리에서 매개장의 유한 전파 시간이 중요해지는 지연 영역도 계산하지 않았다.",
"",
"| 후보 | 동결 R=0 에너지 | 동결 최소 위치 / 에너지 | 거리 완화 최소 R / 에너지 | 완화 곡선의 기저 변화 최댓값 | C6 |",
"|---|---:|---:|---:|---:|---:|"
]
for name,r in zip(names,s["cases"]):
    g, p=r["frozen_grid_minimum"],r["pinned_minimum"]
    lines.append(f"| {name} | {r['frozen_contact']:.4f} | {g['radius']:.3f} / {g['energy']:.5f} | "
                 f"{p['radius']:.3f} / {p['same_basis']:.5f} | {r['pinned_basis_change']:.4f} | {r['c6_nonretarded']:.5f} |")
lines += [
"",
"완화 곡선의 격자상 최저점은 이 표본에서 R=0이지만 곡선 기저 변화가 커서 평형 길이, 장벽, 안정 이성질체를 판정하지 않았다. "
"R=0은 지정된 두 중심의 겹침을 뜻하며, 모든 구성 입자가 한 점에 모인다는 뜻이 아니다. "
"쌍별 RMS 거리와 고립 삼체의 방사 확률분포를 남겼다. 여섯 입자의 단일 분자 형태나 두 개의 국소 최솟값을 확정할 수 없다.",
"",
"## 3. 약한 외부장과 양자 통계",
"",
"전이 합과 독립적인 허수 주파수 적분을 대조했다. 256→321 기저 변화에서 고립 삼체의 분극률과 C6가 각각 약 0.1% 내외로 변했다. "
"선택된 상태는 동일 질량이므로 B↔C 및 두 번째 전하 반전이 정확한 대칭이다. 이 때문에 교차 분극이 0이다. "
"양의 고윳값 두 개가 나온 두 전하 모형에는 위 게이지장에 대한 독립적인 선형 응답이 두 개 있다. 이것이 일반 물질에 대한 제어를 뜻하지는 않는다.",
"",
"| 후보 | 분극률 고윳값 | 첫 쌍극자 허용 여기 간격(리츠) | 고립 삼체 E3 일치 시 C6 |",
"|---|---|---:|---:|",
]
for name,r in zip(names,s["cases"]):
    modes=", ".join(f"{a:.5f}" for a in r["response_eigenvalues"])
    lines.append(f"| {name} | {modes} | {r['first_active_transition_ritz']:.5f} | "
                 f"{r['normalizations']['match_rank1_trimer_energy']['c6']:.5f} |")
lines += [
"",
"구별 가능 바닥상태의 파동함수를 양수로 선택할 수 있는 이 무스핀 해밀토니안에서, 종 내 대칭 공간 상태는 보손 바닥상태에도 허용된다. "
"스핀 1/2인 경우에도 종마다 두 입자가 스핀 싱글렛이면 같은 공간 상태가 허용된다. "
"완전 편극으로 강제된 페르미온 공간 반대칭 부문은 별도의 문제다. 후보 I의 B와 C를 같은 종으로 통합하지 않았다. "
"균일 정전기형 장의 미분 응답만 계산했으며, 강한 장에서 해리되거나 6체가 변형되는 정도는 계산하지 않았다.",
"",
"## 4. 독립 검산과 다음 판정",
]
dmc_path=ROOT/"few_body/hexamer_dmc.json"
if dmc_path.exists():
    lines += ["", "별도 확산 몬테카를로는 대표 후보 I 및 II(eta=1)에 대해 3체와 6체를 비교했다. "
              "시드와 초기 배치, 시간 간격에 따른 차이는 해당 JSON에 남겼다. 유한 시간 간격·개체수 편향이 있어 "
              "이 결과는 정량 확정 또는 분해 문턱의 하한으로 사용하지 않았다."]
    dmc=json.loads(dmc_path.read_text())
    for row in dmc["neutral_channel_finest_dt"]:
        a,b=row["gap_minmax_seed_combination"]
        lines.append(f"- {row['candidate']}: dt={row['dt']}에서 두 중성 삼체 대비 차이 "
                     f"{row['two_trimer_gap_estimate']:.4f} (시드 조합 범위 {a:.4f}–{b:.4f}).")
lines += [
"",
"현 단계에서 두 후보군 모두 후속 연구 가치가 있다. 제어 자유도에는 두 전하가 실제 이점을 보였지만, "
"분산력이 반드시 더 크지는 않았다. 최대 쌍 인력 및 총 인력, 고립 삼체 에너지 일치 정규화를 모두 원자료에 남겼다. "
"전체 쿨롱 계수 s배는 에너지 s²배, 길이 1/s배, 결합 가중 분극률 1/s³배, C6 1/s⁴배이므로 재정규화를 별도 힘 조정으로 해석하지 않는다.",
"",
"다음 관문은 좁은 하한 및 더 작은 오차로 5+1 등 경쟁 채널을 재검증하고, 해리와 재배열을 직접 구분하는 것이다. "
"자연적 형성률, 거시 물질, 비아벨 후보, 표준모형과의 연결은 이 결과의 범위 밖이다. 어떤 후보도 최종 채택하지 않았다.",
"",
"## 재현",
"",
"Python 3, NumPy, SciPy, Matplotlib을 사용했다. 한 스레드 BLAS로 실행하면 작업자 병렬 실행과 간섭이 적다.",
"",
"```sh",
"export OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/stage2-mpl XDG_CACHE_HOME=/tmp/stage2-xdg",
"python experiments/gauge_comparison/stage2_svm.py --workers 4 --unequal --refine 132 168 --diagnostics",
"python experiments/gauge_comparison/stage2_fragments.py --workers 3",
"python experiments/gauge_comparison/stage2_response.py .",
"python experiments/gauge_comparison/stage2_interactions.py",
"python experiments/gauge_comparison/stage2_pinned.py",
"python experiments/gauge_comparison/stage2_dmc.py",
"python -W error experiments/gauge_comparison/stage2_summary.py",
"python experiments/gauge_comparison/stage2_report.py",
 "PYTHONPATH=. python tests/test_stage2_svm.py",
"python -m unittest discover -s tests -p 'test_stage2*.py' -v",
"```",
"",
"핵심 산출물: summary_stage2.json, few_body/neutral_hexamer.json, few_body/fragmentation_thresholds.json, "
"chemistry/trimer_interactions.json, chemistry/pinned_relaxation.json, chemistry/structural_analysis.json, "
"emergent_properties/trimer_response.json, figures/stage2_*.png.",
""]
(ROOT/"report_stage2.md").write_text("\n".join(lines))
