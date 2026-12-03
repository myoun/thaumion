"""Render a simple convergence and breakup comparison from the saved run."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]/"results/gauge_comparison"
data=json.loads((root/"few_body/neutral_trimer.json").read_text())
rows=[r for r in data["cases"] if r["masses"][2]==1 and r["seed"]==329]
labels=["U(1)", "U(1)^2, eta=.25", "U(1)^2, eta=.5", "U(1)^2, eta=1", "U(1)^2, eta=2"]
fig, (a,b)=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for i,(r,label) in enumerate(zip(rows,labels)):
    ladder=r["basis_ladder"]
    a.plot([z["basis_size"] for z in ladder],[z["energy_upper"] for z in ladder],"o-",label=label)
    ctrl=next(v for v in data["equal_total_attraction"] if v["candidate"]==r["candidate"] and v["seed"]==329)
    b.bar(i-.18,r["binding_gap_lower_bound"],.35,color="#387b70",label="Match strongest pair" if not i else None)
    b.bar(i+.18,ctrl["gap_lower_bound"],.35,color="#d78c58",label="Match total attraction" if not i else None)
a.set(xlabel="Correlated Gaussian basis size",ylabel="Variational energy upper bound",title="Numerical convergence")
b.set(ylabel="Gap below breakup (lower bound)",title="Neutral trimer stability")
b.set_xticks(range(5),labels,rotation=23,ha="right")
for ax in (a,b):
    ax.grid(axis="y",alpha=.25)
    ax.legend(fontsize=8)
(root/"figures").mkdir(exist_ok=True)
fig.savefig(root/"figures/neutral_trimer.png",dpi=150)
