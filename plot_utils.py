import os
import csv
from collections import defaultdict
import math
import matplotlib.pyplot as plt


def _safe_name(s: str) -> str:
    out = []
    for ch in str(s):
        if ch.isalnum() or ch in ("-", "_", ".", "="):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def save_csv(results, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fieldnames = list(results[0].keys()) if results else []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow(r)


def aggregate_mean_std(results, group_keys):
    buckets = defaultdict(list)
    for r in results:
        key = tuple(r[k] for k in group_keys)
        buckets[key].append(float(r["cost"]))

    agg = []
    for key, vals in buckets.items():
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
        std = math.sqrt(var)
        row = {k: key[i] for i, k in enumerate(group_keys)}
        row.update({"mean_cost": mean, "std_cost": std, "num_runs": len(vals)})
        agg.append(row)
    return agg


def save_plots(results, run_name):
    base_dir = f"plots/{run_name}"
    os.makedirs(base_dir, exist_ok=True)

    if results:
        save_csv(results, f"{base_dir}/results_raw.csv")

    group_keys = ["policy", "H", "E", "B", "T", "m", "k", "n", "beta"]
    agg = aggregate_mean_std(results, group_keys=group_keys)
    if agg:
        save_csv(agg, f"{base_dir}/results_agg.csv")

    # Ranking globale per policy (sommando tutti gli scenari)
    by_policy = defaultdict(list)
    for r in results:
        by_policy[r["policy"]].append(float(r["cost"]))

    summary = []
    for pol, vals in sorted(by_policy.items()):
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
        summary.append(
            {
                "policy": pol,
                "mean_cost_all": mean,
                "std_cost_all": math.sqrt(var),
                "num_points": len(vals),
            }
        )
    if summary:
        save_csv(summary, f"{base_dir}/summary_by_policy.csv")
        summary_sorted = sorted(summary, key=lambda x: x["mean_cost_all"])
        print("\n=== RANKING GLOBALE (mean_cost_all) ===")
        for r in summary_sorted:
            print(f"{r['policy']:<15} mean={r['mean_cost_all']:.4f}  std={r['std_cost_all']:.4f}  N={r['num_points']}")

    # Plots per scenario
    by_scenario = defaultdict(list)
    for r in agg:
        scen = (
            int(r["T"]),
            int(r["k"]),
            str(r["H"]),
            str(r["E"]),
            str(r["B"]),
            int(r["m"]),
            int(r["n"]),
        )
        by_scenario[scen].append(r)

    for (T, k, H_name, E_name, B_name, m, n), rows in sorted(by_scenario.items()):
        out_dir = os.path.join(
            base_dir,
            f"T={T}",
            f"k={k}",
            f"H={_safe_name(H_name)}",
            f"E={_safe_name(E_name)}",
            f"B={_safe_name(B_name)}",
        )
        os.makedirs(out_dir, exist_ok=True)

        plt.figure(figsize=(9, 5))

        by_policy2 = defaultdict(list)
        for r in rows:
            by_policy2[str(r["policy"])].append(r)

        for pol, pol_rows in sorted(by_policy2.items()):
            pol_rows.sort(key=lambda x: float(x["beta"]))
            betas = [float(x["beta"]) for x in pol_rows]
            means = [float(x["mean_cost"]) for x in pol_rows]
            stds = [float(x["std_cost"]) for x in pol_rows]
            plt.errorbar(betas, means, yerr=stds, marker="o", capsize=3, label=pol)

        plt.xlabel("Razionalità (beta)")
        plt.ylabel("Costo schedule (media ± std)")
        plt.title(f"{run_name} — T={T}, k={k}, H={H_name}, E={E_name}, B={B_name}, m={m}, n={n}")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        plt.tight_layout()

        out_path = os.path.join(out_dir, f"m={m}_n={n}.png")
        plt.savefig(out_path, dpi=200)
        plt.close()

    print(f"\n[OK] Salvati risultati e grafici in: {base_dir}/")
