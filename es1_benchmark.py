import random
import math
import numpy as np

from plot_utils import save_plots

import es1_baseline
import es1_mixed
import es1_hybrid
import es1_mixed_v2
import es1_hybrid_tuned
import es1_hybrid_fw


# -----------------------
# Generatori ambiente
# -----------------------
def randomH(k, m):
    return {i: {j: {s: random.random() for s in range(4)} for j in range(m)} for i in range(k)}


def savannaH(k, m):
    p = random.randint(0, m - 3)
    t = random.randint(p + 1, m - 2)
    starts = (0, p + 1, t + 1, p + 1, 0)
    ends = (p, t, m - 1, t, p)
    pairs = {i: {s: (random.random(), random.randint(1, m)) for s in range(4)} for i in range(k)}
    H = {i: {j: {s: 0 for s in range(4)} for j in range(m)} for i in range(k)}
    for kk in range(k):
        for s in range(4):
            if random.random() <= pairs[kk][s][0]:
                for _ in range(pairs[kk][s][1]):
                    j = random.randint(starts[s], ends[s])
                    H[kk][j][s] += 1 / pairs[kk][s][1]
            else:
                for _ in range(pairs[kk][s][1]):
                    j = random.randint(starts[s + 1], ends[s + 1])
                    H[kk][j][s] += 1 / pairs[kk][s][1]
    return H


# -----------------------
# E, B generators
# -----------------------
X = Y = 5


def randomE(k):
    return {i: random.randint(0, X) for i in range(k)}


def randomB(k):
    return {i: random.randint(0, Y) for i in range(k)}


def value(k):
    if not hasattr(value, "val") or len(value.val) != k:
        value.val = {i: random.randint(0, min(X, Y)) for i in range(k)}
    return value.val


def zeroSumE(k):
    v = value(k)
    return {i: v[i] for i in range(k)}


def zeroSumB(k):
    v = value(k)
    return {i: v[i] for i in range(k)}


def fine(B):
    return sorted(B.values())[math.ceil((len(B) + 1) / 2)]


# -----------------------
# Seed deterministico
# -----------------------
def seed_from_parts(*parts):
    x = 2166136261
    for p in parts:
        s = str(p)
        for ch in s:
            x ^= ord(ch)
            x = (x * 16777619) & 0xFFFFFFFF
    return x


# -----------------------
# Attacco (QRE) + valutazione
# -----------------------
def attack(t, s, env, patrol, beta, MCsim):
    P = {i: 0 for i in range(env["m"])}
    for _ in range(MCsim):
        A = patrol(t, s, env)
        for a in A.values():
            P[a] += 1
    D = {i: P[i] / MCsim for i in range(env["m"])}

    f = fine(env["B"])
    Z = 1.0
    p = []
    actions = [-1]  # no-attack

    for i in range(env["k"]):
        for j in range(env["m"]):
            u = env["H"][i][j][s] * ((1 - D[j]) * env["B"][i] - D[j] * f)
            pij = math.exp(beta * u)
            p.append(pij)
            Z += pij
            actions.append(i * max(env["k"], env["m"]) + j)

    probs = [1.0 / Z] + [x / Z for x in p]
    return np.random.choice(actions, p=probs)


def eval_policy(schedule_fn, env, beta, MCsim):
    patrol = schedule_fn(env)
    cost = 0.0
    for t in range(env["T"]):
        for s in range(4):
            ind = attack(t, s, env, patrol, beta, MCsim)
            if ind != -1:
                i = ind // max(env["k"], env["m"])
                j = ind - i * max(env["k"], env["m"])
                A = patrol(t, s, env)
                if j not in A.values():
                    cost += env["E"][i] * env["H"][i][j][s]
    return cost


def main():
    # ------------ tuning benchmark ------------
    MCsim = 50     # quick; poi 500 per top 3
    RUNS = 50
    SEED0 = 42

    Ts = [10, 100]
    ms = [9, 25]
    ks = [3, 11]
    ns = [3, 8]
    Hs = [randomH, savannaH]
    Es = [randomE, zeroSumE]
    Bs = [randomB, zeroSumB]
    betas = [0, 1, 10]

    policies = [
        ("baseline", es1_baseline.schedule),
        ("mixed", es1_mixed.schedule),
        ("mixed_v2", es1_mixed_v2.schedule),
        ("hybrid", es1_hybrid.schedule),
        ("hybrid_tuned", es1_hybrid_tuned.schedule),
        ("hybrid_fw", es1_hybrid_fw.schedule),
    ]

    results = []

    print("Inizio benchmark...")
    for run in range(RUNS):
        if hasattr(value, "val"):
            delattr(value, "val")

        for T in Ts:
            for m in ms:
                for k in ks:
                    for n in ns:
                        for Hgen in Hs:
                            for Egen in Es:
                                for Bgen in Bs:
                                    # seed per scenario (env uguale per tutti i beta)
                                    scen_seed = seed_from_parts(SEED0, run, T, m, k, n, Hgen.__name__, Egen.__name__, Bgen.__name__)
                                    env_seed = scen_seed ^ 0xA5A5A5A5

                                    random.seed(env_seed)
                                    np.random.seed(env_seed)

                                    env = {
                                        "T": T,
                                        "m": m,
                                        "k": k,
                                        "n": n,
                                        "H": Hgen(k, m),
                                        "E": Egen(k),
                                        "B": Bgen(k),
                                    }

                                    for beta in betas:
                                        sim_seed = seed_from_parts("SIM", scen_seed, beta) ^ 0x5A5A5A5A

                                        for policy_name, schedule_fn in policies:
                                            random.seed(sim_seed)
                                            np.random.seed(sim_seed)

                                            c = eval_policy(schedule_fn, env, beta, MCsim)

                                            results.append(
                                                {
                                                    "run": run,
                                                    "policy": policy_name,
                                                    "H": Hgen.__name__,
                                                    "E": Egen.__name__,
                                                    "B": Bgen.__name__,
                                                    "T": T,
                                                    "m": m,
                                                    "k": k,
                                                    "n": n,
                                                    "beta": beta,
                                                    "cost": float(c),
                                                }
                                            )
                                            print(
                                                f"run={run} pol={policy_name} "
                                                f"H={Hgen.__name__} E={Egen.__name__} B={Bgen.__name__} "
                                                f"T={T} m={m} k={k} n={n} beta={beta} -> cost={c:.2f}"
                                            )

    save_plots(results, run_name="benchmark_es1")
    print("FINE.")


if __name__ == "__main__":
    main()
