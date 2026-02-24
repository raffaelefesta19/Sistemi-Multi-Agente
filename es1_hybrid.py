import random
import math


def schedule(env):
    m = env['m']
    n = env['n']
    k = env['k']
    H = env['H']
    E = env['E']

    n_eff = min(n, m)
    pool_size = 50

    # quanto deterministico vogliamo essere
    core = max(1, n_eff // 2)
    rest = n_eff - core

    # scelta di una strategia randomizzata (resto del tempo baseline pura)
    eps = 0.25  # si può fare tuning

    base = {}           # base[slot] = top-n_eff
    pool = {s: [] for s in range(4)}  # pool[slot] = strategie alternative

    for slot in range(4):
        # weights per area
        weights = []
        for j in range(m):
            w = 0.0
            for i in range(k):
                w += E[i] * H[i][j][slot]
            weights.append(w + 1e-9)

        # baseline subset (top-n_eff)
        scored = [(weights[j], j) for j in range(m)]
        scored.sort(reverse=True)
        top = [j for (_, j) in scored[:n_eff]]
        base[slot] = top

        core_set = top[:core]
        remaining = [j for j in range(m) if j not in core_set]

        # genera pool di strategie: core fisso + resto random pesato
        for _ in range(pool_size):
            if rest <= 0:
                chosen = list(core_set)
            else:
                # Efraimidis–Spirakis su remaining
                keys = []
                for j in remaining:
                    u = random.random()
                    key = -math.log(u) / weights[j]
                    keys.append((key, j))
                keys.sort(key=lambda x: x[0])  # keys più piccole -> più probabili
                rest_set = [j for (_, j) in keys[:rest]]
                chosen = list(core_set) + rest_set

            pool[slot].append(chosen)

    def patrol(t, s, env):
        slot = s % 4

        # epsilon-mix: per beta=0 non si allontana troppo da baseline
        if random.random() < eps:
            chosen = random.choice(pool[slot])
        else:
            chosen = base[slot]

        assignment = {}
        for agent in range(n):
            assignment[agent] = chosen[agent % n_eff]
        return assignment

    return patrol
