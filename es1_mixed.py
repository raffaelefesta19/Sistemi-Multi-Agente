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

    pool = {s: [] for s in range(4)}

    for slot in range(4):
        # pesi per area: w[j] = sum_i E[i] * H[i][j][slot]
        weights = []
        for j in range(m):
            w = 0.0
            for i in range(k):
                w += E[i] * H[i][j][slot]
            weights.append(w + 1e-9)  # epsilon

        # genera pool_size subset (weighted without replacement)
        for _ in range(pool_size):
            scored = []
            for j in range(m):
                u = random.random()
                # Efraimidis–Spirakis: key = -log(u) / w
                key = -math.log(u) / weights[j]
                scored.append((key, j))

            scored.sort(key=lambda x: x[0])  # crescente: keys più piccole = più probabili
            chosen_areas = [j for (_, j) in scored[:n_eff]]

            pool[slot].append(chosen_areas)

    def patrol(t, s, env):
        slot = s % 4
        chosen_areas = random.choice(pool[slot])

        assignment = {}
        # no duplicati se n<=m perché chosen_areas è un subset
        for agent in range(n):
            assignment[agent] = chosen_areas[agent % n_eff]
        return assignment

    return patrol
