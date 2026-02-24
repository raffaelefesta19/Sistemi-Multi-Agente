import random
import math
from collections import defaultdict


def _fine(B):
    return sorted(B.values())[math.ceil((len(B) + 1) / 2)]


def schedule(env):
    m = env['m']
    n = env['n']
    k = env['k']
    H = env['H']
    E = env['E']
    B = env['B']

    n_eff = min(n, m)
    pool_size = 60

    betas = [0, 1, 10]
    beta_w = {0: 0.2, 1: 0.3, 10: 0.5}  # pesa di più beta alti

    f = _fine(B)

    #  RNG locale per non sporcare il random globale del benchmark
    seed = (m * 1000003 + n * 1009 + k * 9176 + int(sum(E.values())) * 97 + int(sum(B.values())) * 31) & 0xFFFFFFFF
    rng = random.Random(seed)

    base = {}
    pool = {slot: [] for slot in range(4)}
    pool_w = {slot: [] for slot in range(4)}  # peso strategia nel pool

    # costruzione base + pool per slot
    for slot in range(4):
        # area risk come mixed_v2: E*H*(B+fine)
        w_area = []
        for j in range(m):
            wj = 0.0
            for i in range(k):
                wj += E[i] * H[i][j][slot] * (B[i] + f)
            w_area.append(wj + 1e-9)

        # baseline subset top-n_eff
        scored = [(w_area[j], j) for j in range(m)]
        scored.sort(reverse=True)
        top = [j for (_, j) in scored[:n_eff]]
        base[slot] = top

        # pool di subset (without replacement) via Efraimidis–Spirakis
        seen = set()
        tries = 0
        while len(pool[slot]) < pool_size and tries < pool_size * 30:
            tries += 1
            keys = []
            for j in range(m):
                u = rng.random()
                key = -math.log(u) / w_area[j]
                keys.append((key, j))
            keys.sort(key=lambda x: x[0])  # crescente
            chosen = tuple(j for (_, j) in keys[:n_eff])
            if chosen in seen:
                continue
            seen.add(chosen)

            subset_score = sum(w_area[j] for j in chosen)  # peso subset
            pool[slot].append(list(chosen))
            pool_w[slot].append(subset_score)

        # fallback
        if not pool[slot]:
            pool[slot] = [top]
            pool_w[slot] = [1.0]

    # calcolo di marginals del pool per slot: P_pool[j] = Prob(j coperta | scegli pool)
    pool_marg = {}
    for slot in range(4):
        denom = sum(pool_w[slot]) + 1e-12
        marg = [0.0] * m
        for strat, w in zip(pool[slot], pool_w[slot]):
            for j in strat:
                marg[j] += w / denom
        pool_marg[slot] = marg

    # costo atteso per uno slot dato D[j]
    def expected_slot_cost(slot, D):
        # D: lista lunghezza m
        cost = 0.0
        for beta in betas:
            Z = 1.0
            expu = [[1.0 for _ in range(m)] for __ in range(k)]  # se beta=0 rimane 1
            if beta != 0:
                for i in range(k):
                    for j in range(m):
                        u = H[i][j][slot] * ((1.0 - D[j]) * B[i] - D[j] * f)
                        expu[i][j] = math.exp(beta * u)
                        Z += expu[i][j]
            else:
                Z += k * m  # perché exp(0)=1 per tutte le azioni

            # q(i,j) = expu/Z
            for i in range(k):
                for j in range(m):
                    q = expu[i][j] / Z
                    # costo se attacco e NON coperto
                    cost += beta_w[beta] * q * (1.0 - D[j]) * E[i] * H[i][j][slot]
        return cost

    # grid search su epsilon (globale) usando marginals base vs pool
    eps_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.70, 1.0]
    best_eps = 0.25
    best_obj = float("inf")

    for eps in eps_grid:
        obj = 0.0
        for slot in range(4):
            D = [0.0] * m
            base_set = set(base[slot])
            marg = pool_marg[slot]
            for j in range(m):
                D_base = 1.0 if j in base_set else 0.0
                D[j] = (1.0 - eps) * D_base + eps * marg[j]
            obj += expected_slot_cost(slot, D)
        if obj < best_obj:
            best_obj = obj
            best_eps = eps

    # patrol con epsilon scelto automaticamente
    def patrol(t, s, env_):
        slot = s % 4
        if rng.random() < best_eps:
            chosen = rng.choices(pool[slot], weights=pool_w[slot], k=1)[0]
        else:
            chosen = base[slot]

        assignment = {}
        for agent in range(n):
            assignment[agent] = chosen[agent % n_eff]
        return assignment

    return patrol
