import random
import math


def schedule(env):
    m = env['m']
    n = env['n']
    k = env['k']
    H = env['H']
    E = env['E']
    B = env['B']

    n_eff = min(n, m)
    pool_size = 60


    f = sorted(B.values())[math.ceil((len(B) + 1) / 2)]

    pool = {slot: [] for slot in range(4)}
    pool_w = {slot: [] for slot in range(4)}  # pesi delle strategie nel pool

    for slot in range(4):
        # combina costo difensore e attrattività attaccante
        w_area = []
        for j in range(m):
            wj = 0.0
            for i in range(k):
                # E: costo difensore, H: presenza, (B+f): incentivo attaccante
                wj += E[i] * H[i][j][slot] * (B[i] + f)
            w_area.append(wj + 1e-9)

        # costruzione pool di subset (without replacement)
        seen = set()
        tries = 0
        while len(pool[slot]) < pool_size and tries < pool_size * 20:
            tries += 1
            scored = []
            for j in range(m):
                u = random.random()
                key = -math.log(u) / w_area[j]  # Efraimidis–Spirakis
                scored.append((key, j))
            scored.sort(key=lambda x: x[0])  # crescente
            chosen = tuple(j for (_, j) in scored[:n_eff])

            if chosen in seen:
                continue
            seen.add(chosen)

            # peso del subset = somma rischi delle aree scelte
            subset_score = sum(w_area[j] for j in chosen)

            pool[slot].append(list(chosen))
            pool_w[slot].append(subset_score)

        # fallback se m piccolo
        if not pool[slot]:
            pool[slot] = [list(range(n_eff))]
            pool_w[slot] = [1.0]

    def patrol(t, s, env_):
        slot = s % 4
        # più probabile subset buono, ma resta randomizzato
        chosen = random.choices(pool[slot], weights=pool_w[slot], k=1)[0]

        assignment = {}
        for agent in range(n):
            assignment[agent] = chosen[agent % n_eff]
        return assignment

    return patrol
