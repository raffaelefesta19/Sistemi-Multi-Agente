import random

def schedule(env):
    m = env['m']
    n = env['n']
    k = env['k']
    H = env['H']
    E = env['E']

    n_eff = min(n, m)

    best_areas = {}

    for s in range(4):
        area_scores = []
        for j in range(m):
            score_j = 0
            for i in range(k):
                score_j += E[i] * H[i][j][s]
            area_scores.append((j, score_j))

        area_scores.sort(key=lambda x: x[1], reverse=True)
        best_areas[s] = [x[0] for x in area_scores[:n_eff]]

    def patrol(t, s, env):
        assignment = {}
        areas = best_areas[s]

        # assegna le prime n_eff senza duplicati
        for agent in range(n_eff):
            assignment[agent] = areas[agent]

        # se n>m completa duplicando
        for agent in range(n_eff, n):
            assignment[agent] = areas[(agent - n_eff) % n_eff]

        return assignment

    return patrol


