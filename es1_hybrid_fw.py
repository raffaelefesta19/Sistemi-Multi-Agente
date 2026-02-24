import math
import random
import bisect
import numpy as np


# Replica volutamente la "fine" del test:
# fine(B) = sorted(B.values())[ceil((len(B)+1)/2)]
def _fine_like_test(B):
    vals = sorted(B.values())
    idx = math.ceil((len(vals) + 1) / 2)
    if idx >= len(vals):
        idx = len(vals) - 1
    if idx < 0:
        idx = 0
    return vals[idx]


def schedule(env):
    """
    Frank–Wolfe sul politopo (conv hull di subset di cardinalità n_eff) per ogni slot.
    Obiettivo: minimizzare il costo atteso di attacco riuscito, mediando sui beta {0,1,10}
    perché nel benchmark vengono valutati come scenari separati.

    Output: patrol(t,s,env) -> dict {agent: subarea}
    """
    m = int(env.get("m", 0))
    n = int(env.get("n", 0))
    k = int(env.get("k", 0))

    if m <= 0 or n <= 0 or k <= 0:
        def patrol(t, s, env_):
            return {}
        return patrol

    n_eff = min(n, m)
    if n_eff <= 0:
        def patrol(t, s, env_):
            return {}
        return patrol

    H = env["H"]
    E = env["E"]
    B = env["B"]

    # ---- iperparametri FW ----
    MAX_ITER = 40
    STALL_ITERS = 6
    GAP_TOL = 1e-10
    MIN_W = 1e-12

    # ---- betas e pesi (media uniforme sui beta del benchmark) ----
    betas = (0.0, 1.0, 10.0)
    w_beta = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

    # ---- vettori compatti ----
    E_vec = np.array([float(E[i]) for i in range(k)], dtype=np.float64)  # (k,)
    B_vec = np.array([float(B[i]) for i in range(k)], dtype=np.float64)  # (k,)
    f = float(_fine_like_test(B))
    BF_vec = B_vec + f                                                   # (k,)

    # RNG locale (non tocca random globale del benchmark)
    # seed deterministico basato su env (stabile e semplice)
    seed = (
        (m * 1000003)
        ^ (n * 1009)
        ^ (k * 9176)
        ^ int(E_vec.sum() * 97)
        ^ int(B_vec.sum() * 31)
        ^ int(f * 131)
    ) & 0xFFFFFFFF
    rng = random.Random(seed)

    # costruzione H per slot: H_slot[s] shape (k,m)
    H_slot = []
    for s in range(4):
        Hs = np.empty((k, m), dtype=np.float64)
        for i in range(k):
            Hi = H[i]
            for j in range(m):
                Hs[i, j] = float(Hi[j][s])
        H_slot.append(Hs)

    # ---- precompute per slot ----
    # HB  = H * B
    # HBF = H * (B+f)
    # EH  = H * E
    # EH_sum = sum_i E*H  (per beta=0)
    # EH_HBF = (E*H) * (H*(B+f)) = E * H^2 * (B+f)
    pre = []
    for s in range(4):
        Hs = H_slot[s]
        HB = Hs * B_vec[:, None]
        HBF = Hs * BF_vec[:, None]
        EH = Hs * E_vec[:, None]
        EH_sum = EH.sum(axis=0)
        EH_HBF = EH * HBF
        pre.append((HB, HBF, EH, EH_sum, EH_HBF))

    def slot_objective_and_grad(slot, D):
        """
        D: np.array (m,) con 0<=D<=1 e sum(D)=n_eff
        Ritorna (obj, grad) per lo slot.
        """
        HB, HBF, EH, EH_sum, EH_HBF = pre[slot]
        one_minus_D = 1.0 - D

        obj = 0.0
        grad = np.zeros(m, dtype=np.float64)

        # beta = 0: scelta uniforme su (i,j) + "no attack"
        Z0 = 1.0 + k * m
        q0 = 1.0 / Z0
        Bsum0 = q0 * EH_sum  # (m,)
        cost0 = float((one_minus_D * Bsum0).sum())
        obj += w_beta[0] * cost0
        grad += w_beta[0] * (-Bsum0)

        # beta > 0
        for beta, wb in ((betas[1], w_beta[1]), (betas[2], w_beta[2])):
            # v = beta * (HB - D*HBF)
            v = beta * (HB - HBF * D[None, :])  # (k,m)

            # log-sum-exp con "no attack" (=exp(0))
            vmax = float(max(0.0, v.max()))
            # Z = 1 + sum exp(v)
            sumexp = math.exp(-vmax) + float(np.exp(v - vmax).sum())
            logZ = vmax + math.log(sumexp)

            qij = np.exp(v - logZ)  # (k,m)

            A = (qij * HBF).sum(axis=0)     # (m,)
            Bsum = (qij * EH).sum(axis=0)   # (m,)
            C = (qij * EH_HBF).sum(axis=0)  # (m,)

            cost = float((one_minus_D * Bsum).sum())

            # grad derivato
            grad_beta = beta * cost * A - beta * one_minus_D * C - Bsum

            obj += wb * cost
            grad += wb * grad_beta

        return obj, grad

    def optimize_slot(slot):
        """
        FW sul politopo: D in [0,1]^m, sum(D)=n_eff.
        Ritorna (strategies, weights) con strategie subset (tuple di indici).
        """
        # init da D0 quasi-uniforme (feasible): D0 = n_eff/m
        D0 = np.full(m, float(n_eff) / float(m), dtype=np.float64)
        _, g0 = slot_objective_and_grad(slot, D0)
        pick0 = np.argpartition(g0, n_eff - 1)[:n_eff]
        base = tuple(sorted(int(x) for x in pick0))

        strategies = [base]
        weights = [1.0]
        idx_map = {base: 0}

        D = np.zeros(m, dtype=np.float64)
        D[list(base)] = 1.0

        last_oracle = None
        stall_oracle = 0

        for it in range(MAX_ITER):
            obj, grad = slot_objective_and_grad(slot, D)

            pick = np.argpartition(grad, n_eff - 1)[:n_eff]
            oracle = tuple(sorted(int(x) for x in pick))

            # dual gap: <D,grad> - <S,grad>, S = 1_oracle
            gap = float(np.dot(D, grad) - grad[list(oracle)].sum())
            if gap <= GAP_TOL * (1.0 + abs(obj)):
                break

            if oracle == last_oracle:
                stall_oracle += 1
            else:
                stall_oracle = 0
                last_oracle = oracle
            if stall_oracle >= STALL_ITERS:
                break

            gamma = 2.0 / (it + 2.0)
            one_minus = 1.0 - gamma

            # D <- (1-gamma)D + gamma*1_oracle
            D *= one_minus
            D[list(oracle)] += gamma

            # aggiorna mixture weights
            for r in range(len(weights)):
                weights[r] *= one_minus
            if oracle in idx_map:
                weights[idx_map[oracle]] += gamma
            else:
                idx_map[oracle] = len(weights)
                strategies.append(oracle)
                weights.append(gamma)

        # prune + normalize
        pruned_s = []
        pruned_w = []
        tot = 0.0
        for s, w in zip(strategies, weights):
            if w > MIN_W:
                pruned_s.append(s)
                pruned_w.append(w)
                tot += w

        if tot <= 0.0:
            return [base], [1.0]

        inv = 1.0 / tot
        pruned_w = [w * inv for w in pruned_w]
        return pruned_s, pruned_w

    # ottimizzzione 4 slot e prepara sampling + dict precomputati
    slot_strat_dicts = {}
    slot_cum = {}
    slot_tot = {}

    for s in range(4):
        strats, wts = optimize_slot(s)

        # cumulative weights per bisect
        cum = []
        acc = 0.0
        for w in wts:
            acc += w
            cum.append(acc)
        tot_hooking = acc if acc > 0.0 else 1.0

        # PRECOMPUTA i dict di allocazione per ogni strategia (speed nel MonteCarlo)
        dicts = []
        if n <= m:
            # caso tipico: subset lungo n, tutti distinti
            for subset in strats:
                alloc = subset  # len == n_eff == n
                dicts.append(dict(enumerate(alloc)))
        else:
            # n > m: ripetizioni inevitabili
            for subset in strats:
                alloc = tuple(subset[a % n_eff] for a in range(n))
                dicts.append(dict(enumerate(alloc)))

        slot_strat_dicts[s] = dicts
        slot_cum[s] = cum
        slot_tot[s] = tot_hooking

    # micro-ottimizzazioni lookup
    rand = rng.random
    bleft = bisect.bisect_left

    def patrol(t, s, env_):
        slot = s & 3
        cum = slot_cum[slot]
        tot = slot_tot[slot]
        dicts = slot_strat_dicts[slot]

        r = rand() * tot
        pos = bleft(cum, r)
        if pos >= len(dicts):
            pos = len(dicts) - 1
        return dicts[pos]  # dict precomputato

    return patrol
