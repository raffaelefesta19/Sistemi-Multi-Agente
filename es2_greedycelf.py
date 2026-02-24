import random
import heapq
import networkx as nx
from collections import defaultdict
import numpy as np

def seed(env):
    """
    Strategia ottimizzata con soglie corrette per N=50/100.
    """
    G = env['G']
    B = env['B']
    w = env['w']
    # E ed A vengono estratti nelle funzioni specifiche o passati
    
    nodes = list(G.nodes())
    n = len(nodes)
    
    # --- CORREZIONE QUI ---
    # Dato che i grafi sono da 50 o 100 nodi:
    # - Se n=50: Consideriamo TUTTI i nodi (il calcolo è veloce abbastanza).
    #            Questo evita di scartare per sbaglio nodi periferici ma cruciali.
    # - Se n=100: Usiamo la preselezione per non rallentare troppo il CELF.
    if n <= 50:
        candidates = nodes
    else:
        # Per grafi grandi, prendiamo i top 40 (40% del grafo) basati su centralità
        candidates = preselect_candidates(G, w, k=40)
    
    # Determina il tipo di strategia basata su B
    # B=10 -> Basso -> Concentrated
    # B=25 -> Alto -> Balanced
    if B <= 15:
        return concentrated_strategy(env, candidates)
    else:
        return balanced_strategy(env, candidates)


def preselect_candidates(G, w, k=30):
    """
    Preselezione candidati basata su metriche topologiche robuste.
    """
    scores = {}
    
    # 1. PageRank Pesato (Importanza Globale)
    try:
        weight_dict = {}
        for u in G.nodes():
            for v in G[u]:
                if (u, v) in w:
                    weight_dict[(u, v)] = w[(u, v)]
        pr = nx.pagerank(G, weight=lambda u, v, d: weight_dict.get((u, v), 0))
    except:
        pr = {u: 1/len(G) for u in G.nodes()}
    
    # 2. Out-Strength (Importanza Locale: somma pesi uscenti)
    out_strength = {}
    for u in G.nodes():
        out_strength[u] = sum(w.get((u, v), 0) for v in G[u])
    
    max_out = max(out_strength.values()) if out_strength else 1
    
    # Score Combinato
    for u in G.nodes():
        # Mix 60% PageRank, 40% Forza Locale
        scores[u] = 0.6 * pr.get(u, 0) + 0.4 * (out_strength.get(u, 0) / max(max_out, 0.01))
    
    # Ordina e prendi i top-k
    sorted_nodes = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [u for u, _ in sorted_nodes[:k]]


def concentrated_strategy(env, candidates):
    """
    Strategia per budget basso (B=10).
    Cerca configurazioni dense (pochi seed, molto budget).
    """
    G = env['G']
    B = env['B']
    
    nodes = list(G.nodes())
    S = {u: 0 for u in nodes}
    
    # Configurazioni aggressive di budget per superare le soglie
    # Es: B=10 -> [10, 5, 3] -> 1 seed da 10, 2 da 5, o 3 da 3.
    budgets_per_seed = [B, B//2, B//3]
    if B >= 4: 
        budgets_per_seed.append(B//4)
    
    best_config = None
    best_value = -1
    
    # Fase 1: Esplorazione configurazioni (Monte Carlo rapido)
    for budget_per_seed in budgets_per_seed:
        if budget_per_seed <= 0: continue
            
        num_seeds = B // budget_per_seed
        if num_seeds == 0: continue
        
        config_value = 0
        trials = 5 # Pochi trial per essere veloci
        
        for _ in range(trials):
            # Campionamento casuale dai candidati
            sample_pool = candidates[:min(len(candidates), 20)] # Prendi dai top 20
            selected = random.sample(sample_pool, min(num_seeds, len(sample_pool)))
            
            S_temp = {u: 0 for u in nodes}
            rem = B
            for u in selected:
                alloc = min(budget_per_seed, rem)
                S_temp[u] = alloc
                rem -= alloc
            
            val = estimate_cascade_value(S_temp, env, samples=3)
            config_value += val
        
        avg_val = config_value / trials
        if avg_val > best_value:
            best_value = avg_val
            best_config = (num_seeds, budget_per_seed)
    
    # Fase 2: Raffinamento Greedy con la configurazione vincente
    if best_config is None:
        best_config = (1, B)
        
    num_seeds, budget_per_seed = best_config
    selected_seeds = []
    remaining_budget = B
    
    for _ in range(num_seeds):
        best_node = None
        best_marginal = -1
        
        # Qui cerchiamo tra TUTTI i candidati (che ora sono 50 se N=50)
        for u in candidates:
            if u in selected_seeds: continue
            
            S_temp = {v: 0 for v in nodes}
            for s in selected_seeds:
                S_temp[s] = budget_per_seed
            
            alloc = min(budget_per_seed, remaining_budget)
            S_temp[u] = alloc
            
            # Simulazione più accurata per la scelta finale
            val = estimate_cascade_value(S_temp, env, samples=5)
            
            if val > best_marginal:
                best_marginal = val
                best_node = u
        
        if best_node:
            selected_seeds.append(best_node)
            alloc = min(budget_per_seed, remaining_budget)
            S[best_node] = alloc
            remaining_budget -= alloc
            
    return S


def balanced_strategy(env, candidates):
    """
    Strategia per budget alto (B=25).
    Usa CELF (Cost-Effective Lazy Forward) per ottimizzare il guadagno marginale.
    """
    G = env['G']
    B = env['B']
    nodes = list(G.nodes())
    
    S = {u: 0 for u in nodes}
    current_budget = 0
    pq = []
    
    # Step sizes: Invece di +1 alla volta, facciamo salti per vedere "oltre" le soglie
    step_sizes = [1, 3, 5, 8]
    
    # Inizializzazione
    for u in candidates:
        first_step = step_sizes[0] # solitamente 1
        
        S_temp = {v: 0 for v in nodes}
        S_temp[u] = first_step
        
        gain = estimate_cascade_value(S_temp, env, samples=3)
        density = gain / first_step
        
        # Heap: max-heap usando valori negativi
        heapq.heappush(pq, (-density, u, first_step, 0)) # 0 = iteration
        
    iteration = 0
    while current_budget < B and pq:
        iteration += 1
        neg_den, u, proposed_step, last_iter = heapq.heappop(pq)
        
        if S[u] >= B: continue
        
        # Verifica se possiamo permetterci questo step
        real_step = min(proposed_step, B - current_budget)
        if real_step <= 0: continue
        
        # Lazy Check
        if last_iter == iteration - 1:
            # Conferma l'acquisto
            S[u] += real_step
            current_budget += real_step
            
            # Prepara il prossimo step per questo nodo
            if S[u] < B and current_budget < B:
                next_step = 1
                for s in step_sizes:
                    if S[u] + s <= B: next_step = s # Cerca step più grande possibile
                
                # Calcola marginale
                S_next = S.copy()
                S_next[u] += next_step
                
                val_now = estimate_cascade_value(S, env, samples=2)
                val_next = estimate_cascade_value(S_next, env, samples=2)
                
                gain = val_next - val_now
                # Evita divisioni per zero o gain negativi spuri
                gain = max(0, gain)
                density = gain / next_step
                
                heapq.heappush(pq, (-density, u, next_step, iteration))
        else:
            # Stale: ricalcola valore attuale
            S_next = S.copy()
            S_next[u] += real_step
            
            # Nota: qui usiamo poche sample (2) per velocità, ma CELF compensa
            val_now = estimate_cascade_value(S, env, samples=2)
            val_next = estimate_cascade_value(S_next, env, samples=2)
            
            gain = max(0, val_next - val_now)
            density = gain / real_step
            
            heapq.heappush(pq, (-density, u, real_step, iteration))
            
    return S


def estimate_cascade_value(S, env, samples=5):
    """
    Simula la cascata usando le funzioni reali E ed A fornite nell'env.
    """
    G = env['G']
    E = env['E']
    w = env['w']
    A = env['A']
    
    total_active = 0
    
    for _ in range(samples):
        # Inizializzazione simulazione
        active_set = set(u for u in G.nodes if S[u] > 0)
        newly_active = [u for u in G.nodes if S[u] > 0]
        # Mappa chi ha attivato chi (per risalire al seed)
        source_map = {u: u for u in active_set}
        # Effort campionato per ogni seed attivo
        seed_efforts = {}
        
        for u in active_set:
            # E[u][budget] è una funzione (CDF). Dobbiamo campionare.
            # Metodo Inverse Transform Sampling approssimato
            r = random.random()
            cdf = E[u][S[u]]
            
            # Binary search per trovare l'effort corrispondente a r
            low, high = 0.0, 1.0
            for _ in range(10): # 10 iterazioni bastano per precisione ~0.001
                mid = (low + high) / 2
                if cdf(mid) < r:
                    low = mid
                else:
                    high = mid
            seed_efforts[u] = high
            
        while newly_active:
            current_batch = []
            for u in newly_active:
                root_seed = source_map[u]
                root_effort = seed_efforts[root_seed]
                
                for v in G[u]:
                    if v not in active_set:
                        # 1. Contatto fisico
                        if random.random() <= w.get((u,v), 0):
                            source_map[v] = root_seed
                            # 2. Persuasione (A dipende dal seed originale)
                            # A[v][seed] è una funzione che prende effort e ritorna prob
                            prob_activation = A[v][root_seed](root_effort)
                            
                            # A volte A ritorna un sample invece di prob (nel caso Normal), 
                            # ma nel test standard ritorna 0/1 (Threshold) o prob (Normal).
                            # Clamping per sicurezza
                            prob_activation = max(0.0, min(1.0, float(prob_activation)))
                            
                            if random.random() <= prob_activation:
                                if v not in active_set and v not in current_batch: # Doppio check
                                    current_batch.append(v)
            
            # Aggiorna liste
            for v in current_batch:
                active_set.add(v)
            newly_active = current_batch
            
        total_active += len(active_set)
        
    return total_active / samples