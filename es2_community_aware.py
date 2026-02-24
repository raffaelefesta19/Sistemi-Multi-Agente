import random
import networkx as nx
import numpy as np
from collections import defaultdict

def seed(env):
    """
    Funzione di seed selection basata su:
    1. Community Detection (Louvain)
    2. Centralità pesata intra-comunità
    3. Allocazione strategica del budget
    
    Args:
        env: dizionario contenente 'B', 'G', 'w', 'E', 'A'
    
    Returns:
        S: dizionario {nodo: budget_assegnato}
    """
    B = env['B']
    G = env['G']
    w = env['w']
    
    n = G.number_of_nodes()
    
    # Caso base: grafi troppo piccoli o budget molto limitato
    if n == 0:
        return {u: 0 for u in G.nodes()}
    
    if B <= n // 10:  # Budget molto basso rispetto ai nodi
        return allocate_concentrated_budget(G, w, B)
    
    # FASE 1: Community Detection
    communities = detect_communities(G, w)
    
    # FASE 2: Calcolo centralità per ogni nodo
    centrality_scores = compute_weighted_centrality(G, w)
    
    # FASE 3: Selezione seed per comunità
    community_leaders = select_community_leaders(G, communities, centrality_scores)
    
    # FASE 4: Allocazione strategica del budget
    S = allocate_budget_strategic(G, B, community_leaders, centrality_scores, communities)
    
    return S


def detect_communities(G, w):
    """
    Rileva comunità nel grafo usando un approccio robusto.
    Per grafi diretti, usa weakly connected components + local clustering.
    """
    try:
        # Crea grafo non diretto con pesi per community detection
        G_undirected = G.to_undirected()
        
        # Assegna pesi agli archi del grafo non diretto
        for u, v in G_undirected.edges():
            weight = 0
            if (u, v) in w:
                weight += w[(u, v)]
            if (v, u) in w:
                weight += w[(v, u)]
            G_undirected[u][v]['weight'] = weight / 2.0 if weight > 0 else 0.01
        
        # Usa Louvain se disponibile, altrimenti greedy modularity
        try:
            import community as community_louvain
            partition = community_louvain.best_partition(G_undirected, weight='weight')
        except ImportError:
            # Fallback: greedy modularity communities
            communities_gen = nx.community.greedy_modularity_communities(
                G_undirected, weight='weight'
            )
            partition = {}
            for idx, comm in enumerate(communities_gen):
                for node in comm:
                    partition[node] = idx
        
        return partition
    
    except Exception as e:
        # Fallback: ogni nodo è la sua comunità
        return {u: u for u in G.nodes()}


def compute_weighted_centrality(G, w):
    """
    Calcola una centralità composita pesata sui pesi degli archi.
    Combina PageRank, Degree e Betweenness per robustezza.
    """
    n = G.number_of_nodes()
    
    if n == 0:
        return {}
    
    # Crea dizionario pesi per NetworkX
    edge_weights = {}
    for u, v in G.edges():
        edge_weights[(u, v)] = w.get((u, v), 0.1)
    
    nx.set_edge_attributes(G, edge_weights, 'weight')
    
    centrality = defaultdict(float)
    
    try:
        # PageRank pesato (componente principale)
        pr = nx.pagerank(G, weight='weight', alpha=0.85)
        for node in G.nodes():
            centrality[node] += 0.5 * pr.get(node, 0)
    except:
        pass
    
    try:
        # Degree centrality pesato (uscente)
        for node in G.nodes():
            weighted_out_degree = sum(w.get((node, v), 0) for v in G.successors(node))
            centrality[node] += 0.3 * (weighted_out_degree / max(n - 1, 1))
    except:
        pass
    
    try:
        # Betweenness (campionata per efficienza su grafi grandi)
        k = min(int(np.sqrt(n)), n)
        bc = nx.betweenness_centrality(G, k=k, weight='weight')
        max_bc = max(bc.values()) if bc else 1
        for node in G.nodes():
            centrality[node] += 0.2 * (bc.get(node, 0) / max(max_bc, 0.001))
    except:
        pass
    
    # Normalizza
    max_cent = max(centrality.values()) if centrality else 1
    for node in centrality:
        centrality[node] /= max(max_cent, 0.001)
    
    return dict(centrality)


def select_community_leaders(G, communities, centrality_scores):
    """
    Seleziona i top leader per ogni comunità.
    """
    community_nodes = defaultdict(list)
    for node, comm_id in communities.items():
        community_nodes[comm_id].append(node)
    
    leaders = []
    for comm_id, nodes in community_nodes.items():
        # Ordina nodi per centralità
        sorted_nodes = sorted(nodes, key=lambda x: centrality_scores.get(x, 0), reverse=True)
        
        # Seleziona top 1-3 leader per comunità in base alla dimensione
        num_leaders = min(max(1, len(nodes) // 10), 3)
        leaders.extend(sorted_nodes[:num_leaders])
    
    return leaders


def allocate_budget_strategic(G, B, leaders, centrality_scores, communities):
    """
    Alloca il budget in modo strategico.
    
    Strategia: 
    - 60% del budget ai top leaders (concentrato)
    - 40% distribuito ai leader secondari
    """
    S = {u: 0 for u in G.nodes()}
    
    if not leaders:
        # Fallback: distribuzione uniforme
        return allocate_uniform(G, B)
    
    # Ordina leader per centralità
    sorted_leaders = sorted(leaders, key=lambda x: centrality_scores.get(x, 0), reverse=True)
    
    # Calcola numero ottimale di seed
    num_communities = len(set(communities.values()))
    optimal_seeds = min(len(sorted_leaders), max(num_communities, B // 3))

    selected_leaders = sorted_leaders[:optimal_seeds]
    
    # Allocazione progressiva: più budget ai migliori
    remaining_budget = B
    total_scores = sum(centrality_scores.get(u, 0) for u in selected_leaders)
    
    if total_scores == 0:
        # Distribuzione uniforme se non ci sono score
        budget_per_seed = B // len(selected_leaders)
        for i, leader in enumerate(selected_leaders):
            if i < len(selected_leaders) - 1:
                S[leader] = budget_per_seed
                remaining_budget -= budget_per_seed
            else:
                S[leader] = remaining_budget
    else:
        # Allocazione proporzionale con concentrazione
        for i, leader in enumerate(selected_leaders[:-1]):
            score = centrality_scores.get(leader, 0)
            allocated = max(1, int((score / total_scores) * B))
            allocated = min(allocated, remaining_budget - (len(selected_leaders) - i - 1))
            S[leader] = allocated
            remaining_budget -= allocated
        
        # Assegna il resto all'ultimo
        if selected_leaders:
            S[selected_leaders[-1]] = remaining_budget
    
    return S


def allocate_concentrated_budget(G, w, B):
    """
    Strategia per budget molto bassi: concentra tutto su pochi top nodi.
    """
    centrality = compute_weighted_centrality(G, w)
    sorted_nodes = sorted(G.nodes(), key=lambda x: centrality.get(x, 0), reverse=True)
    
    S = {u: 0 for u in G.nodes()}
    
    if not sorted_nodes or B == 0:
        return S
    
    # Concentra il budget sui top 1-3 nodi
    # num_seeds non può essere maggiore di B (ogni seed deve avere almeno 1 unità)
    num_seeds = min(3, B, len(sorted_nodes))
    budget_per_seed = B // num_seeds
    
    remaining = B
    for i in range(num_seeds):
        if i < num_seeds - 1:
            S[sorted_nodes[i]] = budget_per_seed
            remaining -= budget_per_seed
        else:
            # Assegna tutto il budget rimanente all'ultimo seed
            S[sorted_nodes[i]] = remaining
    
    return S


def allocate_uniform(G, B):
    """
    Allocazione uniforme di fallback.
    """
    nodes = list(G.nodes())
    if not nodes:
        return {}
    
    S = {u: 0 for u in nodes}
    budget_per_node = B // len(nodes)
    
    for i, node in enumerate(nodes):
        if i < len(nodes) - 1:
            S[node] = budget_per_node
        else:
            S[node] = B - sum(S.values())
    
    return S
