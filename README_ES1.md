# Esercizio 1 — README (Implementazione da testare + Benchmark & Plots)

## 1) Implementazione da testare (submission / policy finale)
L’implementazione **da valutare** per l’Esercizio 1 è la policy basata su **Frank–Wolfe**:

- **File:** `es1_hybrid_fw.py`
- **Funzione richiesta:** `schedule(env)`
- **Output atteso:** `schedule(env)` restituisce una funzione `patrol(t, s, env)` che ritorna un dizionario
  `dict {unit_id: area_id}` (una sottoarea per ogni unità di pattuglia nello slot).

Import previsto:
```python
from es1_hybrid_fw import schedule
```

> Nota: se il tester/runner si aspetta un nome modulo diverso (es. `es1.py` o `es1_baseline.py`),
> è sufficiente **re-esportare** la funzione `schedule` dal modulo richiesto, ad esempio:
> `from es1_hybrid_fw import schedule` (mantenendo invariata la firma).

---

## 2) Altre policy incluse (solo per confronto)
Sono incluse anche altre implementazioni usate nel benchmark:

- `es1_baseline.py` — baseline deterministica
- `es1_mixed.py` — randomizzazione su pool
- `es1_mixed_v2.py` — randomizzazione “risk-aware”
- `es1_hybrid.py` — ibrida (baseline + pool)
- `es1_hybrid_tuned.py` — ibrida con tuning automatico di ε
- `es1_hybrid_fw.py` — (finale) Frank–Wolfe

---

## 3) Benchmark riproducibile (script + settaggi)
Il benchmark è eseguito dallo script che importa `save_plots` e tutte le policy `es1_*`
(es. **`es1_benchmark.py`**).

Lo script:
1. genera molte configurazioni di scenario (variazioni di `T, m, k, n`, generatori `H/E/B`, e `beta ∈ {0,1,10}`),
2. valuta ogni policy con la stessa logica del test (QRE + MonteCarlo per stimare le coperture marginali),
3. usa **seed deterministici**:
   - `env_seed` per rendere **identico** lo scenario per tutte le policy,
   - `sim_seed` per rendere **identica** la sequenza stocastica (attacchi/policy) a parità di scenario e β,
4. salva risultati e grafici via `plot_utils.save_plots(...)`.

Parametri “quick” usati nel benchmark principale:
- `MCsim = 50`
- `RUNS = 50`
- `Ts = [10, 100]`
- `ms = [9, 25]`
- `ks = [3, 11]`
- `ns = [3, 8]`
- `Hs = [randomH, savannaH]`
- `Es = [randomE, zeroSumE]`
- `Bs = [randomB, zeroSumB]`
- `betas = [0, 1, 10]`

Esecuzione tipica:
```bash
python es1_benchmark.py
```

---

## 4) Risultati e grafici (cartelle `plots/`)
Tutti i grafici e gli output del benchmark vengono salvati tramite `plot_utils.save_plots`
nella cartella:

- `plots/benchmark_es1/`

All’interno di `plots/benchmark_es1/` sono presenti sottocartelle (organizzate per parametri come `T`, `k`, tipo di `H`, ecc.)
che contengono i plot generati automaticamente.

---

## 5) Plots “Top 3” con MonteCarlo più accurato (MCsim = 500)
Oltre al benchmark “quick”, è stata eseguita una seconda campagna focalizzata sui **3 vincitori**:
- `hybrid_fw`
- `hybrid_tuned`
- `mixed_v2`

con **gli stessi settings** del benchmark principale ma con **MCsim = 500** (stima più accurata delle coperture marginali).

I relativi plot sono nella cartella:
- `plots_top_3_500_MCS_50_RUNS/`

---

## 6) In breve
- **Policy finale da testare:** `es1_hybrid_fw.py` → `schedule(env)`
- **Benchmark riproducibile:** `es1_benchmark.py`
- **Plot benchmark completo:** `plots/benchmark_es1/`
- **Plot top-3 con MCsim=500:** `plots_top_3_500_MCS_50_RUNS/`
