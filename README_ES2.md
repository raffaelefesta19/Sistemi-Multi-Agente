# Esercizio 2 — README (Implementazione da testare)

## 1) Implementazione da testare (submission / policy finale)

L’implementazione **da valutare** per l’Esercizio 2 è la strategia **Community-Aware Heuristic**:

- **File:** `es2_community_aware.py`
- **Funzione richiesta:** `seed(env)`
- **Output atteso:** `seed(env)` restituisce un dizionario `S = {node_id: budget}` tale che la somma dei budget sia pari a `B`.

> **Nota Metodologica:** Questa implementazione segue un approccio **deterministico e strutturale**. Ignora volutamente le funzioni di attivazione ($E$ ed $A$) per massimizzare la robustezza topologica tramite Community Detection (Louvain) e Centralità Composita.
> 

---

## 2) Altre policy incluse (solo per confronto)

È inclusa un’altra implementazione usata per il benchmarking e l'analisi critica:

- `es2_greedycelf.py` — Benchmark principale. Strategia stocastica che usa simulazioni Monte Carlo dirette (con approccio *Concentrated* per budget bassi e *CELF* per budget alti).

---

## 3) Focus Analisi: Stabilità vs Performance

Oltre al punteggio medio, è stata condotta un'analisi specifica sulla **stabilità** delle soluzioni (Deviazione Standard):

- **Community-Aware (`es2_community_aware.py`):** Mostra una varianza minima (std ~26.07), garantendo risultati predicibili.
- **Monte Carlo (`es2_greedycelf.py`):** Mostra una varianza maggiore (std ~29.74) dovuta al rumore stocastico delle simulazioni interne ($R=5$).

I plot specifici che evidenziano il trade-off tra la stabilità della nostra soluzione e i picchi di performance del Monte Carlo (specialmente nel "Blocco 2") sono disponibili nella relazione.

---

## 4) In breve

- **Policy finale da testare:** `es2_community_aware.py` → `seed(env)`
- **Benchmark riproducibile:** `es2_test.py`
- **Punto di forza:** Stabilità e scalabilità ($O(m\sqrt{n})$).

---

## 5) Setup Ambiente & Dipendenze

Per garantire la riproducibilità dei risultati e il corretto funzionamento degli script (inclusa la *Community Detection* via Louvain), seguire questi passaggi per configurare l'ambiente virtuale.

### 5.1 Creazione del file `requirements.txt`

Creare un file chiamato **`requirements.txt`** nella root del progetto con il seguente contenuto (basato sugli import di `es2_community_aware.py` , `es2_greedycelf.py` e `es2_test.py` ):

`networkx>=3.0
numpy>=1.24.0
scipy>=1.10.0
python-louvain>=0.16`

> **Nota:** La libreria `python-louvain` è necessaria per l'import `import community as community_louvain` utilizzato nella fase di *Community Detection*.
> 

### 7.2 Creazione e Attivazione dell'Ambiente Virtuale (Venv)

**Su Windows:**

Bash

`# 1. Crea l'ambiente virtuale
python -m venv venv

# 2. Attiva l'ambiente
.\venv\Scripts\activate

# 3. Installa le dipendenze
pip install -r requirements.txt`

**Su macOS / Linux:**

Bash

`# 1. Crea l'ambiente virtuale
python3 -m venv venv

# 2. Attiva l'ambiente
source venv/bin/activate

# 3. Installa le dipendenze
pip install -r requirements.txt`

### 7.3 Verifica Installazione

Per verificare che tutto sia installato correttamente, eseguire il benchmark "rapido":

`python es2_test.py`

Se l'esecuzione parte senza errori di importazione (es. `ModuleNotFoundError: No module named 'community'`), l'ambiente è configurato correttamente.