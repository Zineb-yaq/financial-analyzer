# Analyseur Financier Multi-Agents

Système multi-agents pour l'analyse automatisée de rapports financiers.
Construit avec LangChain (agents), LlamaIndex (RAG) et ChromaDB (vector store).
LLM : Ollama (local, gratuit).

---

## Cas d'usage

TechMaroc S.A. génère des rapports financiers trimestriels.
Ce système les analyse automatiquement et produit un rapport exécutif structuré
avec KPIs, analyse comparative, risques et recommandations stratégiques.

---

## Architecture

```
Données privées (PDF/TXT)
        |
        v
[ Pipeline RAG - LlamaIndex + ChromaDB ]
        |
        v
[ Orchestrateur LangChain ]
        |
   _____|______________________
   |          |          |    |
   v          v          v    v
Agent 1    Agent 2    Agent 3  Agent 4
Extracteur Comparateur Stratège Rapporteur
   |          |          |    |
   |__________|__________|____|
                    |
                    v
          [ Rapport Exécutif .md ]
```

Flux séquentiel : chaque agent reçoit le contexte des agents précédents
via un objet SharedState qui s'enrichit à chaque étape.

---

## Stack technologique

| Composant     | Technologie                |
|---------------|---------------------------|
| Agents        | LangChain (ReAct)          |
| RAG           | LlamaIndex                 |
| Vector Store  | ChromaDB (persistant)      |
| LLM           | Ollama - Mistral           |
| Embeddings    | Ollama - nomic-embed-text  |
| Langage       | Python 3.10+               |

---

## Installation

### 1. Prérequis

- Python 3.10+
- [Ollama](https://ollama.ai/) installé et en cours d'exécution

### 2. Cloner le projet

```bash
git clone https://github.com/ton-repo/financial-analyzer.git
cd financial-analyzer
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Télécharger les modèles Ollama

```bash
ollama pull mistral
ollama pull nomic-embed-text
```

### 5. Configurer les variables d'environnement

```bash
cp .env.example .env
# Le fichier .env.example est déjà configuré pour Ollama local.
# Aucune modification requise pour démarrer.
```

---

## Utilisation

### Analyse complète (recommandée)

```bash
python main.py
```

### Reconstruire l'index RAG depuis zéro

```bash
python main.py --rebuild-rag
```

### Tester uniquement le pipeline RAG

```bash
python main.py --rag-only
```

### Utiliser un modèle Ollama différent

```bash
python main.py --model llama3.2 --embed-model nomic-embed-text
```

---

## Structure du projet

```
financial_analyzer/
├── main.py                         # Point d'entrée
├── requirements.txt
├── .env.example
├── README.md
│
├── data/
│   ├── raw/                        # Données privées (rapports financiers)
│   │   ├── rapport_Q1_2024.txt
│   │   ├── rapport_Q2_2024.txt
│   │   ├── rapport_Q3_2024.txt
│   │   └── benchmarks_sectoriels_2024.txt
│   ├── chroma_db/                  # Index vectoriel (généré automatiquement)
│   └── processed/
│
├── rag/
│   ├── __init__.py
│   └── pipeline.py                 # Pipeline RAG LlamaIndex + ChromaDB
│
├── agents/
│   ├── __init__.py
│   ├── agent_extracteur.py         # Agent 1 : extraction KPIs
│   ├── agent_comparateur.py        # Agent 2 : analyse comparative
│   ├── agent_stratege.py           # Agent 3 : recommandations stratégiques
│   └── agent_rapporteur.py         # Agent 4 : rapport exécutif
│
├── orchestrator/
│   ├── __init__.py
│   └── orchestrator.py             # Orchestrateur + SharedState
│
└── outputs/                        # Rapports générés (créé automatiquement)
```

---

## Pipeline RAG - Détails techniques

| Paramètre          | Valeur              | Justification                              |
|--------------------|---------------------|-------------------------------------------|
| Chunk size         | 512 tokens          | Capture un KPI + son contexte             |
| Chunk overlap      | 64 tokens           | Évite de couper une phrase entre 2 chunks |
| Embedding model    | nomic-embed-text    | 768 dimensions, performant en local       |
| Vector store       | ChromaDB persistant | Évite de ré-indexer à chaque lancement    |
| similarity_top_k   | 4-8 selon agent     | 4 pour synthèse, 8 pour comparaison       |
| response_mode      | tree_summarize      | Agrège plusieurs chunks cohéremment       |

---

## Agents - Détails

### Agent 1 : Extracteur
- Rôle : Extraire les KPIs chiffrés de chaque trimestre
- Outils : rag_search, extract_kpis, search_trends
- Raisonnement : ReAct (max 8 itérations)
- Temperature : 0 (précision maximale)

### Agent 2 : Comparateur
- Rôle : Comparer les KPIs entre périodes et avec les benchmarks sectoriels
- Outils : compare_periods, compare_benchmarks, detect_anomalies, search_context
- Raisonnement : ReAct (max 10 itérations)
- Temperature : 0

### Agent 3 : Stratège
- Rôle : Identifier risques, opportunités, formuler des recommandations concrètes
- Outils : analyze_risks, analyze_opportunities, get_strategic_context, benchmark_strategic_position
- Raisonnement : ReAct (max 10 itérations)
- Temperature : 0.1 (légère créativité pour les recommandations)

### Agent 4 : Rapporteur
- Rôle : Compiler toutes les analyses en rapport exécutif Markdown
- Outils : get_summary_data, validate_figures
- Raisonnement : ReAct (max 8 itérations)
- Temperature : 0.2

---

## Orchestration

Le flux est séquentiel avec état partagé (SharedState) :

1. Chaque agent reçoit le contexte complet des agents précédents
2. L'état partagé contient : extraction_result, comparison_result, strategic_result, final_report
3. Un système de logging trace chaque étape avec horodatage
4. Chaque étape est encapsulée dans un try/except : une erreur n'arrête pas le pipeline

---

## Données privées

Les rapports dans `data/raw/` sont des données fictives réalistes pour TechMaroc S.A. :
- 3 rapports trimestriels (Q1, Q2, Q3 2024) avec KPIs complets
- 1 fichier de benchmarks sectoriels MENA

Pour utiliser vos propres données : placez vos fichiers (PDF, TXT, CSV) dans `data/raw/`
et relancez avec `--rebuild-rag`.

---

## Soutenance - Questions probables

**Sur le RAG :**
- Pourquoi chunk_size=512 ? Pour capturer un KPI + son contexte sans dépasser la fenêtre.
- Pourquoi nomic-embed-text ? Modèle local performant, 768 dimensions, gratuit via Ollama.
- Pourquoi ChromaDB ? Persistant sur disque, pas besoin de ré-indexer entre les runs.
- Pourquoi similarity_top_k=4-8 ? Équilibre entre pertinence et surcharge du contexte.

**Sur les agents :**
- Pourquoi ReAct ? Permet à l'agent de raisonner étape par étape et d'utiliser les outils itérativement.
- Pourquoi temperature=0 pour l'extracteur ? On veut des chiffres précis, pas de créativité.
- Comment les agents communiquent ? Via le SharedState passé de run_X() en run_X().

**Sur l'orchestration :**
- Pourquoi séquentiel et non parallèle ? Chaque agent dépend du contexte du précédent.
- Comment gérer une erreur ? Try/except par étape, le pipeline continue même si un agent échoue.
