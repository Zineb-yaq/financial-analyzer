"""
orchestrator/orchestrator.py
Orchestrateur principal du système multi-agents financier.

Flux de travail : Séquentiel avec état partagé
Extracteur -> Comparateur -> Stratège -> Rapporteur

L'état partagé (SharedState) transporte le contexte de chaque agent
vers le suivant, en s'enrichissant à chaque étape.
"""

import time
from dataclasses import dataclass, field
from typing import Optional
from llama_index.core import VectorStoreIndex

from agents.agent_extracteur import create_extracteur_agent, run_extracteur
from agents.agent_comparateur import create_comparateur_agent, run_comparateur
from agents.agent_stratege import create_stratege_agent, run_stratege
from agents.agent_rapporteur import create_rapporteur_agent, run_rapporteur


@dataclass
class SharedState:
    """
    État partagé entre tous les agents.
    Chaque agent lit le contexte des agents précédents et y ajoute le sien.
    """
    extraction_result: Optional[dict] = None
    comparison_result: Optional[dict] = None
    strategic_result: Optional[dict] = None
    final_report: Optional[dict] = None
    pipeline_log: list = field(default_factory=list)
    start_time: float = field(default_factory=time.time)

    def log(self, message: str):
        elapsed = round(time.time() - self.start_time, 2)
        entry = f"[{elapsed}s] {message}"
        self.pipeline_log.append(entry)
        print(entry)

    def summary(self) -> str:
        lines = ["\n" + "="*60, "PIPELINE SUMMARY", "="*60]
        for log in self.pipeline_log:
            lines.append(log)
        if self.final_report:
            lines.append(f"\nRapport généré : {self.final_report.get('report_path', 'N/A')}")
        return "\n".join(lines)


class FinancialAnalyzerOrchestrator:
    """
    Orchestrateur principal.

    Gère :
    - L'initialisation du pipeline RAG
    - La création de chaque agent
    - Le flux séquentiel avec passage de contexte
    - La gestion des erreurs par agent
    - Le logging de l'état global
    """

    def __init__(
        self,
        index: VectorStoreIndex,
        llm_model: str = "mistral",
    ):
        self.index = index
        self.llm_model = llm_model
        self.state = SharedState()

        self.state.log("Initialisation de l'orchestrateur...")

        # Création des 4 agents
        self.state.log("Création de l'Agent 1 (Extracteur)...")
        self.agent_extracteur = create_extracteur_agent(index, llm_model)

        self.state.log("Création de l'Agent 2 (Comparateur)...")
        self.agent_comparateur = create_comparateur_agent(index, llm_model)

        self.state.log("Création de l'Agent 3 (Stratège)...")
        self.agent_stratege = create_stratege_agent(index, llm_model)

        self.state.log("Création de l'Agent 4 (Rapporteur)...")
        self.agent_rapporteur = create_rapporteur_agent(index, llm_model)

        self.state.log("Tous les agents sont prêts.")

    def run(self) -> SharedState:
        """
        Exécute le pipeline complet en mode séquentiel.

        Flux :
        1. Extracteur : lit les rapports via RAG, extrait les KPIs
        2. Comparateur : reçoit les KPIs, compare et identifie les écarts
        3. Stratège : reçoit la comparaison, formule risques et recommandations
        4. Rapporteur : reçoit tout, génère le rapport exécutif final
        """
        print("\n" + "#"*60)
        print("# LANCEMENT DU PIPELINE MULTI-AGENTS")
        print("# Analyseur Financier - TechMaroc S.A.")
        print("#"*60 + "\n")

        # --- ÉTAPE 1 : Extraction ---
        self.state.log("ÉTAPE 1/4 : Extraction des KPIs...")
        try:
            self.state.extraction_result = run_extracteur(self.agent_extracteur)
            self.state.log("Étape 1 terminée avec succès.")
        except Exception as e:
            self.state.log(f"ERREUR Étape 1 : {e}")
            self.state.extraction_result = {"agent": "extracteur", "status": "error", "error": str(e), "raw_output": ""}

        # --- ÉTAPE 2 : Comparaison ---
        self.state.log("ÉTAPE 2/4 : Analyse comparative...")
        try:
            self.state.comparison_result = run_comparateur(
                self.agent_comparateur,
                self.state.extraction_result,
            )
            self.state.log("Étape 2 terminée avec succès.")
        except Exception as e:
            self.state.log(f"ERREUR Étape 2 : {e}")
            self.state.comparison_result = {"agent": "comparateur", "status": "error", "error": str(e), "raw_output": "", "previous_context": self.state.extraction_result}

        # --- ÉTAPE 3 : Stratégie ---
        self.state.log("ÉTAPE 3/4 : Analyse stratégique...")
        try:
            self.state.strategic_result = run_stratege(
                self.agent_stratege,
                self.state.comparison_result,
            )
            self.state.log("Étape 3 terminée avec succès.")
        except Exception as e:
            self.state.log(f"ERREUR Étape 3 : {e}")
            self.state.strategic_result = {"agent": "stratege", "status": "error", "error": str(e), "raw_output": "", "previous_context": self.state.comparison_result}

        # --- ÉTAPE 4 : Rapport ---
        self.state.log("ÉTAPE 4/4 : Génération du rapport exécutif...")
        try:
            self.state.final_report = run_rapporteur(
                self.agent_rapporteur,
                self.state.strategic_result,
            )
            self.state.log("Étape 4 terminée avec succès.")
        except Exception as e:
            self.state.log(f"ERREUR Étape 4 : {e}")
            self.state.final_report = {"agent": "rapporteur", "status": "error", "error": str(e)}

        # Résumé final
        print(self.state.summary())

        return self.state
