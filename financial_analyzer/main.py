"""
main.py
Point d'entrée principal du système multi-agents financier.

Usage :
    python main.py                  # Analyse complète
    python main.py --rebuild-rag    # Reconstruit l'index RAG depuis zéro
    python main.py --rag-only       # Teste le RAG uniquement
"""

import argparse
import sys
from pathlib import Path

from rag.pipeline import build_rag_pipeline
from orchestrator.orchestrator import FinancialAnalyzerOrchestrator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyseur Financier Multi-Agents - TechMaroc S.A."
    )
    parser.add_argument(
        "--rebuild-rag",
        action="store_true",
        help="Reconstruit l'index RAG depuis zéro (supprime l'index existant)",
    )
    parser.add_argument(
        "--rag-only",
        action="store_true",
        help="Teste uniquement le pipeline RAG sans lancer les agents",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mistral",
        help="Modèle Ollama à utiliser (défaut: mistral)",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default="nomic-embed-text",
        help="Modèle d'embedding Ollama (défaut: nomic-embed-text)",
    )
    return parser.parse_args()


def test_rag_pipeline(index):
    """Test rapide du pipeline RAG."""
    print("\n--- TEST RAG ---")
    from rag.pipeline import get_query_engine

    qe = get_query_engine(index)
    test_queries = [
        "Quel est le chiffre d'affaires de Q3 2024 ?",
        "Quelle est la marge nette moyenne sur les trois trimestres ?",
        "Quels sont les benchmarks sectoriels pour la marge EBITDA ?",
    ]
    for q in test_queries:
        print(f"\nQ: {q}")
        response = qe.query(q)
        print(f"R: {response}")
    print("\n--- FIN TEST RAG ---\n")


def main():
    args = parse_args()

    print("="*60)
    print(" SYSTÈME MULTI-AGENTS - ANALYSEUR FINANCIER")
    print(" TechMaroc S.A. | Q1-Q3 2024")
    print("="*60)

    # 1. Construction du pipeline RAG
    print("\n[1/2] Construction du pipeline RAG...")
    index = build_rag_pipeline(
        embed_model=args.embed_model,
        llm_model=args.model,
        force_rebuild=args.rebuild_rag,
    )
    print("[1/2] Pipeline RAG prêt.")

    # Mode test RAG uniquement
    if args.rag_only:
        test_rag_pipeline(index)
        sys.exit(0)

    # 2. Lancement de l'orchestrateur
    print("\n[2/2] Lancement de l'orchestrateur multi-agents...")
    orchestrator = FinancialAnalyzerOrchestrator(
        index=index,
        llm_model=args.model,
    )

    final_state = orchestrator.run()

    # Affichage du rapport final
    if final_state.final_report and final_state.final_report.get("status") == "completed":
        report_path = final_state.final_report.get("report_path")
        print(f"\n{'='*60}")
        print(f"RAPPORT GÉNÉRÉ AVEC SUCCÈS")
        print(f"Fichier : {report_path}")
        print(f"{'='*60}")

        print("\n--- APERÇU DU RAPPORT ---\n")
        content = final_state.final_report.get("report_content", "")
        print(content[:3000])
        if len(content) > 3000:
            print(f"\n... (rapport complet dans {report_path})")
    else:
        print("\nERREUR : Le rapport n'a pas pu être généré.")
        print(f"Détails : {final_state.final_report}")


if __name__ == "__main__":
    main()
