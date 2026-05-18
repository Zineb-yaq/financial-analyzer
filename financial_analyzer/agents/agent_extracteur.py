"""
agents/agent_extracteur.py
Agent 1 : Extracteur de KPIs
Role : Parse les rapports financiers via RAG et extrait les KPIs clés structurés.
"""

import json
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from llama_index.core import VectorStoreIndex


SYSTEM_PROMPT = """Tu es un analyste financier expert spécialisé dans l'extraction de KPIs.
Tu extrais des données financières précises depuis des rapports et les retournes en JSON structuré.
Tu utilises TOUJOURS l'outil RAG pour rechercher les données avant de répondre.
Tu ne génères JAMAIS de chiffres inventés. Si une donnée est absente, tu indiques "N/A".
"""

REACT_PROMPT_TEMPLATE = """Tu es un analyste financier expert. Réponds aux questions en utilisant les outils disponibles.

Outils disponibles:
{tools}

Noms des outils: {tool_names}

Format de réponse:
Thought: réfléchis à l'étape suivante
Action: nom_de_l_outil
Action Input: ce que tu envoies à l'outil
Observation: résultat de l'outil
... (répète si nécessaire)
Thought: j'ai maintenant les informations nécessaires
Final Answer: ta réponse finale en JSON structuré

Question: {input}
{agent_scratchpad}"""


def create_extracteur_agent(index: VectorStoreIndex, llm_model: str = "mistral"):
    """
    Crée l'agent extracteur avec ses outils RAG.
    """
    from llama_index.core import VectorStoreIndex

    query_engine = index.as_query_engine(
        similarity_top_k=6,
        response_mode="tree_summarize",
    )

    # Tool 1 : recherche RAG générale
    def rag_search(query: str) -> str:
        response = query_engine.query(query)
        return str(response)

    # Tool 2 : extraction KPIs spécifiques
    def extract_kpis(period: str) -> str:
        query = f"""
        Extrait TOUS les KPIs financiers pour la période {period} :
        - Chiffre d'affaires total et par segment
        - EBITDA et marge EBITDA
        - Résultat net et marge nette
        - Marge opérationnelle
        - Trésorerie
        - Ratio de liquidité générale
        - Ratio d'endettement D/E
        - ROE, ROA
        - DSO (Days Sales Outstanding)
        - Effectif total
        Retourne les valeurs exactes avec leurs unités.
        """
        response = query_engine.query(query)
        return str(response)

    # Tool 3 : recherche de tendances
    def search_trends(metric: str) -> str:
        query = f"Evolution et tendance de {metric} sur tous les trimestres disponibles"
        response = query_engine.query(query)
        return str(response)

    tools = [
        Tool(
            name="rag_search",
            func=rag_search,
            description=(
                "Recherche sémantique dans les rapports financiers. "
                "Utilise pour toute question sur les données financières. "
                "Input: une question en langage naturel."
            ),
        ),
        Tool(
            name="extract_kpis",
            func=extract_kpis,
            description=(
                "Extrait tous les KPIs financiers d'une période donnée. "
                "Input: la période (ex: 'Q1 2024', 'Q2 2024', 'Q3 2024')."
            ),
        ),
        Tool(
            name="search_trends",
            func=search_trends,
            description=(
                "Cherche l'évolution d'une métrique sur les trimestres. "
                "Input: nom de la métrique (ex: 'chiffre d affaires', 'marge nette', 'DSO')."
            ),
        ),
    ]

    llm = ChatOllama(model=llm_model, temperature=0)

    prompt = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=8,
        handle_parsing_errors=True,
    )

    return agent_executor


def run_extracteur(agent_executor: AgentExecutor) -> dict:
    """
    Lance l'extraction complète des KPIs sur tous les trimestres.
    """
    print("\n" + "="*60)
    print("AGENT 1 : EXTRACTEUR DE KPIs")
    print("="*60)

    query = """
    Extrais tous les KPIs financiers disponibles pour CHAQUE trimestre (Q1 2024, Q2 2024, Q3 2024).
    Pour chaque trimestre, fournis :
    - Chiffre d'affaires (MAD)
    - Marge EBITDA (%)
    - Marge nette (%)
    - Marge opérationnelle (%)
    - Trésorerie (MAD)
    - DSO (jours)
    - ROE (%)
    - Ratio D/E
    - Effectif

    Retourne un JSON structuré avec les données de chaque trimestre.
    Inclus aussi les benchmarks sectoriels si disponibles.
    """

    result = agent_executor.invoke({"input": query})
    output = result.get("output", "")

    print(f"\n[Extracteur] Résultat brut obtenu.")

    # Structuration de sortie pour l'orchestrateur
    extraction_result = {
        "agent": "extracteur",
        "status": "completed",
        "raw_output": output,
        "periods_analyzed": ["Q1 2024", "Q2 2024", "Q3 2024"],
    }

    return extraction_result
