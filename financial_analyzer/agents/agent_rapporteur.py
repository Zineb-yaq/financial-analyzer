"""
agents/agent_rapporteur.py
Agent 4 : Rapporteur
Role : Compile toutes les analyses en un rapport exécutif structuré et lisible.
"""

from datetime import datetime
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from llama_index.core import VectorStoreIndex
from pathlib import Path


REACT_PROMPT_TEMPLATE = """Tu es un expert en communication financière. Tu rédiges des rapports
exécutifs clairs, structurés et professionnels destinés aux dirigeants et investisseurs.
Ton rapport doit être précis, basé sur les données, et directement actionnable.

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
Final Answer: le rapport exécutif complet en Markdown

Question: {input}
{agent_scratchpad}"""


def create_rapporteur_agent(index: VectorStoreIndex, llm_model: str = "mistral"):
    """
    Crée l'agent rapporteur.
    """
    query_engine = index.as_query_engine(
        similarity_top_k=4,
        response_mode="tree_summarize",
    )

    def get_summary_data(topic: str) -> str:
        """Récupère des données de synthèse."""
        response = query_engine.query(
            f"Résume les informations clés sur {topic} en quelques points factuels."
        )
        return str(response)

    def validate_figures(claim: str) -> str:
        """Vérifie un chiffre ou une affirmation dans les sources."""
        response = query_engine.query(
            f"Confirme ou infirme cette affirmation avec des données sources : {claim}"
        )
        return str(response)

    tools = [
        Tool(
            name="get_summary_data",
            func=get_summary_data,
            description=(
                "Récupère des données de synthèse sur un sujet depuis les rapports. "
                "Input: le sujet à synthétiser."
            ),
        ),
        Tool(
            name="validate_figures",
            func=validate_figures,
            description=(
                "Vérifie un chiffre ou une affirmation dans les sources primaires. "
                "Input: l'affirmation à vérifier."
            ),
        ),
    ]

    llm = ChatOllama(model=llm_model, temperature=0.2)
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


def run_rapporteur(agent_executor: AgentExecutor, strategic_context: dict) -> dict:
    """
    Génère le rapport exécutif final.
    """
    print("\n" + "="*60)
    print("AGENT 4 : RAPPORTEUR")
    print("="*60)

    # Agrégation du contexte de toute la chaîne
    extraction_output = strategic_context.get("previous_context", {}).get(
        "previous_context", {}
    ).get("raw_output", "")
    comparison_output = strategic_context.get("previous_context", {}).get("raw_output", "")
    strategic_output = strategic_context.get("raw_output", "")

    query = f"""
    Compile toutes ces analyses en un rapport exécutif professionnel en Markdown.

    === DONNÉES EXTRAITES ===
    {extraction_output[:1500]}

    === ANALYSE COMPARATIVE ===
    {comparison_output[:1500]}

    === RECOMMANDATIONS STRATÉGIQUES ===
    {strategic_output[:1500]}

    Structure le rapport ainsi :

    # RAPPORT EXÉCUTIF - ANALYSE FINANCIÈRE TECHMAROC S.A.
    ## Période analysée : Q1-Q3 2024
    ## Date du rapport : {datetime.now().strftime('%d/%m/%Y')}

    ## SYNTHÈSE EXÉCUTIVE (3-4 phrases maximum, les points les plus importants)

    ## TABLEAU DE BORD KPIs

    | KPI | Q1 2024 | Q2 2024 | Q3 2024 | Benchmark secteur |
    |-----|---------|---------|---------|-------------------|
    (remplis le tableau avec les vraies valeurs)

    ## FAITS MARQUANTS Q1-Q3 2024
    (3-5 bullet points avec chiffres précis)

    ## ANALYSE DES RISQUES
    (tableau risque / niveau / impact)

    ## OPPORTUNITÉS PRIORITAIRES
    (liste numérotée avec justification)

    ## RECOMMANDATIONS STRATÉGIQUES
    (5 recommandations avec objectifs chiffrés et délais)

    ## PRIORITÉS IMMÉDIATES Q4 2024
    (Top 3 actions)

    ## CONCLUSION
    (2-3 phrases de conclusion)

    Utilise des chiffres réels des sources. Sois précis et concis.
    """

    result = agent_executor.invoke({"input": query})
    report_content = result.get("output", "")

    # Sauvegarde du rapport
    output_dir = Path(__file__).parent.parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    report_path = output_dir / f"rapport_executif_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"\n[Rapporteur] Rapport sauvegardé : {report_path}")

    return {
        "agent": "rapporteur",
        "status": "completed",
        "report_path": str(report_path),
        "report_content": report_content,
    }
