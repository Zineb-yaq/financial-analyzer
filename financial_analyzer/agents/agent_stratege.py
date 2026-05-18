"""
agents/agent_stratege.py
Agent 3 : Stratège
Role : Interprète les tendances, identifie risques et opportunités,
       formule des recommandations stratégiques concrètes.
"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from llama_index.core import VectorStoreIndex


REACT_PROMPT_TEMPLATE = """Tu es un directeur financier (CFO) expérimenté avec 20 ans d'expérience
dans les entreprises tech en Afrique du Nord. Tu formules des recommandations stratégiques
concrètes et actionnables basées sur l'analyse financière.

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
Final Answer: tes recommandations stratégiques structurées

Question: {input}
{agent_scratchpad}"""


def create_stratege_agent(index: VectorStoreIndex, llm_model: str = "mistral"):
    """
    Crée l'agent stratège avec ses outils d'analyse stratégique.
    """
    query_engine = index.as_query_engine(
        similarity_top_k=6,
        response_mode="tree_summarize",
    )

    def analyze_risks(domain: str) -> str:
        """Analyse les risques financiers."""
        response = query_engine.query(
            f"Quels sont les risques financiers liés à {domain} pour TechMaroc ? "
            f"Base-toi sur les données des rapports et les commentaires de la direction."
        )
        return str(response)

    def analyze_opportunities(domain: str) -> str:
        """Analyse les opportunités de croissance."""
        response = query_engine.query(
            f"Quelles sont les opportunités de croissance identifiées pour {domain} ? "
            f"Considère les tendances sectorielles et les performances récentes."
        )
        return str(response)

    def get_strategic_context(topic: str) -> str:
        """Récupère le contexte stratégique depuis les documents."""
        response = query_engine.query(
            f"Quelles informations stratégiques importantes concernent {topic} dans les rapports ?"
        )
        return str(response)

    def benchmark_strategic_position(aspect: str) -> str:
        """Évalue la position stratégique vs le marché."""
        response = query_engine.query(
            f"Comment TechMaroc se positionne-t-elle sur {aspect} par rapport au secteur ? "
            f"Quels sont ses avantages compétitifs ou faiblesses ?"
        )
        return str(response)

    tools = [
        Tool(
            name="analyze_risks",
            func=analyze_risks,
            description=(
                "Analyse les risques financiers sur un domaine spécifique. "
                "Input: le domaine de risque (ex: 'liquidité', 'endettement', 'recouvrement')."
            ),
        ),
        Tool(
            name="analyze_opportunities",
            func=analyze_opportunities,
            description=(
                "Identifie les opportunités de croissance sur un domaine. "
                "Input: le domaine (ex: 'SaaS', 'international', 'marges', 'recrutement')."
            ),
        ),
        Tool(
            name="get_strategic_context",
            func=get_strategic_context,
            description=(
                "Récupère les informations stratégiques contextuelles des rapports. "
                "Input: le sujet stratégique à investiguer."
            ),
        ),
        Tool(
            name="benchmark_strategic_position",
            func=benchmark_strategic_position,
            description=(
                "Évalue la position compétitive de TechMaroc sur un aspect donné. "
                "Input: l'aspect à évaluer (ex: 'marges', 'croissance', 'efficacité opérationnelle')."
            ),
        ),
    ]

    llm = ChatOllama(model=llm_model, temperature=0.1)
    prompt = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=10,
        handle_parsing_errors=True,
    )

    return agent_executor


def run_stratege(agent_executor: AgentExecutor, comparison_context: dict) -> dict:
    """
    Lance l'analyse stratégique basée sur les comparaisons précédentes.
    """
    print("\n" + "="*60)
    print("AGENT 3 : STRATÈGE")
    print("="*60)

    comparison_output = comparison_context.get("raw_output", "")

    query = f"""
    En te basant sur cette analyse comparative :
    {comparison_output[:2000]}

    Formule une analyse stratégique complète pour TechMaroc S.A. :

    SECTION 1 - RISQUES IDENTIFIÉS :
    - Liste chaque risque avec son niveau (Élevé / Moyen / Faible)
    - Explique l'impact potentiel de chaque risque
    - Priorise les risques par urgence

    SECTION 2 - OPPORTUNITÉS IDENTIFIÉES :
    - Liste chaque opportunité avec son potentiel
    - Justifie chaque opportunité avec des données concrètes
    - Priorise par impact business

    SECTION 3 - RECOMMANDATIONS STRATÉGIQUES (5 recommandations minimum) :
    Pour chaque recommandation :
    - Action concrète à mener
    - Objectif chiffré (ex: réduire DSO de 65 à 55 jours d'ici Q1 2025)
    - Délai de mise en oeuvre (court terme < 3 mois, moyen terme 3-6 mois)
    - Impact attendu sur les KPIs

    SECTION 4 - PRIORITÉS Q4 2024 :
    - Top 3 actions immédiates à lancer

    Base-toi sur les données réelles des rapports, pas sur des généralités.
    """

    result = agent_executor.invoke({"input": query})
    output = result.get("output", "")

    print(f"\n[Stratège] Recommandations stratégiques formulées.")

    strategic_result = {
        "agent": "stratege",
        "status": "completed",
        "raw_output": output,
        "previous_context": comparison_context,
    }

    return strategic_result
