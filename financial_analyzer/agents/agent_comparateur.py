"""
agents/agent_comparateur.py
Agent 2 : Comparateur
Role : Compare les KPIs entre trimestres et avec les benchmarks sectoriels.
Identifie les écarts significatifs et les tendances.
"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from llama_index.core import VectorStoreIndex


REACT_PROMPT_TEMPLATE = """Tu es un analyste financier expert en comparaison et analyse d'écarts.
Tu compares des KPIs entre périodes et avec des benchmarks sectoriels.
Tu identifies les tendances, écarts significatifs, signaux positifs et signaux d'alerte.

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
Final Answer: ton analyse comparative complète

Question: {input}
{agent_scratchpad}"""


def create_comparateur_agent(index: VectorStoreIndex, llm_model: str = "mistral"):
    """
    Crée l'agent comparateur avec ses outils d'analyse.
    """
    query_engine = index.as_query_engine(
        similarity_top_k=8,
        response_mode="tree_summarize",
    )

    def compare_periods(query: str) -> str:
        """Compare les données entre périodes."""
        response = query_engine.query(
            f"Compare les données financières entre trimestres pour : {query}. "
            f"Donne les valeurs de Q1, Q2 et Q3 2024 et calcule les variations en %."
        )
        return str(response)

    def compare_benchmarks(metric: str) -> str:
        """Compare une métrique avec les benchmarks sectoriels."""
        response = query_engine.query(
            f"Compare la valeur de {metric} de TechMaroc avec les benchmarks sectoriels. "
            f"Est-ce au-dessus ou en-dessous de la moyenne du secteur ?"
        )
        return str(response)

    def detect_anomalies(query: str) -> str:
        """Détecte les anomalies ou variations significatives."""
        response = query_engine.query(
            f"Y a-t-il des variations ou anomalies significatives concernant : {query} ? "
            f"Identifie les écarts supérieurs à 10% entre trimestres."
        )
        return str(response)

    def search_context(query: str) -> str:
        """Recherche de contexte explicatif dans les commentaires direction."""
        response = query_engine.query(
            f"Selon les commentaires de la direction, quelle est l'explication pour : {query} ?"
        )
        return str(response)

    tools = [
        Tool(
            name="compare_periods",
            func=compare_periods,
            description=(
                "Compare une métrique financière entre les trimestres Q1, Q2 et Q3 2024. "
                "Input: la métrique à comparer (ex: 'chiffre d affaires', 'marge nette', 'DSO')."
            ),
        ),
        Tool(
            name="compare_benchmarks",
            func=compare_benchmarks,
            description=(
                "Compare une métrique de TechMaroc avec les benchmarks sectoriels. "
                "Input: nom de la métrique."
            ),
        ),
        Tool(
            name="detect_anomalies",
            func=detect_anomalies,
            description=(
                "Détecte les variations ou anomalies significatives sur une métrique. "
                "Input: la métrique ou le domaine à analyser."
            ),
        ),
        Tool(
            name="search_context",
            func=search_context,
            description=(
                "Cherche les explications de la direction pour une variation observée. "
                "Input: la variation ou le phénomène à expliquer."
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
        max_iterations=10,
        handle_parsing_errors=True,
    )

    return agent_executor


def run_comparateur(agent_executor: AgentExecutor, extraction_context: dict) -> dict:
    """
    Lance l'analyse comparative en utilisant le contexte de l'agent extracteur.
    """
    print("\n" + "="*60)
    print("AGENT 2 : COMPARATEUR")
    print("="*60)

    raw_data = extraction_context.get("raw_output", "")

    query = f"""
    En utilisant les données extraites et les benchmarks sectoriels :

    Contexte de l'extraction précédente :
    {raw_data[:2000]}

    Effectue une analyse comparative complète :

    1. EVOLUTION TRIMESTRIELLE (Q1 vs Q2 vs Q3 2024) :
       - Variation du CA en % entre chaque trimestre
       - Evolution des marges (EBITDA, opérationnelle, nette)
       - Tendance du DSO
       - Evolution de la trésorerie
       - Evolution du ROE et ROA

    2. COMPARAISON AVEC BENCHMARKS SECTORIELS :
       - Les marges de TechMaroc vs moyennes sectorielles
       - Le DSO vs moyenne sectorielle
       - Le ROE vs moyenne sectorielle
       - L'endettement vs sectoriel

    3. SIGNAUX POSITIFS identifiés

    4. SIGNAUX D'ALERTE identifiés (variations > 10% ou métriques hors normes)

    Sois précis avec des chiffres et des pourcentages de variation.
    """

    result = agent_executor.invoke({"input": query})
    output = result.get("output", "")

    print(f"\n[Comparateur] Analyse comparative terminée.")

    comparison_result = {
        "agent": "comparateur",
        "status": "completed",
        "raw_output": output,
        "previous_context": extraction_context,
    }

    return comparison_result
