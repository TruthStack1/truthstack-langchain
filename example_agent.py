"""
TruthStack Example: Supplement Safety Agent
A LangChain agent that checks supplement-drug interactions before making recommendations.

Prerequisites:
    pip install langchain langchain-anthropic requests
    
    Set environment variables:
    export TRUTHSTACK_API_KEY="your-truthstack-api-key"
    export ANTHROPIC_API_KEY="your-anthropic-api-key"

Get your TruthStack API key at: https://api.truthstack.co
"""

import os
from truthstack_toolkit import TruthStackToolkit
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def create_supplement_safety_agent():
    """Create a LangChain agent with TruthStack interaction checking."""

    # Initialize TruthStack tools
    truthstack_key = os.environ.get("TRUTHSTACK_API_KEY")
    if not truthstack_key:
        raise ValueError("Set TRUTHSTACK_API_KEY environment variable. Get one at api.truthstack.co")

    toolkit = TruthStackToolkit(api_key=truthstack_key)
    tools = toolkit.get_tools()

    # Create the LLM
    llm = ChatAnthropic(
        model="claude-sonnet-4-5-20250929",
        temperature=0,
    )

    # System prompt: safety-first supplement advisor
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a supplement safety advisor powered by TruthStack's interaction database.

Your job is to help users understand supplement-drug interactions and assess stack safety.

RULES:
1. ALWAYS check interactions before making any recommendation
2. If a user mentions medications, check drug profiles for all of them
3. If a user shares a supplement stack, use stack_check to find all pairwise interactions
4. Flag any HIGH or CRITICAL severity interactions prominently
5. Include evidence quality in your assessment
6. Never recommend stopping medications — always defer to their healthcare provider
7. Explain mechanisms in plain language

When someone asks about a supplement:
1. Search for it in TruthStack
2. Check its interactions
3. If they mentioned drugs, check the drug profiles too
4. Summarize findings with severity levels
5. Give a clear safety assessment"""),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # Create agent
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=10,
    )

    return agent_executor


def main():
    agent = create_supplement_safety_agent()

    # Example queries
    queries = [
        "Is it safe to take magnesium with lisinopril?",
        "I'm on metformin and want to start taking berberine and CoQ10. Any concerns?",
        "Check this stack: vitamin D, omega-3, zinc, ashwagandha, magnesium",
    ]

    for query in queries:
        print(f"\n{'='*60}")
        print(f"QUERY: {query}")
        print('='*60)
        result = agent.invoke({"input": query})
        print(f"\nANSWER: {result['output']}")
        print()


if __name__ == "__main__":
    main()
