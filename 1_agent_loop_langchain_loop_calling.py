from unittest import result

from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "gpt-4o-mini"

# --------- TOOLS (LangChain @tool decorator) ---------
@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalogue.

    Available product categories:
    laptop, headphones, keyboard.

    Each category represents a single product with a fixed price.
    No specific brand or model is required.

    Args:
        product: One of: 'laptop', 'headphones', or 'keyboard'.
    """
    print(f"    >> Executing get_product_price (product= '{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0.0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount (price= '{price}, discount_tier= '{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


@traceable(name="LangChain Agent Loop.")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    llm = init_chat_model(f"openai:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catalogue tool "
                "and a discount tool.\n\n"
                "STRICT RULES: you must follow theses exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You must call the get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price - DO NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user explicitly specifies a discount tier, "
                "use that tier directly without asking for confirmation. "
                "Only ask for clarification if no discount tier is specified.\n"
                "5. Product names refer to catalogue categories, "
                "not specific brands or models. "
                "If the user mentions a valid category, "
                "use it directly without asking for clarification.\n "
            )
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS+1):
        print(f"\n--- Iteration {iteration} ---")

        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # if no tool calls, this is the final answer
        if not tool_calls:
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # Process only the FIRST tool call - force one tool per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"  [Tool Selected] {tool_name} with args: {tool_args}]")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found.")

        observation = tool_to_use.invoke(tool_args)
        print(f"  [Tool Observation] {observation}")

        messages.append(ai_message)
        messages.append(ToolMessage(tool_call_id=tool_call_id,
                                    content=str(observation))
                        )

    print("ERROR: Max iterations reached without a final answer.")
    return None


if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")