from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)
from langsmith import traceable

MAX_ITERATIONS = 10


# =====================
# TOOLS
# =====================

@tool
def get_food_price(item: str) -> float:
    """Get price of food item"""

    menu = {
        "pizza": 299,
        "burger": 149,
        "pasta": 249,
        "fries": 99,
        "cold coffee": 149
    }

    return menu.get(item.lower(), 0)


@tool
def check_availability(item: str) -> str:
    """Check food availability"""

    available = [
        "pizza",
        "burger",
        "pasta",
        "fries",
        "cold coffee"
    ]

    if item.lower() in available:
        return "Available"

    return "Out of Stock"


@tool
def apply_coupon(
    price: float,
    coupon_code: str
) -> float:
    """Apply coupon discount"""

    coupons = {
        "SAVE10": 10,
        "SAVE20": 20,
        "SAVE30": 30
    }

    discount = coupons.get(
        coupon_code.upper(),
        0
    )

    return round(
        price * (1 - discount / 100),
        2
    )


# =====================
# AGENT
# =====================

@traceable(name="Food Agent")
def run_agent(question: str):

    tools = [
        get_food_price,
        check_availability,
        apply_coupon
    ]

    tools_dict = {
        t.name: t
        for t in tools
    }

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(
            content="""
You are a food ordering assistant.

Rules:

1. Never guess prices.
2. Always call get_food_price.
3. Never calculate discounts yourself.
4. Always use apply_coupon.
5. Use tools whenever needed.
"""
        ),
        HumanMessage(content=question)
    ]

    for _ in range(MAX_ITERATIONS):

        ai_message = llm_with_tools.invoke(
            messages
        )

        if not ai_message.tool_calls:
            return ai_message.content

        tool_call = ai_message.tool_calls[0]

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        observation = (
            tools_dict[tool_name]
            .invoke(tool_args)
        )

        messages.append(ai_message)

        messages.append(
            ToolMessage(
                content=str(observation),
                tool_call_id=tool_call["id"]
            )
        )

    return "Max iterations reached."