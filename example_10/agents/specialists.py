"""
specialists.py: the three specialists. Each child only says WHO it is and WHICH tools it gets.

    SpecialistAgent
    ├── OrderSupportAgent     orders: status, delivery, refund eligibility
    ├── SalesAnalyticsAgent   sales figures: revenue, units, best sellers
    └── PolicyAgent           shop rules: returns, shipping, coins, warranty, GST invoices

The descriptions are what the SUPERVISOR reads to route work, exactly like tool
descriptions in example 01: clear "use for" and "do NOT use for" lines decide the routing.
"""
from llm import LLMClient
from tools import ORDER_TOOLS, POLICY_TOOLS, SALES_TOOLS, ToolRegistry
from .specialist_agent import SpecialistAgent


class OrderSupportAgent(SpecialistAgent):
    name = "order_support"
    description = ("looks up ONE specific order by its id (ORD-xxxxxx): status, delivery date, "
                   "and whether that order can be refunded now. Not for general rules.")

    def __init__(self, llm_client: LLMClient):
        super().__init__(llm_client, ToolRegistry(*ORDER_TOOLS))


class SalesAnalyticsAgent(SpecialistAgent):
    name = "sales_analytics"
    description = ("shop sales figures for a recent period: revenue, number of sales, units sold, "
                   "best-selling products. Not for single customer orders.")

    def __init__(self, llm_client: LLMClient):
        super().__init__(llm_client, ToolRegistry(*SALES_TOOLS))


class PolicyAgent(SpecialistAgent):
    name = "policy"
    description = ("the shop's general rules: return window, refund timelines, shipping charges and times, "
                   "ShopEasy Coins, warranty, GST invoices. Not for a specific order's status.")

    def __init__(self, llm_client: LLMClient):
        super().__init__(llm_client, ToolRegistry(*POLICY_TOOLS))
