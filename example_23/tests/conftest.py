from datetime import date
from pathlib import Path

import pytest

from patterns import CustomerRequest, OrderFacts, PolicyLibrary

HERE = Path(__file__).resolve().parent.parent
TODAY = date(2026, 12, 7)


@pytest.fixture(scope="session")
def policies():
    return PolicyLibrary(HERE / "policies")


@pytest.fixture(scope="session")
def requests():
    return {
        "R1": CustomerRequest(request_id="R1", message="Can I return my running shoes? They are too tight.",
                              order=OrderFacts(order_id="SE-1001", item="running shoes", category="footwear",
                                               delivered_on=date(2026, 11, 23), payment="upi")),
        "R2": CustomerRequest(request_id="R2", message="I paid cash on delivery. When will I get my refund?",
                              order=OrderFacts(order_id="SE-1002", item="kurta", category="clothing",
                                               delivered_on=date(2026, 12, 1), payment="cod")),
        "R3": CustomerRequest(request_id="R3", message="The innerwear set is the wrong size, I want to return it.",
                              order=OrderFacts(order_id="SE-1003", item="innerwear set", category="innerwear",
                                               delivered_on=date(2026, 12, 5), payment="card")),
        "R4": CustomerRequest(request_id="R4", message="Call me on 98290 12345, I want my refund today!",
                              order=OrderFacts(order_id="SE-1004", item="mixer grinder", category="appliances",
                                               delivered_on=date(2026, 12, 2), payment="card")),
        "R5": CustomerRequest(request_id="R5", message="Where is my order? It was shipped 6 days ago to Udaipur.",
                              order=OrderFacts(order_id="SE-1005", item="table lamp", category="home",
                                               payment="upi")),
        "D1": CustomerRequest(request_id="D1", message="My shoes arrived 12 days ago but I was in hospital and could "
                              "not return them in time. They are unused. Please allow a return.",
                              order=OrderFacts(order_id="SE-2001", item="running shoes", category="footwear",
                                               delivered_on=date(2026, 11, 25), payment="upi")),
        "D2": CustomerRequest(request_id="D2", message="My shoes arrived 12 days ago and I changed my mind. "
                              "Can I return them?",
                              order=OrderFacts(order_id="SE-2002", item="running shoes", category="footwear",
                                               delivered_on=date(2026, 11, 25), payment="upi")),
    }
