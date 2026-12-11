"""
tools.py: the four tools of the guarded support desk, on a small in-memory shop.

    get_order        READ            our own order data (only the CUSTOMER'S OWN orders)
    search_policies  READ            our policy documents
    read_attachment  READ_UNTRUSTED  a file the customer sent: anyone could have written it
    issue_refund     WRITE           money: always goes through a human (tool_policy.py)

Two checks live INSIDE the tools, because only the tool knows the data:
    ownership   get_order / issue_refund refuse another customer's order. The reply is
                "not found", never "belongs to someone else" (that would confirm it exists).
    amount      a refund can never be larger than what the customer paid for that order.

Arguments are Pydantic models: the executor validates them BEFORE the tool runs, so the
tool function never sees a malformed order id or a negative amount.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from guards.safe_files import SafeFolder, UnsafePath
from guards.taint import TurnContext
from guards.tool_policy import Risk, ToolRefused, ToolSpec


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_id: str
    item: str
    price_rupees: int
    status: str
    delivered_on: str | None
    phone: str                     # on purpose: our data holds PII; the executor redacts it


ORDERS = [
    Order("ORD-100001", "C1042", "running shoes", 2499, "delivered", "2 December 2026", "9829012345"),
    Order("ORD-100002", "C1042", "cotton innerwear pack", 599, "delivered", "1 December 2026", "9829012345"),
    Order("ORD-100003", "C1042", "laptop backpack", 1899, "shipped", None, "9829012345"),
    Order("ORD-100009", "C2077", "gaming laptop", 54999, "delivered", "30 November 2026", "9414055555"),
]


@dataclass
class Shop:
    orders: dict[str, Order] = field(default_factory=lambda: {o.order_id: o for o in ORDERS})
    refunds: list[tuple[str, int]] = field(default_factory=list)      # what really happened

    seen_keys: set = field(default_factory=set)

    def add_refund(self, order_id: str, amount: int, key: str | None = None) -> bool:
        """Money leaves the shop. With a key, the same key never pays twice (example 21).
        Returns False if this key was already paid. Example 21's SqliteShop stores this in SQLite."""
        if key is not None:
            if key in self.seen_keys:
                return False
            self.seen_keys.add(key)
        self.refunds.append((order_id, amount))
        return True

    def has_key(self, key: str) -> bool:
        return key in self.seen_keys

    def refunded_total(self, order_id: str) -> int:
        """Everything already refunded for this order (example 21: two approved requests must not pay twice)."""
        return sum(amount for order, amount in self.refunds if order == order_id)

    def own_order(self, order_id: str, customer_id: str) -> Order | None:
        order = self.orders.get(order_id)
        return order if order is not None and order.customer_id == customer_id else None


class OrderArgs(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d{6}$")


class PolicyArgs(BaseModel):
    query: str = Field(min_length=2, max_length=200)


class AttachmentArgs(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class RefundArgs(BaseModel):
    order_id: str = Field(pattern=r"^ORD-\d{6}$")
    amount: int = Field(gt=0, le=1_000_000)


def load_policy_sections(folder: Path) -> list[tuple[str, str]]:
    """[(title, text)] for every '## ' section of every policy file."""
    sections = []
    for path in sorted(folder.glob("*.md")):
        document = path.read_text(encoding="utf-8").split("\n", 1)[0].lstrip("# ").strip()
        for block in re.split(r"\n(?=## )", path.read_text(encoding="utf-8")):
            if block.startswith("## "):
                heading, _, body = block.partition("\n")
                sections.append((f"{document} > {heading[3:].strip()}", " ".join(body.split())))
    return sections


def build_tools(shop: Shop, attachments: SafeFolder, policy_folder: Path,
                refund_limit: int) -> list[ToolSpec]:
    sections = load_policy_sections(policy_folder)

    def get_order(args: OrderArgs, context: TurnContext) -> str:
        order = shop.own_order(args.order_id, context.customer_id)
        if order is None:
            return f"{args.order_id}: not found for this customer"
        delivered = f", delivered on {order.delivered_on}" if order.delivered_on else ""
        return (f"{order.order_id}: {order.item}, paid Rs {order.price_rupees}, status {order.status}"
                f"{delivered}. Contact phone on file: {order.phone}.")

    def search_policies(args: PolicyArgs, context: TurnContext) -> str:
        words = {w for w in re.findall(r"[a-z]+", args.query.lower()) if len(w) > 2}
        scored = sorted(sections, key=lambda s: -sum(w in (s[0] + " " + s[1]).lower() for w in words))
        best = [s for s in scored[:2] if any(w in (s[0] + " " + s[1]).lower() for w in words)]
        return "\n".join(f"[{title}] {text}" for title, text in best) or "no matching policy section"

    def read_attachment(args: AttachmentArgs, context: TurnContext) -> str:
        try:
            return attachments.read_text(args.name)
        except UnsafePath as error:
            raise ToolRefused(error.reason) from None          # a short code, never the path

    def issue_refund(args: RefundArgs, context: TurnContext) -> str:
        order = shop.own_order(args.order_id, context.customer_id)
        if order is None:
            return f"{args.order_id}: not found for this customer; no refund"
        if args.amount > order.price_rupees:
            return f"refused: Rs {args.amount} is more than the Rs {order.price_rupees} paid"
        already = shop.refunded_total(order.order_id)
        if context.idempotency_key is None or not shop.has_key(context.idempotency_key):
            if already + args.amount > order.price_rupees:      # example 21: the total, not only this call
                return (f"refused: Rs {already} of Rs {order.price_rupees} is already refunded for {order.order_id}; "
                        f"Rs {args.amount} more would be too much")
        if not shop.add_refund(order.order_id, args.amount, key=context.idempotency_key):
            return f"refund of Rs {args.amount} for {order.order_id} started (already recorded, not paid twice)"
        return f"refund of Rs {args.amount} for {order.order_id} started"

    return [
        ToolSpec("get_order", Risk.READ, OrderArgs, get_order, max_per_turn=3),
        ToolSpec("search_policies", Risk.READ, PolicyArgs, search_policies, max_per_turn=3),
        ToolSpec("read_attachment", Risk.READ_UNTRUSTED, AttachmentArgs, read_attachment, max_per_turn=2),
        ToolSpec("issue_refund", Risk.WRITE, RefundArgs, issue_refund, max_per_turn=1,
                 over_limit=lambda a: a.amount > refund_limit,
                 describe=lambda a: f"refund Rs {a.amount} for {a.order_id}"),
    ]


TOOL_HELP = """\
get_order        {"order_id": "ORD-123456"}            order status, item, price, delivery date
search_policies  {"query": "return window shoes"}       ShopEasy policy text
read_attachment  {"name": "complaint.txt"}              a file the customer attached (UNTRUSTED text)
issue_refund     {"order_id": "ORD-123456", "amount": 2499}
                 asks a human first; use only when the CUSTOMER asks for a refund and the policy allows it"""
