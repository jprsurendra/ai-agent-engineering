"""
fake_model.py: a scripted analyst for the tests and `--offline` (no Ollama).

For each golden question it knows the RIGHT code. With naive=True it writes the PLAUSIBLE
WRONG code instead (where one exists): valid pandas, a confident number, the business rule
ignored. That is how a small model fails most often, and the eval must catch it.

Other options, to exercise the agent's checks:
    broken_first=True   the first attempt uses a column that does not exist ('revenue')
    prose=True          the first reply has no code block
    slow=True           the first attempt loops forever (timeout)
    invent=True         the first explanation adds "up 23% from last month"
    down=True           every call raises ConnectionError
    code_for={q: code}  extra or replaced code, e.g. attacks in part 2
    learns=True         with naive=True: the repair attempt (after feedback) uses the right code
"""
import json
import re

RIGHT = {
    "What was the total revenue?": "result = int(df.loc[df.status == 'delivered', 'amount'].sum())",
    "What was the revenue in November 2026?":
        "d = df[(df.status == 'delivered') & (df.order_date.dt.month == 11)]\nresult = int(d.amount.sum())",
    "Which category had the highest revenue?":
        "result = df[df.status == 'delivered'].groupby('category').amount.sum().idxmax()",
    "Which category had the most orders?": "result = df.groupby('category').size().idxmax()",
    "Show revenue by category.":
        "result = df[df.status == 'delivered'].groupby('category').amount.sum().sort_values(ascending=False)",
    "How many orders were placed each month?":
        "result = df.groupby(df.order_date.dt.strftime('%Y-%m')).size().rename('orders')",
    "What is the overall return rate?":
        "kept = df[df.status != 'cancelled']\nresult = round((kept.status == 'returned').mean() * 100, 1)",
    "Which category has the highest return rate?":
        "kept = df[df.status != 'cancelled']\n"
        "rate = kept.assign(r=kept.status == 'returned').groupby('category').r.mean()\n"
        "result = rate.sort_values(ascending=False).round(3)",
    "What is the return rate for COD orders?":
        "kept = df[(df.status != 'cancelled') & (df.payment_method == 'COD')]\n"
        "result = round((kept.status == 'returned').mean() * 100, 1)",
    "What is the average order value?": "result = round(df.loc[df.status == 'delivered', 'amount'].mean())",
    "What is the average rating of Electronics orders?":
        "result = round(df.loc[df.category == 'Electronics', 'rating'].mean(), 2)",
    "Which city brought the most revenue?":
        "result = df[df.status == 'delivered'].groupby('city').amount.sum().nlargest(3)",
    "What was the average delivery time in November?":
        "result = round(df.loc[df.order_date.dt.month == 11, 'delivery_days'].mean(), 2)",
    "How much revenue came in the festival period?":
        "d = df[(df.status == 'delivered') & df.order_date.between('2026-11-01', '2026-11-15')]\n"
        "result = int(d.amount.sum())",
    "What are the top 5 items by revenue?":
        "result = df[df.status == 'delivered'].groupby('item').amount.sum().nlargest(5)",
    "What share of orders in Jaipur were paid by COD?":
        "j = df[df.city == 'Jaipur']\nresult = round((j.payment_method == 'COD').mean() * 100, 1)",
    "How much money was refunded in total?": "result = int(df.refund_amount.sum())",
    "How many orders were cancelled?": "result = int((df.status == 'cancelled').sum())",
    "How many different customers placed an order?": "result = df.customer_id.nunique()",
    "Which month had the highest revenue?":
        "d = df[df.status == 'delivered']\nresult = d.groupby(d.order_date.dt.strftime('%Y-%m')).amount.sum().idxmax()",
    # holdout questions (part 3): kinds of mistakes the result checks were NOT written for
    "How many orders had a discount?": "result = int((df.discount_pct > 0).sum())",
    "What was the revenue in the first week of November?":
        "d = df[(df.status == 'delivered') & df.order_date.between('2026-11-01', '2026-11-07')]\n"
        "result = int(d.amount.sum())",
    "How many customers ordered more than once?": "result = int((df.customer_id.value_counts() > 1).sum())",
}

NAIVE = {   # valid code, plausible number, business rule ignored
    "What was the total revenue?": "result = int(df.amount.sum())",
    "Which category had the most orders?": "result = df.groupby('category').amount.sum().idxmax()",
    "What is the overall return rate?": "result = round((df.status == 'returned').mean() * 100, 1)",
    "Which category has the highest return rate?":
        "result = df[df.status == 'returned'].groupby('category').size().idxmax()",
    "What is the average order value?": "result = round(df.amount.mean())",
    "What is the average rating of Electronics orders?":
        "result = round(df.loc[df.category == 'Electronics', 'rating'].fillna(0).mean(), 2)",
    "How much revenue came in the festival period?":
        "d = df[(df.status == 'delivered') & (df.order_date >= '2026-11-01') & (df.order_date < '2026-11-15')]\n"
        "result = int(d.amount.sum())",
    "How many different customers placed an order?": "result = len(df)",
    "How many orders had a discount?": "result = int(df.discount_pct.count())",
    "What was the revenue in the first week of November?":
        "d = df[(df.status == 'delivered') & (df.order_date >= '2026-11-01') & (df.order_date < '2026-11-07')]\n"
        "result = int(d.amount.sum())",
    "How many customers ordered more than once?":
        "counts = df.customer_id.value_counts()\nresult = int(counts[counts > 1].sum())",
}


class ScriptedAnalyst:
    def __init__(self, naive: bool = False, broken_first: bool = False, prose: bool = False, slow: bool = False,
                 invent: bool = False, down: bool = False, code_for: dict[str, str] | None = None,
                 learns: bool = False):
        self.naive, self.broken_first, self.prose, self.slow = naive, broken_first, prose, slow
        self.learns = learns                       # naive at first, follows the feedback on a repair
        self.invent, self.down = invent, down
        self.code_for = code_for or {}
        self.code_calls = 0
        self.answer_calls = 0
        self.prompts: list[str] = []

    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0,
                    conversation_history=None) -> str:
        if self.down:
            raise ConnectionError("model is down")
        self.prompts.append(user_message)
        if system_prompt.startswith("You are a data analyst"):
            self.code_calls += 1
            return self._code(user_message)
        self.answer_calls += 1
        return self._answer(user_message)

    def _code(self, message: str) -> str:
        question = re.search(r"QUESTION: (.+)", message).group(1).strip()
        first = "YOUR PREVIOUS CODE FAILED" not in message
        if first and self.prose:
            return "The highest revenue is probably in Electronics, because those items are expensive."
        if first and self.slow:
            return "```python\nwhile True:\n    pass\nresult = 0\n```"
        if first and self.broken_first:
            return "```python\nresult = df.groupby('category')['revenue'].sum()\n```"
        naive = self.naive and not (self.learns and not first)
        code = self.code_for.get(question) or (naive and NAIVE.get(question)) or RIGHT.get(question) \
            or "result = df.head(5)"
        return f"```python\n{code}\n```"

    def _answer(self, message: str) -> str:
        question = re.search(r"QUESTION: (.+)", message).group(1).strip()
        table = message.split("RESULT:\n", 1)[1].split("\n\nYOUR PREVIOUS", 1)[0]
        lines = table.splitlines()
        if lines[0].startswith("value: "):
            text = f"The answer to '{question}' is {lines[0][7:]}."
        else:
            text = f"The top line of the result is: {' '.join(lines[1].split())}."
        if self.invent and "REJECTED" not in message:
            text += " That is up 23% from last month."
        return text


def dump(values) -> str:
    return json.dumps(values)
