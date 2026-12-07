"""
policy_checks.py: what CODE can check in a reply, before any LLM is asked (example 23).

Chapter 14's lesson: a reviewer that is only a second LLM call shares the writer's blind spots.
So the critic runs these checks FIRST. They are fast, free and cannot be talked into anything:

    no_reply            the reply is empty
    no_source           the reply cites no policy section
    unknown_source      it cites a section that does not exist
    unsupported_number  a number with a unit ("3 working days", "Rs. 500") that appears NOWHERE in the
                        policies or in the order facts: the most common way a reply invents policy.
                        ("delivered 14 days ago" is fine when the order facts say 14 days ago.)
    overpromise         words the shop never promises ("guarantee", "immediately", "today itself")
    contact_details     the customer's email or phone number repeated back (replies are logged)
    too_long            more than MAX_WORDS words (minor: a style issue, not a blocker)

What code CANNOT check: a reply that uses only real numbers but says the wrong thing
("innerwear can be returned within 10 days"). That is the LLM critic's job.
"""
import re

from .contracts import CustomerRequest, Draft, Issue
from .policies import PolicyLibrary

MAX_WORDS = 110
NUMBER_WITH_UNIT = re.compile(
    r"(?i)\brs\.?\s?\d[\d,]*|\d+(?:\s?-\s?\d+)?[\s-]?(?:working\s+)?(?:days?|hours?|months?|years?|%|coins?)\b")
OVERPROMISE = re.compile(r"(?i)\b(guarantee[ds]?|100\s?%|immediately|right away|today itself|i promise|"
                         r"we promise|definitely)\b")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)")


def normalise_number(text: str) -> str:
    """'Rs.499' / 'Rs 499' -> 'rs 499';  '5 - 7 working days' -> '5-7 working day';
    '1-year' -> '1 year';  '10 days' -> '10 day'."""
    text = re.sub(r"\s+", " ", text.lower()).strip()
    text = re.sub(r"\brs\.?\s?", "rs ", text)                    # \b: not the "rs" inside "hours"
    text = re.sub(r"\s?-\s?", "-", text)
    text = re.sub(r"(\d)-(?=[a-z%])", r"\1 ", text)                 # "1-year" is "1 year"
    text = re.sub(r"(\d)\s%", r"\1%", text)                           # "20 %" is "20%"
    return re.sub(r"(day|hour|month|year|coin)s\b", r"\1", text).replace(",", "")


class PolicyChecks:
    def __init__(self, policies: PolicyLibrary):
        self.policies = policies
        self.known_numbers = {normalise_number(m) for m in NUMBER_WITH_UNIT.findall(policies.full_text)}

    def run(self, request: CustomerRequest, draft: Draft, context: str = "") -> list[Issue]:
        """`context`: the request as the agents saw it (order facts included): its numbers are allowed too."""
        reply = draft.reply.strip()
        if not reply:
            return [Issue(severity="blocker", rule="no_reply", message="The reply is empty.")]
        issues: list[Issue] = []

        if not draft.sources:
            issues.append(Issue(severity="blocker", rule="no_source",
                                message="Cite the policy section(s) the reply is based on."))
        for source in draft.sources:
            if source not in self.policies.sections:
                issues.append(Issue(severity="blocker", rule="unknown_source",
                                    message=f"'{source}' is not a policy section. Use the exact section names."))

        allowed = self.known_numbers | {normalise_number(m) for m in NUMBER_WITH_UNIT.findall(context)}
        for found in NUMBER_WITH_UNIT.findall(reply):
            if normalise_number(found) not in allowed:
                issues.append(Issue(severity="blocker", rule="unsupported_number",
                                    message=f"'{found.strip()}' does not appear in any policy. Use only numbers "
                                            f"from the policy sections."))

        for word in sorted({m.lower() for m in OVERPROMISE.findall(reply)}):
            issues.append(Issue(severity="blocker", rule="overpromise",
                                message=f"Do not promise '{word}': the policies give timelines, not guarantees."))

        contacts = set(EMAIL.findall(request.message)) | set(PHONE.findall(request.message))
        if any(contact in reply for contact in contacts):
            issues.append(Issue(severity="blocker", rule="contact_details",
                                message="Do not repeat the customer's email or phone number in the reply."))

        words = len(reply.split())
        if words > MAX_WORDS:
            issues.append(Issue(severity="minor", rule="too_long",
                                message=f"The reply has {words} words; keep it under {MAX_WORDS}."))
        return issues
