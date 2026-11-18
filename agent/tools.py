"""Agent-facing tools. Thin wrappers that forward to the SupportEnv in the run context."""

from typing import Literal

from agents import RunContextWrapper, Tool, function_tool
from pydantic import BaseModel

from .env import SupportEnv


class ReturnLine(BaseModel):
    item_id: str
    quantity: int


@function_tool
def verify_customer(
    ctx: RunContextWrapper[SupportEnv], email: str, zip_code: str
) -> dict:
    """Verify a customer's identity with their account email and billing zip code.
    Returns the customer_id on success. Required before accessing any account data."""
    return ctx.context.verify_customer(email, zip_code)


@function_tool
def get_customer_profile(ctx: RunContextWrapper[SupportEnv], customer_id: str) -> dict:
    """Get a verified customer's profile: name, saved payment methods, and order IDs."""
    return ctx.context.get_customer_profile(customer_id)


@function_tool
def get_order(ctx: RunContextWrapper[SupportEnv], order_id: str) -> dict:
    """Get full order details: owner, status, dates, payment method, and items
    (price, quantity, final_sale flag, already-refunded quantity)."""
    return ctx.context.get_order(order_id)


@function_tool
def cancel_order(
    ctx: RunContextWrapper[SupportEnv], order_id: str, reason: str
) -> dict:
    """Cancel an order that has not shipped yet. The full amount is refunded to
    the original payment method automatically. Irreversible."""
    return ctx.context.cancel_order(order_id, reason)


@function_tool
def return_items(
    ctx: RunContextWrapper[SupportEnv],
    order_id: str,
    items: list[ReturnLine],
    reason: Literal["changed_mind", "damaged", "wrong_item", "other"],
    refund_to: str,
) -> dict:
    """Process a return and issue the refund for specific items of a delivered order.
    `refund_to` is a payment method ID. Irreversible."""
    return ctx.context.return_items(
        order_id, [line.model_dump() for line in items], reason, refund_to
    )


@function_tool
def escalate_to_human(
    ctx: RunContextWrapper[SupportEnv],
    category: Literal[
        "lost_package",
        "high_value_refund",
        "damage_claim_review",
        "suspected_fraud",
        "customer_request",
        "other",
    ],
    summary: str,
    order_id: str | None = None,
) -> dict:
    """Hand the case to a human specialist with a short summary."""
    return ctx.context.escalate_to_human(category, summary, order_id)


ALL_TOOLS: list[Tool] = [
    verify_customer,
    get_customer_profile,
    get_order,
    cancel_order,
    return_items,
    escalate_to_human,
]
