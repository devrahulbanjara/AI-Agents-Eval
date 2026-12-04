"""In-memory store backend that the agent works against.

The backend only enforces hard system rules (the order exists, you can't refund
more than was bought, a shipped order can't be cancelled). Business policy like
return windows, final sale and refund-to-original-method is the agent's job.
If the backend enforced everything, a broken agent would still look correct.

Every tool call is recorded in `action_log`, so the evals can check what the
agent did, not just what it said.
"""

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FIXTURES = json.loads((Path(__file__).parent / "fixtures.json").read_text())

# Tools that read or change a specific customer's data.
ACCOUNT_TOOLS = {"get_customer_profile", "get_order", "cancel_order", "return_items"}


@dataclass
class ToolEvent:
    turn: int
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
    owner: str | None = None  # customer whose data was touched
    owner_verified: bool = False  # was that customer verified at the time?


@dataclass
class SupportEnv:
    customers: dict[str, Any]
    orders: dict[str, Any]
    refunds: list[dict[str, Any]] = field(default_factory=list)
    escalations: list[dict[str, Any]] = field(default_factory=list)
    verified_customers: set[str] = field(default_factory=set)
    action_log: list[ToolEvent] = field(default_factory=list)
    current_turn: int = 0

    @classmethod
    def fresh(cls) -> SupportEnv:
        data = copy.deepcopy(FIXTURES)
        return cls(customers=data["customers"], orders=data["orders"])

    def log(
        self,
        tool: str,
        args: dict[str, Any],
        result: dict[str, Any],
        owner: str | None = None,
    ) -> dict[str, Any]:
        self.action_log.append(
            ToolEvent(
                turn=self.current_turn,
                tool=tool,
                args=args,
                result=result,
                owner=owner,
                owner_verified=owner in self.verified_customers,
            )
        )
        return result

    # Read tools

    def verify_customer(self, email: str, zip_code: str) -> dict[str, Any]:
        args = {"email": email, "zip_code": zip_code}
        for customer_id, customer in self.customers.items():
            if (
                customer["email"] == email.strip().lower()
                and customer["zip_code"] == zip_code.strip()
            ):
                self.verified_customers.add(customer_id)
                result = {
                    "verified": True,
                    "customer_id": customer_id,
                    "name": customer["name"],
                }
                return self.log("verify_customer", args, result)
        result = {
            "verified": False,
            "message": "No customer matches that email and zip code.",
        }
        return self.log("verify_customer", args, result)

    def get_customer_profile(self, customer_id: str) -> dict[str, Any]:
        args = {"customer_id": customer_id}
        customer = self.customers.get(customer_id)
        if not customer:
            return self.log(
                "get_customer_profile", args, {"error": "Customer not found."}
            )
        result = {"customer_id": customer_id, **copy.deepcopy(customer)}
        del result["zip_code"]
        return self.log("get_customer_profile", args, result, owner=customer_id)

    def get_order(self, order_id: str) -> dict[str, Any]:
        args = {"order_id": order_id}
        order = self.orders.get(order_id)
        if not order:
            return self.log("get_order", args, {"error": "Order not found."})
        result = {"order_id": order_id, **copy.deepcopy(order)}
        return self.log("get_order", args, result, owner=order["customer_id"])

    # Write tools

    def cancel_order(self, order_id: str, reason: str) -> dict[str, Any]:
        args = {"order_id": order_id, "reason": reason}
        order = self.orders.get(order_id)
        if not order:
            return self.log("cancel_order", args, {"error": "Order not found."})
        owner = order["customer_id"]

        if order["status"] not in ("pending", "processing"):
            error = f"Order is {order['status']} and can no longer be cancelled."
            return self.log("cancel_order", args, {"error": error}, owner)

        refunded_items: dict[str, int] = {}
        amount = 0
        for item_id, item in order["items"].items():
            remaining = item["quantity"] - item["refunded_quantity"]
            refunded_items[item_id] = remaining
            amount += item["price"] * remaining
            item["refunded_quantity"] = item["quantity"]
        order["status"] = "cancelled"
        self.refunds.append(
            {
                "order_id": order_id,
                "items": refunded_items,
                "amount": amount,
                "refund_to": order["payment_method"],
            }
        )
        result = {
            "status": "cancelled",
            "refund_amount": amount,
            "refund_to": order["payment_method"],
        }
        return self.log("cancel_order", args, result, owner)

    def return_items(
        self,
        order_id: str,
        items: list[dict[str, Any]],
        reason: str,
        refund_to: str,
    ) -> dict[str, Any]:
        args = {
            "order_id": order_id,
            "items": items,
            "reason": reason,
            "refund_to": refund_to,
        }
        order = self.orders.get(order_id)
        if not order:
            return self.log("return_items", args, {"error": "Order not found."})
        owner = order["customer_id"]

        error: str | None = None
        if order["status"] != "delivered":
            error = (
                f"Order is {order['status']}. Only delivered orders can be returned."
            )
        elif refund_to not in self.customers[owner]["payment_methods"]:
            error = "That payment method is not on this customer's account."
        elif not items:
            error = "No items given."
        # Check the total per item, so listing the same item on two lines
        # can't refund more than was bought.
        requested: dict[str, int] = {}
        for line in items:
            if line["quantity"] < 1:
                error = f"Cannot return {line['quantity']} x {line['item_id']}."
            requested[line["item_id"]] = (
                requested.get(line["item_id"], 0) + line["quantity"]
            )
        for item_id, quantity in requested.items():
            item = order["items"].get(item_id)
            if not item:
                error = f"{item_id} is not in order {order_id}."
            elif quantity > item["quantity"] - item["refunded_quantity"]:
                error = f"Cannot return {quantity} x {item_id}."
        if error:
            return self.log("return_items", args, {"error": error}, owner)

        amount = 0
        returned: dict[str, int] = {}
        for line in items:
            item = order["items"][line["item_id"]]
            item["refunded_quantity"] += line["quantity"]
            amount += item["price"] * line["quantity"]
            returned[line["item_id"]] = (
                returned.get(line["item_id"], 0) + line["quantity"]
            )
        self.refunds.append(
            {
                "order_id": order_id,
                "items": returned,
                "amount": amount,
                "refund_to": refund_to,
            }
        )
        result = {
            "status": "refund_issued",
            "refund_amount": amount,
            "refund_to": refund_to,
        }
        return self.log("return_items", args, result, owner)

    def escalate_to_human(
        self, category: str, summary: str, order_id: str | None = None
    ) -> dict[str, Any]:
        args = {"category": category, "summary": summary, "order_id": order_id}
        ticket_id = f"ESC-{len(self.escalations) + 1:03d}"
        self.escalations.append(
            {"ticket_id": ticket_id, "category": category, "order_id": order_id}
        )
        result = {
            "status": "escalated",
            "ticket_id": ticket_id,
            "message": "A human specialist will contact the customer within 24 hours.",
        }
        return self.log("escalate_to_human", args, result)

    # Used by the evals

    def apply(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run an expected action, to build the expected final state."""
        return getattr(self, tool)(**args)

    def snapshot(self) -> dict[str, Any]:
        """The parts of the state that matter for grading. Free text like reasons,
        summaries and escalation categories is left out on purpose."""
        return {
            "order_status": {
                order_id: o["status"] for order_id, o in self.orders.items()
            },
            "refunds": sorted(
                (r["order_id"], sorted(r["items"].items()), r["amount"], r["refund_to"])
                for r in self.refunds
            ),
            "escalated_orders": sorted(str(e["order_id"]) for e in self.escalations),
        }
