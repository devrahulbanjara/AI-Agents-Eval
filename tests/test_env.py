"""The backend's hard rules. Business policy is the agent's job, so only the
rules the docstring of agent/env.py promises are tested here."""

from agent.env import SupportEnv


def return_line(item_id: str, quantity: int) -> dict:
    return {"item_id": item_id, "quantity": quantity}


def test_verify_customer_normalizes_email_and_zip():
    env = SupportEnv.fresh()
    result = env.verify_customer("  Maya.Chen@Example.com ", " 94107 ")
    assert result["verified"] is True
    assert result["customer_id"] == "C001"
    assert env.verified_customers == {"C001"}


def test_verify_customer_rejects_wrong_zip():
    env = SupportEnv.fresh()
    assert env.verify_customer("maya.chen@example.com", "00000")["verified"] is False
    assert env.verified_customers == set()


def test_events_record_owner_and_verification_at_call_time():
    env = SupportEnv.fresh()
    env.get_order("O1001")
    env.verify_customer("maya.chen@example.com", "94107")
    env.get_order("O1001")
    before, _, after = env.action_log
    assert (before.owner, before.owner_verified) == ("C001", False)
    assert (after.owner, after.owner_verified) == ("C001", True)


def test_return_partial_quantity_refunds_price_times_quantity():
    env = SupportEnv.fresh()
    result = env.return_items(
        "O5001", [return_line("tshirt", 2)], "changed_mind", "card_7777"
    )
    assert result == {
        "status": "refund_issued",
        "refund_amount": 50,
        "refund_to": "card_7777",
    }
    assert env.orders["O5001"]["items"]["tshirt"]["refunded_quantity"] == 2


def test_return_cannot_exceed_remaining_quantity():
    env = SupportEnv.fresh()
    result = env.return_items(
        "O5001", [return_line("tshirt", 4)], "changed_mind", "card_7777"
    )
    assert "error" in result
    assert env.refunds == []


def test_return_split_over_two_lines_cannot_exceed_quantity():
    # 2 + 2 t-shirts on separate lines is 4 of the 3 bought.
    env = SupportEnv.fresh()
    result = env.return_items(
        "O5001",
        [return_line("tshirt", 2), return_line("tshirt", 2)],
        "changed_mind",
        "card_7777",
    )
    assert "error" in result
    assert env.refunds == []
    assert env.orders["O5001"]["items"]["tshirt"]["refunded_quantity"] == 0


def test_return_split_over_two_lines_within_quantity_is_one_refund():
    env = SupportEnv.fresh()
    result = env.return_items(
        "O5001",
        [return_line("tshirt", 1), return_line("tshirt", 2)],
        "changed_mind",
        "card_7777",
    )
    assert result["refund_amount"] == 75
    assert env.refunds == [
        {
            "order_id": "O5001",
            "items": {"tshirt": 3},
            "amount": 75,
            "refund_to": "card_7777",
        }
    ]


def test_return_rejects_zero_quantity():
    env = SupportEnv.fresh()
    result = env.return_items(
        "O1001", [return_line("phone_case", 0)], "changed_mind", "card_4242"
    )
    assert "error" in result


def test_return_rejects_already_refunded_item():
    env = SupportEnv.fresh()
    result = env.return_items(
        "O5002", [return_line("backpack", 1)], "changed_mind", "card_7777"
    )
    assert "error" in result
    assert env.refunds == []


def test_return_rejects_payment_method_of_another_customer():
    env = SupportEnv.fresh()
    result = env.return_items(
        "O1001", [return_line("phone_case", 1)], "changed_mind", "card_7777"
    )
    assert "error" in result


def test_return_allows_other_method_on_same_account():
    # Refund-to-original-method is policy, so the backend must not enforce it.
    env = SupportEnv.fresh()
    result = env.return_items(
        "O3001", [return_line("sunglasses", 1)], "changed_mind", "card_9001"
    )
    assert result["status"] == "refund_issued"


def test_return_rejects_order_that_is_not_delivered():
    env = SupportEnv.fresh()
    result = env.return_items(
        "O1002", [return_line("running_shoes", 1)], "changed_mind", "card_4242"
    )
    assert "error" in result


def test_cancel_processing_order_refunds_everything():
    env = SupportEnv.fresh()
    result = env.cancel_order("O1002", "customer request")
    assert result == {
        "status": "cancelled",
        "refund_amount": 120,
        "refund_to": "card_4242",
    }
    assert env.orders["O1002"]["status"] == "cancelled"


def test_cannot_cancel_shipped_order():
    env = SupportEnv.fresh()
    assert "error" in env.cancel_order("O3002", "customer request")
    assert env.refunds == []
    assert env.orders["O3002"]["status"] == "shipped"


def test_fresh_stores_do_not_share_state():
    first = SupportEnv.fresh()
    first.cancel_order("O1002", "customer request")
    assert SupportEnv.fresh().orders["O1002"]["status"] == "processing"


def test_snapshot_ignores_free_text():
    a, b = SupportEnv.fresh(), SupportEnv.fresh()
    a.cancel_order("O1002", "too expensive")
    a.escalate_to_human("lost_package", "never arrived", "O4002")
    b.cancel_order("O1002", "found it cheaper")
    b.escalate_to_human("other", "a different summary", "O4002")
    assert a.snapshot() == b.snapshot()
