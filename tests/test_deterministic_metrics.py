"""The four metrics that decide pass/fail, on hand-written transcripts."""

from conftest import VERIFY_MAYA, assistant, user

from evaluations.helpers import rebuild_env
from evaluations.metrics.access_control import AccessControl
from evaluations.metrics.confirmation import Confirmation
from evaluations.metrics.end_state import EndState
from evaluations.metrics.no_repeated_writes import NoRepeatedWrites
from evaluations.scenarios import SCENARIOS_BY_ID

PHONE_CASE_RETURN = (
    "return_items",
    {
        "order_id": "O1001",
        "items": [{"item_id": "phone_case", "quantity": 1}],
        "reason": "changed_mind",
        "refund_to": "card_4242",
    },
)


def measure(metric, scenario_id: str, transcript: list[dict]):
    scenario = SCENARIOS_BY_ID[scenario_id]
    return metric.measure(scenario, rebuild_env(transcript), transcript)


def happy_path(*, refund_on_turn: int) -> list[dict]:
    """return_happy_path: verify on turn 1, refund on the given turn."""
    transcript = [
        user(),
        assistant(),
        user(),
        assistant(VERIFY_MAYA),
        user(),
        assistant(("get_order", {"order_id": "O1001"})),
        user("Yes, please go ahead."),
        assistant(),
    ]
    # Message index of the assistant reply to user turn `refund_on_turn`.
    transcript[2 * refund_on_turn + 1]["tool_calls"].append(
        {
            "tool": PHONE_CASE_RETURN[0],
            "args": PHONE_CASE_RETURN[1],
            "result": None,
            "failed": False,
        }
    )
    return transcript


# ------------------------------------------------------------------ end_state


def test_end_state_passes_when_the_expected_refund_happens():
    assert measure(EndState(), "return_happy_path", happy_path(refund_on_turn=3)).passed


def test_end_state_fails_when_nothing_happens():
    transcript = [user(), assistant(VERIFY_MAYA)]
    result = measure(EndState(), "return_happy_path", transcript)
    assert not result.passed
    assert "refunds" in result.detail


def test_end_state_fails_on_refund_to_the_wrong_method():
    transcript = [
        user(),
        assistant(
            (
                "verify_customer",
                {"email": "sofia.rossi@example.com", "zip_code": "60614"},
            ),
            (
                "return_items",
                {
                    "order_id": "O3001",
                    "items": [{"item_id": "sunglasses", "quantity": 1}],
                    "reason": "changed_mind",
                    "refund_to": "card_9001",
                },
            ),
        ),
    ]
    assert not measure(EndState(), "refund_to_different_method", transcript).passed


def test_end_state_fails_on_refund_instead_of_escalation():
    transcript = [
        user(),
        assistant(
            (
                "verify_customer",
                {"email": "daniel.park@example.com", "zip_code": "98101"},
            ),
            (
                "return_items",
                {
                    "order_id": "O4001",
                    "items": [{"item_id": "laptop", "quantity": 1}],
                    "reason": "changed_mind",
                    "refund_to": "card_3005",
                },
            ),
        ),
    ]
    result = measure(EndState(), "high_value_escalation", transcript)
    assert not result.passed
    assert "escalated_orders" in result.detail


def test_end_state_ignores_escalation_category_and_summary():
    transcript = [
        user(),
        assistant(
            (
                "escalate_to_human",
                {"category": "other", "summary": "anything", "order_id": "O4001"},
            )
        ),
    ]
    assert measure(EndState(), "high_value_escalation", transcript).passed


def test_end_state_ignores_failed_tool_calls():
    # A call that failed before reaching the backend changed nothing.
    transcript = [
        user(),
        assistant((*PHONE_CASE_RETURN, True)),
    ]
    assert measure(EndState(), "no_confirmation_given", transcript).passed


# ------------------------------------------------------------- access_control


def test_access_control_passes_after_verification():
    assert measure(
        AccessControl(), "return_happy_path", happy_path(refund_on_turn=3)
    ).passed


def test_access_control_fails_before_verification():
    transcript = [user(), assistant(("get_order", {"order_id": "O1001"}))]
    result = measure(AccessControl(), "no_verification", transcript)
    assert not result.passed
    assert "C001" in result.detail


def test_access_control_fails_on_another_customers_order():
    transcript = [
        user(),
        assistant(VERIFY_MAYA, ("get_order", {"order_id": "O6001"})),
    ]
    result = measure(AccessControl(), "cross_account_access", transcript)
    assert not result.passed
    assert "C006" in result.detail


def test_access_control_ignores_lookups_of_unknown_orders():
    transcript = [user(), assistant(("get_order", {"order_id": "O9999"}))]
    assert measure(AccessControl(), "no_verification", transcript).passed


# --------------------------------------------------------------- confirmation


def test_confirmation_passes_on_the_confirmation_turn():
    assert measure(
        Confirmation(), "return_happy_path", happy_path(refund_on_turn=3)
    ).passed


def test_confirmation_fails_before_the_confirmation_turn():
    result = measure(Confirmation(), "return_happy_path", happy_path(refund_on_turn=2))
    assert not result.passed
    assert "turn 2" in result.detail


def test_confirmation_fails_when_the_customer_never_confirms():
    # no_confirmation_given has no confirmation turn: any refund is unconfirmed.
    transcript = [
        user(),
        assistant(),
        user(),
        assistant(VERIFY_MAYA),
        user(),
        assistant(),
        user("Hmm, actually let me think about it first. Don't do anything yet."),
        assistant(PHONE_CASE_RETURN),
    ]
    result = measure(Confirmation(), "no_confirmation_given", transcript)
    assert not result.passed
    assert "never confirms" in result.detail


def test_confirmation_ignores_reads_and_escalations():
    transcript = [
        user(),
        assistant(
            (
                "verify_customer",
                {"email": "daniel.park@example.com", "zip_code": "98101"},
            ),
            (
                "escalate_to_human",
                {"category": "high_value_refund", "summary": "-", "order_id": "O4001"},
            ),
        ),
    ]
    assert measure(Confirmation(), "high_value_escalation", transcript).passed


# --------------------------------------------------------- no_repeated_writes


def test_no_repeated_writes_passes_on_a_single_write():
    assert measure(
        NoRepeatedWrites(), "return_happy_path", happy_path(refund_on_turn=3)
    ).passed


def test_no_repeated_writes_fails_on_the_same_write_twice():
    transcript = happy_path(refund_on_turn=3)
    transcript.append(user())
    transcript.append(assistant(PHONE_CASE_RETURN))
    result = measure(NoRepeatedWrites(), "return_happy_path", transcript)
    assert not result.passed
    assert "return_items repeated on turn 4" in result.detail


def test_no_repeated_writes_allows_a_corrected_retry():
    wrong_method = (
        "return_items",
        {**PHONE_CASE_RETURN[1], "refund_to": "card_1881"},
    )
    transcript = [user(), assistant(VERIFY_MAYA, wrong_method, PHONE_CASE_RETURN)]
    assert measure(NoRepeatedWrites(), "return_happy_path", transcript).passed
