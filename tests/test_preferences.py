from sqlpilot.preferences import choose_pair


def test_prefers_an_executable_negative_and_uses_gold_if_needed():
    good = {"sql": "SELECT 1", "correct": True, "valid": True}
    wrong = {"sql": "SELECT 2", "correct": False, "valid": True}
    invalid = {"sql": "invalid", "correct": False, "valid": False}
    assert choose_pair([], "SELECT 1", [good]) is None
    assert choose_pair([], "SELECT 1", [invalid, wrong]) == choose_pair(
        [], "SELECT 1", [invalid, good, wrong]
    )
    pair = choose_pair([], "SELECT 1", [invalid, wrong])
    assert pair["rejected"][0]["content"] == "SELECT 2"
