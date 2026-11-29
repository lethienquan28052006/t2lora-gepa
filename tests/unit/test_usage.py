from gepa_repro.runner import _usage_delta


def test_empty_usage_does_not_fabricate_zero_cost():
    assert _usage_delta([]) == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cost": None,
        "model_calls": 0,
    }


def test_missing_usage_normalized_by_litellm_to_zero_is_reported_as_unknown():
    history = [{"usage": {"prompt_tokens": 0, "completion_tokens": 0}, "cost": None}]

    assert _usage_delta(history) == {
        "input_tokens": None,
        "output_tokens": None,
        "cost": None,
        "model_calls": 1,
    }
