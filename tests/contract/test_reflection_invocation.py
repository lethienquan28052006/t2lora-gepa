from gepa_artifact.gepa.instruction_proposal import call_lm_and_extract_response


def test_reflection_call_does_not_override_the_configured_token_limit():
    calls = []

    class RecordingLM:
        def __call__(self, prompt, **kwargs):
            calls.append(kwargs)
            return ["```new reflection instruction```"]

    result = call_lm_and_extract_response(
        prompt="Current <curr_instructions>; examples <inputs_outputs_feedback>",
        lm=RecordingLM(),
        current_instruction_doc="task instruction",
        user_examples_and_feedback="one example",
    )

    assert result == "new reflection instruction"
    assert calls == [{}]
