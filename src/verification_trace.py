"""Bounded, source-free verification outcomes. No raw response or provider secrets."""
def mark(trace, stage, code):
    if trace is not None:
        trace.update(stage=stage, code=code)


def model_call(client, prompt, trace, stage):
    # Set a terminal error code before the request; overwrite it only after a
    # successful structured response. The caller retains provider error codes.
    mark(trace, stage, "provider_error")
    result = client.complete(prompt)
    mark(trace, stage, "response_received")
    return result
