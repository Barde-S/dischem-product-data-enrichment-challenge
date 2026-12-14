from dischem.llm import FakeGenerator


def test_fake_generator_returns_one_reply_per_prompt_and_counts_tokens():
    fake = FakeGenerator(lambda prompt, cap: f"{prompt[0]['content']} {cap}")
    replies = fake.generate(
        [[{"role": "user", "content": "first"}], [{"role": "user", "content": "second"}]], 256
    )
    assert replies == ["first 256", "second 256"]
    assert fake.stats["output_tokens"] == 4


class FakeOOM(Exception):
    pass


def _runner(fail_when):
    """A chunk runner that records each call and raises FakeOOM when `fail_when(chunk)` is true."""
    calls = []

    def run_chunk(chunk):
        calls.append(list(chunk))
        if fail_when(chunk):
            raise FakeOOM
        return [f"r{item}" for item in chunk]

    return run_chunk, calls


def test_run_batches_keeps_order_and_batch_size_when_memory_fits():
    from dischem.llm import run_batches

    run_chunk, calls = _runner(lambda chunk: False)
    events = []
    assert run_batches(list(range(5)), 2, run_chunk, FakeOOM, lambda: events.append(1)) == [
        "r0", "r1", "r2", "r3", "r4"]
    assert calls == [[0, 1], [2, 3], [4]] and events == []


def test_run_batches_retries_only_the_failed_batch_one_item_at_a_time():
    from dischem.llm import run_batches

    run_chunk, calls = _runner(lambda chunk: len(chunk) > 1 and 4 in chunk)
    events = []
    replies = run_batches(list(range(6)), 3, run_chunk, FakeOOM, lambda: events.append(1))
    assert replies == ["r0", "r1", "r2", "r3", "r4", "r5"]
    assert calls == [[0, 1, 2], [3, 4, 5], [3], [4], [5]]
    assert events == [1]


def test_run_batches_stops_when_the_single_retry_also_fails():
    import pytest

    from dischem.llm import run_batches

    run_chunk, calls = _runner(lambda chunk: 1 in chunk)
    with pytest.raises(FakeOOM):
        run_batches([0, 1, 2], 2, run_chunk, FakeOOM, lambda: None)
    assert calls == [[0, 1], [0], [1]]  # one retry, then the error reaches the caller


def test_run_batches_does_not_retry_other_errors():
    import pytest

    from dischem.llm import run_batches

    def run_chunk(chunk):
        raise ValueError("bad prompt")

    with pytest.raises(ValueError):
        run_batches([0, 1], 2, run_chunk, FakeOOM, lambda: None)
