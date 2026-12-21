import pytest

from agriflood.preprocess.remote import with_retries


def test_retries_until_success() -> None:
    calls, waits = [], []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise OSError("stalled")
        return "ok"

    assert with_retries(flaky, sleep=waits.append, delay_s=2) == "ok"
    assert waits == [2, 4]


def test_gives_up_and_does_not_retry_bugs() -> None:
    def broken() -> None:
        raise OSError("down")

    with pytest.raises(OSError):
        with_retries(broken, attempts=2, sleep=lambda _: None)
    calls: list[int] = []

    def bug() -> None:
        calls.append(1)
        raise KeyError("typo")

    with pytest.raises(KeyError):
        with_retries(bug, sleep=lambda _: None)
    assert len(calls) == 1
