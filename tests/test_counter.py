from contextpilot.tokenization.counter import TokenCounter


def test_empty():
    assert TokenCounter().count("") == 0


def test_known_text():
    assert TokenCounter().count("Hello world") == 2


def test_reduction():
    assert TokenCounter().reduction_percent("Hello world", "Hello") == 50.0


def test_special_text():
    assert TokenCounter().count("<|endoftext|>") > 0


def test_zero_original():
    assert TokenCounter().reduction_percent("", "") == 0.0
