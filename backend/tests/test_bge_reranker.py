"""The real rating model. Skipped on a computer that has not downloaded it yet."""

import pytest

from app.config import get_config
from app.models.bge_reranker import BgeMatchChecker


@pytest.fixture(scope="module")
def checker():
    checker = BgeMatchChecker(get_config().match_check.model)
    try:
        # Loads it now, before each test gets its own empty data folder.
        checker.check("load", ["now"])
    except FileNotFoundError:
        pytest.skip("model not downloaded")
    return checker


def test_right_text_scores_higher_in_any_company(checker):
    texts = ["I am here to hypnotize you", "How are you doing tonight?", "yeah"]
    scores = checker.check("hypnotize", texts)
    assert scores[0] > max(scores[1:])
    # A shot must keep its score whatever else was found.
    assert checker.check("hypnotize", texts[:1]) == [scores[0]]


def test_very_long_search_and_text(checker):
    assert len(checker.check("qzxjkv " * 42, ["short", "a long text " * 200, ""])) == 3
