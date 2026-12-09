import pytest

from src.pipeline import (
    explain_words,
    load_dataset,
    load_model,
    predict_many,
    predict_text,
)


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_dataset_is_clean():
    df, info = load_dataset()
    assert set(df["label"].unique()) == {0, 1}
    assert not df["message"].duplicated().any()
    assert info["total"] == len(df)
    assert info["spam"] + info["ham"] == info["total"]


def test_obvious_spam_is_detected(model):
    msg = "WINNER! You have won a free prize. Call now to claim your cash reward!"
    assert predict_text(model, msg)["is_spam"] is True


def test_normal_message_is_not_spam(model):
    msg = "Hi, the college meeting is scheduled for tomorrow at 10 AM."
    assert predict_text(model, msg)["is_spam"] is False


def test_threshold_changes_decision(model):
    msg = "Free entry in a weekly competition, text WIN to 80086 now"
    assert predict_text(model, msg, threshold=0.01)["is_spam"] is True
    assert predict_text(model, msg, threshold=0.999999)["is_spam"] is False


def test_predict_many_shape(model):
    out = predict_many(model, ["hello there", "Win a free prize now!!!"])
    assert list(out.columns) == ["message", "prediction", "spam_probability_%"]
    assert len(out) == 2


def test_explain_words_aligned(model):
    tokens, scores = explain_words(model, "Claim your free prize now")
    assert len(tokens) == len(scores) == 5
    assert explain_words(model, "") == ([], [])