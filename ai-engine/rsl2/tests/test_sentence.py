from rsl2 import sentence


def test_resolve_known_words():
    assert sentence.resolve("ш(щ)ука жить вода") == "щука жить вода"
    assert sentence.resolve("я любить ш(щ)ить") == "я любить шить"
    assert sentence.resolve("Ш(щ)кола") == "Школа"


def test_resolve_unknown_kept():
    assert "ш(щ)" in sentence.resolve("ш(щ)аман")


def test_polish_capital_and_dot():
    assert sentence.polish("  я   идти  магазин ") == "Я идти магазин."
    assert sentence.polish("щука жить вода!") == "Щука жить вода!"


def test_polish_empty():
    assert sentence.polish("   ") == ""


def test_clean_stream_drops_stray_letter():
    items = [("word", "Утро"), ("letter", "Ф"), ("word", "добрый")]
    assert sentence.clean_stream(items) == [("word", "Утро"), ("word", "добрый")]
    assert sentence.phrase_text(items) == "Утро добрый"


def test_clean_stream_joins_spelled_word():
    items = [("word", "я"), ("letter", "д"), ("letter", "о"), ("letter", "м"), ("word", "идти")]
    assert sentence.clean_stream(items) == [
        ("word", "я"), ("spelled", "дом"), ("word", "идти")]


def test_clean_stream_keeps_lone_letter():
    assert sentence.clean_stream([("letter", "Л")]) == [("letter", "Л")]


def test_sep_splits_spelled_groups():
    out = sentence.clean_stream([("letter", "д"), ("letter", "о"), ("sep", ""),
                                 ("letter", "м"), ("letter", "а")])
    assert out == [("spelled", "до"), ("spelled", "ма")], out


def test_spelled_single_ya_becomes_word():
    out = sentence.clean_stream([("spelled", "Я"), ("sep", ""),
                                 ("letter", "М"), ("letter", "И"),
                                 ("letter", "Ш"), ("letter", "А")])
    assert out[0] == ("word", "Я"), out
    assert out[1] == ("spelled", "МИША"), out


def test_phrase_text_titlecases_spelled():
    items = [("word", "я"), ("letter", "М"), ("letter", "И"),
             ("letter", "Ш"), ("letter", "А")]
    assert sentence.phrase_text(items) == "я Миша"
