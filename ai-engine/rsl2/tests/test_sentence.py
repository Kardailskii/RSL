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
