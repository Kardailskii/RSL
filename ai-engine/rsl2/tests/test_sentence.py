from rsl2.sentence import add, clear, text


def test_add_collapses_repeats():
    t = add([], "привет")
    t = add(t, "привет")
    assert t == ["привет"], t


def test_add_keeps_order():
    t = add(["я"], "идти")
    t = add(t, "дом")
    assert t == ["я", "идти", "дом"], t


def test_add_limits_length():
    t = []
    for i in range(20):
        t = add(t, f"w{i}", max_len=5)
    assert len(t) == 5 and t[-1] == "w19", t


def test_add_ignores_empty():
    assert add(["я"], "") == ["я"]
    assert add(["я"], "   ") == ["я"]


def test_text_capitalizes():
    assert text(["я", "идти"]) == "Я идти"
    assert text([]) == ""


def test_clear():
    assert clear() == []
