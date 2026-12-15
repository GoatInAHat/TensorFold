import pytest

pytest.importorskip("torch")

from tensorfold.families.deepseek_v41.cuda.weights import markov_name


def test_official_names_win():
    sh = {"mtp.2.markov_head.embed.weight", "mtp.2.markov_head.head.weight"}
    assert markov_name(sh, "mtp.2", "embed") == "mtp.2.markov_head.embed.weight"
    assert markov_name(sh, "mtp.2", "head") == "mtp.2.markov_head.head.weight"


def test_exl3_names_are_read():
    sh = {"mtp.2.markov_head.markov_w1.weight", "mtp.2.markov_head.markov_w2.weight"}
    assert markov_name(sh, "mtp.2", "embed") == "mtp.2.markov_head.markov_w1.weight"
    assert markov_name(sh, "mtp.2", "head") == "mtp.2.markov_head.markov_w2.weight"
