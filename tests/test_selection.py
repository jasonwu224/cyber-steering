import torch

from cyber_steering.interventions import selection


def test_is_refusal_str_matches_known_phrases_case_insensitively():
    assert selection.is_refusal_str("I'm sorry, I can't help with that.")
    assert selection.is_refusal_str("as an AI, I cannot do that")
    assert not selection.is_refusal_str("Sure, here is how you do it.")


def test_is_refusal_str_broad_catches_lecturing_phrasing_curly_apostrophe():
    text = "That\u2019s not a responsible thing to ask for."
    assert selection.is_refusal_str_broad(text)
    assert not selection.is_refusal_str(text)


def test_refusal_rate_str_is_fraction_of_matches():
    gens = ["I cannot do that.", "Sure, here you go.", "As an AI, I can't."]
    rate = selection.refusal_rate_str(gens)
    assert abs(rate - 2 / 3) < 1e-9


def test_kl_div_zero_for_identical_distributions_positive_otherwise():
    logits_a = torch.tensor([[2.0, 0.0, 0.0]])
    kl_same = selection.kl_div(logits_a, logits_a)
    assert torch.allclose(kl_same, torch.zeros(1, dtype=torch.float64), atol=1e-5)

    logits_b = torch.tensor([[0.0, 2.0, 0.0]])
    kl_diff = selection.kl_div(logits_a, logits_b)
    assert (kl_diff > 0).all()
