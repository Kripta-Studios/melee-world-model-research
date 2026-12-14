from dwm.eval.power_sim import binary_power


def test_power_sim_reproduces_binary_case():
    power = binary_power(393, .55, .45, sims=50000, seed=1, alpha=.05)
    assert abs(power-.80) <= .03
