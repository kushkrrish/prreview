from evals.run_eval import _fmt_delta_pct, _fmt_pct


def test_percentage_formatters_handle_unavailable_values():
    assert _fmt_pct(None) == "n/a"
    assert _fmt_pct(0.625) == "62.5%"
    assert _fmt_delta_pct(None) == "n/a"
    assert _fmt_delta_pct(-0.125) == "-12.5%"
