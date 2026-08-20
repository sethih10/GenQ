from litbench.score.attribute import Verdict, attribute


def test_deviation_below_protocol_bound_is_uninformative():
    a = attribute("B0", deviation_pct=2.0, extraction_bound_pct=0.5, protocol_bound_pct=5.0)
    assert a.verdict == Verdict.UNINFORMATIVE
    assert a.model_residual_pct == 0.0


def test_deviation_fully_explained_by_bounds_is_indeterminate():
    a = attribute("B0", deviation_pct=3.0, extraction_bound_pct=1.5, protocol_bound_pct=1.5)
    assert a.verdict == Verdict.INDETERMINATE
    assert a.model_residual_pct == 0.0


def test_deviation_exceeding_bounds_is_informative_with_residual():
    a = attribute("B0", deviation_pct=10.0, extraction_bound_pct=1.0, protocol_bound_pct=2.0)
    assert a.verdict == Verdict.INFORMATIVE
    assert a.model_residual_pct == 7.0


def test_negative_deviation_uses_absolute_value():
    a = attribute("B0", deviation_pct=-10.0, extraction_bound_pct=1.0, protocol_bound_pct=2.0)
    assert a.verdict == Verdict.INFORMATIVE
    assert a.model_residual_pct == 7.0
