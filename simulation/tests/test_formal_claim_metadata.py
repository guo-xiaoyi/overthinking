"""Phase 0 coverage markers named after every formal paper label."""

from overthinking_sim.claims import load_claim_registry


def _assert_registered(label: str, formal_type: str) -> None:
    claim = load_claim_registry().by_label()[label]
    assert claim.formal_type == formal_type
    assert claim.planned_test_identifiers
    assert claim.final_validation_status is None


def test_lem_dominance_registry_metadata() -> None:
    _assert_registered("lem:dominance", "lemma")


def test_lem_threshold_registry_metadata() -> None:
    _assert_registered("lem:threshold", "lemma")


def test_prop_late_registry_metadata() -> None:
    _assert_registered("prop:late", "proposition")


def test_prop_leaknaive_registry_metadata() -> None:
    _assert_registered("prop:leaknaive", "proposition")


def test_lem_leakage_rule_registry_metadata() -> None:
    _assert_registered("lem:leakage-rule", "lemma")


def test_lem_rplus_registry_metadata() -> None:
    _assert_registered("lem:rplus", "lemma")


def test_prop_iid_registry_metadata() -> None:
    _assert_registered("prop:iid", "proposition")


def test_thm_reversal_registry_metadata() -> None:
    _assert_registered("thm:reversal", "theorem")


def test_cor_alpha0_registry_metadata() -> None:
    _assert_registered("cor:alpha0", "corollary")


def test_cor_alphacrit_registry_metadata() -> None:
    _assert_registered("cor:alphacrit", "corollary")
