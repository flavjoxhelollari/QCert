from pathlib import Path

from qtcert.paper_claims import all_claims, report

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_every_hardware_claim_is_reproduced_from_archived_results():
    claims = all_claims(RESULTS)
    bad = [c for c in claims if not c.ok]
    assert not bad, report(bad)
    assert len(claims) >= 90
