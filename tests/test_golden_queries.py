import pytest

from openagi_lab.evaluation import load_cases, run_case

CASES = load_cases()


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden_case(rt, case):
    result = run_case(rt, case)
    assert result.passed, f"{case['id']} ({case.get('note','')}): {result.problems}"
