import pytest

from skillbisect.cli import parser


@pytest.mark.parametrize("command", ["run", "bisect"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e309", "-1"])
def test_budget_requires_finite_nonnegative_amount(command, value):
    with pytest.raises(SystemExit) as error:
        parser().parse_args([command, f"--budget={value}"])
    assert error.value.code == 2


@pytest.mark.parametrize("command", ["run", "bisect", "prompts"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e309", "-1", "0"])
def test_cap_requires_finite_positive_amount(command, value):
    with pytest.raises(SystemExit) as error:
        parser().parse_args([command, f"--cap={value}"])
    assert error.value.code == 2


@pytest.mark.parametrize("command", ["run", "bisect"])
@pytest.mark.parametrize("value", ["0", "0.5", "10"])
def test_budget_accepts_zero_and_positive_values(command, value):
    assert parser().parse_args([command, f"--budget={value}"]).budget == float(value)


@pytest.mark.parametrize("command", ["run", "bisect", "prompts"])
@pytest.mark.parametrize("value", ["0.01", "0.5", "10"])
def test_cap_accepts_positive_values(command, value):
    assert parser().parse_args([command, f"--cap={value}"]).cap == float(value)
