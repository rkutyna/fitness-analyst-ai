"""The engine's one capability list: sorted, served on /health, each token's API there."""
import health_advisor
from health_advisor import analysis, metrics, receiver, vault


def test_capabilities_is_one_sorted_tuple_of_distinct_names():
    caps = health_advisor.CAPABILITIES
    assert isinstance(caps, tuple)
    assert list(caps) == sorted(set(caps))
    assert all(isinstance(name, str) and name.isascii() and 0 < len(name) <= 40
               for name in caps)


def test_the_receiver_serves_the_same_list_not_a_copy():
    assert receiver.CAPABILITIES is health_advisor.CAPABILITIES


def test_every_token_is_described_in_the_package_docstring():
    for name in health_advisor.CAPABILITIES:
        assert f"``{name}``" in health_advisor.__doc__, name


def test_dated_block_line_names_an_api_that_exists():
    assert "dated_block_line" in health_advisor.CAPABILITIES
    for module, name in ((vault, "block_qualify_hr_max_history"),
                         (vault, "set_block_qualify_hr_max_history"),
                         (vault, "BlockLineHistoryInvalid"),
                         (metrics, "block_qualify_hr_max_in_force"),
                         (analysis, "session_local_date"),
                         (analysis, "LINE_INVALID")):
        assert hasattr(module, name), (module.__name__, name)
