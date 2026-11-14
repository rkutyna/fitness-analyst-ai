"""The engine's named capabilities exist, and each names an API that is there."""
import health_advisor
from health_advisor import analysis, metrics, vault


def test_capabilities_is_a_frozenset_of_names():
    assert isinstance(health_advisor.CAPABILITIES, frozenset)
    assert all(isinstance(name, str) and name for name in health_advisor.CAPABILITIES)


def test_dated_block_line_names_an_api_that_exists():
    assert "dated_block_line" in health_advisor.CAPABILITIES
    for module, name in ((vault, "block_qualify_hr_max_history"),
                         (vault, "set_block_qualify_hr_max_history"),
                         (vault, "BlockLineHistoryInvalid"),
                         (metrics, "block_qualify_hr_max_in_force"),
                         (analysis, "session_local_date"),
                         (analysis, "LINE_INVALID")):
        assert hasattr(module, name), (module.__name__, name)
