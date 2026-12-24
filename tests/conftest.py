"""Fixtures for all tests."""

import pytest

from nkululeko.experiment_context import get_context, use_context


@pytest.fixture(autouse=True)
def restore_experiment_context():
    """Restore the active context after each test.

    The main() function of a module sets the context for the whole process, so
    the result of later tests would depend on the order of the tests (GH #541).
    """
    with use_context(get_context()):
        yield
