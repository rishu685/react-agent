import os

from react_agent.context import Context


def test_context_init() -> None:
    context = Context(model="openai/gpt-4o-mini")
    assert context.model == "openai/gpt-4o-mini"


def test_context_init_with_env_vars() -> None:
    os.environ["MODEL"] = "openai/gpt-4o-mini"
    context = Context()
    assert context.model == "openai/gpt-4o-mini"


def test_context_init_with_env_vars_and_passed_values() -> None:
    os.environ["MODEL"] = "openai/gpt-4o-mini"
    context = Context(model="openai/gpt-5o-mini")
    assert context.model == "openai/gpt-5o-mini"


def test_context_type_conversion_int() -> None:
    """Test that integer environment variables are properly converted."""
    # Clean up any existing env var
    if "MAX_SEARCH_RESULTS" in os.environ:
        del os.environ["MAX_SEARCH_RESULTS"]
    
    # Test valid integer string
    os.environ["MAX_SEARCH_RESULTS"] = "25"
    context = Context()
    assert context.max_search_results == 25
    assert isinstance(context.max_search_results, int)
    
    # Clean up
    del os.environ["MAX_SEARCH_RESULTS"]


def test_context_type_conversion_int_invalid() -> None:
    """Test behavior with invalid integer environment variables."""
    # Clean up any existing env var
    if "MAX_SEARCH_RESULTS" in os.environ:
        del os.environ["MAX_SEARCH_RESULTS"]
    
    # Test invalid integer string - should fall back to string
    os.environ["MAX_SEARCH_RESULTS"] = "invalid"
    context = Context()
    assert context.max_search_results == "invalid"
    assert isinstance(context.max_search_results, str)
    
    # Clean up
    del os.environ["MAX_SEARCH_RESULTS"]


def test_context_type_conversion_int_float_string() -> None:
    """Test behavior with float string for integer field."""
    # Clean up any existing env var
    if "MAX_SEARCH_RESULTS" in os.environ:
        del os.environ["MAX_SEARCH_RESULTS"]
    
    # Test float string for int field - should fall back to string
    os.environ["MAX_SEARCH_RESULTS"] = "15.5"
    context = Context()
    assert context.max_search_results == "15.5"
    assert isinstance(context.max_search_results, str)
    
    # Clean up
    del os.environ["MAX_SEARCH_RESULTS"]


def test_context_passed_values_override_env_vars() -> None:
    """Test that passed values override environment variables."""
    # Clean up any existing env var
    if "MAX_SEARCH_RESULTS" in os.environ:
        del os.environ["MAX_SEARCH_RESULTS"]
    
    # Set env var but pass explicit value
    os.environ["MAX_SEARCH_RESULTS"] = "30"
    context = Context(max_search_results=15)
    assert context.max_search_results == 15
    assert isinstance(context.max_search_results, int)
    
    # Clean up
    del os.environ["MAX_SEARCH_RESULTS"]


def test_context_annotated_type_conversion() -> None:
    """Test that Annotated types are handled correctly."""
    # Clean up any existing env var
    if "MODEL" in os.environ:
        del os.environ["MODEL"]
    
    # Test string field with Annotated type
    os.environ["MODEL"] = "test-model"
    context = Context()
    assert context.model == "test-model"
    assert isinstance(context.model, str)
    
    # Clean up
    del os.environ["MODEL"]
