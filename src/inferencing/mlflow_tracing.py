from mlflow.entities import SpanType
import inspect
import os

import src.inferencing.configuration as configuration_module


def tracing_enabled() -> bool:
    """Return whether MLflow tracing is enabled for this process.

    Tracing is controlled by the ``RAG_MLFLOW_TRACING`` environment variable.
    The value is stripped of surrounding whitespace and lowercased before
    comparison. Only ``"1"``, ``"true"``, ``"yes"``, and ``"on"`` enable
    tracing. An unset or empty variable, or any other value, disables it.

    Returns:
        bool: ``True`` if ``RAG_MLFLOW_TRACING`` is set to an accepted truthy
        value, otherwise ``False``.

    Example:
        >>> os.environ["RAG_MLFLOW_TRACING"] = " TRUE "
        >>> tracing_enabled()
        True
    """

    TRACING_ENV_VAR = "RAG_MLFLOW_TRACING"
    return os.getenv(TRACING_ENV_VAR, "").strip().lower() in {"1", "true", "yes", "on"}


def trace(name: str | None = None, span_type: str = SpanType.UNKNOWN):
    """Return a decorator that wraps a function with ``mlflow.trace``.

    This behaves like ``mlflow.trace``, but it is a no-op when tracing is
    disabled. The tracing flag is checked when the decorator is applied, which
    usually happens at import time. Set ``RAG_MLFLOW_TRACING`` before importing
    the decorated module.

    Args:
        name (str | None): The span name. If ``None``, MLflow uses the
            decorated function's name. Defaults to ``None``.
        span_type (str): The MLflow span type, such as
            ``SpanType.RETRIEVER``, ``SpanType.LLM``, or ``SpanType.CHAIN``.
            Defaults to ``SpanType.UNKNOWN``.

    Returns:
        Callable: A decorator. When tracing is disabled, it returns the
        original function unchanged. When tracing is enabled, it returns the
        function wrapped by ``mlflow.trace``.

    Example:
        >>> @trace(name="retrieve_documents", span_type=SpanType.RETRIEVER)
        ... def retrieve(query: str) -> list[str]:
        ...     ...
    """

    def decorator(fn):
        if not tracing_enabled():
            return fn
        import mlflow

        return mlflow.trace(name=name, span_type=span_type)(fn)

    return decorator


def trace_methods(cls, span_type: str = SpanType.UNKNOWN):
    """Class decorator that wraps the public methods of ``cls`` with tracing.

    Each eligible method is replaced in place with an ``mlflow.trace``-wrapped
    version, and the span is named ``"<ClassName>.<method_name>"``. The class
    is modified directly and the same object is returned. When tracing is
    disabled, the class is returned without changes.

    Only plain functions defined directly in the class body are wrapped. The
    following are skipped:

    - Names starting with ``_``, including private and dunder methods.
    - ``staticmethod``, ``classmethod``, and ``property`` objects.
    - Methods inherited from base classes. Decorate those base classes
      separately if you need them traced.

    Args:
        cls (type): The class whose methods should be traced.
        span_type (str): The MLflow span type applied to every wrapped method.
            Defaults to ``SpanType.UNKNOWN``.

    Returns:
        type: The same class object, with eligible methods wrapped when
        tracing is enabled.

    Example:
        >>> @trace_methods(span_type=SpanType.RETRIEVER)
        ... class Retriever:
        ...     def search(self, query: str) -> list[str]:  # traced
        ...         ...
        ...     def _normalize(self, text: str) -> str:     # not traced
        ...         ...
    """

    if not tracing_enabled():
        return cls
    import mlflow

    for name, attr in list(vars(cls).items()):
        if name.startswith("_") or not inspect.isfunction(attr):
            continue
        setattr(
            cls,
            name,
            mlflow.trace(name=f"{cls.__name__}.{name}", span_type=span_type)(attr),
        )
    return cls


def set_span_attributes(**attrs) -> None:
    """Record key-value attributes on the currently active MLflow span.

    Call this from inside a traced function. The flag is checked on every call,
    not only at import time. The function does nothing if tracing is disabled
    or if no span is active, so it is safe to call from untraced code paths.

    Args:
        **attrs: Attribute names and values to record on the active span.
            Values should be serializable by MLflow.

    Returns:
        None

    Example:
        >>> @trace(span_type=SpanType.RETRIEVER)
        ... def retrieve(query: str) -> list[str]:
        ...     results = ...
        ...     set_span_attributes(query_length=len(query), num_results=len(results))
        ...     return results
    """

    if not tracing_enabled():
        return
    import mlflow

    span = mlflow.get_current_active_span()
    if span is not None:
        span.set_attributes(attrs)


def configure_tracing() -> None:
    """Set up MLflow tracing for the process if tracing is enabled.

    Does nothing unless ``tracing_enabled()`` returns True, which means the
    ``RAG_MLFLOW_TRACING`` environment variable is set to a truthy value. When
    tracing is enabled, the function:

    1. Points MLflow at the tracking server at ``http://127.0.0.1:5000``.
    2. Activates the ``skill-router`` experiment, creating it if it does not
       already exist.
    3. Turns on MLflow autologging with ``mlflow.autolog()``, which instruments
       every supported library that is installed.

    The function changes global MLflow state for the whole process. Any later
    MLflow call uses the tracking URI and experiment set here, and autologging
    affects every supported library call made after this runs. Call it once,
    early in startup, before any traced code runs. Calling it again repeats
    the same setup.

    The ``mlflow`` import happens inside the function. When tracing is disabled,
    MLflow is never imported, so the module can be loaded without it.

    Returns:
        None

    Raises:
        mlflow.exceptions.MlflowException: May be raised by
            ``set_experiment`` if the tracking server cannot be reached or
            the experiment cannot be created.

    Example:
        >>> os.environ["RAG_MLFLOW_TRACING"] = "1"
        >>> configure_tracing()  # tracking URI, experiment, and autologging are now set
        >>> configure_tracing()  # no-op if RAG_MLFLOW_TRACING is unset or false
    """

    if not tracing_enabled():
        return
    import mlflow

    mlflow.set_tracking_uri(configuration_module.MLFLOW_URL)
    mlflow.set_experiment(configuration_module.VECTOR_NAME)
    mlflow.autolog()
