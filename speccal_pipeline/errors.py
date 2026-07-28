class PipelineConfigError(ValueError):
    """Raised when the pipeline config is invalid."""


class PipelineExecutionError(RuntimeError):
    """Raised when an external command fails."""
