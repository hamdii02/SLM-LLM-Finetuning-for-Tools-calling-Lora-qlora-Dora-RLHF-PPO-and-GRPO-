"""Application entry point."""
from pathlib import Path
from typing import Any, Dict

from kedro.framework.context import KedroContext
from kedro.framework.hooks import hook_impl


class ProjectContext(KedroContext):
    """Users can override the remaining methods from the parent class here,
    or create new ones (e.g. as required by plugins)
    """

    project_name = "SLM Finetuning"
    project_version = "0.1.0"

    @hook_impl
    def after_catalog_created(self, catalog):
        """Hook implementation to modify catalog after creation."""
        pass
