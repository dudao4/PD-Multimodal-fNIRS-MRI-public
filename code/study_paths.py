"""Resolve external study inputs and isolated output paths supplied by the researcher."""
import os
from pathlib import Path

def configured_path(variable, relative=""):
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(f"Set {variable} to the appropriate local directory before running this pipeline stage.")
    result = str(Path(value).expanduser().resolve() / relative.strip("/"))
    return result + os.sep if relative.endswith("/") else result
