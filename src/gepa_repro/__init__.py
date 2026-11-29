"""Configuration-driven, API-only reproduction of the GEPA paper."""

import os

# The CLI loads the selected env file explicitly; dependency auto-loading would
# make an unrelated root .env look like higher-priority process configuration.
os.environ["PYTHON_DOTENV_DISABLED"] = "true"

__version__ = "0.1.0"
