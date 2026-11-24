"""Keeps the suite's uploads out of the file a running sandbox reads."""

import os
import tempfile
from pathlib import Path

from sandbox.attachments import ATTACHMENTS_PATH_VARIABLE

os.environ.setdefault(ATTACHMENTS_PATH_VARIABLE, str(Path(tempfile.mkdtemp(prefix="medagent-tests-")) / "attachments.db"))
