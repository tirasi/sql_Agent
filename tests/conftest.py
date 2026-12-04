"""Keep the mistake memory out of the real lessons.json while tests run."""
import os
import tempfile

os.environ.setdefault("LESSONS_FILE", os.path.join(tempfile.mkdtemp(prefix="nlq_lessons_"), "lessons.json"))
