"""Run the Python unit tests and import the app modules; prints a short summary."""
import contextlib
import io
import sys
import traceback
import unittest

sys.path.insert(0, ".")
buffer = io.StringIO()
try:
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        suite = unittest.defaultTestLoader.discover("tests")
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        import hmr_fbt.app  # noqa: E402,F401
        import hmr_fbt.tabs  # noqa: E402,F401
        imports_ok = True
except BaseException:
    traceback.print_exc()
    sys.exit(1)
out = buffer.getvalue()
print("\n".join(line for line in out.splitlines() if line.startswith(("Ran ", "OK", "FAILED", "ERROR:", "FAIL:", "TypeError", "AttributeError")))[-1500:])
print("app imports ok" if imports_ok else "app import failed")
sys.exit(0 if result.wasSuccessful() and imports_ok else 1)