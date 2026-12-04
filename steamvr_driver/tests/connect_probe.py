"""Call the app's SteamVR connection method without a camera; prints the real error it reports."""
import contextlib
import io
import sys
import time
import traceback

sys.path.insert(0, ".")
import hmr_fbt.app as app  # noqa: E402

try:
    cls = next(c for c in vars(app).values() if isinstance(c, type) and hasattr(c, "_connect_steamvr"))
    obj = cls.__new__(cls)
    obj._steamvr_retry_at, obj._steamvr_retry_reason = 0.0, None
    try:
        target = cls._connect_steamvr(obj)
        print("connected:", target.connected)
        target.close()
    except Exception as error:
        print("first attempt:", type(error).__name__, "-", error)
    try:
        cls._connect_steamvr(obj)
    except Exception as error:
        print("second attempt:", type(error).__name__, "-", error)
    obj._steamvr_retry_at, obj._steamvr_retry_reason = 0.0, None
except BaseException:
    traceback.print_exc()
    sys.exit(1)