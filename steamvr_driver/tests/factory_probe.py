"""Load the built driver DLL and call its entry point the way SteamVR does."""
import ctypes
import re
from pathlib import Path

root = Path(__file__).resolve().parent.parent
header = (root / "openvr" / "headers" / "openvr_driver.h").read_text(encoding="utf-8")
version = re.search(r'IServerTrackedDeviceProvider_Version\s*=\s*"([^"]+)"', header).group(1)
print("version string in header:", version)

# Load with the altered-search flag and resolve by name, as SteamVR does.
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.LoadLibraryExW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint]
kernel.LoadLibraryExW.restype = ctypes.c_void_p
kernel.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
kernel.GetProcAddress.restype = ctypes.c_void_p
dll_path = str(root / "hmrfbt" / "bin" / "win64" / "driver_hmrfbt.dll")
handle = kernel.LoadLibraryExW(dll_path, None, 0x8)
print("LoadLibraryEx altered-search ->", hex(handle or 0), "error", ctypes.get_last_error())
proc = kernel.GetProcAddress(handle, b"HmdDriverFactory")
print("GetProcAddress('HmdDriverFactory') ->", hex(proc or 0), "error", ctypes.get_last_error())

factory = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int))(proc)
for label, name in (("header version", version), ("wrong version", "ServerProvider_003")):
    code = ctypes.c_int(-1)
    result = factory(name.encode(), ctypes.byref(code))
    print(f"HmdDriverFactory({label}) ->", hex(result or 0), "code", code.value)
