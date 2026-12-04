"""Connect to the running HMR_FBT SteamVR driver and stream one frame of test poses."""
import math
import os
import struct
import sys
import time
import traceback

PIPE = r"\\.\pipe\hmr_fbt_trackers"


def packet(command, tracker, position=(0.0, 0.0, 0.0)):
    data = bytearray(struct.pack("<4sBBHI3d4dI", b"HMR1", 1, command, tracker, 0, *position, 1.0, 0.0, 0.0, 0.0, 0))
    checksum = 2166136261
    for value in data[:-4]:
        checksum = ((checksum ^ value) * 16777619) & 0xFFFFFFFF
    data[-4:] = struct.pack("<I", checksum)
    return bytes(data)


def main():
    import msvcrt
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.WaitNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR] * 0 + [wintypes.DWORD] * 0 + [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    print("pipe exists:", bool([p for p in os.listdir(r"\\.\pipe\\") if "hmr" in p.lower()]))
    if not kernel.WaitNamedPipeW(PIPE, 2000):
        raise ctypes.WinError(ctypes.get_last_error())
    handle = kernel.CreateFileW(PIPE, 0x40000000, 0, None, 3, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    stream = open(msvcrt.open_osfhandle(handle, os.O_BINARY), "r+b", buffering=0)
    stream.write(b"HMRFBT1\n")
    for frame in range(90):
        angle = frame * math.radians(4)
        pose = packet(1, 1, (math.sin(angle) * 0.5, 1.0, -math.cos(angle) * 0.5))
        stream.write(pose)
        time.sleep(1 / 30)
    stream.close()
    print("sent 90 hips frames; check SteamVR tracker status")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)