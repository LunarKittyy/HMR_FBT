using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Runtime.InteropServices;
using System.Windows.Forms;

namespace HMRFBTLauncher
{
    internal static class Program
    {
        private const string UvZipUrl =
            "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip";

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AllocConsole();

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool FreeConsole();

        [DllImport("kernel32.dll")]
        private static extern IntPtr GetConsoleWindow();

        [DllImport("user32.dll")]
        private static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);

        private delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

        [DllImport("user32.dll")]
        private static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);

        [DllImport("user32.dll")]
        private static extern bool IsWindowVisible(IntPtr hWnd);

        [DllImport("user32.dll")]
        private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);

        [DllImport("user32.dll", CharSet = CharSet.Auto)]
        private static extern int GetWindowText(IntPtr hWnd, System.Text.StringBuilder lpString, int nMaxCount);

        [DllImport("user32.dll", CharSet = CharSet.Auto)]
        private static extern int GetWindowTextLength(IntPtr hWnd);

        private const uint TH32CS_SNAPPROCESS = 0x00000002;

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
        private struct PROCESSENTRY32
        {
            public uint dwSize;
            public uint cntUsage;
            public uint th32ProcessID;
            public IntPtr th32DefaultHeapID;
            public uint th32ModuleID;
            public uint cntThreads;
            public uint th32ParentProcessID;
            public int pcPriClassBase;
            public uint dwFlags;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)]
            public string szExeFile;
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr CreateToolhelp32Snapshot(uint dwFlags, uint th32ProcessID);

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Auto)]
        private static extern bool Process32First(IntPtr hSnapshot, ref PROCESSENTRY32 lppe);

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Auto)]
        private static extern bool Process32Next(IntPtr hSnapshot, ref PROCESSENTRY32 lppe);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool CloseHandle(IntPtr hObject);

        [STAThread]
        private static int Main()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(
                Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            Directory.SetCurrentDirectory(baseDir);

            string venvDir = Path.Combine(baseDir, ".venv");
            string pythonExe = Path.Combine(venvDir, "Scripts", "python.exe");
            string pythonwExe = Path.Combine(venvDir, "Scripts", "pythonw.exe");
            string readyMarker = Path.Combine(venvDir, ".hmr_fbt_ready");
            string guiScript = Path.Combine(baseDir, "hmr_fbt_gui.py");

            if (!File.Exists(guiScript))
            {
                MessageBox.Show(
                    "Could not find hmr_fbt_gui.py in:\n" + baseDir,
                    "HMR_FBT",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return 1;
            }

            bool needsSetup = !File.Exists(pythonwExe) || !File.Exists(readyMarker);
            if (needsSetup)
            {
                AllocConsole();
                Console.Title = "HMR_FBT — First-Time Setup";
                try
                {
                    RunSetup(baseDir, venvDir, pythonExe);
                    Console.WriteLine();
                    Console.WriteLine("[4/4] Launching HMR_FBT GUI (waiting for window)...");

                    if (!LaunchAndWaitForGui(pythonwExe, guiScript, baseDir))
                    {
                        Console.WriteLine("Press any key to exit...");
                        try { Console.ReadKey(true); } catch { }
                        return 1;
                    }

                    File.WriteAllText(readyMarker, DateTime.UtcNow.ToString("o"));
                    Console.WriteLine("HMR_FBT GUI is running!");
                    System.Threading.Thread.Sleep(800);
                    return 0;
                }
                catch (Exception ex)
                {
                    Console.WriteLine();
                    Console.WriteLine("Setup failed: " + ex.Message);
                    Console.WriteLine("Press any key to exit...");
                    try { Console.ReadKey(true); } catch { }
                    return 1;
                }
                finally
                {
                    IntPtr consoleWnd = GetConsoleWindow();
                    if (consoleWnd != IntPtr.Zero)
                    {
                        ShowWindow(consoleWnd, 0);
                    }
                    FreeConsole();
                }
            }

            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = pythonwExe,
                    Arguments = "\"" + guiScript + "\"",
                    WorkingDirectory = baseDir,
                    UseShellExecute = false
                };
                Process.Start(psi);
                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Failed to launch HMR_FBT:\n" + ex.Message,
                    "HMR_FBT",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return 1;
            }
        }

        private static void RunSetup(string baseDir, string venvDir, string pythonExe)
        {
            Console.WriteLine("HMR_FBT First-Time Setup");
            Console.WriteLine("========================");
            Console.WriteLine();

            string uvExe = EnsureUv(baseDir);

            if (!File.Exists(pythonExe))
            {
                Console.WriteLine("[1/3] Creating Python 3.12 virtual environment...");
                RunCommand(uvExe, "venv \"" + venvDir + "\" --python 3.12", baseDir);
            }
            else
            {
                Console.WriteLine("[1/3] Virtual environment found.");
            }

            Console.WriteLine("[2/3] Installing PyTorch (CUDA 12.8)...");
            RunCommand(
                uvExe,
                "pip install --python \"" + pythonExe + "\" torch torchvision --index-url https://download.pytorch.org/whl/cu128",
                baseDir);

            string reqFile = Path.Combine(baseDir, "requirements.txt");
            if (!File.Exists(reqFile))
            {
                throw new FileNotFoundException("requirements.txt not found", reqFile);
            }

            Console.WriteLine("[3/3] Installing HMR_FBT dependencies...");
            RunCommand(
                uvExe,
                "pip install --python \"" + pythonExe + "\" -r \"" + reqFile + "\"",
                baseDir);

            string dmlOrtDir = Path.Combine(baseDir, ".dml_ort");
            Console.WriteLine("[3b/3] Installing DirectML runtime (AMD/Intel/Integrated GPU)...");
            RunCommand(
                uvExe,
                "pip install --python \"" + pythonExe + "\" --target \"" + dmlOrtDir + "\" --no-deps onnxruntime-directml",
                baseDir);
        }

        private static string EnsureUv(string baseDir)
        {
            string toolsDir = Path.Combine(baseDir, ".tools");
            string localUv = Path.Combine(toolsDir, "uv.exe");
            if (File.Exists(localUv))
            {
                return localUv;
            }

            string pathUv = FindOnPath("uv.exe");
            if (pathUv != null)
            {
                return pathUv;
            }

            Console.WriteLine("[0/3] Downloading uv package manager...");
            Directory.CreateDirectory(toolsDir);
            string zipPath = Path.Combine(toolsDir, "uv.zip");

            ServicePointManager.SecurityProtocol =
                SecurityProtocolType.Tls12 | (SecurityProtocolType)3072;

            using (var wc = new WebClient())
            {
                wc.Headers.Add("User-Agent", "HMR_FBT-Launcher");
                wc.DownloadFile(UvZipUrl, zipPath);
            }

            using (ZipArchive archive = ZipFile.OpenRead(zipPath))
            {
                foreach (ZipArchiveEntry entry in archive.Entries)
                {
                    if (entry.Name.Equals("uv.exe", StringComparison.OrdinalIgnoreCase))
                    {
                        entry.ExtractToFile(localUv, true);
                        break;
                    }
                }
            }

            try { File.Delete(zipPath); } catch { }

            if (!File.Exists(localUv))
            {
                throw new InvalidOperationException("Failed to extract uv.exe from archive.");
            }

            return localUv;
        }

        private static string FindOnPath(string exeName)
        {
            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
            foreach (string dir in pathEnv.Split(Path.PathSeparator))
            {
                if (string.IsNullOrWhiteSpace(dir)) continue;
                try
                {
                    string candidate = Path.Combine(dir.Trim(), exeName);
                    if (File.Exists(candidate)) return candidate;
                }
                catch { }
            }
            return null;
        }

        private static void RunCommand(string fileName, string arguments, string workingDir)
        {
            var psi = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = arguments,
                WorkingDirectory = workingDir,
                UseShellExecute = false
            };

            using (Process proc = Process.Start(psi))
            {
                if (proc == null)
                {
                    throw new InvalidOperationException("Could not start " + fileName);
                }
                proc.WaitForExit();
                if (proc.ExitCode != 0)
                {
                    throw new InvalidOperationException(
                        string.Format("Command failed (exit code {0}): {1} {2}", proc.ExitCode, fileName, arguments));
                }
            }
        }

        private static bool LaunchAndWaitForGui(string pythonwExe, string guiScript, string workingDir)
        {
            var psi = new ProcessStartInfo
            {
                FileName = pythonwExe,
                Arguments = "\"" + guiScript + "\"",
                WorkingDirectory = workingDir,
                UseShellExecute = false
            };

            Process proc = Process.Start(psi);
            if (proc == null)
            {
                Console.WriteLine("Failed to start HMR_FBT GUI process.");
                return false;
            }

            var sw = Stopwatch.StartNew();
            int dots = 0;
            while (!proc.HasExited)
            {
                if (HasGuiWindow((uint)proc.Id))
                {
                    Console.WriteLine();
                    return true;
                }

                if (sw.Elapsed.TotalSeconds > 60)
                {
                    Console.WriteLine();
                    Console.WriteLine("GUI is still starting in the background...");
                    return true;
                }

                dots = (dots + 1) % 4;
                Console.Write("\rWaiting for GUI window" + new string('.', dots) + new string(' ', 3 - dots));
                System.Threading.Thread.Sleep(500);
            }

            Console.WriteLine();
            Console.WriteLine("HMR_FBT GUI exited unexpectedly (exit code " + proc.ExitCode + ").");
            return false;
        }

        private static HashSet<uint> GetProcessTreePids(uint rootPid)
        {
            var pids = new HashSet<uint> { rootPid };
            IntPtr snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if (snapshot == IntPtr.Zero || snapshot == new IntPtr(-1))
            {
                return pids;
            }

            try
            {
                var relations = new List<KeyValuePair<uint, uint>>();
                var entry = new PROCESSENTRY32
                {
                    dwSize = (uint)Marshal.SizeOf(typeof(PROCESSENTRY32))
                };

                if (Process32First(snapshot, ref entry))
                {
                    do
                    {
                        relations.Add(new KeyValuePair<uint, uint>(
                            entry.th32ProcessID, entry.th32ParentProcessID));
                    } while (Process32Next(snapshot, ref entry));
                }

                bool added;
                do
                {
                    added = false;
                    foreach (var rel in relations)
                    {
                        if (pids.Contains(rel.Value) && pids.Add(rel.Key))
                        {
                            added = true;
                        }
                    }
                } while (added);
            }
            finally
            {
                CloseHandle(snapshot);
            }

            return pids;
        }

        private static bool HasGuiWindow(uint pid)
        {
            HashSet<uint> treePids = GetProcessTreePids(pid);
            bool found = false;
            EnumWindows((hWnd, lParam) =>
            {
                uint windowPid;
                GetWindowThreadProcessId(hWnd, out windowPid);
                if (!treePids.Contains(windowPid) || !IsWindowVisible(hWnd))
                {
                    return true;
                }

                int len = GetWindowTextLength(hWnd);
                if (len <= 0)
                {
                    return true;
                }

                var sb = new System.Text.StringBuilder(len + 1);
                GetWindowText(hWnd, sb, sb.Capacity);
                if (sb.ToString().StartsWith("HMR_FBT", StringComparison.Ordinal))
                {
                    found = true;
                    return false;
                }
                return true;
            }, IntPtr.Zero);
            return found;
        }
    }
}
