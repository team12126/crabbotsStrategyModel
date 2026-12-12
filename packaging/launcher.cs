// Crabbots Scout.exe: the program the shortcuts start, and the program's own window.
//
// It finds the user's data folder, sets the environment the program expects (nothing is read from or written to the
// machine's own Python, user site or caches), starts the bundled Python (`-m app --no-window`, which serves the app on
// this computer only) and shows the app in a window of its own: an embedded WebView2 control (Chromium, in the program's own copy), so there is
// no browser, no tabs and no address bar. The Python program and everything it started end with the window (a job
// object kills the whole tree, even if this program is killed). If the program stops with an error it shows the end of
// app.log.
//
// The engine that draws the window (the WebView2 Runtime, a "fixed version" copy) is in the program's own webview2\
// folder, so nothing needs to be installed on the computer.
//
// Build (packaging/build_windows.py does this; the WebView2 SDK files come from the NuGet package):
//   csc /nologo /target:winexe /platform:x64 /optimize+ /win32icon:app\icon.ico /win32manifest:packaging\launcher.manifest
//       /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Web.Extensions.dll
//       /r:Microsoft.Web.WebView2.Core.dll /r:Microsoft.Web.WebView2.WinForms.dll
//       /out:"Crabbots Scout.exe" packaging\launcher.cs
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

static class Launcher
{
    const string Title = "Crabbots Scout";

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    static extern IntPtr FindWindow(string cls, string title);
    [DllImport("user32.dll")]
    static extern bool ShowWindow(IntPtr hwnd, int cmd);
    [DllImport("user32.dll")]
    static extern bool SetForegroundWindow(IntPtr hwnd);

    [STAThread]
    static int Main(string[] args)
    {
        try
        {
            return Run(args);
        }
        catch (Exception e)
        {
            Say(e.Message, MessageBoxIcon.Error);
            return 1;
        }
    }

    internal static void Say(string text, MessageBoxIcon icon)
    {
        MessageBox.Show(text, Title, MessageBoxButtons.OK, icon);
    }

    // The text of a file, as UTF-8 if it is (with or without a byte order mark), else in the system's code page.
    static string ReadText(string file)
    {
        byte[] bytes = File.ReadAllBytes(file);
        try
        {
            string s = new UTF8Encoding(false, true).GetString(bytes);
            return s.Length > 0 && s[0] == '\uFEFF' ? s.Substring(1) : s;
        }
        catch (DecoderFallbackException)
        {
            return Encoding.Default.GetString(bytes);
        }
    }

    // The folder the user chose when installing (or later in Settings): {"data": "D:\\Scout data"}.
    static string DataFolder(string root, string locationFile)
    {
        string data = Path.Combine(root, "data");              // the portable copy keeps its data next to the program
        if (File.Exists(locationFile))
        {
            try
            {
                var d = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(ReadText(locationFile));
                object v;
                if (d != null && d.TryGetValue("data", out v) && v is string && ((string)v).Trim().Length > 0)
                    data = ((string)v).Trim();
            }
            catch (Exception)
            {
                // an unreadable file: use the default folder
            }
        }
        return Path.GetFullPath(data);
    }

    static string Quote(string a)
    {
        return a.Length > 0 && a.IndexOfAny(new[] { ' ', '\t', '"' }) < 0 ? a : "\"" + a.Replace("\"", "\\\"") + "\"";
    }

    internal static string Tail(string file, int lines)
    {
        try
        {
            if (!File.Exists(file)) return "";
            string[] all = File.ReadAllLines(file, Encoding.UTF8);
            int from = Math.Max(0, all.Length - lines);
            return string.Join("\n", all, from, all.Length - from);
        }
        catch (Exception)
        {
            return "";
        }
    }

    static int FreePort()
    {
        var l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        int port = ((IPEndPoint)l.LocalEndpoint).Port;
        l.Stop();
        return port;
    }

    static int Run(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string python = Path.Combine(root, "python", "pythonw.exe");
        if (!File.Exists(python) || !Directory.Exists(Path.Combine(root, "app")))
            throw new Exception("The program files are missing from\n" + root + "\n\nRun the installer again.");

        bool first;
        using (var one = new Mutex(true, "Local\\CrabbotsScoutApp", out first))
        {
            if (!first)
            {
                IntPtr other = FindWindow(null, Title);
                if (other != IntPtr.Zero)
                {
                    ShowWindow(other, 9);                       // restore, if it was minimised
                    SetForegroundWindow(other);
                }
                else
                {
                    Say("Crabbots Scout is already open. Look for its window in the taskbar.", MessageBoxIcon.Information);
                }
                return 0;
            }

            string appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
            string locationFile = Path.Combine(appData, "Crabbots Scout", "location.json");
            string data = DataFolder(root, locationFile);
            try
            {
                Directory.CreateDirectory(data);
            }
            catch (Exception e)
            {
                throw new Exception("The data folder\n" + data + "\ncannot be used: " + e.Message +
                                    "\n\nChoose another folder: delete " + locationFile + " and start again, or run the installer again.");
            }

            bool headless = Array.IndexOf(args, "--no-window") >= 0;     // only serve (for another computer): no window of ours
            int port = FreePort();
            for (int i = 0; i + 1 < args.Length; i++)
                if (args[i] == "--port") int.TryParse(args[i + 1], out port);

            var psi = new ProcessStartInfo(python, "-m app")
            {
                WorkingDirectory = root,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            var env = psi.EnvironmentVariables;
            env["FRCTRACK_DATA"] = data;
            env["FRCTRACK_RUNS"] = Path.Combine(data, "runs");
            env["SCOUT_LAUNCHER_FILE"] = locationFile;
            env["PYTHONNOUSERSITE"] = "1";                     // only what is in the program folder
            env["PYTHONUTF8"] = "1";
            env["HF_HUB_OFFLINE"] = "1";                       // the models are on this computer; nothing is fetched
            env["TRANSFORMERS_OFFLINE"] = "1";
            env["YOLO_OFFLINE"] = "true";
            env["YOLO_AUTOINSTALL"] = "false";
            env.Remove("PYTHONHOME");
            env.Remove("PYTHONPATH");
            string path = env.ContainsKey("PATH") ? env["PATH"] : "";
            env["PATH"] = Path.Combine(root, "tools") + ";" + Path.Combine(root, "python") + ";" + path;
            if (!headless) psi.Arguments += " --no-window --port " + port;
            foreach (string a in args)                          // --no-window, --port N: passed on to the program
                psi.Arguments += " " + Quote(a);

            string log = Path.Combine(data, "app", "app.log");
            using (var job = new KillOnClose())
            {
                Process p = Process.Start(psi);
                job.Add(p);
                if (headless)
                {
                    p.WaitForExit();
                    return Failed(p.ExitCode, log);
                }
                Application.EnableVisualStyles();
                var window = new MainWindow(p, port, root, data, job);
                Application.Run(window);
                return window.Code;
            }
        }
    }

    internal static int Failed(int code, string log)
    {
        if (code == 0) return 0;
        string tail = Tail(log, 14);
        Say("Crabbots Scout stopped with an error (code " + code + ").\n\n" +
            (tail.Length > 0 ? tail + "\n\n" : "") + "The full log is in\n" + log, MessageBoxIcon.Error);
        return code;
    }

    internal static void OpenOutside(string uri)
    {
        try
        {
            Process.Start(new ProcessStartInfo(uri) { UseShellExecute = true });
        }
        catch (Exception)
        {
            // nothing sensible to do if the system cannot open it
        }
    }
}

// Everything started under it ends when this program ends, however it ends.
sealed class KillOnClose : IDisposable
{
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    static extern IntPtr CreateJobObject(IntPtr attributes, string name);
    [DllImport("kernel32.dll")]
    static extern bool SetInformationJobObject(IntPtr job, int infoClass, IntPtr info, uint size);
    [DllImport("kernel32.dll")]
    static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll")]
    static extern bool TerminateJobObject(IntPtr job, uint code);
    [DllImport("kernel32.dll")]
    static extern bool CloseHandle(IntPtr handle);

    [StructLayout(LayoutKind.Sequential)]
    struct BasicLimits
    {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct Counters
    {
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount;
        public ulong ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct ExtendedLimits
    {
        public BasicLimits Basic;
        public Counters Io;
        public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
    }

    IntPtr job;

    public KillOnClose()
    {
        job = CreateJobObject(IntPtr.Zero, null);
        if (job == IntPtr.Zero) return;
        var limits = new ExtendedLimits();
        limits.Basic.LimitFlags = 0x2000;                       // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        IntPtr buffer = Marshal.AllocHGlobal(Marshal.SizeOf(typeof(ExtendedLimits)));
        try
        {
            Marshal.StructureToPtr(limits, buffer, false);
            if (!SetInformationJobObject(job, 9, buffer, (uint)Marshal.SizeOf(typeof(ExtendedLimits))))
            {
                CloseHandle(job);
                job = IntPtr.Zero;
            }
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
        }
    }

    public void Add(Process p)
    {
        if (job != IntPtr.Zero) AssignProcessToJobObject(job, p.Handle);
    }

    public void KillAll()
    {
        if (job != IntPtr.Zero) TerminateJobObject(job, 1);
    }

    public void Dispose()
    {
        if (job != IntPtr.Zero)
        {
            CloseHandle(job);
            job = IntPtr.Zero;
        }
    }
}

sealed class MainWindow : Form
{
    const string Title = "Crabbots Scout";

    [DllImport("dwmapi.dll")]
    static extern int DwmSetWindowAttribute(IntPtr hwnd, int attribute, ref int value, int size);

    readonly Process python;
    readonly int port;
    readonly string root, data, url;
    readonly KillOnClose job;
    readonly WebView2 web = new WebView2();
    readonly Label status = new Label();
    bool serverUp, webUp, shown, closing;

    public int Code;

    public MainWindow(Process python, int port, string root, string data, KillOnClose job)
    {
        this.python = python;
        this.port = port;
        this.root = root;
        this.data = data;
        this.job = job;
        url = "http://127.0.0.1:" + port + "/";

        Text = Title;
        try
        {
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        }
        catch (Exception)
        {
            // the default icon
        }
        BackColor = Color.Black;
        ForeColor = Color.White;
        Rectangle area = Screen.PrimaryScreen.WorkingArea;
        ClientSize = new Size(Math.Min(1440, area.Width - 60), Math.Min(900, area.Height - 100));
        MinimumSize = new Size(Math.Min(1000, area.Width), Math.Min(640, area.Height));
        StartPosition = FormStartPosition.CenterScreen;

        status.Dock = DockStyle.Fill;
        status.TextAlign = ContentAlignment.MiddleCenter;
        status.Font = new Font("Segoe UI", 12f);
        status.ForeColor = Color.FromArgb(170, 170, 170);
        status.Text = "Starting Crabbots Scout...";
        Controls.Add(status);

        web.Dock = DockStyle.Fill;
        web.Visible = false;
        web.DefaultBackgroundColor = Color.Black;
        Controls.Add(web);

        python.EnableRaisingEvents = true;
        python.Exited += delegate
        {
            if (!IsDisposed && IsHandleCreated) BeginInvoke(new MethodInvoker(PythonStopped));
        };
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        int on = 1, black = 0;                                  // a black title bar to match the program (Windows 10 / 11)
        DwmSetWindowAttribute(Handle, 20, ref on, 4);
        DwmSetWindowAttribute(Handle, 19, ref on, 4);
        DwmSetWindowAttribute(Handle, 35, ref black, 4);
    }

    protected override void OnShown(EventArgs e)
    {
        base.OnShown(e);
        shown = true;
        var t = new Thread(WaitForServer);
        t.IsBackground = true;
        t.Start();
        StartWebView();
    }

    void WaitForServer()
    {
        DateTime until = DateTime.UtcNow.AddMinutes(4);
        while (!closing && DateTime.UtcNow < until)
        {
            try
            {
                if (Get("/", 1500) != null)
                {
                    serverUp = true;
                    BeginInvoke(new MethodInvoker(Navigate));
                    return;
                }
            }
            catch (Exception)
            {
                // not up yet
            }
            Thread.Sleep(300);
        }
        if (!closing && !IsDisposed)
            BeginInvoke(new MethodInvoker(delegate
            {
                Launcher.Say("Crabbots Scout did not start within four minutes.\n\nThe log is in\n" +
                             Path.Combine(data, "app", "app.log"), MessageBoxIcon.Error);
                Code = 1;
                Close();
            }));
    }

    string Get(string path, int timeoutMs)
    {
        var request = (HttpWebRequest)WebRequest.Create(url.TrimEnd('/') + path);
        request.Timeout = timeoutMs;
        request.Proxy = null;
        using (var response = (HttpWebResponse)request.GetResponse())
        using (var reader = new StreamReader(response.GetResponseStream(), Encoding.UTF8))
            return reader.ReadToEnd();
    }

    async void StartWebView()
    {
        try
        {
            string profile = Path.Combine(data, "app", "window");
            string engine = Path.Combine(root, "webview2");      // the program's own copy of the engine
            CoreWebView2Environment environment =
                await CoreWebView2Environment.CreateAsync(Directory.Exists(engine) ? engine : null, profile);
            await web.EnsureCoreWebView2Async(environment);
        }
        catch (Exception e)
        {
            NoRuntime(e);
            return;
        }
        CoreWebView2Settings s = web.CoreWebView2.Settings;
        s.AreDevToolsEnabled = false;
        s.IsStatusBarEnabled = false;
        web.CoreWebView2.NewWindowRequested += delegate (object sender, CoreWebView2NewWindowRequestedEventArgs ev)
        {
            ev.Handled = true;                                   // never a second window: a web address goes to the browser
            if (!ev.Uri.StartsWith(url, StringComparison.OrdinalIgnoreCase)) Launcher.OpenOutside(ev.Uri);
        };
        web.CoreWebView2.NavigationStarting += delegate (object sender, CoreWebView2NavigationStartingEventArgs ev)
        {
            if (!ev.Uri.StartsWith("http://127.0.0.1:" + port + "/", StringComparison.OrdinalIgnoreCase) &&
                !ev.Uri.StartsWith("about:", StringComparison.OrdinalIgnoreCase) &&
                !ev.Uri.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
            {
                ev.Cancel = true;                                // the program shows only itself; other pages open in the browser
                if (ev.Uri.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
                    ev.Uri.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
                    Launcher.OpenOutside(ev.Uri);                // (a file dropped on the window is never opened by itself)
            }
        };
        // A video dropped on the window: the page may not read a file's path, so it posts the file here and gets the path back.
        web.CoreWebView2.WebMessageReceived += delegate (object sender, CoreWebView2WebMessageReceivedEventArgs ev)
        {
            try
            {
                if (!ev.Source.StartsWith(url, StringComparison.OrdinalIgnoreCase)) return;
                foreach (object o in ev.AdditionalObjects)
                {
                    CoreWebView2File f = o as CoreWebView2File;
                    if (f == null) continue;
                    var reply = new Dictionary<string, object>();
                    reply["video"] = f.Path;
                    web.CoreWebView2.PostWebMessageAsJson(new JavaScriptSerializer().Serialize(reply));
                    return;
                }
            }
            catch (Exception)
            {
                // a drop that cannot be read: the page does nothing
            }
        };
        web.CoreWebView2.NavigationCompleted += delegate
        {
            if (!web.Visible && web.Source != null && web.Source.AbsoluteUri.StartsWith(url, StringComparison.OrdinalIgnoreCase))
            {
                web.Visible = true;
                status.Visible = false;
            }
        };
        webUp = true;
        Navigate();
    }

    void NoRuntime(Exception e)
    {
        closing = true;
        Launcher.Say("The window of Crabbots Scout could not start (" + e.Message + ").\n\nRun the installer again. " +
                     "If it keeps happening, the log is in\n" + Path.Combine(data, "app", "app.log"), MessageBoxIcon.Error);
        Code = 1;
        Close();
    }

    void Navigate()
    {
        if (serverUp && webUp && !closing && web.CoreWebView2 != null) web.CoreWebView2.Navigate(url);
    }

    void PythonStopped()
    {
        if (closing) return;
        closing = true;
        int code = 1;
        try
        {
            code = python.ExitCode;
        }
        catch (Exception)
        {
            // keep 1
        }
        Code = Launcher.Failed(code == 0 ? 1 : code, Path.Combine(data, "app", "app.log"));
        Close();
    }

    // True if a match is still being downloaded or processed.
    bool Busy()
    {
        try
        {
            object[] jobs = new JavaScriptSerializer().Deserialize<object[]>(Get("/api/jobs", 1500));
            foreach (object o in jobs)
            {
                var d = o as Dictionary<string, object>;
                object state;
                if (d != null && d.TryGetValue("state", out state) && (Equals(state, "running") || Equals(state, "waiting")))
                    return true;
            }
        }
        catch (Exception)
        {
            // the program does not answer: nothing to protect
        }
        return false;
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (!closing && shown && Busy() &&
            MessageBox.Show(this, "A match is still being processed.\n\nClose the app and stop it?", Title,
                            MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes)
        {
            e.Cancel = true;
            return;
        }
        closing = true;
        base.OnFormClosing(e);
    }

    protected override void OnFormClosed(FormClosedEventArgs e)
    {
        base.OnFormClosed(e);
        try
        {
            web.Dispose();
        }
        catch (Exception)
        {
            // the window is going away anyway
        }
        job.KillAll();
    }
}
