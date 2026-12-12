// Crabbots Scout.exe: the program the shortcuts start.
//
// It does not do any work itself. It finds the user's data folder, sets the environment the program expects
// (nothing is read from or written to the machine's own Python, user site or caches) and starts the bundled
// Python with `-m app` and no console window. If the program stops with an error it shows the end of app.log.
//
// Build (packaging/build_windows.py does this):
//   csc /nologo /target:winexe /optimize+ /win32icon:app\icon.ico /r:System.Windows.Forms.dll
//       /r:System.Web.Extensions.dll /out:"Crabbots Scout.exe" packaging\launcher.cs
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;

static class Launcher
{
    const string Title = "Crabbots Scout";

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

    static void Say(string text, MessageBoxIcon icon)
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

    static string Tail(string file, int lines)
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
                Say("Crabbots Scout is already open. Look for its window in the taskbar.", MessageBoxIcon.Information);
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
            foreach (string a in args)                          // --no-window, --port N: passed on to the program
                psi.Arguments += " " + Quote(a);

            Process p = Process.Start(psi);
            p.WaitForExit();
            if (p.ExitCode != 0)
            {
                string log = Path.Combine(data, "app", "app.log");
                string tail = Tail(log, 14);
                Say("Crabbots Scout stopped with an error (code " + p.ExitCode + ").\n\n" +
                    (tail.Length > 0 ? tail + "\n\n" : "") + "The full log is in\n" + log, MessageBoxIcon.Error);
                return p.ExitCode;
            }
        }
        return 0;
    }
}
