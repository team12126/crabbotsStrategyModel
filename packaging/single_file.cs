// CrabbotsScout-<version>-Installer.exe: the installer as one file.
//
// The Inno Setup installer is too big for one file (over 2 GB, so it comes as Setup.exe plus .bin parts). This small
// program carries those parts at the end of its own file (packaging/build_windows.py appends them and a table that says
// where each one is), copies them to a temporary folder, starts the Setup .exe from there with the same command line, waits
// for it, and deletes the folder again. The parts are already compressed, so they are stored as they are.
//
// File layout:  [this program][part 1][part 2]...[table][8 bytes: where the table starts][8 bytes: CSCOUT01]
// Table:        int32 count, then per part: string name, int64 offset, int64 length   (BinaryWriter format)
//
// Build (packaging/build_windows.py does this):
//   csc /nologo /target:winexe /optimize+ /win32icon:app\icon.ico /r:System.Windows.Forms.dll /r:System.Drawing.dll
//       /out:stub.exe packaging\single_file.cs
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Text;
using System.Threading;
using System.Windows.Forms;

static class Installer
{
    const string Title = "Crabbots Scout";
    static readonly byte[] Magic = Encoding.ASCII.GetBytes("CSCOUT01");

    sealed class Part
    {
        public string Name;
        public long Offset, Length;
    }

    [STAThread]
    static int Main(string[] args)
    {
        string dir = null;
        try
        {
            string me = Application.ExecutablePath;
            List<Part> parts = ReadTable(me);
            long total = 0;
            foreach (Part p in parts) total += p.Length;

            dir = Path.Combine(Path.GetTempPath(), "CrabbotsScoutSetup-" + Guid.NewGuid().ToString("N").Substring(0, 8));
            Directory.CreateDirectory(dir);
            long free = new DriveInfo(Path.GetPathRoot(Path.GetFullPath(dir))).AvailableFreeSpace;
            if (free < total + (300L << 20))
            {
                Say("There is not enough free space to unpack the installer.\n\nIt needs about "
                    + Gb(total + (300L << 20)) + " in the temporary folder (" + Path.GetTempPath() + ") and has "
                    + Gb(free) + ".\n\nFree some space on that drive and start it again. The program itself needs about 7 GB more where it is installed.",
                    MessageBoxIcon.Warning);
                return 2;
            }

            if (!Unpack(me, parts, total, dir)) return 3;

            // Setup looks for its .bin parts under a name made from its own file name, so it keeps the name it was built with.
            string setup = null;
            foreach (Part p in parts)
                if (p.Name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase)) setup = Path.Combine(dir, p.Name);
            if (setup == null) throw new InvalidDataException("This installer file is damaged. Download it again.");
            ProcessStartInfo psi = new ProcessStartInfo(setup, Join(args));
            psi.WorkingDirectory = dir;
            psi.UseShellExecute = true;
            int code;
            using (Process proc = Process.Start(psi))
            {
                proc.WaitForExit();
                code = proc.ExitCode;
            }
            return code;
        }
        catch (Exception e)
        {
            Say(e.Message, MessageBoxIcon.Error);
            return 1;
        }
        finally
        {
            Cleanup(dir);
        }
    }

    static string Join(string[] args)
    {
        StringBuilder b = new StringBuilder();
        foreach (string a in args)
        {
            if (b.Length > 0) b.Append(' ');
            b.Append(a.IndexOf(' ') >= 0 && !a.StartsWith("\"") && a.IndexOf('=') < 0 ? "\"" + a + "\"" : QuoteValue(a));
        }
        return b.ToString();
    }

    // "/DIR=C:\some folder" must reach Setup.exe as /DIR="C:\some folder".
    static string QuoteValue(string a)
    {
        int eq = a.IndexOf('=');
        if (eq > 0 && eq + 1 < a.Length && a.IndexOf(' ') >= 0 && a[eq + 1] != '"') return a.Substring(0, eq + 1) + "\"" + a.Substring(eq + 1) + "\"";
        return a;
    }

    static string Gb(long bytes)
    {
        return (bytes / 1073741824.0).ToString("0.0") + " GB";
    }

    static void Say(string text, MessageBoxIcon icon)
    {
        MessageBox.Show(text, Title, MessageBoxButtons.OK, icon);
    }

    static void Cleanup(string dir)
    {
        if (dir == null) return;
        for (int i = 0; i < 20; i++)
        {
            try
            {
                if (Directory.Exists(dir)) Directory.Delete(dir, true);
                return;
            }
            catch (Exception)
            {
                Thread.Sleep(500);
            }
        }
    }

    static List<Part> ReadTable(string path)
    {
        using (FileStream f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            if (f.Length < 16) throw new InvalidDataException("This installer file is incomplete. Download it again.");
            f.Seek(f.Length - 16, SeekOrigin.Begin);
            BinaryReader r = new BinaryReader(f);
            long table = r.ReadInt64();
            byte[] magic = r.ReadBytes(8);
            for (int i = 0; i < Magic.Length; i++)
                if (magic[i] != Magic[i])
                    throw new InvalidDataException("This installer file is incomplete or damaged. Download it again.");
            if (table < 0 || table >= f.Length - 16) throw new InvalidDataException("This installer file is damaged. Download it again.");
            f.Seek(table, SeekOrigin.Begin);
            int n = r.ReadInt32();
            List<Part> parts = new List<Part>();
            for (int i = 0; i < n; i++)
            {
                Part p = new Part();
                p.Name = r.ReadString();
                p.Offset = r.ReadInt64();
                p.Length = r.ReadInt64();
                if (p.Offset < 0 || p.Length < 0 || p.Offset + p.Length > table || p.Name.IndexOfAny(new char[] { '\\', '/', ':' }) >= 0)
                    throw new InvalidDataException("This installer file is damaged. Download it again.");
                parts.Add(p);
            }
            return parts;
        }
    }

    // Copies the parts out with a small window that shows how far it is. Returns false if the user closed it.
    static bool Unpack(string me, List<Part> parts, long total, string dir)
    {
        bool cancelled = false, done = false;
        Exception failure = null;
        long copied = 0;

        Form form = new Form();
        form.Text = Title;
        form.FormBorderStyle = FormBorderStyle.FixedDialog;
        form.MaximizeBox = false;
        form.MinimizeBox = false;
        form.StartPosition = FormStartPosition.CenterScreen;
        form.ClientSize = new Size(460, 112);
        form.BackColor = Color.FromArgb(10, 10, 10);
        form.ForeColor = Color.White;
        form.Icon = Icon.ExtractAssociatedIcon(me);

        Label head = new Label();
        head.Text = "Preparing the installer";
        head.Font = new Font("Segoe UI Semibold", 11f);
        head.ForeColor = Color.FromArgb(255, 95, 0);
        head.SetBounds(20, 16, 420, 24);
        form.Controls.Add(head);

        Label sub = new Label();
        sub.Text = "Unpacking about " + Gb(total) + " to a temporary folder. The installer opens when this is done.";
        sub.Font = new Font("Segoe UI", 9f);
        sub.ForeColor = Color.FromArgb(190, 190, 190);
        sub.SetBounds(20, 44, 420, 32);
        form.Controls.Add(sub);

        ProgressBar bar = new ProgressBar();
        bar.Minimum = 0;
        bar.Maximum = 1000;
        bar.SetBounds(20, 82, 420, 12);
        form.Controls.Add(bar);

        form.FormClosing += delegate (object s, FormClosingEventArgs e)
        {
            if (!done) cancelled = true;
        };

        System.Windows.Forms.Timer tick = new System.Windows.Forms.Timer();
        tick.Interval = 150;
        tick.Tick += delegate
        {
            long c = Interlocked.Read(ref copied);
            bar.Value = total > 0 ? (int)Math.Min(1000, c * 1000 / total) : 1000;
            if (done) form.Close();
        };

        Thread worker = new Thread(delegate ()
        {
            try
            {
                byte[] buffer = new byte[4 << 20];
                using (FileStream src = new FileStream(me, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20))
                {
                    foreach (Part p in parts)
                    {
                        src.Seek(p.Offset, SeekOrigin.Begin);
                        using (FileStream dst = new FileStream(Path.Combine(dir, p.Name), FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20))
                        {
                            long left = p.Length;
                            while (left > 0)
                            {
                                if (cancelled) return;
                                int n = src.Read(buffer, 0, (int)Math.Min(buffer.Length, left));
                                if (n <= 0) throw new EndOfStreamException("This installer file is incomplete. Download it again.");
                                dst.Write(buffer, 0, n);
                                left -= n;
                                Interlocked.Add(ref copied, n);
                            }
                        }
                    }
                }
            }
            catch (Exception e)
            {
                failure = e;
            }
            finally
            {
                done = true;
            }
        });
        worker.IsBackground = true;
        form.Shown += delegate
        {
            tick.Start();
            worker.Start();
        };
        Application.Run(form);
        tick.Stop();
        worker.Join();

        if (failure != null) throw new IOException("The installer could not be unpacked: " + failure.Message, failure);
        return !cancelled;
    }
}
