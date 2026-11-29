// Copyright 2026 Sergejs Burtovojs. SPDX-License-Identifier: Apache-2.0
using System;
using System.IO;
using System.Text;
using System.Linq;
using System.Text.RegularExpressions;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Security.Cryptography;
using System.Web.Script.Serialization;
using System.Windows.Forms;

public static class FullPackageLauncher {
    static string Quote(string value) {
        return "\"" + Regex.Replace(value, @"(\\*)""", "$1$1\\\"").TrimEnd('\\')
            + new string('\\', 2 * (value.Length-value.TrimEnd('\\').Length)) + "\"";
    }
    static readonly JavaScriptSerializer Json = new JavaScriptSerializer();
    public static string Hash(string path) {
        using (var stream = File.OpenRead(path)) using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
    }
    static Dictionary<string, object> Read(string path) {
        return Json.Deserialize<Dictionary<string, object>>(File.ReadAllText(path));
    }
    static List<KeyValuePair<string,string>> Terms(string root, Dictionary<string, object> config) {
        var result = new List<KeyValuePair<string,string>>();
        foreach (Dictionary<string,object> row in (IEnumerable)config["documents"]) {
            string path = Path.GetFullPath(Path.Combine(root,(string)row["path"]));
            if (!path.StartsWith(root.TrimEnd('\\')+"\\",StringComparison.OrdinalIgnoreCase)) throw new Exception("Terms path escapes package.");
            if (Hash(path)!=(string)row["sha256"]) throw new Exception("Missing or altered terms: "+row["title"]);
            result.Add(new KeyValuePair<string,string>((string)row["title"],File.ReadAllText(path, row.ContainsKey("encoding") ? Encoding.GetEncoding((string)row["encoding"]) : new UTF8Encoding(false,true))));
        }
        if (result.Count < 5) throw new Exception("Incomplete component terms.");
        return result;
    }
    public static string Runtime(string root, bool enabled) {
        string path = Path.Combine(root, enabled ? "neural\\runtimes" : "no-bundled-neural-runtime");
        if (enabled && !File.Exists(Path.Combine(path,"tapnext","manifest.json"))) throw new Exception("Bundled runtime missing.");
        if (!enabled && Directory.Exists(path)) throw new Exception("Disabled runtime directory must not exist.");
        return path;
    }
    sealed class TermsForm : Form {
        public string Choice = "cancel";
        public readonly CheckBox Agreement = new CheckBox();
        public readonly Button Enable = new Button();
        public readonly TabControl Tabs = new TabControl();
        public TermsForm(List<KeyValuePair<string,string>> docs, string root) {
            Text="IMUlyzer - optional bundled runtime terms"; Size=new Size(1080,760);
            MinimumSize=new Size(850,600); StartPosition=FormStartPosition.CenterScreen;
            var layout = new TableLayoutPanel { Dock=DockStyle.Fill, RowCount=3, ColumnCount=1 };
            layout.RowStyles.Add(new RowStyle(SizeType.Percent,100));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute,70));
            layout.RowStyles.Add(new RowStyle(SizeType.Absolute,48));
            Tabs.Dock=DockStyle.Fill;
            foreach(var doc in docs) {
                var tab = new TabPage(doc.Key);
                tab.Controls.Add(new RichTextBox { Dock=DockStyle.Fill, ReadOnly=true, DetectUrls=false, Font=new Font("Segoe UI",10), Text=doc.Value });
                Tabs.TabPages.Add(tab);
            }
            Agreement.Dock=DockStyle.Fill; Agreement.Checked=false;
            Agreement.Text="I have reviewed and agree to the terms applicable to bundled NVIDIA and Intel components, and have authority to do so. Open-source rights remain unchanged.";
            Enable.Text="Enable bundled runtime"; Enable.AutoSize=true; Enable.Enabled=false;
            Agreement.CheckedChanged += delegate { Enable.Enabled=Agreement.Checked; };
            Enable.Click += delegate { if(Agreement.Checked) { Choice="accept"; Close(); } };
            var without = new Button { Text="Open without bundled runtime",AutoSize=true };
            without.Click += delegate { Choice="without"; Close(); };
            var cancel = new Button { Text="Cancel", AutoSize=true };
            cancel.Click += delegate { Choice="cancel"; Close(); };
            var buttons = new FlowLayoutPanel { Dock=DockStyle.Fill, FlowDirection=FlowDirection.RightToLeft };
            buttons.Controls.Add(Enable); buttons.Controls.Add(without); buttons.Controls.Add(cancel);
            var licenses = new Button { Text="All licenses", AutoSize=true };
            licenses.Click += delegate {
                Process.Start(new ProcessStartInfo(Path.Combine(root,"licenses","INDEX.html")) {UseShellExecute=true});
            };
            buttons.Controls.Add(licenses);
            layout.Controls.Add(Tabs,0,0); layout.Controls.Add(Agreement,0,1); layout.Controls.Add(buttons,0,2);
            Controls.Add(layout);
        }
    }
    [STAThread] public static int Main(string[] args) {
        bool validate = args.Length==2 && args[0]=="--validate-only";
        try {
            string root=Path.GetDirectoryName(System.Reflection.Assembly.GetExecutingAssembly().Location);
            string exe=Path.Combine(root,"app","CervicalIMULab.exe");
            if(!File.Exists(exe)) throw new Exception("Application executable missing.");
            string roster = Path.Combine(root, "SHA256SUMS.txt");
            if (File.Exists(roster)) {
                foreach (string line in File.ReadLines(roster)) {
                    if (line.Length <= 66) continue;
                    string file = Path.Combine(root, line.Substring(66).Replace('/', Path.DirectorySeparatorChar));
                    if (file.Length >= 260 && !File.Exists(file))
                        throw new IOException("A packaged file cannot be opened at this folder depth. Extract the whole portable to a shorter local folder and try again. File: " + file);
                }
            }
            byte[] manifest=File.ReadAllBytes(Path.Combine(root,"terms","recipient-terms.json"));
            var config=Json.Deserialize<Dictionary<string,object>>(new UTF8Encoding(false,true).GetString(manifest).TrimStart('\uFEFF'));
            var docs=Terms(root,config);
            string fingerprint;
            using(var sha=SHA256.Create()) fingerprint=BitConverter.ToString(sha.ComputeHash(manifest)).Replace("-","").ToLowerInvariant();
            if(validate) {
                using(var form=new TermsForm(docs,root)) {
                    if(form.Agreement.Checked || form.Enable.Enabled || form.Choice!="cancel") throw new Exception("Unsafe consent default.");
                    form.Agreement.Checked=true; if(!form.Enable.Enabled) throw new Exception("Consent event failed.");
                    form.Agreement.Checked=false; if(form.Enable.Enabled) throw new Exception("Uncheck event failed.");
                    if(File.Exists(args[1])) throw new Exception("Refuse to overwrite validation evidence.");
                    File.WriteAllText(args[1],Json.Serialize(new {passed=true,terms_documents=docs.Count,unchecked_by_default=true,acceptance_recorded=false,app_launched=false,enabled_runtime=Runtime(root,true),disabled_runtime=Runtime(root,false),terms_sha256=fingerprint, repository_root=root, session_root=Path.Combine(root,"Sessions Library")}),new UTF8Encoding(false));
                }
                return 0;
            }
            bool enabled=!args.Contains("--without-neural");
            if(enabled) {
                string receiptRoot=Path.Combine(root,"user-data","runtime-terms");
                string receipt=Path.Combine(receiptRoot,fingerprint+".json"); bool accepted=false;
                if(File.Exists(receipt) && !args.Contains("--review-terms")) {
                    try { var prior=Read(receipt); accepted=(bool)prior["accepted"] && (string)prior["terms_sha256"]==fingerprint; } catch { accepted=false; }
                }
                if(!accepted) {
                    Application.EnableVisualStyles();
                    using(var form=new TermsForm(docs,root)) {
                        form.ShowDialog();
                        if(form.Choice=="cancel") return 0;
                        if(form.Choice=="without") enabled=false;
                        else if(form.Choice=="accept") {
                            Directory.CreateDirectory(receiptRoot);
                            File.WriteAllText(receipt,Json.Serialize(new {accepted=true,terms_sha256=fingerprint,documents=config["documents"],accepted_utc=DateTime.UtcNow.ToString("o"),scope="Bundled component terms only; no telemetry"}),new UTF8Encoding(false));
                        } else throw new Exception("Unknown terms choice.");
                    }
                }
            }
            if (!File.Exists(Path.Combine(root,"Sessions Library","last_saved.json"))) throw new Exception("Packaged session library is missing.");
            var forwarded=args.Where(x => x!="--without-neural" && x!="--review-terms").ToArray();
            if (forwarded.Any(x => x=="--repo-root" || x.StartsWith("--repo-root="))) throw new Exception("This launcher uses the packaged repository.");
            var start=new ProcessStartInfo(exe) {UseShellExecute=false,WorkingDirectory=root,
                Arguments="--repo-root "+Quote(root)+" "+String.Join(" ",forwarded.Select(Quote).ToArray())};
            foreach(string key in new[]{"PYTHONPATH","PYTHONHOME","QT_PLUGIN_PATH","QT_QPA_PLATFORM_PLUGIN_PATH"}) start.EnvironmentVariables.Remove(key);
            start.EnvironmentVariables["CERVICAL_IMU_SESSION_ROOT"]=Path.Combine(root,"Sessions Library");
            start.EnvironmentVariables["IMULYZER_PARAMETER_RESULTS_ROOT"]=Path.Combine(root,"article-parameter-results");
            start.EnvironmentVariables["CERVICAL_IMU_DATA_DIR"]=Path.Combine(root,"user-data");
            start.EnvironmentVariables["CERVICAL_IMU_NEURAL_RUNTIME_ROOT"]=Runtime(root,enabled);
            start.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"]="1";
            start.EnvironmentVariables["CERVICAL_IMU_TAPNEXT_CACHE_ROOT"]=Path.Combine(root,"user-data","tapnext-pass-cache");
            Process.Start(start); return 0;
        } catch(Exception error) {
            if(!validate) MessageBox.Show(error.Message,"IMUlyzer startup error",MessageBoxButtons.OK,MessageBoxIcon.Error);
            else Console.Error.WriteLine(error.ToString());
            return 1;
        }
    }
}
