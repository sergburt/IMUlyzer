[CmdletBinding()]
param([switch]$WithoutNeural, [switch]$ReviewTerms, [switch]$ValidateOnly, [switch]$DefinitionsOnly)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Get-PackageTerms([string]$Root) {
    $configPath = Join-Path $Root 'terms\recipient-terms.json'
    $config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $documents = @()
    foreach ($entry in $config.documents) {
        $path = [IO.Path]::GetFullPath((Join-Path $Root $entry.path))
        if (-not $path.StartsWith($Root.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Terms path escaped package.' }
        if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) { throw "Missing or altered terms: $($entry.title)" }
        $documents += [pscustomobject]@{Title=$entry.title; Text=[IO.File]::ReadAllText($path)}
    }
    return [pscustomobject]@{Documents=$documents; Fingerprint=(Get-FileHash -LiteralPath $configPath -Algorithm SHA256).Hash.ToLowerInvariant()}
}

function New-TermsDialog($Terms) {
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    $form = New-Object System.Windows.Forms.Form
    $form.Text = 'IMUlyzer - optional bundled runtime terms'
    $form.Size = New-Object System.Drawing.Size(1080, 760)
    $form.MinimumSize = New-Object System.Drawing.Size(850, 600)
    $form.StartPosition = 'CenterScreen'
    $form.Tag = 'cancel'
    $layout = New-Object System.Windows.Forms.TableLayoutPanel
    $layout.Dock = 'Fill'; $layout.RowCount = 3; $layout.ColumnCount = 1
    [void]$layout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle('Percent',100)))
    [void]$layout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle('Absolute',70)))
    [void]$layout.RowStyles.Add((New-Object System.Windows.Forms.RowStyle('Absolute',48)))
    $tabs = New-Object System.Windows.Forms.TabControl; $tabs.Dock = 'Fill'
    foreach ($doc in $Terms.Documents) {
        $tab = New-Object System.Windows.Forms.TabPage; $tab.Text = $doc.Title
        $text = New-Object System.Windows.Forms.RichTextBox
        $text.Dock = 'Fill'; $text.ReadOnly = $true; $text.DetectUrls = $false
        $text.Font = New-Object System.Drawing.Font('Segoe UI',10)
        $text.Text = $doc.Text
        $tab.Controls.Add($text); $tabs.TabPages.Add($tab)
    }
    $check = New-Object System.Windows.Forms.CheckBox
    $check.Dock = 'Fill'; $check.Checked = $false
    $check.Text = 'I have reviewed and agree to the terms applicable to the bundled NVIDIA and Intel components, and have authority to do so. Open-source rights remain unchanged.'
    $buttons = New-Object System.Windows.Forms.FlowLayoutPanel
    $buttons.Dock = 'Fill'; $buttons.FlowDirection = 'RightToLeft'
    $accept = New-Object System.Windows.Forms.Button
    $accept.Text = 'Enable bundled runtime'; $accept.AutoSize = $true; $accept.Enabled = $false
    $decline = New-Object System.Windows.Forms.Button
    $decline.Text = 'Open without bundled runtime'; $decline.AutoSize = $true
    $cancel = New-Object System.Windows.Forms.Button; $cancel.Text = 'Cancel'; $cancel.AutoSize = $true
    $check.Add_CheckedChanged({$accept.Enabled = $check.Checked}.GetNewClosure())
    $accept.Add_Click({if ($check.Checked) { $form.Tag = 'accept'; $form.Close() }}.GetNewClosure())
    $decline.Add_Click({$form.Tag = 'without'; $form.Close()}.GetNewClosure())
    $cancel.Add_Click({$form.Tag = 'cancel'; $form.Close()}.GetNewClosure())
    $buttons.Controls.Add($accept); $buttons.Controls.Add($decline); $buttons.Controls.Add($cancel)
    $layout.Controls.Add($tabs,0,0); $layout.Controls.Add($check,0,1); $layout.Controls.Add($buttons,0,2)
    $form.Controls.Add($layout)
    return [pscustomobject]@{Form=$form; Accept=$accept; Check=$check; Decline=$decline; Cancel=$cancel; Tabs=$tabs}
}

function Get-LaunchConfiguration([string]$Root, [bool]$EnableNeural) {
    $exe = Join-Path $Root 'app\CervicalIMULab.exe'
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Application executable is missing.' }
    $runtime = if ($EnableNeural) { Join-Path $Root 'neural\runtimes' } else { Join-Path $Root 'no-bundled-neural-runtime' }
    if ($EnableNeural -and -not (Test-Path -LiteralPath (Join-Path $runtime 'tapnext\manifest.json'))) { throw 'Bundled runtime is missing.' }
    if (-not $EnableNeural -and (Test-Path -LiteralPath $runtime)) { throw 'Disabled runtime path must not exist.' }
    return [pscustomobject]@{Executable=$exe; RuntimeRoot=$runtime; WorkingDirectory=(Join-Path $Root 'app')}
}

if ($DefinitionsOnly) { return }
$packageRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$terms = Get-PackageTerms $packageRoot
if ($ValidateOnly) {
    Get-LaunchConfiguration $packageRoot $true | ConvertTo-Json
    Write-Output "Terms verified: $($terms.Documents.Count); fingerprint: $($terms.Fingerprint). No agreement accepted and no app launched."
    return
}
$useNeural = -not $WithoutNeural
if ($useNeural) {
    $receiptRoot = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'IMUlyzer\runtime-terms'
    $receipt = Join-Path $receiptRoot ($terms.Fingerprint + '.json')
    $accepted = $false
    if ((Test-Path -LiteralPath $receipt) -and -not $ReviewTerms) {
        try { $prior = Get-Content -LiteralPath $receipt -Raw | ConvertFrom-Json; $accepted = $prior.accepted -eq $true -and $prior.terms_sha256 -eq $terms.Fingerprint } catch { $accepted = $false }
    }
    if (-not $accepted) {
        $dialog = New-TermsDialog $terms
        [void]$dialog.Form.ShowDialog()
        $choice = $dialog.Form.Tag
        $dialog.Form.Dispose()
        if ($choice -eq 'cancel') { return }
        if ($choice -eq 'without') { $useNeural = $false }
        elseif ($choice -eq 'accept') {
            [void][IO.Directory]::CreateDirectory($receiptRoot)
            $record = @{accepted=$true; terms_sha256=$terms.Fingerprint; accepted_utc=[DateTime]::UtcNow.ToString('o'); scope='Bundled component terms only; no telemetry'}
            [IO.File]::WriteAllText($receipt, ($record | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
        } else { throw 'Unknown terms choice.' }
    }
}
$launch = Get-LaunchConfiguration $packageRoot $useNeural
$start = New-Object System.Diagnostics.ProcessStartInfo
$start.FileName = $launch.Executable; $start.WorkingDirectory = $launch.WorkingDirectory
$start.UseShellExecute = $false
$start.EnvironmentVariables['CERVICAL_IMU_NEURAL_RUNTIME_ROOT'] = $launch.RuntimeRoot
$start.EnvironmentVariables['PYTHONDONTWRITEBYTECODE'] = '1'
$start.EnvironmentVariables['CERVICAL_IMU_TAPNEXT_CACHE_ROOT'] = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'IMUlyzer\tapnext-pass-cache'
[void][System.Diagnostics.Process]::Start($start)
