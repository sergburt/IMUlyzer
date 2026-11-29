[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Bundle,
    [Parameter(Mandatory = $true)][string]$Manifest,
    [Parameter(Mandatory = $true)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$ManifestSha256,
    [Parameter(Mandatory = $true)][string]$Output,
    [ValidateSet('DevelopmentHost', 'DisposableWindows')][string]$EnvironmentKind = 'DevelopmentHost',
    [string]$EnvironmentEvidence = '',
    [switch]$VerifyOnly,
    [ValidateRange(30, 600)][int]$TimeoutSeconds = 180
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$bundleRoot = (Resolve-Path -LiteralPath $Bundle).Path.TrimEnd('\')
$outputRoot = [IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $outputRoot) { throw 'Use a new output directory.' }
if ($outputRoot.Equals($bundleRoot, [StringComparison]::OrdinalIgnoreCase) -or
    $outputRoot.StartsWith($bundleRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Output must be outside the candidate.'
}
if ($EnvironmentKind -eq 'DisposableWindows' -and [string]::IsNullOrWhiteSpace($EnvironmentEvidence)) {
    throw 'Describe the disposable image, snapshot, and installed prerequisites.'
}
if ((Get-FileHash -LiteralPath $Manifest -Algorithm SHA256).Hash -ne $ManifestSha256) {
    throw 'Assembly manifest hash mismatch.'
}
$inventory = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
$expected = @{}
foreach ($entry in $inventory.files) {
    $relative = [string]$entry.path
    if ([IO.Path]::IsPathRooted($relative) -or $relative.Contains(':')) { throw 'Unsafe manifest path.' }
    $absolute = [IO.Path]::GetFullPath((Join-Path $bundleRoot $relative))
    if (-not $absolute.StartsWith($bundleRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Manifest path escaped candidate.'
    }
    $key = $absolute.Substring($bundleRoot.Length + 1).Replace('\', '/')
    if ($expected.ContainsKey($key)) { throw 'Duplicate manifest path.' }
    $expected[$key] = $entry
}
if ($expected.Count -eq 0) { throw 'Empty manifest.' }
function Test-CandidateIntegrity {
    $all = @(Get-ChildItem -LiteralPath $bundleRoot -Recurse -Force)
    if (@($all | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count) {
        throw 'Candidate contains a reparse point; inspect it before qualification.'
    }
    $files = @($all | Where-Object { -not $_.PSIsContainer })
    if ($files.Count -ne $expected.Count) { throw 'Candidate file count differs from manifest.' }
    foreach ($file in $files) {
        $key = $file.FullName.Substring($bundleRoot.Length + 1).Replace('\', '/')
        if (-not $expected.ContainsKey($key)) { throw "Unlisted candidate file: $key" }
        $entry = $expected[$key]
        if ($file.Length -ne $entry.size -or
            (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -ne $entry.sha256) {
            throw "Candidate content mismatch: $key"
        }
    }
}
Test-CandidateIntegrity
$null = New-Item -ItemType Directory -Path $outputRoot
$report = [ordered]@{
    status = 'INCOMPLETE'; scope = 'Candidate integrity and isolated frozen non-neural smoke only'
    environment_kind = $EnvironmentKind; environment_evidence = $EnvironmentEvidence
    clean_machine_qualification = 'NOT ESTABLISHED - operator evidence and results require review'
    release_clearance = 'NOT ESTABLISHED'; microsoft_entitlement = 'NOT ESTABLISHED'
    started_utc = [DateTime]::UtcNow.ToString('o'); windows = [Environment]::OSVersion.VersionString
    os_64bit = [Environment]::Is64BitOperatingSystem
    manifest_sha256 = $ManifestSha256.ToLowerInvariant(); verified_files = $expected.Count
    runner_sha256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
    integrity_before = $true; integrity_after = $false; smoke_executed = $false
}
$savedEnvironment = @{}
try {
    if (-not $VerifyOnly) {
        $exe = Join-Path $bundleRoot 'CervicalIMULab.exe'
        if (-not $expected.ContainsKey('CervicalIMULab.exe')) { throw 'Executable absent from manifest.' }
        $windowsRoot = [Environment]::GetEnvironmentVariable('SystemRoot', 'Process')
        $diagnosticRoot = Join-Path $outputRoot 'diagnostic'
        foreach ($name in @('PATH', 'PYTHONPATH', 'PYTHONHOME', 'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_PLATFORM')) {
            $savedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $null, 'Process')
        }
        [Environment]::SetEnvironmentVariable('PATH', (Join-Path $windowsRoot 'System32') + ';' + $windowsRoot, 'Process')
        [Environment]::SetEnvironmentVariable('QT_QPA_PLATFORM', 'windows', 'Process')
        $report.smoke_executed = $true
        $process = Start-Process -FilePath $exe -ArgumentList @('--validate-release', ('"' + $diagnosticRoot + '"')) -WorkingDirectory $outputRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $outputRoot 'stdout.txt') -RedirectStandardError (Join-Path $outputRoot 'stderr.txt')
        if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
            Stop-Process -Id $process.Id -ErrorAction SilentlyContinue
            throw 'Owned diagnostic process timed out; inspect retained output.'
        }
        $process.Refresh()
        if ($process.ExitCode -ne 0) { throw "Diagnostic exited with code $($process.ExitCode)." }
        $diagnostic = Get-Content -LiteralPath (Join-Path $diagnosticRoot 'result.json') -Raw | ConvertFrom-Json
        if (-not $diagnostic.frozen -or $diagnostic.ipp_enabled -or $diagnostic.license_files_indexed -lt 1 -or
            $diagnostic.status -ne 'functional smoke PASS; release clearance NOT established') {
            throw 'Diagnostic acceptance checks failed.'
        }
        if ($diagnostic.loaded_modules.status -ne 'enumerated') { throw 'Native modules were not enumerated.' }
        $external = @(foreach ($module in $diagnostic.loaded_modules.files) {
            if (-not $module.path.StartsWith($bundleRoot + '\', [StringComparison]::OrdinalIgnoreCase) -and
                -not $module.path.StartsWith($windowsRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
                $signature = Get-AuthenticodeSignature -LiteralPath $module.path
                [ordered]@{ path = $module.path; sha256 = $module.sha256; signature_status = [string]$signature.Status }
            }
        })
        $report.external_modules_requiring_review = $external
        $report.diagnostic_sha256 = (Get-FileHash -LiteralPath (Join-Path $diagnosticRoot 'result.json') -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    Test-CandidateIntegrity
    $report.integrity_after = $true
    $report.status = if ($VerifyOnly) { 'INTEGRITY PASS - smoke not requested' } else { 'SMOKE AND INTEGRITY PASS - external review gates remain' }
} catch {
    $report.status = 'FAILED'
    $report.error = $_.Exception.Message
    throw
} finally {
    foreach ($name in $savedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnvironment[$name], 'Process')
    }
    $report.finished_utc = [DateTime]::UtcNow.ToString('o')
    $report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $outputRoot 'qualification.json') -Encoding utf8
}
Write-Output $report.status
