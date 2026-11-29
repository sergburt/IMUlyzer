[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Bundle,
    [Parameter(Mandatory = $true)][string]$Inventory,
    [Parameter(Mandatory = $true)][string]$Output
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Use a new signature audit output.' }
$bundleRoot = (Resolve-Path -LiteralPath $Bundle).Path
$payload = Get-Content -LiteralPath $Inventory -Raw | ConvertFrom-Json
$rows = foreach ($entry in $payload.native_files) {
    if ([System.IO.Path]::GetFileName($entry.path) -notmatch '^(?i:msvcp|vcruntime|concrt).*\.dll$') { continue }
    $runtimePath = [System.IO.Path]::GetFullPath((Join-Path $bundleRoot $entry.path))
    if (-not $runtimePath.StartsWith($bundleRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Runtime path escaped bundle.'
    }
    $hash = (Get-FileHash -LiteralPath $runtimePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $entry.sha256) { throw "Runtime differs from inventory: $($entry.path)" }
    $signature = Get-AuthenticodeSignature -LiteralPath $runtimePath
    $version = (Get-Item -LiteralPath $runtimePath).VersionInfo
    [ordered]@{
        path = $entry.path; sha256 = $hash; status = [string]$signature.Status
        signer = $signature.SignerCertificate.Subject
        certificate_thumbprint = $signature.SignerCertificate.Thumbprint
        company = $version.CompanyName; file_version = $version.FileVersion
        original_filename = $version.OriginalFilename
    }
}
$report = [ordered]@{
    scope = 'Exact shipped Microsoft runtime identity and signature evidence; not redistribution permission'
    runtime_count = @($rows).Count
    all_signatures_valid = (@($rows | Where-Object { $_.status -ne 'Valid' }).Count -eq 0)
    redistribution_entitlement = 'NOT ESTABLISHED - distributing person or institution must confirm'
    files = @($rows)
}
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $Output -Encoding utf8
Write-Output "Recorded $(@($rows).Count) runtimes; all signatures valid: $($report.all_signatures_valid)"
