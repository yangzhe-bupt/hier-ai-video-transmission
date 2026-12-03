[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidateSet('send','receive')][string]$Role,
    [Parameter(Mandatory=$true)][ValidateSet('baseline','loss5')][string]$Case,
    [string]$ReceiverIP,
    [string]$VideoPath,
    [string]$Python='python',
    [ValidateRange(1,65535)][int]$Port=19527,
    [string]$BundleRoot,
    [switch]$PlanOnly
)

$ErrorActionPreference='Stop'
if (-not $BundleRoot) { $BundleRoot=$PSScriptRoot }
$bundle=(Resolve-Path -LiteralPath $BundleRoot).Path
if (-not (Test-Path -LiteralPath (Join-Path $bundle 'bundle_manifest.json') -PathType Leaf)) {
    throw 'Use the directory containing the unpacked 6-bit LAN bundle.'
}
if ($Role -eq 'send') {
    if (-not $ReceiverIP -or -not $VideoPath) {
        throw 'Sender requires -ReceiverIP and -VideoPath.'
    }
    $inputVideo=(Get-Item -LiteralPath $VideoPath).FullName
}

$stamp=Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$outputDir=Join-Path $bundle "outputs/controlled6_${Case}_${Role}_$stamp"
if (Test-Path -LiteralPath $outputDir) {
    throw "Output directory already exists: $outputDir"
}

$pyArgs=@('-B','-u','-m','adaptive.common32_udp','--model','wide','--seconds','5',
    $Role,'--checkpoint','assets/wide/best.pt','--device','cpu','--port',"$Port",
    '--output',$outputDir,'--control-timeout','5','--control-attempts','12')
if ($Role -eq 'receive') {
    $injection=if ($Case -eq 'loss5') {'0.05'} else {'0'}
    $pyArgs+=@('--bind','0.0.0.0','--idle-timeout','300','--inject-loss',$injection)
} else {
    $pyArgs+=@('--host',$ReceiverIP,'--video',$inputVideo,'--policy','fixed','--fixed-bits','6',
        '--pacing-bps','20000000','--initial-bps','20000000','--deadline-ms','2000',
        '--repair-attempts','4','--no-lossless-compression')
}

Write-Host "Case=$Case Role=$Role Profile=wide Seconds=5"
Write-Host "Output: $outputDir"
if ($PlanOnly) {
    [pscustomobject]@{ python=$Python; cwd=$bundle; arguments=$pyArgs } | ConvertTo-Json -Depth 3
    return
}

Push-Location -LiteralPath $bundle
try {
    & $Python -B -m adaptive.lan6_preflight --model wide --verify-only
    if ($LASTEXITCODE -ne 0) { throw '6-bit bundle preflight failed.' }
    & $Python @pyArgs
    if ($LASTEXITCODE -ne 0) { throw "Transfer failed. Keep the logs in $outputDir" }

    $result=Get-Content -Raw -LiteralPath (Join-Path $outputDir 'result.json') | ConvertFrom-Json
    $rows=@(Import-Csv -LiteralPath (Join-Path $outputDir 'gop_metrics.csv'))
    if ($result.status -ne 'completed' -or $rows.Count -ne $result.gops -or $rows.Count -eq 0) {
        throw "Incomplete result. Logs: $outputDir"
    }
    if ($Role -eq 'receive') {
        $injected=[int]$result.application_discard_count
        if (($Case -eq 'baseline' -and $injected -ne 0) -or ($Case -eq 'loss5' -and $injected -eq 0)) {
            throw "Injection verification failed: $injected injected discards. Logs: $outputDir"
        }
        if (@($rows | Where-Object { $_.state -ne 'complete' -or [int]$_.missing_elements -ne 0 }).Count) {
            throw "At least one GOP has missing features. Logs: $outputDir"
        }
        Write-Host "Receiver check passed. Injected discards: $injected"
    } else {
        if (@($rows | Where-Object { $_.features_match -ne 'True' }).Count) {
            throw "Feature equality check failed. Logs: $outputDir"
        }
        $retransmitted=($rows | Measure-Object -Property retransmitted_packets -Sum).Sum
        Write-Host "Sender check passed. Retransmitted data packets: $retransmitted"
    }
    Write-Host "Completed: $($result.frames) frames, $($result.gops) GOPs. $outputDir"
} finally {
    Pop-Location
}
