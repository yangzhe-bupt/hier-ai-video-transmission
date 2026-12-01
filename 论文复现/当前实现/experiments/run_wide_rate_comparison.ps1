[CmdletBinding()]
param(
    [string] $Project,
    [string] $Python = 'D:\python_envs\pytorch\python.exe',
    [string] $RedsRoot = 'D:\Datasets\REDS',
    [string] $XiphRoot = 'D:\Datasets\Xiph\derf_cif',
    [string] $RunDirectory,
    [switch] $SummaryOnly
)

$ErrorActionPreference = 'Stop'
if (-not $Project) { $Project = Split-Path -Parent $PSScriptRoot }
$Project = (Resolve-Path -LiteralPath $Project).Path
$trainScript = Join-Path $Project 'experiments\run_step58_subset.py'
$evalScript = Join-Path $Project 'tools\stage1_codec.py'
$outputs = Join-Path $Project 'outputs\REDS'
$experiments = Join-Path $outputs 'mstvsclike_common32_wide_3bit_finetune'
$variant = 'mstvsclike_common32_wide_detail'
$epochs = 3
$expectedUpdates = 6000 * $epochs
$anchor = Join-Path $Project 'data\01.mp4'
$videos = [ordered]@{ akiyo_cif = 75; football_cif = 65; mobile_cif = 75 }

$wide6Run = Join-Path $outputs 'mstvsclike_common32_wide_full_ft5e6\20261130_130550'
$references = [ordered]@{
    narrow_6bit = Join-Path $outputs 'mstvsclike_common32_capacity_pilot\20261130_012707\training\base_96kib\20261130_012711_865487\mstvsclike_common32\best.pt'
    wide_4bit = Join-Path $outputs 'mstvsclike_common32_wide_4bit_finetune\20261130_181821\training\20261130_181826_271947\mstvsclike_common32_wide_detail\best.pt'
    wide_6bit = Join-Path $wide6Run 'training\20261130_130609_514909\mstvsclike_common32_wide_detail\best.pt'
}

function Get-LatestDirectory([string] $Path) {
    if (Test-Path -LiteralPath $Path -PathType Container) {
        Get-ChildItem -LiteralPath $Path -Directory | Sort-Object Name -Descending | Select-Object -First 1
    }
}

function Read-Json([string] $Path) {
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = [IO.FileStream]::new($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    try {
        $reader = [IO.StreamReader]::new($stream)
        try {
            # Windows PowerShell 5.1 can emit a JSON array as one pipeline item.
            $parsed = ConvertFrom-Json -InputObject ($reader.ReadToEnd())
            foreach ($item in $parsed) { $item }
        }
        finally { $reader.Dispose() }
    }
    finally { $stream.Dispose() }
}

function Test-RunningPython([string] $OutputDirectory) {
    $processes = Get-CimInstance -ClassName Win32_Process -Filter "Name = 'python.exe'"
    foreach ($process in $processes) {
        if ($process.CommandLine -and
            $process.CommandLine.IndexOf($OutputDirectory, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
            return $true
        }
    }
    return $false
}

function Get-Comparison([string] $Path, [string[]] $Checkpoints, [int] $Gops) {
    $latest = Get-LatestDirectory $Path
    if (-not $latest) { return }
    $file = Join-Path $latest.FullName 'comparison.json'
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { return }
    $rows = @(Read-Json $file)
    $selected = foreach ($checkpoint in $Checkpoints) {
        $matches = @($rows | Where-Object { $_.checkpoint -eq $checkpoint -and $_.gops -eq $Gops })
        if ($matches.Count -ne 1) { return }
        $matches[0]
    }
    $selected
}

$required = @($Python, $trainScript, $evalScript, $anchor, (Join-Path $RedsRoot 'val_sharp.zip'))
$required += @($references.Values)
$required += @($videos.Keys | ForEach-Object { Join-Path $XiphRoot "$_.y4m" })
foreach ($path in $required) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required file missing: $path" }
}

$existing = if ($RunDirectory) { Get-Item -LiteralPath $RunDirectory } else { Get-LatestDirectory $experiments }
if ($existing) {
    if (-not $existing.PSIsContainer) { throw "Expected a run directory: $RunDirectory" }
    $run = $existing.FullName
    if ((Split-Path -Parent $run) -ne $experiments) { throw "Expected a run under $experiments" }
    $training = Join-Path $run 'training'
    Write-Host "Reusing 3-bit run: $run"
} else {
    if ($SummaryOnly) { throw "No existing 3-bit run found under $experiments" }
    $archive = Join-Path $RedsRoot 'train_sharp.zip'
    if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) { throw "Required file missing: $archive" }
    $run = Join-Path $experiments (Get-Date -Format 'yyyyMMdd_HHmmss')
    $training = Join-Path $run 'training'
    Write-Host "Training the 3-bit wide model: $run"
    & $Python -B $trainScript train `
        --project $Project --variant $variant --warm-start $references.wide_4bit `
        --full-reds-root $RedsRoot --full-frame --train-gops-per-sequence 25 `
        --epochs $epochs --batch-size 1 --quantization-bits 3 --lr 1e-5 --aux-weight 0.001 `
        --seed 42 --device cuda --progress-every 250 --output-root $training
    if ($LASTEXITCODE -ne 0) { throw '3-bit training failed' }
}

$trainRun = Get-LatestDirectory $training
if (-not $trainRun) { throw "Training run not found: $training" }
$config = Read-Json (Join-Path $trainRun.FullName 'config.json')
if ($config.arguments.variant -ne $variant -or $config.arguments.quantization_bits -ne 3 -or
    $config.arguments.epochs -ne $epochs -or $config.data.train.gops -ne 6000 -or
    $config.data.validation.gops -ne 750 -or $config.packet_loss -ne 0 -or
    $config.arguments.init_checkpoint -ne $references.wide_4bit) {
    throw "Training configuration does not match the 3-bit full-REDS comparison: $($trainRun.FullName)"
}
$variantDir = Join-Path $trainRun.FullName $variant
$historyPath = Join-Path $variantDir 'history.json'
$trainingSummary = Join-Path $trainRun.FullName 'comparison.json'
$lastEpoch = -1
while ($true) {
    if (Test-Path -LiteralPath $historyPath -PathType Leaf) {
        $last = @(Read-Json $historyPath)[-1]
        if ($last.epoch -ne $lastEpoch) {
            Write-Host ('REDS epoch {0}/{1}, {2} updates, {3:F3} dB' -f $last.epoch, $epochs, $last.updates, $last.psnr_db)
            $lastEpoch = $last.epoch
        }
        if ($last.updates -eq $expectedUpdates -and (Test-Path -LiteralPath $trainingSummary -PathType Leaf)) { break }
    }
    if ($SummaryOnly -or -not $existing) { throw "Training results are incomplete: $training" }
    if (-not (Test-RunningPython $training)) {
        # The process may have saved the final files between the two checks.
        if ((Test-Path -LiteralPath $trainingSummary -PathType Leaf) -and
            @(Read-Json $historyPath)[-1].updates -eq $expectedUpdates) { break }
        throw "No matching training process is running. Incomplete files remain at $training"
    }
    Start-Sleep -Seconds 15
}

$wide3 = Join-Path $variantDir 'best.pt'
if (-not (Test-Path -LiteralPath $wide3 -PathType Leaf)) { throw "Checkpoint missing: $wide3" }
$checkpoints = @($references.narrow_6bit, $references.wide_4bit, $wide3)
$xiph = Join-Path $run 'xiph'
$scores = @{}
foreach ($name in $videos.Keys) {
    $path = Join-Path $xiph $name
    $gops = $videos[$name]
    $rows = @(Get-Comparison $path $checkpoints $gops)
    if ($SummaryOnly -and $rows.Count -eq 0) { throw "Xiph results are incomplete: $path" }

    if ($existing -and $rows.Count -eq 0) {
        # Give the original PowerShell job time to finish its queued Xiph evaluation.
        $deadline = (Get-Date).AddSeconds(45)
        do {
            Start-Sleep -Seconds 5
            $rows = @(Get-Comparison $path $checkpoints $gops)
        } while ($rows.Count -eq 0 -and (Get-Date) -lt $deadline)
        if ($rows.Count -eq 0 -and (Test-RunningPython $path)) {
            $deadline = (Get-Date).AddMinutes(2)
            while (Test-RunningPython $path) {
                if ((Get-Date) -ge $deadline) { throw "Another Xiph evaluation is still running: $path" }
                Start-Sleep -Seconds 5
            }
            $rows = @(Get-Comparison $path $checkpoints $gops)
        }
    }

    if ($rows.Count -eq 0) {
        Write-Host "Evaluating $name ($gops GOPs)"
        $video = Join-Path $XiphRoot "$name.y4m"
        & $Python -B $evalScript evaluate `
            --project-root $Project --video $anchor --val-video $video --val-gops $gops --batch-size 1 `
            --device cuda --checkpoint $references.narrow_6bit --checkpoint $references.wide_4bit `
            --checkpoint $wide3 --output-root $path
        if ($LASTEXITCODE -ne 0) { throw "Xiph evaluation failed: $name" }
        $rows = @(Get-Comparison $path $checkpoints $gops)
        if ($rows.Count -eq 0) { throw "Xiph output incomplete: $path" }
    }
    $wide6 = @(Get-Comparison (Join-Path $wide6Run "xiph\$name") @($references.wide_6bit) $gops)
    if ($wide6.Count -eq 0) { throw "Recorded 6-bit Xiph result missing: $name" }
    $scores[$name] = @($rows + $wide6)
}

$profiles = [ordered]@{
    narrow_6bit = @{ Checkpoint = $references.narrow_6bit; Bits = 6; KiB = 96 }
    wide_3bit = @{ Checkpoint = $wide3; Bits = 3; KiB = 96 }
    wide_4bit = @{ Checkpoint = $references.wide_4bit; Bits = 4; KiB = 128 }
    wide_6bit = @{ Checkpoint = $references.wide_6bit; Bits = 6; KiB = 192 }
}
$table = foreach ($profile in $profiles.Keys) {
    $item = $profiles[$profile]
    $metrics = Read-Json (Join-Path (Split-Path -Parent $item.Checkpoint) 'metrics.json')
    if ($metrics.gops -ne 750) { throw "Expected full REDS validation metrics: $($item.Checkpoint)" }
    $record = [ordered]@{
        Profile = $profile
        Bits = $item.Bits
        KiB_per_GOP = $item.KiB
        REDS_PSNR_dB = [math]::Round($metrics.psnr_db, 4)
    }
    foreach ($name in $videos.Keys) {
        $entry = @($scores[$name] | Where-Object { $_.checkpoint -eq $item.Checkpoint })
        if ($entry.Count -ne 1 -or $entry[0].quantization_bits -ne $item.Bits -or
            $entry[0].feature_bytes_per_gop -ne 1024 * $item.KiB) {
            throw "Xiph settings mismatch: $profile / $name"
        }
        $record["${name}_PSNR_dB"] = [math]::Round($entry[0].psnr_db, 4)
    }
    [pscustomobject]$record
}

$csv = Join-Path $run 'rate_comparison.csv'
$table | Export-Csv -LiteralPath $csv -NoTypeInformation -Encoding UTF8
$table | Format-Table -AutoSize
Write-Host "Comparison saved: $csv"
