param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-f]{7,40}$')]
    [string]$Commit
)
$ErrorActionPreference = 'Stop'
$matlabHome = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'MATLAB'
$repo = Split-Path -Parent $PSScriptRoot
$data = Join-Path $matlabHome 'drive_mirror'
$execution = Join-Path $data 'long_144_execution'
$run24 = Join-Path $data 'long_run_24'
$matlab = 'C:\Program Files\MATLAB\R2026b\bin\matlab.exe'
$solver = Join-Path $matlabHome 'diablo_build_win\code0_randphase\diablo_randphase.exe'
$run19 = Join-Path $data 'long_run_19'
$checkpoint = Join-Path $data 'diff_ext_run\diablo.saved.0060000'
$flowPath = 'kolmogorov_flow'
$protocolPath = "$flowPath/PROTOCOL_144_physics_history.md"
$comparisonPath = "$flowPath/kolmogorov_flow_144_physics_history.m"
$pipelinePath = "$flowPath/run_pipeline_144.ps1"
$pipelineLog = Join-Path $execution 'pipeline.log'

function Write-Milestone([string]$Message) {
    Add-Content -LiteralPath $pipelineLog -Value ('{0:yyyy-MM-dd HH:mm:ss zzz} {1}' -f (Get-Date), $Message)
}

function Invoke-Comparison([string]$LogName, [bool]$SmokeTest) {
    $env:C144_DRY = if ($SmokeTest) { '1' } else { $null }
    $logPath = Join-Path $execution $LogName
    $launch = @{
        FilePath = $matlab
        WorkingDirectory = $frozenFlow
        ArgumentList = @('-wait','-logfile',('"' + $logPath + '"'),'-batch','kolmogorov_flow_144_physics_history')
        WindowStyle = 'Hidden'
        Wait = $true
        PassThru = $true
    }
    $matlabRun = Start-Process @launch
    if ($matlabRun.ExitCode -ne 0 -or !(Test-Path -LiteralPath $logPath) -or
        !(Select-String -LiteralPath $logPath -Pattern 'Code 144 finished' -SimpleMatch -Quiet)) {
        throw "MATLAB evaluation failed. See $logPath."
    }
}

function Confirm-SolverSaves([string]$Prefix, [long]$Bytes) {
    $saves = @(Get-ChildItem -LiteralPath $run24 -File -Filter "$Prefix.*" | Sort-Object Name)
    if ($saves.Count -ne 5251) {
        throw "Run 24 has $($saves.Count) $Prefix saves. Expected 5251."
    }
    for ($index = 0; $index -lt $saves.Count; $index++) {
        $expectedName = '{0}.{1:D7}' -f $Prefix, (60000 + 100 * $index)
        if ($saves[$index].Name -ne $expectedName -or $saves[$index].Length -ne $Bytes) {
            throw "Unexpected run 20 save name or byte count at $expectedName."
        }
    }
}

if ((Test-Path -LiteralPath $execution) -or (Test-Path -LiteralPath $run24) -or
    (Test-Path -LiteralPath (Join-Path $data 'long_144')) -or
    (Test-Path -LiteralPath (Join-Path $data 'long_144_dry'))) {
    throw 'Code 144 execution or output already exists. Preserve it before starting another attempt.'
}
New-Item -ItemType Directory -Path $execution | Out-Null
try {
    $frozenCommit = git -C $repo rev-parse --verify "$Commit^{commit}"
    if ($LASTEXITCODE -ne 0) { throw 'The specified freeze commit does not exist.' }
    git -C $repo diff --quiet $frozenCommit -- $pipelinePath
    if ($LASTEXITCODE -ne 0) { throw 'The runner differs from the frozen commit.' }
    $archive = Join-Path $execution 'frozen_source.zip'
    git -C $repo archive --format=zip "--output=$archive" $frozenCommit -- 'diablo_matlab' $protocolPath $comparisonPath $pipelinePath "kolmogorov_flow/code144_velocity_step.m"
    if ($LASTEXITCODE -ne 0) { throw 'Could not export the frozen comparison source.' }
    $frozenRoot = Join-Path $execution 'frozen_source'
    Expand-Archive -LiteralPath $archive -DestinationPath $frozenRoot
    $frozenFlow = Join-Path $frozenRoot $flowPath
    foreach ($required in @($solver,$matlab,$checkpoint,(Join-Path $run19 'input.dat'),(Join-Path $run19 'input_per.dat'))) {
        if (!(Test-Path -LiteralPath $required -PathType Leaf)) { throw "Missing input $required." }
    }
    Write-Milestone "Frozen source $frozenCommit. Checking that Code 143 completed."
    while (@(Get-CimInstance Win32_Process | Where-Object {
        $_.ProcessId -ne $PID -and (
            ($_.Name -match '^(pwsh|powershell)\.exe$' -and $_.CommandLine -match 'run_pipeline_143\.ps1')
        )
    }).Count) {
        Start-Sleep -Seconds 45
    }
    $rolloutLog = Join-Path $data 'long_143_execution\pipeline.log'
    if (!(Test-Path -LiteralPath $rolloutLog) -or
        !(Select-String -LiteralPath $rolloutLog -Pattern 'Code 143 completed.' -SimpleMatch -Quiet)) {
        throw 'Code 143 did not complete successfully.'
    }
    $ref = Join-Path $data 'long_140'
    $baselineFiles = @((Join-Path $ref 'choices_140.mat'), (Join-Path $ref 'candidate_fits\family_1_seed_1_ridge_3.mat'))
    for ($seedIndex = 1; $seedIndex -le 5; $seedIndex++) {
        $baselineFiles += Join-Path $ref "candidate_fits\family_2_seed_$($seedIndex)_ridge_1.mat"
    }
    $replay = Join-Path $data 'long_143_execution\production\run08_origin0501\base_a'
    $baselineFiles += (Join-Path $replay 'diablo.start'), (Join-Path $replay 'diablo.saved.0285100'),
        (Join-Path $replay 'code143_forcing_used.dat')
    $baselineHashes = Get-FileHash -Algorithm SHA256 -LiteralPath $baselineFiles
    $baselineHashes | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $execution 'frozen_baselines.json')
    Write-Milestone 'MATLAB smoke test starting.'
    Invoke-Comparison 'smoke.log' $true
    Write-Milestone 'MATLAB smoke test passed. Preparing sealed run 24.'
    New-Item -ItemType Directory -Path $run24 | Out-Null
    Copy-Item -LiteralPath $checkpoint -Destination (Join-Path $run24 'diablo.start')
    Copy-Item -LiteralPath (Join-Path $run19 'input.dat'),(Join-Path $run19 'input_per.dat') -Destination $run24
    $generation = [ordered]@{
        freezeCommit = $frozenCommit
        checkpointStep = 60000
        expectedSaves = 5251
        inputHashes = @(Get-FileHash -Algorithm SHA256 -LiteralPath $solver,(Join-Path $run24 'diablo.start'),(Join-Path $run24 'input.dat'),(Join-Path $run24 'input_per.dat'))
    }
    $generation | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $run24 'generation_inputs.json')
    Write-Milestone 'Run 24 solver starting.'
    $solverLaunch = @{
        FilePath = $solver
        WorkingDirectory = $run24
        RedirectStandardOutput = Join-Path $run24 'run_win.log'
        RedirectStandardError = Join-Path $run24 'run_win_stderr.log'
        WindowStyle = 'Hidden'
        Wait = $true
        PassThru = $true
    }
    $solverRun = Start-Process @solverLaunch
    if ($solverRun.ExitCode -ne 0 -or !(Select-String -LiteralPath $solverLaunch.RedirectStandardOutput -Pattern 'Have a nice day!' -SimpleMatch -Quiet)) {
        throw "Run 24 solver failed (exit $($solverRun.ExitCode)). See its generation logs."
    }
    Confirm-SolverSaves 'diablo.saved' 705952
    Confirm-SolverSaves 'diablo_th01.saved' 235360
    $generation.verifiedAt = (Get-Date).ToString('o')
    $generation | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $run24 'generation_complete.json')
    $currentHashes = Get-FileHash -Algorithm SHA256 -LiteralPath $baselineFiles
    if (Compare-Object $baselineHashes $currentHashes -Property Path,Hash) {
        throw 'The frozen Code 140 fits or DIABLO replay inputs changed after launch.'
    }
    Write-Milestone 'Run 24 verified (5251 saves). Scored Code 144 comparison starting.'
    Invoke-Comparison 'comparison.log' $false
    $results = Join-Path $data 'long_144\long_144_results.mat'
    if (!(Test-Path -LiteralPath $results -PathType Leaf)) { throw 'Code 144 did not save its results.' }
    Write-Milestone "Code 144 completed. Results: $results"
} catch {
    Write-Milestone "STOPPED: $($_.Exception.Message)"
    throw
}
