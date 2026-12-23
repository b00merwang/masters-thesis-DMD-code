param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-f]{7,40}$')]
    [string]$Commit
)
$ErrorActionPreference = 'Stop'
$matlabHome = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'MATLAB'
$repo = Split-Path -Parent $PSScriptRoot
$data = Join-Path $matlabHome 'drive_mirror'
$execution = Join-Path $data 'long_145_execution'
$run25 = Join-Path $data 'long_run_25'
$matlab = 'C:\Program Files\MATLAB\R2026b\bin\matlab.exe'
$solver = Join-Path $matlabHome 'diablo_build_win\code0_randphase\diablo_randphase.exe'
$run19 = Join-Path $data 'long_run_19'
$checkpoint = Join-Path $data 'diff_ext_run\diablo.saved.0080000'
$flowPath = 'kolmogorov_flow'
$protocolPath = "$flowPath/PROTOCOL_145_vortex_history.md"
$comparisonPath = "$flowPath/kolmogorov_flow_145_vortex_history.m"
$pipelinePath = "$flowPath/run_pipeline_145.ps1"
$pipelineLog = Join-Path $execution 'pipeline.log'

function Write-Milestone([string]$Message) {
    Add-Content -LiteralPath $pipelineLog -Value ('{0:yyyy-MM-dd HH:mm:ss zzz} {1}' -f (Get-Date), $Message)
}

function Invoke-Comparison([string]$LogName, [bool]$SmokeTest) {
    $env:C145_DRY = if ($SmokeTest) { '1' } else { $null }
    $logPath = Join-Path $execution $LogName
    $launch = @{
        FilePath = $matlab
        WorkingDirectory = $frozenFlow
        ArgumentList = @('-wait','-logfile',('"' + $logPath + '"'),'-batch','kolmogorov_flow_145_vortex_history')
        WindowStyle = 'Hidden'
        Wait = $true
        PassThru = $true
    }
    $matlabRun = Start-Process @launch
    if ($matlabRun.ExitCode -ne 0 -or !(Test-Path -LiteralPath $logPath) -or
        !(Select-String -LiteralPath $logPath -Pattern 'Code 145 finished' -SimpleMatch -Quiet)) {
        throw "MATLAB evaluation failed. See $logPath."
    }
}

function Confirm-SolverSaves([string]$Prefix, [long]$Bytes) {
    $saves = @(Get-ChildItem -LiteralPath $run25 -File -Filter "$Prefix.*" | Sort-Object Name)
    if ($saves.Count -ne 5251) {
        throw "Run 25 has $($saves.Count) $Prefix saves. Expected 5251."
    }
    for ($index = 0; $index -lt $saves.Count; $index++) {
        $expectedName = '{0}.{1:D7}' -f $Prefix, (80000 + 100 * $index)
        if ($saves[$index].Name -ne $expectedName -or $saves[$index].Length -ne $Bytes) {
            throw "Unexpected run 25 save name or byte count at $expectedName."
        }
    }
}

if ((Test-Path -LiteralPath $execution) -or (Test-Path -LiteralPath $run25) -or
    (Test-Path -LiteralPath (Join-Path $data 'long_145')) -or
    (Test-Path -LiteralPath (Join-Path $data 'long_145_dry'))) {
    throw 'Code 145 execution or output already exists. Preserve it before starting another attempt.'
}
New-Item -ItemType Directory -Path $execution | Out-Null
try {
    $frozenCommit = git -C $repo rev-parse --verify "$Commit^{commit}"
    if ($LASTEXITCODE -ne 0) { throw 'The specified freeze commit does not exist.' }
    git -C $repo diff --quiet $frozenCommit -- $pipelinePath
    if ($LASTEXITCODE -ne 0) { throw 'The runner differs from the frozen commit.' }
    $archive = Join-Path $execution 'frozen_source.zip'
    git -C $repo archive --format=zip "--output=$archive" $frozenCommit -- 'diablo_matlab' $protocolPath $comparisonPath $pipelinePath
    if ($LASTEXITCODE -ne 0) { throw 'Could not export the frozen comparison source.' }
    $frozenRoot = Join-Path $execution 'frozen_source'
    Expand-Archive -LiteralPath $archive -DestinationPath $frozenRoot
    $frozenFlow = Join-Path $frozenRoot $flowPath
    foreach ($required in @($solver,$matlab,$checkpoint,(Join-Path $run19 'input.dat'),(Join-Path $run19 'input_per.dat'))) {
        if (!(Test-Path -LiteralPath $required -PathType Leaf)) { throw "Missing input $required." }
    }
    Write-Milestone "Frozen source $frozenCommit. Waiting for Code 144 to exit."
    while (@(Get-CimInstance Win32_Process | Where-Object {
        $_.ProcessId -ne $PID -and (
            ($_.Name -match '^(pwsh|powershell)\.exe$' -and $_.CommandLine -match 'run_pipeline_144\.ps1') -or
            ($_.Name -ieq 'matlab.exe' -and $_.CommandLine -match 'kolmogorov_flow_144_physics_history')
        )
    }).Count) { Start-Sleep -Seconds 45 }
    Write-Milestone 'MATLAB smoke test starting.'
    Invoke-Comparison 'smoke.log' $true
    Write-Milestone 'MATLAB smoke test passed. Preparing sealed run 25.'
    New-Item -ItemType Directory -Path $run25 | Out-Null
    Copy-Item -LiteralPath $checkpoint -Destination (Join-Path $run25 'diablo.start')
    Copy-Item -LiteralPath (Join-Path $run19 'input.dat'),(Join-Path $run19 'input_per.dat') -Destination $run25
    $generation = [ordered]@{
        freezeCommit = $frozenCommit
        checkpointStep = 80000
        expectedSaves = 5251
        inputHashes = @(Get-FileHash -Algorithm SHA256 -LiteralPath $solver,(Join-Path $run25 'diablo.start'),(Join-Path $run25 'input.dat'),(Join-Path $run25 'input_per.dat'))
    }
    $generation | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $run25 'generation_inputs.json')
    Write-Milestone 'Run 25 solver starting.'
    $solverLaunch = @{
        FilePath = $solver
        WorkingDirectory = $run25
        RedirectStandardOutput = Join-Path $run25 'run_win.log'
        RedirectStandardError = Join-Path $run25 'run_win_stderr.log'
        WindowStyle = 'Hidden'
        Wait = $true
        PassThru = $true
    }
    $solverRun = Start-Process @solverLaunch
    if ($solverRun.ExitCode -ne 0 -or !(Select-String -LiteralPath $solverLaunch.RedirectStandardOutput -Pattern 'Have a nice day!' -SimpleMatch -Quiet)) {
        throw "Run 25 solver failed (exit $($solverRun.ExitCode)). See its generation logs."
    }
    Confirm-SolverSaves 'diablo.saved' 705952
    Confirm-SolverSaves 'diablo_th01.saved' 235360
    $generation.verifiedAt = (Get-Date).ToString('o')
    $generation | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $run25 'generation_complete.json')
    Write-Milestone 'Run 25 verified (5251 saves). Scored Code 145 comparison starting.'
    Invoke-Comparison 'comparison.log' $false
    $results = Join-Path $data 'long_145\long_145_results.mat'
    if (!(Test-Path -LiteralPath $results -PathType Leaf)) { throw 'Code 145 did not save its results.' }
    Write-Milestone "Code 145 completed. Results: $results"
} catch {
    Write-Milestone "STOPPED: $($_.Exception.Message)"
    throw
}
