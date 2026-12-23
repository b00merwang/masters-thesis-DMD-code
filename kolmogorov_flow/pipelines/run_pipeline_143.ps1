param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-f]{7,40}$')]
    [string]$Commit
)
$ErrorActionPreference = 'Stop'
$matlabHome = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'MATLAB'
$repo = Split-Path -Parent $PSScriptRoot
$data = Join-Path $matlabHome 'drive_mirror'
$execution = Join-Path $data 'long_143_execution'
$matlab = 'C:\Program Files\MATLAB\R2026b\bin\matlab.exe'
$compiler = 'C:\msys64\ucrt64\bin\gfortran.exe'
$fftw = Join-Path $matlabHome 'diablo_build_win\fftw2\lib'
$template = Join-Path $data 'long_run_19'
$flowPath = 'kolmogorov_flow'
$protocolPath = "$flowPath/PROTOCOL_143_diablo_predictability.md"
$comparisonPath = "$flowPath/kolmogorov_flow_143_diablo_predictability.m"
$pipelinePath = "$flowPath/run_pipeline_143.ps1"
$forcingPath = "$flowPath/code143_draw.f"
$pipelineLog = Join-Path $execution 'pipeline.log'

function Write-Milestone([string]$Message) {
    Add-Content -LiteralPath $pipelineLog -Value ('{0:yyyy-MM-dd HH:mm:ss zzz} {1}' -f (Get-Date), $Message)
}

function Build-Solver {
    $build = Join-Path $execution 'solver_build'
    $sourceRoot = Join-Path $frozenRoot 'diablo_matlab'
    Copy-Item -LiteralPath (Join-Path $sourceRoot 'original_fortran') -Destination $build -Recurse
    Copy-Item -LiteralPath (Join-Path $sourceRoot 'cases\case1\grid_def') -Destination (Join-Path $build 'grid_def') -Force
    Copy-Item -LiteralPath (Join-Path $frozenRoot $forcingPath) -Destination $build
    $periodicPath = Join-Path $build 'periodic.f'
    $periodic = [IO.File]::ReadAllText($periodicPath)
    $draw = 'CALL RANDOM_NUMBER(RNUM2) !phase'
    if ([regex]::Matches($periodic,[regex]::Escape($draw)).Count -ne 1) { throw 'Unexpected DIABLO forcing draw anchor.' }
    $periodic = $periodic.Replace('open(1001,name=','open(1001,file=')
    $periodic = $periodic.Replace('IF (0) THEN','IF (.FALSE.) THEN')
    $periodic = $periodic.Replace("IF ((FLAVRS.eq.'BSTA'))THEN",'IF (.FALSE.) THEN')
    $periodic = $periodic.Replace('        COm(I,K,J)=COm(I,K,J)*sqrt(EK0/EK)','!        COm(I,K,J)=COm(I,K,J)*sqrt(EK0/EK)')
    $periodic = $periodic.Replace('!        COm(I,K,J)=COm(I,K,J)+rrth*alph','        COm(I,K,J)=COm(I,K,J)+rrth*alph')
    $periodic = $periodic.Replace($draw,'CALL CODE143_DRAW(RNUM2)')
    [IO.File]::WriteAllText($periodicPath,$periodic)
    $mainPath = Join-Path $build 'diablo.f'
    $main = [IO.File]::ReadAllText($mainPath).Replace('if (0) then !Control spin up','if (.FALSE.) then !Control spin up')
    [IO.File]::WriteAllText($mainPath,$main)
    $env:PATH = (Split-Path -Parent $compiler)+';'+$env:PATH
    $flags = @('-O2','-fdefault-integer-8','-std=legacy','-fallow-argument-mismatch','-w','-I.')
    $units = [ordered]@{
        diablo_io='diablo_io.f'; periodic='periodic.f'; channel='channel.f'; duct='duct.f'
        cavity='cavity.f'; fft='fft.f'; rand='rand.f'; code143_draw='code143_draw.f'
        no_les='dummy_code/no_les.f'; no_netcdf='dummy_code/no_netcdf.f'; mpi_serial='dummy_code/mpi_serial.f'
        ensem_hooks='dummy_code/ensem_dummy.f'; batch_hooks='dummy_code/batch_dummy.f'
    }
    $log = Join-Path $execution 'solver_build.log'
    $exe = Join-Path $build 'diablo_code143.exe'
    Push-Location $build
    try {
        foreach ($name in $units.Keys) {
            & $compiler @flags '-c' $units[$name] '-o' "$name.o" >> $log 2>&1
            if ($LASTEXITCODE -ne 0) { throw "DIABLO compile failed for $name. See $log." }
        }
        $objects = @($units.Keys | ForEach-Object { "$_.o" })
        & $compiler @flags 'diablo.f' '-o' $exe @objects "-L$fftw" '-lrfftw' '-lfftw' '-static' >> $log 2>&1
        if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $exe)) { throw "DIABLO link failed. See $log." }
    } finally {
        Pop-Location
    }
    $exe
}

function Invoke-MatlabStage([string]$Work,[string]$Stage,[bool]$Smoke) {
    $env:C143_WORK = $Work
    $env:C143_STAGE = $Stage
    $env:C143_DRY = if ($Smoke) { '1' } else { $null }
    $log = Join-Path $Work "$Stage.log"
    $launch = @{
        FilePath = $matlab
        WorkingDirectory = $frozenFlow
        ArgumentList = @('-wait','-logfile',('"' + $log + '"'),'-batch','kolmogorov_flow_143_diablo_predictability')
        WindowStyle = 'Hidden'
        Wait = $true
        PassThru = $true
    }
    $process = Start-Process @launch
    $marker = if ($Stage -eq 'prepare') { 'Code 143 restarts prepared' } else { 'Code 143 finished' }
    if ($process.ExitCode -ne 0 -or !(Test-Path -LiteralPath $log) -or
        !(Select-String -LiteralPath $log -Pattern $marker -SimpleMatch -Quiet)) {
        throw "MATLAB $Stage failed. See $log."
    }
}

function Invoke-CaseBatch([string]$Work,[bool]$Smoke) {
    New-Item -ItemType Directory -Path $Work | Out-Null
    Invoke-MatlabStage $Work 'prepare' $Smoke
    $cases = @(Get-ChildItem -LiteralPath $Work -Filter 'diablo.start' -File -Recurse | Sort-Object FullName)
    $target = if ($Smoke) { 7 } else { 72 }
    if ($cases.Count -ne $target) { throw "Expected $target DIABLO cases, found $($cases.Count)." }
    $input = [IO.File]::ReadAllText((Join-Path $template 'input.dat'))
    $stepPattern = '(?m)^([ \t]*)525000(?=[ \t]+0\.002[ \t])'
    if ([regex]::Matches($input,$stepPattern).Count -ne 1) { throw 'Unexpected reference solver input.' }
    $input = [regex]::Replace($input,$stepPattern,[Text.RegularExpressions.MatchEvaluator]{
        param($match)
        $match.Groups[1].Value + '500'
    })
    if ([regex]::Matches($input,'(?m)^[ \t]*500(?=[ \t]+0\.002[ \t])').Count -ne 1) {
        throw 'The DIABLO input does not specify exactly 500 integration steps.'
    }
    $done = 0
    foreach ($case in $cases) {
        $dir = $case.DirectoryName
        [IO.File]::WriteAllText((Join-Path $dir 'input.dat'),$input)
        Copy-Item -LiteralPath (Join-Path $template 'input_per.dat') -Destination $dir
        $launch = @{
            FilePath = $solverExe
            WorkingDirectory = $dir
            RedirectStandardOutput = Join-Path $dir 'solver.log'
            RedirectStandardError = Join-Path $dir 'solver_stderr.log'
            WindowStyle = 'Hidden'
            Wait = $true
            PassThru = $true
        }
        $process = Start-Process @launch
        $saves = @(Get-ChildItem -LiteralPath $dir -Filter 'diablo.saved.*' -File)
        if ($process.ExitCode -ne 0 -or $saves.Count -ne 6 -or @($saves | Where-Object Length -ne 705952).Count -or
            !(Select-String -LiteralPath $launch.RedirectStandardOutput -Pattern 'Have a nice day!' -SimpleMatch -Quiet)) {
            throw "DIABLO case failed or has incomplete saves. See $dir."
        }
        $done++
        if ($done % 6 -eq 0 -or $done -eq $target) { Write-Milestone "DIABLO cases finished $done/$target for $Work." }
    }
    Invoke-MatlabStage $Work 'score' $Smoke
}

if (Test-Path -LiteralPath $execution) { throw 'Code 143 execution already exists. Preserve it before retrying.' }
New-Item -ItemType Directory -Path $execution | Out-Null
try {
    $frozenCommit = git -C $repo rev-parse --verify "$Commit^{commit}"
    if ($LASTEXITCODE -ne 0) { throw 'The specified freeze commit does not exist.' }
    git -C $repo diff --quiet $frozenCommit -- $pipelinePath
    if ($LASTEXITCODE -ne 0) { throw 'The runner differs from the frozen commit.' }
    $archive = Join-Path $execution 'frozen_source.zip'
    git -C $repo archive --format=zip "--output=$archive" $frozenCommit -- 'diablo_matlab' $protocolPath $comparisonPath $pipelinePath $forcingPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not export the frozen source.' }
    $frozenRoot = Join-Path $execution 'frozen_source'
    Expand-Archive -LiteralPath $archive -DestinationPath $frozenRoot
    $frozenFlow = Join-Path $frozenRoot $flowPath
    Write-Milestone "Frozen source $frozenCommit. Waiting for Code 142 to complete."
    while (@(Get-CimInstance Win32_Process | Where-Object {
        $_.ProcessId -ne $PID -and (
            ($_.Name -match '^(pwsh|powershell)\.exe$' -and $_.CommandLine -match 'run_pipeline_142\.ps1') -or
            ($_.Name -ieq 'matlab.exe' -and $_.CommandLine -match 'kolmogorov_flow_142_stochastic_closure')
        )
    }).Count) { Start-Sleep -Seconds 45 }
    $prior = Join-Path $data 'long_142_execution\pipeline.log'
    if (!(Test-Path -LiteralPath $prior) -or
        !(Select-String -LiteralPath $prior -Pattern 'Code 142 completed.' -SimpleMatch -Quiet)) {
        throw 'Code 142 did not complete successfully.'
    }
    Write-Milestone 'Building the isolated DIABLO phase-tape solver.'
    $solverExe = Build-Solver
    Get-FileHash -Algorithm SHA256 -LiteralPath $solverExe,$compiler,(Join-Path $template 'input.dat'),(Join-Path $template 'input_per.dat') |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $execution 'solver_inputs.json')
    Write-Milestone 'Smoke test starting, including the duplicate-trajectory control.'
    Invoke-CaseBatch (Join-Path $execution 'smoke') $true
    Write-Milestone 'Smoke test passed. Starting twelve production origins.'
    Invoke-CaseBatch (Join-Path $execution 'production') $false
    $results = Join-Path $execution 'production\code143_results.mat'
    if (!(Test-Path -LiteralPath $results -PathType Leaf)) { throw 'Code 143 did not save results.' }
    Write-Milestone "Code 143 completed. Results: $results"
} catch {
    Write-Milestone "STOPPED: $($_.Exception.Message)"
    throw
}
