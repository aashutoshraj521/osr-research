[CmdletBinding()]
param(
    [ValidateSet('install', 'uninstall', 'start', 'stop', 'resume', 'status', 'verify', 'logs')]
    [string]$Action = 'install',

    [switch]$StartNow,

    [string]$TaskName = 'OSR-ImageNet-Build-v13-C0-Supervisor',
    [string]$ConfigPath = 'configs/production.yaml',
    [string]$DatasetRoot = '',
    [string]$AnalysisOutput = 'C:/OSR-Training/analysis/builds',
    [string]$PythonExe = '',
    [string]$PythonWExe = '',
    [int]$PollSeconds = 30,
    [int]$StallSeconds = 1800,
    [int]$StopTimeout = 60,
    [int]$MaxConsecutiveFailures = 5,
    [int]$Tail = 60,
    [switch]$Json,
    [switch]$NoScheduler
)

$ErrorActionPreference = 'Stop'
foreach ($value in $PSBoundParameters.Values) {
    if ($value -is [string] -and [IO.Path]::IsPathRooted($value) -and $value -notmatch '^[Cc]:[/\\]') {
        throw 'Use C: paths only.'
    }
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$SupervisorScript = (Resolve-Path (Join-Path $PSScriptRoot 'build_supervisor.py')).Path

function Resolve-VenvPythonPath {
    param([string]$Explicit)
    if ($Explicit) {
        if (-not (Test-Path $Explicit)) {
            throw "Specified Python executable not found: $Explicit"
        }
        $resolved = (Resolve-Path $Explicit).Path
    } else {
        $projectVenv = Join-Path $RepoRoot '.venv\Scripts\python.exe'
        if (-not (Test-Path $projectVenv)) {
            throw "Unable to locate pinned .venv Python executable at '$projectVenv'. Pass -PythonExe explicitly."
        }
        $resolved = (Resolve-Path $projectVenv).Path
    }

    & $resolved -B -c "import torch, pyarrow, yaml, cv2, scipy" 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "Python executable '$resolved' failed required dependency import check (torch, pyarrow, yaml, cv2, scipy)."
    }
    return $resolved
}

if (-not $DatasetRoot -or $DatasetRoot -notmatch '^[Cc]:[/\\]') {
    throw 'Specify -DatasetRoot under C:/OSR-Training/builds and the matching -ConfigPath.'
}
if (-not [IO.Path]::IsPathRooted($ConfigPath)) {
    $ConfigPath = Join-Path $RepoRoot $ConfigPath
}
$ResolvedPython = Resolve-VenvPythonPath -Explicit $PythonExe
if ($PythonWExe) {
    if (-not (Test-Path $PythonWExe)) {
        throw "Specified pythonw executable not found: $PythonWExe"
    }
    $ResolvedPythonW = (Resolve-Path $PythonWExe).Path
} else {
    $siblingW = Join-Path (Split-Path $ResolvedPython -Parent) 'pythonw.exe'
    if (Test-Path $siblingW) {
        $ResolvedPythonW = (Resolve-Path $siblingW).Path
    } else {
        $ResolvedPythonW = $ResolvedPython
    }
}

function Invoke-SupervisorCli {
    param([string[]]$SubArgs)
    $baseArgs = @(
        '-B',
        $SupervisorScript
    ) + $SubArgs + @(
        '--config', $ConfigPath,
        '--root', $DatasetRoot,
        '--analysis-output', $AnalysisOutput,
        '--task-name', $TaskName
    )
    if ($NoScheduler) {
        $baseArgs += '--no-scheduler'
    }
    & $ResolvedPython @baseArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

switch ($Action) {
    'status' {
        $extra = @('status')
        if ($Json) { $extra += '--json' }
        Invoke-SupervisorCli -SubArgs $extra
        return
    }
    'stop' {
        $extra = @('stop', '--stop-timeout', "$StopTimeout")
        if ($Json) { $extra += '--json' }
        Invoke-SupervisorCli -SubArgs $extra
        return
    }
    'resume' {
        $extra = @('resume', '--python', $ResolvedPython)
        if ($Json) { $extra += '--json' }
        Invoke-SupervisorCli -SubArgs $extra
        return
    }
    'start' {
        $extra = @('start')
        if ($Json) { $extra += '--json' }
        Invoke-SupervisorCli -SubArgs $extra
        return
    }
    'verify' {
        Invoke-SupervisorCli -SubArgs @('verify', '--python', $ResolvedPython)
        return
    }
    'logs' {
        Invoke-SupervisorCli -SubArgs @('logs', '--tail', "$Tail")
        return
    }
    'uninstall' {
        Invoke-SupervisorCli -SubArgs @('stop', '--stop-timeout', "$StopTimeout")
        $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if ($existing) {
            Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
            Write-Host "Unregistered scheduled task: $TaskName"
        } else {
            Write-Host "Scheduled task not registered: $TaskName"
        }
        return
    }
    'install' {
        # Pre-flight validation using supervisor verify (--no-scheduler before registering)
        & $ResolvedPython -B $SupervisorScript verify `
            --config $ConfigPath `
            --root $DatasetRoot `
            --python $ResolvedPython `
            --analysis-output $AnalysisOutput `
            --task-name $TaskName `
            --no-scheduler
        if ($LASTEXITCODE -ne 0) {
            throw "Supervisor pre-flight verification failed (exit $LASTEXITCODE)."
        }

        $argList = @(
            '-B',
            "`"$SupervisorScript`"",
            'run',
            '--config', "`"$ConfigPath`"",
            '--root', "`"$DatasetRoot`"",
            '--python', "`"$ResolvedPython`"",
            '--analysis-output', "`"$AnalysisOutput`"",
            '--task-name', "`"$TaskName`"",
            '--poll-seconds', "$PollSeconds",
            '--stall-seconds', "$StallSeconds",
            '--stop-timeout', "$StopTimeout",
            '--max-consecutive-failures', "$MaxConsecutiveFailures"
        ) -join ' '

        $userId = "$env:USERDOMAIN\$env:USERNAME"
        $taskAction = New-ScheduledTaskAction -Execute $ResolvedPythonW -Argument $argList -WorkingDirectory $RepoRoot

        $logonTrigger = New-ScheduledTaskTrigger -AtLogOn -User $userId
        $logonTrigger.ExecutionTimeLimit = 'PT0S'

        $periodicTrigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
        $periodicTrigger.ExecutionTimeLimit = 'PT0S'
        $periodicTrigger.Repetition.StopAtDurationEnd = $false

        $principal = New-ScheduledTaskPrincipal -UserId $userId -LogonType Interactive -RunLevel Limited
        $settings = New-ScheduledTaskSettingsSet `
            -AllowStartIfOnBatteries `
            -DontStopIfGoingOnBatteries `
            -DontStopOnIdleEnd `
            -MultipleInstances IgnoreNew `
            -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
            -RestartInterval (New-TimeSpan -Minutes 1) `
            -RestartCount 999 `
            -StartWhenAvailable

        try {
            Register-ScheduledTask `
                -TaskName $TaskName `
                -Action $taskAction `
                -Trigger @($logonTrigger, $periodicTrigger) `
                -Principal $principal `
                -Settings $settings `
                -Description "Persistent self-recovering ImageNet-1K v1.3 (C0 + D_adapt) foreground extraction supervisor (OSR Research)." `
                -Force | Out-Null
        } catch {
            Write-Error "Failed to register Scheduled Task '$TaskName': $_"
            Write-Host "Execute this command in a normal Windows PowerShell terminal:"
            Write-Host "powershell -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Action install -StartNow"
            exit 1
        }

        $stopMarker = Join-Path $DatasetRoot 'SUPERVISOR_STOP'
        $buildStopMarker = Join-Path $DatasetRoot 'STOP'
        if ((Test-Path $stopMarker) -or (Test-Path $buildStopMarker)) {
            Disable-ScheduledTask -TaskName $TaskName | Out-Null
            Write-Host "Registered scheduled task '$TaskName' in Disabled state because user stop marker is active."
        } elseif ($StartNow) {
            $tCur = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            if (-not $tCur -or $tCur.State -ne 'Running') {
                Start-ScheduledTask -TaskName $TaskName
                $deadline = (Get-Date).AddSeconds(6)
                while ((Get-Date) -lt $deadline) {
                    $tNow = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
                    if ($tNow -and $tNow.State -eq 'Running') {
                        Start-Sleep -Milliseconds 750
                        break
                    }
                    Start-Sleep -Milliseconds 250
                }
            }
        }

        Invoke-SupervisorCli -SubArgs @('status')
    }
}
