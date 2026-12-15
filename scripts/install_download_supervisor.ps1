[CmdletBinding()]
param(
    [ValidateSet('install', 'uninstall', 'start', 'stop', 'resume', 'status', 'verify', 'logs')]
    [string]$Action = 'install',

    [switch]$StartNow,

    [string]$TaskName = 'OSR-ImageNet-Download-Supervisor',
    [string]$DownloadRoot = 'D:/OSR-Datasets/downloads',
    [string]$PlanPath = '',
    [string]$TorrentPath = '',
    [string]$ExpectedInfoHash = 'a306397ccf9c2ead27155983c254227c0fd938e2',
    [string]$PythonExe = '',
    [string]$PythonWExe = '',
    [string]$InventoryPythonExe = '',
    [string]$AuditOutput = 'D:/OSR-Datasets/inventory/dataset-audit',
    [string]$ValidationXml = 'C:/Users/Aashutosh Raj/Desktop/test research/data/ILSVRC2012_bbox_val_v3.tgz',
    [string]$ExternalConfig = 'D:/osr.yaml',
    [int]$PollSeconds = 30,
    [int]$StallSeconds = 600,
    [int]$Tail = 60,
    [switch]$Json,
    [switch]$NoScheduler
)

$ErrorActionPreference = 'Stop'

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$SupervisorScript = (Resolve-Path (Join-Path $PSScriptRoot 'download_supervisor.py')).Path

if (-not $PlanPath) {
    $PlanPath = Join-Path $RepoRoot 'configs\images.plan.json'
}
if (-not $TorrentPath) {
    $TorrentPath = Join-Path $DownloadRoot "torrents\ILSVRC2012_img_train.tar-$ExpectedInfoHash.torrent"
}

function Resolve-Python312Path {
    param([string]$Explicit)
    if ($Explicit) {
        if (-not (Test-Path $Explicit)) {
            throw "Specified Python executable not found: $Explicit"
        }
        return (Resolve-Path $Explicit).Path
    }
    $default312 = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.12-64\python.exe'
    if (Test-Path $default312) {
        return (Resolve-Path $default312).Path
    }
    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($pyCmd) {
        $resolved = (& $pyCmd.Source -3.12 -c "import sys; print(sys.executable)" 2>$null)
        if ($LASTEXITCODE -eq 0 -and $resolved -and (Test-Path $resolved.Trim())) {
            return (Resolve-Path $resolved.Trim()).Path
        }
    }
    throw "Unable to locate Python 3.12 executable. Pass -PythonExe explicitly."
}

$ResolvedPython = Resolve-Python312Path -Explicit $PythonExe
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

if ($InventoryPythonExe) {
    if (-not (Test-Path $InventoryPythonExe)) {
        throw "Specified inventory Python executable not found: $InventoryPythonExe"
    }
    $ResolvedInventoryPython = (Resolve-Path $InventoryPythonExe).Path
} else {
    $siblingVenv = Join-Path (Split-Path $RepoRoot -Parent) 'test research\.venv\Scripts\python.exe'
    if (Test-Path $siblingVenv) {
        $ResolvedInventoryPython = (Resolve-Path $siblingVenv).Path
    } else {
        $ResolvedInventoryPython = $ResolvedPython
    }
}

function Invoke-SupervisorCli {
    param([string[]]$SubArgs)
    $baseArgs = @(
        '-B',
        $SupervisorScript
    ) + $SubArgs + @(
        '--root', $DownloadRoot,
        '--plan', $PlanPath,
        '--torrent', $TorrentPath,
        '--expected-info-hash', $ExpectedInfoHash,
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
        $extra = @('stop')
        if ($Json) { $extra += '--json' }
        Invoke-SupervisorCli -SubArgs $extra
        return
    }
    'resume' {
        $extra = @(
            'resume',
            '--python', $ResolvedPython,
            '--inventory-python', $ResolvedInventoryPython,
            '--audit-output', $AuditOutput,
            '--validation-xml', $ValidationXml,
            '--external-config', $ExternalConfig
        )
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
        Invoke-SupervisorCli -SubArgs @(
            'verify',
            '--python', $ResolvedPython,
            '--inventory-python', $ResolvedInventoryPython,
            '--audit-output', $AuditOutput,
            '--validation-xml', $ValidationXml,
            '--external-config', $ExternalConfig
        )
        return
    }
    'logs' {
        Invoke-SupervisorCli -SubArgs @('logs', '--tail', "$Tail")
        return
    }
    'uninstall' {
        Invoke-SupervisorCli -SubArgs @('stop')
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
            --root $DownloadRoot `
            --plan $PlanPath `
            --torrent $TorrentPath `
            --expected-info-hash $ExpectedInfoHash `
            --python $ResolvedPython `
            --inventory-python $ResolvedInventoryPython `
            --audit-output $AuditOutput `
            --validation-xml $ValidationXml `
            --external-config $ExternalConfig `
            --allow-recheck `
            --no-scheduler
        if ($LASTEXITCODE -ne 0) {
            throw "Supervisor pre-flight verification failed (exit $LASTEXITCODE)."
        }

        $argList = @(
            '-B',
            "`"$SupervisorScript`"",
            'run',
            '--root', "`"$DownloadRoot`"",
            '--plan', "`"$PlanPath`"",
            '--torrent', "`"$TorrentPath`"",
            '--expected-info-hash', $ExpectedInfoHash,
            '--python', "`"$ResolvedPython`"",
            '--inventory-python', "`"$ResolvedInventoryPython`"",
            '--audit-output', "`"$AuditOutput`"",
            '--validation-xml', "`"$ValidationXml`"",
            '--external-config', "`"$ExternalConfig`"",
            '--task-name', "`"$TaskName`"",
            '--poll-seconds', "$PollSeconds",
            '--stall-seconds', "$StallSeconds",
            '--stop-timeout', '60'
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
                -Description "Persistent self-recovering ImageNet-1K ILSVRC2012_img_train.tar acquisition supervisor (OSR Research)." `
                -Force | Out-Null
        } catch {
            Write-Error "Failed to register Scheduled Task '$TaskName': $_"
            Write-Host "Execute this command in a normal Windows PowerShell terminal:"
            Write-Host "powershell -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Action install -StartNow"
            exit 1
        }

        $stopMarker = Join-Path $DownloadRoot 'SUPERVISOR_STOP'
        $dlStopMarker = Join-Path $DownloadRoot 'STOP'
        if ((Test-Path $stopMarker) -or (Test-Path $dlStopMarker)) {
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
