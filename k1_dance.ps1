param(
    [ValidateSet('Train', 'Smoke', 'Play', 'PrepareBreakdance')]
    [string]$Mode = 'Train',
    [ValidateSet('MJ', 'Breakdance')]
    [string]$Dance = 'MJ',
    [ValidateRange(1, 8192)]
    [int]$NumEnvs = 1024,
    [ValidateRange(1, 1000000)]
    [int]$Iterations = 20000,
    [string]$Checkpoint,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$roboticsRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $roboticsRoot 'e\k1\python.exe'
$simRoot = Join-Path $roboticsRoot 'isaac-sim'
$labRoot = Join-Path $roboticsRoot 'il'
$sourcePaths = @(
    (Join-Path $simRoot 'site'),
    (Join-Path $roboticsRoot 'booster_assets\src'),
    (Join-Path $PSScriptRoot 'source\booster_train')
)
$sourcePaths += Get-ChildItem (Join-Path $labRoot 'source') -Directory |
    Where-Object { $_.Name -like 'isaaclab*' } | ForEach-Object { $_.FullName }
foreach ($required in @($python, (Join-Path $simRoot 'kit'), (Join-Path $labRoot 'apps')) + $sourcePaths) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing installation path: $required" }
}

# Override stale editable-install paths for this process only, after folder relocation.
$envNames = @('PYTHONPATH', 'CARB_APP_PATH', 'ISAAC_PATH', 'EXP_PATH', 'PATH')
$saved = @{}
foreach ($name in $envNames) { $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    $env:PYTHONPATH = $sourcePaths -join ';'
    $env:CARB_APP_PATH = Join-Path $simRoot 'kit'
    $env:ISAAC_PATH = $simRoot
    $env:EXP_PATH = Join-Path $simRoot 'apps'
    $env:PATH = "$(Split-Path $python);$(Join-Path (Split-Path $python) 'Library\bin');$env:PATH"
    $task = 'Booster-K1-Dance-Starter-v0'
    $experiment = 'k1_dance_starter'
    if ($Dance -eq 'Breakdance') {
        $task = 'Booster-K1-AIST-Breakdance-v0'
        $experiment = 'k1_aist_breakdance'
    }
    if ($Mode -eq 'Smoke') { $experiment += '_smoke' }
    # Preserve the original smoke folder for the MJ workflow.
    if ($Mode -eq 'Smoke' -and $Dance -eq 'MJ') { $experiment = 'k1_dance_smoke' }
    if ($Mode -eq 'PrepareBreakdance') {
        $motionDir = Join-Path $PSScriptRoot 'motions\aist_k1\gBR_sBM_cAll_d04_mBR0_ch01'
        $scriptArgs = @('scripts/csv_to_npz.py', '--headless', '--device', 'cuda:0', '--robot', 'k1', '--input_file', (Join-Path $motionDir 'motion.csv'), '--input_fps', '60', '--output_fps', '50', '--output_file', (Join-Path $motionDir 'motion.npz'))
    } elseif ($Mode -eq 'Play') {
        if (-not $Checkpoint -or -not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
            throw 'Play requires -Checkpoint with the path to a saved model_*.pt file.'
        }
        $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
        $scriptArgs = @('scripts/rsl_rl/play.py', '--task', "$task-Play", '--num_envs', '1', '--checkpoint', $Checkpoint, '--real-time')
    } else {
        if ($Mode -eq 'Smoke') { $NumEnvs = 32; $Iterations = 2 }
        $scriptArgs = @('scripts/rsl_rl/train.py', '--task', $task, '--headless', '--device', 'cuda:0', '--num_envs', "$NumEnvs", '--max_iterations', "$Iterations", '--logger', 'tensorboard')
        $scriptArgs += @('--experiment_name', $experiment)
        if ($Resume) {
            if (-not $Checkpoint -or -not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
                throw 'Resume requires -Checkpoint with the path to a saved model_*.pt file.'
            }
            $resolvedCheckpoint = Get-Item -LiteralPath $Checkpoint
            $expectedRoot = Join-Path $PSScriptRoot "logs\rsl_rl\$experiment"
            if ($resolvedCheckpoint.Directory.Parent.FullName -ne $expectedRoot) {
                throw "Resume requires a checkpoint from $expectedRoot (a Smoke checkpoint is only for testing)."
            }
            $scriptArgs += @('--resume', '--load_run', ('^' + [regex]::Escape($resolvedCheckpoint.Directory.Name) + '$'), '--checkpoint', ('^' + [regex]::Escape($resolvedCheckpoint.Name) + '$'))
        }
    }
    Push-Location $PSScriptRoot
    try {
        & $python @scriptArgs
        if ($LASTEXITCODE -ne 0) { throw "Isaac Lab exited with code $LASTEXITCODE." }
    } finally { Pop-Location }
} finally {
    foreach ($name in $envNames) { [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process') }
}
