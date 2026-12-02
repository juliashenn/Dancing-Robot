param(
    [ValidateSet('Prepare', 'Smoke', 'Train', 'Play')]
    [string]$Mode = 'Train',
    [ValidateRange(1, 8192)]
    [int]$NumEnvs = 4096,
    [ValidateRange(1, 1000000)]
    [int]$Iterations = 1000,
    [string]$Checkpoint,
    [switch]$Resume,
    [switch]$Video,
    [ValidateRange(1, 1000000)]
    [int]$VideoLength = 600
)

$ErrorActionPreference = 'Stop'
$roboticsRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $roboticsRoot 'e\k1\python.exe'
$simRoot = Join-Path $roboticsRoot 'isaac-sim'
$labRoot = Join-Path $roboticsRoot 'il'
$motionDir = Join-Path $PSScriptRoot 'motions\aist_k1\gBR_sBM_cAll_d05_mBR0_ch06'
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

$envNames = @('PYTHONPATH', 'CARB_APP_PATH', 'ISAAC_PATH', 'EXP_PATH', 'PATH')
$saved = @{}
foreach ($name in $envNames) { $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    $env:PYTHONPATH = $sourcePaths -join ';'
    $env:CARB_APP_PATH = Join-Path $simRoot 'kit'
    $env:ISAAC_PATH = $simRoot
    $env:EXP_PATH = Join-Path $simRoot 'apps'
    $env:PATH = "$(Split-Path $python);$(Join-Path (Split-Path $python) 'Library\bin');$env:PATH"
    $task = 'Booster-K1-AIST-Advanced-Dance-v0'
    $experiment = 'k1_aist_advanced_dance'
    if ($Mode -eq 'Prepare') {
        $inputCsv = Join-Path $motionDir 'motion.csv'
        if (-not (Test-Path -LiteralPath $inputCsv -PathType Leaf)) { throw "Missing retargeted motion: $inputCsv" }
        $scriptArgs = @('scripts/csv_to_npz.py', '--headless', '--device', 'cuda:0', '--robot', 'k1', '--input_file', $inputCsv, '--input_fps', '60', '--output_fps', '50', '--output_file', (Join-Path $motionDir 'motion.npz'))
    } elseif ($Mode -eq 'Play') {
        if (-not $Checkpoint -or -not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
            throw 'Play requires -Checkpoint with a saved model_*.pt file.'
        }
        $resolved = (Resolve-Path -LiteralPath $Checkpoint).Path
        $scriptArgs = @('scripts/rsl_rl/play.py', '--task', "$task-Play", '--num_envs', '1', '--checkpoint', $resolved, '--real-time')
        if ($Video) { $scriptArgs += @('--video', '--video_length', "$VideoLength") }
    } else {
        if ($Mode -eq 'Smoke') {
            $NumEnvs = 32
            $Iterations = 2
            $experiment += '_smoke'
        }
        $motionNpz = Join-Path $motionDir 'motion.npz'
        if (-not (Test-Path -LiteralPath $motionNpz -PathType Leaf)) { throw "Run -Mode Prepare first: $motionNpz" }
        $scriptArgs = @('scripts/rsl_rl/train.py', '--task', $task, '--headless', '--device', 'cuda:0', '--num_envs', "$NumEnvs", '--max_iterations', "$Iterations", '--logger', 'tensorboard', '--experiment_name', $experiment)
        if ($Resume) {
            if (-not $Checkpoint -or -not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
                throw 'Resume requires -Checkpoint with a saved model_*.pt file.'
            }
            $resolved = Get-Item -LiteralPath $Checkpoint
            $expectedRoot = Join-Path $PSScriptRoot "logs\rsl_rl\$experiment"
            if ($resolved.Directory.Parent.FullName -ne $expectedRoot) {
                throw "Resume requires a checkpoint from $expectedRoot"
            }
            $scriptArgs += @('--resume', '--load_run', ('^' + [regex]::Escape($resolved.Directory.Name) + '$'), '--checkpoint', ('^' + [regex]::Escape($resolved.Name) + '$'))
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
