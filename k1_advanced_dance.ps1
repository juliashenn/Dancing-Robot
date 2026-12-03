param(
    [ValidateSet('Prepare', 'Smoke', 'Train', 'Play')]
    [string]$Mode = 'Train',
    [ValidateRange(1, 8192)]
    [int]$NumEnvs = 4096,
    [ValidateRange(1, 1000000)]
    [int]$Iterations = 1000,
    [string]$Checkpoint,
    [string]$WarmStartCheckpoint,
    [string]$MotionFile,
    [ValidatePattern('^[a-zA-Z0-9_]+$')]
    [string]$Clip = 'gBR_sBM_cAll_d05_mBR0_ch06',
    [switch]$DisableObsNormalization,
    [switch]$IgnoreFootTrackingReset,
    [switch]$LocalFlatTerrain,
    [switch]$OriginalTerrain,
    [switch]$ReferenceActions,
    [switch]$Resume,
    [ValidateRange(1, 1000000)]
    [int]$EvaluateSteps,
    [ValidateRange(1, 3600)]
    [int]$EpisodeLengthSeconds,
    [switch]$Video,
    [ValidateRange(1, 1000000)]
    [int]$VideoLength = 600
)

$ErrorActionPreference = 'Stop'
if ($LocalFlatTerrain -and $OriginalTerrain) { throw 'Choose one terrain option.' }
if ($WarmStartCheckpoint -and ($Resume -or $Mode -notin @('Train', 'Smoke'))) {
    throw 'Warm start requires Train or Smoke mode without -Resume.'
}
if ($EvaluateSteps -and ($Mode -ne 'Play' -or $Video)) { throw 'Evaluation requires Play mode without -Video.' }
$roboticsRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $roboticsRoot 'e\k1\python.exe'
$simRoot = Join-Path $roboticsRoot 'isaac-sim'
$labRoot = Join-Path $roboticsRoot 'il'
$motionDir = Join-Path $PSScriptRoot "motions\aist_k1\$Clip"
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

$envNames = @('PYTHONPATH', 'CARB_APP_PATH', 'ISAAC_PATH', 'EXP_PATH', 'PATH', 'BOOSTER_K1_USD_DIR')
$saved = @{}
foreach ($name in $envNames) { $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    $env:BOOSTER_K1_USD_DIR = Join-Path $roboticsRoot "tmp\k1-usd\$([guid]::NewGuid())"
    $env:PYTHONPATH = $sourcePaths -join ';'
    $env:CARB_APP_PATH = Join-Path $simRoot 'kit'
    $env:ISAAC_PATH = $simRoot
    $env:EXP_PATH = Join-Path $simRoot 'apps'
    $env:PATH = "$(Split-Path $python);$(Join-Path (Split-Path $python) 'Library\bin');$env:PATH"
    $task = 'Booster-K1-AIST-Advanced-Dance-v0'
    $experiment = 'k1_aist_advanced_dance'
    if ($Clip -ne 'gBR_sBM_cAll_d05_mBR0_ch06') {
        $experiment = "k1_aist_$Clip"
        if ($Mode -eq 'Play' -and -not $MotionFile) {
            $MotionFile = Join-Path $motionDir 'motion.npz'
        }
    }
    if ($ReferenceActions) { $experiment += '_reference_actions' }
    if ($Mode -eq 'Prepare') {
        $inputCsv = Join-Path $motionDir 'motion.csv'
        if (-not (Test-Path -LiteralPath $inputCsv -PathType Leaf)) { throw "Missing retargeted motion: $inputCsv" }
        $scriptArgs = @('scripts/csv_to_npz.py', '--headless', '--device', 'cuda:0', '--robot', 'k1', '--input_file', $inputCsv, '--input_fps', '60', '--output_fps', '50', '--output_file', (Join-Path $motionDir 'motion.npz'))
    } elseif ($Mode -eq 'Play') {
        if (-not $Checkpoint -or -not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
            throw 'Play requires -Checkpoint with a saved model_*.pt file.'
        }
        $resolved = (Resolve-Path -LiteralPath $Checkpoint).Path
        $scriptArgs = @('scripts/rsl_rl/play.py', '--task', "$task-Play", '--num_envs', '1', '--checkpoint', $resolved)
        if ($EvaluateSteps) {
            $scriptArgs += @('--headless', '--evaluate_steps', "$EvaluateSteps")
        } else {
            $scriptArgs += '--real-time'
        }
        if ($EpisodeLengthSeconds) {
            $scriptArgs += "env.episode_length_s=$EpisodeLengthSeconds"
        }
        if ($MotionFile) {
            $motion = (Resolve-Path -LiteralPath $MotionFile).Path.Replace('\', '/')
            $scriptArgs += "env.commands.motion.motion_file='$motion'"
        }
        if ($DisableObsNormalization) {
            $scriptArgs += @('agent.policy.actor_obs_normalization=false', 'agent.policy.critic_obs_normalization=false')
        }
        if ($IgnoreFootTrackingReset) {
            $scriptArgs += 'env.terminations.ee_body_pos=null'
        }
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
        if ($ReferenceActions) { $scriptArgs += 'agent.policy.init_noise_std=0.15' }
        if ($Clip -ne 'gBR_sBM_cAll_d05_mBR0_ch06') {
            $motion = $motionNpz.Replace('\', '/')
            $scriptArgs += "env.commands.motion.motion_file='$motion'"
        }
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
        } elseif ($WarmStartCheckpoint) {
            $warmStartPath = (Resolve-Path -LiteralPath $WarmStartCheckpoint).Path
            $scriptArgs += @('--warm_start_checkpoint', $warmStartPath, '--run_name', 'warm_start')
        }
    }
    if ($Mode -ne 'Prepare' -and -not $OriginalTerrain -and ($LocalFlatTerrain -or $Clip -ne 'gBR_sBM_cAll_d05_mBR0_ch06')) {
        $scriptArgs += @('env.scene.terrain.visual_material=null', "env.scene.terrain.class_type='booster_train.tasks.manager_based.beyond_mimic.robots.k1.aist_advanced.env_cfg:LocalFlatTerrainImporter'")
    }
    if ($Mode -ne 'Prepare' -and $ReferenceActions) {
        $scriptArgs += "env.actions.joint_pos.class_type='booster_train.tasks.manager_based.beyond_mimic.robots.k1.aist_advanced.env_cfg:ReferenceJointPositionAction'"
    }
    Push-Location $PSScriptRoot
    try {
        & $python @scriptArgs
        if ($LASTEXITCODE -ne 0) { throw "Isaac Lab exited with code $LASTEXITCODE." }
    } finally { Pop-Location }
} finally {
    foreach ($name in $envNames) { [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process') }
}
