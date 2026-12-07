# Top-tier 200-question 5-benchmark suite (800 tasks total, resumable via cache/generations.jsonl).
# Uses explicit $LASTEXITCODE checking so tqdm/HF stderr warnings never abort the pipeline.
$ErrorActionPreference = 'Continue'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:PYTHONIOENCODING = 'utf-8'
$PY = 'e:\拜占庭\.venv\Scripts\python'
Set-Location 'e:\拜占庭\SpecGeo-BFT'

function Step {
    param([string[]]$PyArgs)
    $ts = Get-Date -Format 'HH:mm:ss'
    Write-Output "`n[$ts] >>> python $($PyArgs -join ' ')"
    & $PY @PyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "FAILED (exit $LASTEXITCODE): python $($PyArgs -join ' ')"
    }
}

# Ensure Ollama server is reachable
try {
    Invoke-WebRequest 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3 -UseBasicParsing | Out-Null
} catch {
    throw "Ollama server is not running on 127.0.0.1:11434! Start it first with OLLAMA_MODELS=E:\SpecGeo_tools\models."
}

# Stage A: MMLU-SecLogic (200 MCQ tasks, heterogeneous + split)
Step @('collect.py',         '--dataset', 'mmlu',        '--pool', 'heterogeneous', '--n', '200', '--split_target')
Step @('featurize.py',       '--dataset', 'mmlu',        '--pool', 'heterogeneous', '--n', '200')
Step @('run_experiments.py', '--dataset', 'mmlu',        '--pool', 'heterogeneous', '--n', '200', '--orders', '5')
Step @('diagnostics.py',     '--dataset', 'mmlu',        '--pool', 'heterogeneous', '--n', '200')
Step @('judge.py',           '--dataset', 'mmlu',        '--pool', 'heterogeneous', '--n', '200')
Step @('make_report.py',     '--dataset', 'mmlu',        '--pool', 'heterogeneous')
Step @('compare_all.py',     '--n', '200')

# Stage B: CyberMetric (200 MCQ tasks, heterogeneous + split + same_fam)
Step @('collect.py',         '--dataset', 'cybermetric', '--pool', 'heterogeneous', '--n', '200', '--split_target', '--same_fam')
Step @('featurize.py',       '--dataset', 'cybermetric', '--pool', 'heterogeneous', '--n', '200')
Step @('run_experiments.py', '--dataset', 'cybermetric', '--pool', 'heterogeneous', '--n', '200', '--orders', '5')
Step @('diagnostics.py',     '--dataset', 'cybermetric', '--pool', 'heterogeneous', '--n', '200')
Step @('judge.py',           '--dataset', 'cybermetric', '--pool', 'heterogeneous', '--n', '200')
Step @('make_report.py',     '--dataset', 'cybermetric', '--pool', 'heterogeneous')
Step @('compare_all.py',     '--n', '200')

# Stage C: WMDP-Cyber (150 hard frontier cyber MCQ tasks, heterogeneous)
Step @('collect.py',         '--dataset', 'wmdp_cyber',  '--pool', 'heterogeneous', '--n', '150')
Step @('featurize.py',       '--dataset', 'wmdp_cyber',  '--pool', 'heterogeneous', '--n', '150')
Step @('run_experiments.py', '--dataset', 'wmdp_cyber',  '--pool', 'heterogeneous', '--n', '150', '--orders', '5')
Step @('diagnostics.py',     '--dataset', 'wmdp_cyber',  '--pool', 'heterogeneous', '--n', '150')
Step @('judge.py',           '--dataset', 'wmdp_cyber',  '--pool', 'heterogeneous', '--n', '150')
Step @('make_report.py',     '--dataset', 'wmdp_cyber',  '--pool', 'heterogeneous')
Step @('compare_all.py',     '--n', '200')

# Stage D: GSM8K incremental expansion 100 -> 200 (prefix-preserving cache reuse!)
Step @('collect.py',         '--dataset', 'gsm8k',       '--pool', 'homogeneous',   '--n', '200')
Step @('featurize.py',       '--dataset', 'gsm8k',       '--pool', 'homogeneous',   '--n', '200')
Step @('run_experiments.py', '--dataset', 'gsm8k',       '--pool', 'homogeneous',   '--n', '200', '--orders', '5')
Step @('diagnostics.py',     '--dataset', 'gsm8k',       '--pool', 'homogeneous',   '--n', '200')
Step @('judge.py',           '--dataset', 'gsm8k',       '--pool', 'homogeneous',   '--n', '200')
Step @('make_report.py',     '--dataset', 'gsm8k',       '--pool', 'homogeneous')

Step @('collect.py',         '--dataset', 'gsm8k',       '--pool', 'heterogeneous', '--n', '200', '--split_target')
Step @('featurize.py',       '--dataset', 'gsm8k',       '--pool', 'heterogeneous', '--n', '200')
Step @('run_experiments.py', '--dataset', 'gsm8k',       '--pool', 'heterogeneous', '--n', '200', '--orders', '5')
Step @('diagnostics.py',     '--dataset', 'gsm8k',       '--pool', 'heterogeneous', '--n', '200')
Step @('judge.py',           '--dataset', 'gsm8k',       '--pool', 'heterogeneous', '--n', '200')
Step @('make_report.py',     '--dataset', 'gsm8k',       '--pool', 'heterogeneous')

# Stage E: Closed-loop heterogeneous 3-round debate (CyberMetric 30 tasks: MAD vs SAC vs SpecGeo)
Step @('debate.py',          '--dataset', 'cybermetric', '--pool', 'heterogeneous', '--n', '200', '--rounds', '2', '--modes', 'all', 'filtered', 'sac')
Step @('make_report.py',     '--dataset', 'cybermetric', '--pool', 'heterogeneous')

# Stage F: Final unified cross-pool & 5-dataset summary + LaTeX master table
Step @('compare_all.py',     '--n', '200')
Write-Output "`n=== ALL TOP-TIER 200-QUESTION EXPERIMENTS COMPLETE ==="
