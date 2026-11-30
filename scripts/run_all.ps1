# Rebuilds the feature tables from the cached epochs and reruns every
# experiment reported in the README. Needs `plp download` and `plp preprocess`
# to have been run first. Takes roughly an hour on a 24-core machine; lower
# $Jobs on a smaller one.
#
#   .\scripts\run_all.ps1
#   .\scripts\run_all.ps1 -Jobs 8 -Permutations 100

param(
    [int]$Jobs = 20,
    [int]$Permutations = 100
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$plp = if (Test-Path ".\.venv\Scripts\plp.exe") { ".\.venv\Scripts\plp.exe" } else { "plp" }
$log = "results\run_all_log.txt"
New-Item -ItemType Directory -Force results | Out-Null
"run_all started $(Get-Date -Format s)" | Out-File -Encoding utf8 $log

function Invoke-Plp {
    param([string]$Arguments)
    "`n=== plp $Arguments" | Out-File -Append -Encoding utf8 $log
    $ErrorActionPreference = "Continue"   # warnings on stderr are not failures
    & $plp @($Arguments -split ' ') 2>&1 |
        Where-Object { "$_" -notmatch 'Warning|warnings\.warn' } |
        Out-File -Append -Encoding utf8 $log
    if ($LASTEXITCODE -ne 0) { "!!! exit code $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log }
}

# Feature tables: one row per recording, and one row per 2 s epoch.
Invoke-Plp "features"
Invoke-Plp "features --level epoch --out data\derivatives\features_epoch.csv"

# Experiment 3: which feature sets and reduction help (all four tasks/variants).
Invoke-Plp "compare --task plp_vs_noplp --average-subjects --jobs $Jobs"
Invoke-Plp "compare --task plp_vs_noplp --average-subjects --cap 128 --jobs $Jobs"
Invoke-Plp "compare --task amputee_vs_control --average-subjects --jobs $Jobs"
Invoke-Plp "compare --task plp_within_amputees --average-subjects --jobs $Jobs"

# Experiments 1 and 2 with shuffled-label nulls (tuned, same procedure as the score).
Invoke-Plp "run --task plp_vs_noplp --average-subjects --feature-sets band --permutations $Permutations --jobs $Jobs"
Invoke-Plp "run --task plp_vs_noplp --average-subjects --permutations $Permutations --jobs $Jobs"
Invoke-Plp "run --task amputee_vs_control --average-subjects --permutations $Permutations --jobs $Jobs"

# Other ways of using the data: recording rows, eyes closed/open, epoch rows.
Invoke-Plp "run --task plp_vs_noplp --max-rows-per-subject 4"
Invoke-Plp "run --task plp_vs_noplp --average-subjects --condition EYESCLOSED"
Invoke-Plp "run --task plp_vs_noplp --average-subjects --condition EYESOPEN"
Invoke-Plp "run --task plp_vs_noplp --features data\derivatives\features_epoch.csv --max-rows-per-subject 150 --models logreg rf mlp --no-tune"

# Which single features differ between the groups.
Invoke-Plp "importance --task plp_vs_noplp"
Invoke-Plp "importance --task amputee_vs_control"
Invoke-Plp "importance --task plp_within_amputees"

Invoke-Plp "plot"
"`nrun_all finished $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
Write-Host "Done. Log: $log"
