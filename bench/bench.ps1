# Reproducible Inkwell benchmarks: speed, quality (ppl), recall (needle in a haystack). Same steps as bench.sh.
# usage: .\bench\bench.ps1 [corpus|env|speed|ref|quality|noise|niah|all] [-Model F] [-ModelRef F] [-Inkwell F]
#        [-Kvs "q8 mix q4"] [-Ctxs "32768 131072"] [-Repeat 3] [-Noise 3] [-NiahCtx 131072] [-Out DIR]
# Paths not given come from inkwell.json ("model") or the defaults below.
param(
    [string]$Command = "all",
    [string]$Inkwell = "",
    [string]$Model = "",
    [string]$ModelRef = "",
    [string]$Kvs = "q8 mix q4",
    [string]$Ctxs = "32768 131072",
    [int]$Repeat = 3,
    [int]$Noise = 3,
    [int]$NiahCtx = 131072,
    [string]$NoiseKv = "q4",
    [string]$Out = ""
)
# "Continue": Windows PowerShell turns the progress lines inkwell prints on stderr into errors under "Stop";
# failures are checked explicitly and end in Fail
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
$CorpusRepo = "https://github.com/ggml-org/llama.cpp"
$CorpusTag = "v1.1.0"
$CorpusCommit = "171527522610996f5f0acf12334e185156ca8f44"
$CorpusDir = "bench/corpus/llama.cpp"
$RefBin = "bench/corpus/ref_q8xl_32k.bin"

function Fail([string]$msg) { Write-Error "bench: $msg"; exit 1 }
$cfg = $null
if (Test-Path inkwell.json) { $cfg = Get-Content inkwell.json -Raw | ConvertFrom-Json }
if (-not $Inkwell) {
    $t = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { "target" }
    foreach ($c in @("$t/release/inkwell.exe", "$t/release/inkwell")) { if (Test-Path $c) { $Inkwell = $c; break } }
    if (-not $Inkwell) { $g = Get-Command inkwell -ErrorAction SilentlyContinue; if ($g) { $Inkwell = $g.Source } }
}
if (-not $Model -and $cfg -and $cfg.model) { $Model = $cfg.model }
$commit = (git rev-parse --short HEAD 2>$null); if (-not $commit) { $commit = "unknown" }
if (-not $Out) { $Out = "bench/results/" + (Get-Date -Format "yyyyMMdd-HHmm") + "_" + $commit }
$env:INKWELL_CORPUS = $CorpusDir

function Need-Bin { if (-not $Inkwell -or -not (Test-Path $Inkwell)) { Fail "inkwell binary not found: build it (cargo build --release) or pass -Inkwell" } }
function Need-Model { if (-not $Model -or -not (Test-Path $Model)) { Fail "model not found: pass -Model or set ""model"" in inkwell.json" } }
function Ensure-Out { New-Item -ItemType Directory -Force $Out | Out-Null }

function Get-Corpus {
    # the corpus is the llama.cpp source tree at a fixed commit, checked out without line-ending conversion
    if (-not (Test-Path "$CorpusDir/.git")) {
        New-Item -ItemType Directory -Force bench/corpus | Out-Null
        git -c core.autocrlf=false clone --quiet --filter=blob:none --no-checkout $CorpusRepo $CorpusDir
        if ($LASTEXITCODE) { Fail "clone of $CorpusRepo failed" }
    }
    git -C $CorpusDir -c core.autocrlf=false -c advice.detachedHead=false checkout --quiet $CorpusCommit
    $head = git -C $CorpusDir rev-parse HEAD
    if ($head -ne $CorpusCommit) { Fail "corpus at $head, expected $CorpusCommit" }
    if (git -C $CorpusDir status --porcelain) { Fail "corpus has local changes: delete $CorpusDir and run again" }
    Write-Host "corpus: llama.cpp $CorpusTag ($CorpusCommit) in $CorpusDir"
}

function Write-Env {
    Ensure-Out
    $gpu = (nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,pstate,temperature.gpu --format=csv,noheader 2>$null | Select-Object -First 1)
    # programs holding GPU memory (Windows lists every desktop app with [N/A]: those are left out)
    $other = ((nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader 2>$null | Where-Object { $_ -notmatch "N/A" }) -join ";")
    $dirty = [bool](git status --porcelain --untracked-files=no 2>$null)
    [ordered]@{
        inkwell_commit = (git rev-parse HEAD 2>$null); inkwell_dirty = $dirty; model = $Model
        corpus = "llama.cpp $CorpusTag $CorpusCommit"; gpu = $gpu; other_gpu_processes = $other
        os = [System.Environment]::OSVersion.VersionString; date = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ"); repeat = $Repeat
    } | ConvertTo-Json -Compress | Set-Content -Encoding utf8 "$Out/env.json"
    Write-Host "environment: $Out/env.json"
    if ($other) { Write-Warning "other programs use the GPU ($other); speeds will be lower" }
}

function Get-Stats([double[]]$v) {
    if (-not $v -or $v.Count -eq 0) { return @{ median = $null; min = $null; max = $null } }
    $s = $v | Sort-Object
    $n = $s.Count
    $m = if ($n % 2) { $s[($n - 1) / 2] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 }
    @{ median = [math]::Round($m, 1); min = [math]::Round($s[0], 1); max = [math]::Round($s[-1], 1) }
}

function Run-Speed {
    Need-Bin; Need-Model; Ensure-Out
    foreach ($kv in $Kvs.Split(" ", [StringSplitOptions]::RemoveEmptyEntries)) {
        foreach ($ctx in $Ctxs.Split(" ", [StringSplitOptions]::RemoveEmptyEntries)) {
            $runs = @()
            for ($r = 1; $r -le $Repeat; $r++) {
                $line = & $Inkwell matrix $Model $kv $ctx bench 2>>"$Out/speed.log" | Where-Object { $_ -like "{*" } | Select-Object -First 1
                if (-not $line) { "{""kv"":""$kv"",""ctx"":$ctx,""run"":$r,""error"":true}" | Add-Content "$Out/speed_runs.jsonl"; continue }
                $o = $line | ConvertFrom-Json
                $o | Add-Member run $r
                $o | ConvertTo-Json -Compress | Add-Content "$Out/speed_runs.jsonl"
                $runs += $o
            }
            $p = Get-Stats ($runs | ForEach-Object { [double]$_.prefill_tok_s })
            $d = Get-Stats ($runs | ForEach-Object { [double]$_.decode_tok_s })
            $row = [ordered]@{ kv = $kv; ctx = [int]$ctx; runs = $runs.Count; prompt_median = $p.median; prompt_min = $p.min; prompt_max = $p.max
                gen_median = $d.median; gen_min = $d.min; gen_max = $d.max } | ConvertTo-Json -Compress
            $row | Add-Content "$Out/speed.jsonl"; Write-Host $row
        }
    }
}

function Make-Ref {
    # the quality reference: predictions of UD-Q8_K_XL with f16 KV on the first 32,768 corpus tokens
    Need-Bin
    if (-not $ModelRef -or -not (Test-Path $ModelRef)) { Fail "pass -ModelRef Inkling-2-Mini-UD-Q8_K_XL.gguf" }
    & $Inkwell ppl --model $ModelRef --corpus $CorpusDir --n 32768 --kv f16 --save $RefBin
    Write-Host "reference: $RefBin"
}

function Ppl-Once([string]$kv) {
    $line = & $Inkwell ppl --model $Model --corpus $CorpusDir --n 32768 --kv $kv --ref $RefBin 2>&1 | Where-Object { "$_" -match "reference" } | Select-Object -First 1
    if ("$line" -match "top-1 agreement ([0-9.]+)\s+mean dNLL ([-+0-9.]+)") { return @([double]$Matches[1], [double]$Matches[2]) }
    Fail "ppl failed for kv $kv"
}

function Run-Quality {
    Need-Bin; Need-Model; Ensure-Out
    if (-not (Test-Path $RefBin)) { Fail "no reference: run '.\bench\bench.ps1 ref -ModelRef <UD-Q8_K_XL.gguf>' first" }
    foreach ($kv in $Kvs.Split(" ", [StringSplitOptions]::RemoveEmptyEntries)) {
        $q = Ppl-Once $kv
        $row = [ordered]@{ kv = $kv; top1 = $q[0]; dnll = $q[1] } | ConvertTo-Json -Compress
        $row | Add-Content "$Out/quality.jsonl"; Write-Host $row
    }
}

function Run-Noise {
    # the same ppl run $Noise times: the spread is the band within which two builds count as equal
    Need-Bin; Need-Model; Ensure-Out
    if (-not (Test-Path $RefBin)) { Fail "no reference: run '.\bench\bench.ps1 ref' first" }
    $vals = @()
    for ($r = 1; $r -le $Noise; $r++) {
        $q = Ppl-Once $NoiseKv
        $vals += $q[1]
        ([ordered]@{ kv = $NoiseKv; run = $r; top1 = $q[0]; dnll = $q[1] } | ConvertTo-Json -Compress) | Add-Content "$Out/noise_runs.jsonl"
    }
    $s = $vals | Sort-Object
    $row = [ordered]@{ kv = $NoiseKv; runs = $Noise; dnll_min = $s[0]; dnll_max = $s[-1] } | ConvertTo-Json -Compress
    $row | Add-Content "$Out/noise.jsonl"; Write-Host $row
}

function Run-Niah {
    Need-Bin; Need-Model; Ensure-Out
    & $Inkwell niah --model $Model --corpus $CorpusDir --ctx $NiahCtx --depths 0.1,0.5,0.9 --kv mix 2>&1 |
        Where-Object { "$_" -match "^(ctx|recall)" } | Tee-Object -FilePath "$Out/niah.txt"
}

function Write-Summary {
    $md = @("# Inkwell benchmark $(Split-Path -Leaf $Out)", "", '```json', (Get-Content "$Out/env.json" -Raw).Trim(), '```', "")
    if (Test-Path "$Out/speed.jsonl") {
        $md += "## Speed (tokens/s, median of $Repeat runs, min-max)", "", "| KV | context | prompt | generation |", "|---|---|---|---|"
        foreach ($o in (Get-Content "$Out/speed.jsonl" | ConvertFrom-Json)) {
            $md += "| $($o.kv) | $($o.ctx) | $($o.prompt_median) ($($o.prompt_min)-$($o.prompt_max)) | $($o.gen_median) ($($o.gen_min)-$($o.gen_max)) |"
        }
        $md += ""
    }
    if (Test-Path "$Out/quality.jsonl") {
        $md += "## Quality (32,768 tokens, against UD-Q8_K_XL with f16 KV)", "", "| KV | same top-1 token | dNLL |", "|---|---|---|"
        foreach ($o in (Get-Content "$Out/quality.jsonl" | ConvertFrom-Json)) { $md += "| $($o.kv) | $($o.top1) | $($o.dnll) |" }
        $md += ""
    }
    if (Test-Path "$Out/noise.jsonl") { $md += "## Noise band (same build, repeated ppl)", ""; $md += (Get-Content "$Out/noise.jsonl" | ForEach-Object { "    $_" }); $md += "" }
    if (Test-Path "$Out/niah.txt") { $md += "## Needle in a haystack", "", '```'; $md += Get-Content "$Out/niah.txt"; $md += '```' }
    $md | Set-Content -Encoding utf8 "$Out/summary.md"
    Write-Host "summary: $Out/summary.md"
}

switch ($Command) {
    "corpus" { Get-Corpus }
    "env" { Write-Env }
    "speed" { Get-Corpus; Write-Env; Run-Speed; Write-Summary }
    "ref" { Get-Corpus; Make-Ref }
    "quality" { Get-Corpus; Write-Env; Run-Quality; Write-Summary }
    "noise" { Get-Corpus; Write-Env; Run-Noise; Write-Summary }
    "niah" { Get-Corpus; Write-Env; Run-Niah; Write-Summary }
    "all" {
        Get-Corpus; Write-Env; Run-Speed
        if (Test-Path $RefBin) { Run-Quality; Run-Noise } else { Write-Warning "skipping quality: no reference (bench.ps1 ref -ModelRef ...)" }
        Run-Niah; Write-Summary
    }
    default { Fail "unknown command $Command (corpus|env|speed|ref|quality|noise|niah|all)" }
}
