# The switch registry's first step (docs/design-shared-gemm.md 6.0a point 2; the plan's section 6): one row for every
# ARC_* switch any program reads (src/arc_switches.h, scripts\gen-switch-list.ps1), with its kind and its fate, in
# scripts/switches.tsv. Run from the repository root:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gen-switch-registry.ps1          write the file
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gen-switch-registry.ps1 -Check   exit 1 when the file
#     is not what this script writes now (a switch added or gone), or a switch has no kind (tests\test_switch_registry.ps1)
# Columns:
#   switch   the name
#   kind     what it touches, by the family rules below (the glossary's groups: prompt GEMMs, the wide-tile XMX GEMM,
#            generation GEMVs, H8, attention, DeltaNet, experts, the expert cache, memory, multi-GPU, drafting, the
#            encoders, a model's own path, the NPU, the host CPU, the server, the kernels' build, logs and profiles,
#            tests, the failsafe); a switch no rule matches is **none** and fails -Check: add a rule
#   steers   yes when it picks a GEMM, GEMV, expert or attention form (the shared layer's catalog takes those over)
#   lists    where it is listed today: user (scripts/options.tsv), best (scripts/best-setups.tsv), sweep
#            (bench/gpu_sweep.ps1 / .sh), kind (docs/xe2-tuning.md's defaults per GPU kind), docs (another doc or the
#            CHANGELOG), or none (named only in the code)
#   fate     what the migration does with it:
#            - "stays: a user option": in options.tsv; the launcher's rows come from the registry later (plan step 1)
#            - "stays: the failsafe", "stays hidden: test / log / profile": not a setting a user tunes
#            - "catalog + tuner": a form choice with a measured default per GPU kind; it becomes catalog entries and a
#              tuner setting, the switch an alias for a release, then retired with its routes.md row
#            - "decide in Phase 1": a form choice in no list; kept as a catalog entry, or retired with its route
#            - "registry row": an engine setting outside the GEMM layer (memory, splits, drafting, a model's path),
#              kept, with its row filled in step 0 of the plan (values, applies, exactness, effect per GPU kind)
#            - "decide: named nowhere": in no list and in no doc; checked before Phase 1 ends (keep or retire)
# Windows PowerShell 5.1 and PowerShell 7.
param([string]$Out = "scripts\switches.tsv", [switch]$Check)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$utf8 = New-Object Text.UTF8Encoding $false
$names = @(Select-String -Path src\arc_switches.h -Pattern '"(ARC_\w+)"' -Encoding UTF8 | ForEach-Object { $_.Matches[0].Groups[1].Value })

# where each name is listed today
function Get-Names([string[]]$files) {
  $h = @{}
  foreach ($f in $files) {
    if (-not (Test-Path $f)) { continue }
    foreach ($m in [regex]::Matches([IO.File]::ReadAllText((Resolve-Path $f).Path), 'ARC_[A-Z0-9_]+')) { $h[$m.Value] = $true }
  }
  return $h
}
# (user: the name column of options.tsv's kind=env rows only; a note or a conflicts column naming another switch made
#  that one a "user option": ARC_TP_OVERLAP from tp_p2p's "not with ARC_TP_OVERLAP", the review of 502ad96)
$opts = @(Import-Csv scripts\options.tsv -Delimiter "`t" -Encoding UTF8)
$user = @{}
foreach ($o in $opts) { if ($o.kind -eq "env" -and $o.name -match '^ARC_[A-Z0-9_]+$') { $user[$o.name] = $true } }
# (best: best-setups.tsv's settings name option ids (Opt=<id>, through options.tsv's id -> name) and the launcher's
#  own fields (Npu=on is the launcher's -Npu, serverz --npu, whose env twin is ARC_NPU); Gpus / NoMtp set no ARC_)
$optName = @{}
foreach ($o in $opts) { if ($o.kind -eq "env") { $optName[$o.id] = $o.name } }
$fieldEnv = @{ Npu = "ARC_NPU" }
$best = @{}
foreach ($b in @(Import-Csv scripts\best-setups.tsv -Delimiter "`t" -Encoding UTF8)) {
  foreach ($t in ($b.settings -split '[;, ]+' | Where-Object { $_ })) {
    $k, $v = $t -split '=', 2
    if ($k -eq "Opt" -and $optName.ContainsKey($v)) { $best[$optName[$v]] = $true }
    elseif ($fieldEnv.ContainsKey($k)) { $best[$fieldEnv[$k]] = $true }
  }
}
$sweep = Get-Names @("bench\gpu_sweep.ps1", "bench\gpu_sweep.sh")
$kindL = Get-Names @("docs\xe2-tuning.md")
# (userdoc: what users read or run to set a switch: the usage page, the launchers, the install and log pages; a switch
#  named there is never "hidden" or "retire" (-Check fails on one), or Phase 1 would drop a switch users set)
$userdoc = Get-Names @("USAGE.md", "README.md", "zero-launcher.sh", "scripts\zero-server.ps1",
                       "scripts\launcher-downloads.ps1", "docs\logging.md", "docs\install.md")
# (test: the tests' and benches' own runs, which move with a switch too)
$testL = Get-Names (@("tests\gemm_golden.ps1", "bench\f33_sweep.ps1") + @(Get-ChildItem bench -Include kl_options.*, contrib_kit.* -Recurse | ForEach-Object { $_.FullName }))
$docs = Get-Names (@(Get-ChildItem docs -Filter *.md | ForEach-Object { $_.FullName }) + @("CHANGELOG.md", "CONTRIBUTING.md"))

# kind rules, the first that matches: (name regex without ARC_, kind, steers)
$rules = @(
  @('^(GPU_WAIT_S|GPU_FAULT_TEST|IGNORE_HANG|WAIT_STATS|ZE_WATCH|ZE_SYNC_EACH|TP_HANG|TP_TIMEOUT|XBUILD_STALL_S)$', 'the failsafe', 'no'),
  @('^(SELFTEST_|SELF_CHECK|TEST_DRIVER|FAKE_OOM|FAIL_PASS|XBUILD_TEST_|XBUILD_STALL_TEST|TP_SIM|TP_LINKS_SIM|TP_OOM|SPEECH_OOM|DSP_ORACLE|DSP_CHECK|DSP_CMP|EXPERTS_CHECK|PACK_CHECK|XCHECK|XVERIFY|XBUILD_VERIFY|GV_PROBE|GEMM_XW_DIAG|H8_E2E|ATTN_XEMU|GDN_XEMU|MOE_RG_XEMU|XMX_Q8_TEST|XFILL_OOM_TEST|REPLAY_FORCE|PLE_CHECK|CHECK_ROUTES)', 'tests', 'no'),
  @('^(VIS_LM|VIS_EMB|VIS_STATE|VIS_TEXT|VIS_CTX|AUDIO_)', 'tests', 'no'),  # (the test tools' own: vision_testz, the audio harness)
  @('^(REPLAY_WHY|DBG_|DEBUG_|DUMP_|INK_DUMP|DSP_DUMP|PROF|LAUNCH_STATS|GEMM_PLAN|XTRACE|XHIST|XDEMAND|LOG_|BENCH_RUNS|KL_|KLIST|GC_)', 'logs, profiles and the KL tools', 'no'),
  @('^(ARG_CACHE)', 'command submission', 'no'),  # (the launches' argument cache, not a form)
  @('^(140T|GEMM_XW|X8_W|XMX_|NO_XMX|NO_SG8|ARDEFS|ARSG)', 'the wide-tile XMX GEMM and the GPU kind', 'yes'),
  @('^(X16)', 'the f16 GEMM', 'yes'),
  @('^(H8)', 'H8 (rotated int8 prompt GEMMs)', 'yes'),
  @('^(GEMM_|IQ3S_TILE|RG_IMUL|W8_MINS|W8_RESIDENT|W8_PARTIAL_GB|WIDE_ROWS|TIGHT_SMALL|NO_GU_FLT|NO_QKV_FLT|NO_QZ_FLT|NO_QZAB16|GPREP_GRF|CT$|VCG|VGDEFS|VWGY)', 'the prompt GEMMs', 'yes'),
  @('^(GEMV|GV|HEAD_Q)', 'the generation GEMVs and the head', 'yes'),
  @('^(ATTN_|FA_|QWEN_DSPLIT|QWEN_DS_S|QWEN_PS)', 'attention', 'yes'),
  @('^(GDN_|CONV_GRF)', 'DeltaNet', 'yes'),
  @('^(MOE_|TP_RG_GU|G4_RG_GU|G4_RTILE|NVFP4_FOLD)', 'the experts', 'yes'),
  @('^(XCACHE_GB|XRAM_|XBUF|XBUILD_|XCOPY|XPF_MIN|XPLACE|XPREAD_QD|XSTAGE|XTMP_DAYS|XWARM|XLIST_SYNC|ZERO_NO_STREAM|XSPLIT|XALL|XCPU|XDEEP_MIN|XTIER_)', 'the expert cache and its file', 'no'),
  @('^(TP_|GPU_ORDER)', 'multi-GPU', 'no'),
  @('^(DIST_KEEP)', 'packaging and setup', 'no'),
  @('^(COPY_|DFL_|DSP_|MTP_|SELFTEST_DRAFT)', 'drafting', 'no'),
  @('^(NPU)', 'the NPU', 'yes'),
  @('^(HOST_CPU|HOST_GEMV)', 'the host CPU', 'yes'),
  @('^(WH_GEMV|WH_Q2|WH_ARSG|WH_RB|WH_FT|VIT_F32|VIT_Q2|ASR_Q2)', 'the encoders (vision, audio, speech)', 'yes'),
  @('^(ASR_|WH_|VIT_|VIS_|MEDIA_)', 'the encoders (vision, audio, speech)', 'no'),
  @('^(FN_|HC_|HCF_|QSA)', 'a model''s own path: Flash Next', 'yes'),
  @('^(G4_)', 'a model''s own path: Gemma 4', 'yes'),
  @('^(DS_)', 'a model''s own path: DeepSeek-V4.1', 'yes'),
  @('^(INK_)', 'a model''s own path: Inkling 2', 'yes'),
  @('^(Q3_)', 'a model''s own path: Qwen3', 'yes'),
  @('^(GPU_MEM_GB|HOST_KEEP_GB|HOST_WEIGHTS_GB|DRIVER_RESERVE_GB|FIT_PARTS|SLOT_BYTES|PROMPT_WARM)', 'memory and the memory plan', 'no'),
  @('^(BATCH|NO_BATCH|ECOQOS|REPLAY|LOGITS_FULL)', 'command submission', 'no'),
  @('^(NO_KCACHE|KCACHE_GB|VCVARS|ZE_KPROPS)', 'the kernels'' build and cache', 'no'),  # (KCACHE_GB: the kernel cache on disk)
  @('^(DATA_DIR|MODEL_DIRS|JSON_PREFIX|TOOL_CONSTRAINT|TOOL_PREFIX|HF_RATE)', 'the server and its files', 'no')  # (HF_RATE: downloads)
)
# fates no rule gives, from the review of 502ad96 (a fresh reader against the code, 2026-12-01): name without ARC_ ->
# fate. A rerun keeps them; a name here that no program reads any more fails -Check (remove its line)
$hid = "stays hidden: test / log / profile"
$reg = "registry row"
$cat = "catalog + tuner"
$ret = "retire"
$useropt = "stays: a user option"
$diag = "stays: a documented diagnostic"
$overrides = @{
  # (the test tools' and the tests' own; logs)
  AUDIO_PREP = $hid; AUDIO_REPLY = $hid; AUDIO_WAV = $hid; VIS_LM_FORCE = $hid; VIS_EMB = $hid
  VIS_STATE = $hid; VIS_TEXT = $hid; VIS_CTX = $hid
  # (developer tools and diagnostics users are told about (docs/install.md's tools, docs/logging.md): kept as they are,
  #  not settings a user tunes and not dropped)
  AUDIO_EMB = $diag; VIS_LM = $diag; KLIST = $diag; PROF = $diag; WAIT_STATS = $diag
  PROMPT_WARM = $hid; TP_DEVSYNC_WRAP = $hid; GEMM_XW_LANES = $hid; GEMM_XW_TRY = $hid; GEMM_DEFS = $hid
  GDN_FUSE = $hid; INK_FUSE = $hid  # (golden's fusion-off rows)
  FN_KV16 = $hid; QSA_TOPK = $hid; XSPLIT_TP = $hid; XLIST_SYNC = $hid; LOGITS_FULL = $hid; QSA_ALWAYS = $hid
  XMX_TRY = $hid; X16_TRY = $hid; XMX_SPEED = $hid; TP_F16_LIMIT = $hid; GPU_FAULT_TEST = $hid
  XPREAD_QD = $hid; XSPLIT_VERIFY = $hid
  FIT_PARTS = $hid; SLOT_BYTES = $hid; MEDIA_PASSES = $hid
  REPLAY_PROBE = $hid; REPLAY_EV = $hid  # (replay's measuring switches, Phase 2 item 4, 2026-12-05)
  DIST_KEEP = "stays hidden: packaging"
  # (the failsafes, ZE_KPROPS the spill gate's source, docs/spills.md)
  SELF_CHECK = "stays: the failsafe"; H8_E2E = "stays: the failsafe"; PACK_CHECK = "stays: the failsafe"
  EXPERTS_CHECK = "stays: the failsafe"; XBUILD_VERIFY = "stays: the failsafe"; ZE_KPROPS = "stays: the failsafe"
  CHECK_ROUTES = "stays: the failsafe"  # (a debug check of the experts' routing and cache table, docs/gpu-failsafe.md)
  # (engine settings outside the GEMM layer)
  DFL_GAPMAX = $reg; ECOQOS = $reg; VIT_F32 = $reg; WH_Q2 = $reg; XPF_MIN = $reg; XWARM = $reg; DS_KV32 = $reg
  G4_KF16 = $reg; Q3_KF32 = $reg  # (memory: server_catalog.h's estimate key reads them)
  G4_ATT8 = $reg; G4_ONE = $reg; G4_Q2MM = $reg; Q3_Q2 = $reg  # (an accuracy mode; engine_sessions.h's estimate reads them)
  FN_AB32 = $reg; FN_HCBF16 = $reg; FN_RT32 = $reg; HC_F32 = $reg; HEAD_Q = $reg; HEAD_Q4 = $reg; ASR_Q2 = $reg
  VIT_Q2 = $reg; W8_MINS = $reg; INK_RESIDENT = $reg; NPU_DOWN = $reg; NPU_MIN = $reg; NPU_QKV = $reg; NPU_SHARE = $reg
  XCPU_THREADS = $reg; XDEEP_MIN = $reg; XSPLIT = $reg; XALL = $reg; ARG_CACHE = $reg; TP_OVERLAP = $reg
  W8_PARTIAL_GB = $reg; W8_RESIDENT = $reg; TIGHT_SMALL = $reg; HOST_CPU_THREADS = $reg; HOST_CPU_NATIVE = $reg; DS_LM = $reg
  # (aliases of a user flag)
  ZERO_NO_STREAM = "alias of a user option (--no-stream)"; COPY_DRAFT = "alias of a user option (--copy-draft)"
  # (form choices: catalog entries and a tuner setting)
  DS_ATTN_HPW = $cat; QSA_RT = $cat; FA_ROWS = $cat; FA_GQ = $cat; FA_KB = $cat; FA_SPLIT = $cat; WH_ARSG = $cat
  WH_FT = $cat; WH_RB = $cat; '140T_MIN' = $cat; GEMM_XW_GRF = $cat; X16_GRF = $cat; GEMM_XW_K128 = $cat
  GEMM_XW_SLM = $cat; GEMV_ROWS = $cat; GV_K4 = $cat; GV_SMALL = $cat; GV_SMALL_ANY = $cat; GV4 = $cat
  HOST_GEMV_MB = $cat; G4_RG_GU = $cat; G4_RTILE = $cat; MOE_ASCT = $cat; MOE_RG_MAX = $cat; MOE_RG_NY = $cat
  MOE_G = $cat; FA_FS = $cat; FA_GR = $cat; FA_HL = $cat; FA_QB = $cat; HC_UPQ = $cat; HCF_ROWS = $cat
  GPREP_GRF = "catalog GRF setting, the switch retired"
  # (retired with their old kernels or as aliases)
  ARDEFS = $ret; ARSG = $ret; VCG = $ret; VGDEFS = $ret; VWGY = $ret; CT = $ret; WH_GEMV = $ret; FA_GH = $ret
  DS_ATTN_GH = $ret; DS_ATTN1 = $ret; DS_IX1 = $ret; DS_MIX1 = $ret; CONV_GRF = $ret; RG_IMUL = $ret; NVFP4_FOLD = $ret
  NO_GU_FLT = $ret; NO_QKV_FLT = $ret; NO_QZ_FLT = $ret; NO_QZAB16 = $ret; QWEN_PS = $ret; FN_Q2 = $ret
  INK_F32SG = "retire (after the pilot)"; INK_STACK = "retire (after the pilot)"
  QSA_DENSE = "retire (an alias of ARC_QSA=0)"; TP_LM = "retire (an alias of ARC_TP_OVERLAP)"
  # (what users set: never hidden or retired)
  NPU = $useropt; LOG_DIR = $useropt; LOG_LEVEL = $useropt; DATA_DIR = $useropt; MODEL_DIRS = $useropt; HF_RATE = $useropt
  DRIVER_RESERVE_GB = $useropt; HOST_KEEP_GB = $useropt; XRAM_GB = $useropt; NO_BATCH = $useropt
  TOOL_CONSTRAINT = $useropt; TOOL_PREFIX = $useropt; VCVARS = $useropt; GPU_ORDER = $useropt
  TP_DEVSYNC = "stays: a user option (README.md advertises it)"
}
# (item 7's opt-in forms: each branch's own switches, decided with its check, bit for bit or KL against f32)
$item7 = "decide in item 7: an opt-in form, kept or deleted with its check"
foreach ($k in @("MOE_GU2", "MOE_GU_MC")) { $overrides[$k] = $item7 }  # (fix/moe-gateup-q-spill-r)
# (fix/moe-gateup-q-spill-r: ARC_MOE_GRF=256 reaches the down projection's prompt tiles too, not gate / up alone)
$overrides["MOE_GRF"] = "catalog + tuner (since 2026-12-01 also the down projection's prompt tiles, TM 8 / 16)"
foreach ($k in @("INK_DOWN_TILE")) { $overrides[$k] = $item7 }  # (fix/igpu-moe-down-tile-r)
foreach ($k in @("INK_MOE_GEMM", "INK_MOE_GEMM_MIN")) { $overrides[$k] = $item7 }  # (fix/ink-moe-gemm-r)
foreach ($k in @("INK_ATTN_DEC", "INK_ATTN_DEC_CK", "INK_ATTN_DEC_PP")) { $overrides[$k] = $item7 }  # (fix/ink-attn-dec-r)
foreach ($k in @("INK_ATTN_DEC_KB", "INK_ATTN_DEC_SG")) { $overrides[$k] = $item7 }  # (fix/ink-kv-heads, fix/ink-attn-sg32)
foreach ($k in @("INK_CHUNK_AUTO")) { $overrides[$k] = $item7 }  # (fix/ink-igpu-bigchunk)
# (the tests' own switches: a fallback's or a fill's out-of-memory forced, fix/xmx-check-q8, fix/xcache-fill-oom)
foreach ($k in @("XMX_Q8_TEST", "XFILL_OOM_TEST", "REPLAY_FORCE", "REPLAY_WHY")) { $overrides[$k] = $hid }
$overrides["INK_ATTN_OWN"] = $hid  # (fix/ink-buf-alias: the attention rows in buffers of their own again, an A/B)
# (Phase 1's gate: the model files' products through the shared layer, bit for bit either way; deleted at Phase 4)
$overrides["GEMM_SHARED"] = "retire at Phase 4 (the shared layer's gate, design 6.0a point 2)"
foreach ($k in @("INK_ATTN_PP", "INK_ATTN_PP_TT")) { $overrides[$k] = $item7 }  # (fix/ink-attn-pp-r)
foreach ($k in @("INK_ATTN_PP", "INK_ATTN_PP_TT")) { $overrides[$k] = $item7 }  # (fix/ink-attn-pp-r)
foreach ($k in @("INK_ATTN_PS", "INK_ATTN_QB", "INK_ATTN_QB_QPS", "INK_ATTN_QB_ROWS")) { $overrides[$k] = $item7 }  # (fix/ink-attn-split-r)
foreach ($k in @("INK_CTRL_TILE")) { $overrides[$k] = $item7 }  # (fix/ink-ctrl-gemm-r)
# (design-step-waits step 1: ARC_XCPU's rows by the copy kernel, opt-in until a B60 / B70's hashes; the Researcher)
$overrides["XCPU_KCOPY"] = "decide after the owners' check: the default once a B60 / B70 hashes it equal to =0"
# (issue #133: the RAM tier as the GPU cache's complement, the default since 2026-12-04; =0 the old tier)
$overrides["XTIER_COMP"] = "the default since 2026-12-04 (three owners: the SSD's reads 815 -> 215, 62.3 -> 20.7, 196.5 -> 132.3 GB); =0 the old tier"
$rows = New-Object System.Collections.ArrayList
$none = 0
$guard = @()  # (a switch users set whose fate would drop it)
$stale = @($overrides.Keys | Where-Object { $names -notcontains "ARC_$_" } | Sort-Object)
foreach ($n in ($names | Sort-Object)) {
  $s = $n.Substring(4)
  $hit = $null
  foreach ($r in $rules) { if ($s -match $r[0]) { $hit = $r; break } }
  $kind = $(if ($hit) { $hit[1] } else { "**none**" })
  $steers = $(if ($hit) { $hit[2] } else { "-" })
  if (-not $hit) { $none++ }
  $lists = @()
  if ($user.ContainsKey($n)) { $lists += "user" }
  if ($best.ContainsKey($n)) { $lists += "best" }
  if ($sweep.ContainsKey($n)) { $lists += "sweep" }
  if ($kindL.ContainsKey($n)) { $lists += "kind" }
  if ($userdoc.ContainsKey($n)) { $lists += "userdoc" }
  if ($testL.ContainsKey($n)) { $lists += "test" }
  if (-not $lists.Count -and $docs.ContainsKey($n)) { $lists += "docs" }
  $ls = $(if ($lists.Count) { $lists -join "," } else { "none" })
  $fate = $(
    if ($overrides.ContainsKey($s)) { $overrides[$s] }
    elseif ($kind -eq "the failsafe") { "stays: the failsafe" }
    elseif ($kind -eq "tests" -or $kind -like "logs*") { $hid }
    elseif ($user.ContainsKey($n)) { $useropt }
    elseif ($steers -eq "yes" -and ($sweep.ContainsKey($n) -or $kindL.ContainsKey($n) -or $best.ContainsKey($n))) { $cat }
    elseif ($steers -eq "yes" -and $ls -ne "none") { "decide in Phase 1" }
    elseif ($ls -eq "test") { $hid }  # (named only by the tests' and benches' own runs)
    elseif ($ls -ne "none") { $reg }
    else { "decide: named nowhere" })
  # (the guard: a switch in options.tsv, best-setups or a page users read is never dropped)
  if (($user.ContainsKey($n) -or $best.ContainsKey($n) -or $userdoc.ContainsKey($n)) -and $fate -match '^(stays hidden|retire)') { $guard += "$n ($fate)" }
  [void]$rows.Add("$n`t$kind`t$steers`t$ls`t$fate")
}
$text = "# scripts/switches.tsv: every ARC_* switch with its kind and fate (written by scripts\gen-switch-registry.ps1; do not`n" +
        "# edit, run it again; its header says what each column means). The registry's first step (design 6.0a point 2).`n" +
        "switch`tkind`tsteers`tlists`tfate`n" + (($rows | ForEach-Object { $_ }) -join "`n") + "`n"
foreach ($g in $guard) { Write-Host "gen-switch-registry: users set ${g}: give it a kept fate (an override)" }
foreach ($x in $stale) { Write-Host "gen-switch-registry: override ARC_$x names a switch no program reads: remove it" }
if ($Check) {
  $cur = $(if (Test-Path $Out) { [IO.File]::ReadAllText((Resolve-Path $Out).Path) } else { "" })
  if ($none) { Write-Host "gen-switch-registry: $none switch(es) with no kind: add a rule" }
  if ($cur -ne $text) { Write-Host "gen-switch-registry: $Out is not current: run scripts\gen-switch-registry.ps1"; exit 1 }
  if ($none -or $guard.Count -or $stale.Count) { exit 1 }
  Write-Host "gen-switch-registry: $Out is current ($($rows.Count) switches)"
  exit 0
}
[IO.File]::WriteAllText((Join-Path $root $Out), $text, $utf8)
$fates = $rows | ForEach-Object { ($_ -split "`t")[4] } | Group-Object | Sort-Object Count -Descending | ForEach-Object { "$($_.Count) $($_.Name)" }
Write-Host "gen-switch-registry: $($rows.Count) switches, $none with no kind; $($fates -join '; ')"
