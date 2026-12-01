param(
    [Parameter(Mandatory=$true)][string]$Editor,
    [Parameter(Mandatory=$true)][string]$Project,
    [Parameter(Mandatory=$true)][string]$Episodes,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Map='/Game/ThirdPerson/Lvl_ThirdPerson',
    [int]$Frames=4800,
    [int]$Seed=1,
    [string]$Appearance='default',
    [int]$AppearanceSeed=1,
    [double]$Exposure=0.0
)
$ErrorActionPreference='Stop'
foreach ($item in @($Editor,$Project,$Episodes)) {
    if (-not (Test-Path $item)) { throw "Input not found: $item" }
}
if ($Frames -lt 1) { throw 'Frames must be positive' }
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$Output=(Resolve-Path $Output).Path
$Episodes=(Resolve-Path $Episodes).Path
$argsList=@($Project,$Map,'-game','-windowed','-ForceRes','-NoLiveCoding','-NoSound',
    '-unattended','-nosplash','-NoTextureStreaming','-ParkourCapture',
    "-ParkourEpisodes=$($Episodes.Replace('\','/'))",
    "-DatasetOutput=$($Output.Replace('\','/'))",'-DatasetWidth=1280','-DatasetHeight=704',
    "-DatasetFrames=$Frames",'-DatasetWarmup=96','-DatasetWarmupWallSeconds=20',
    '-DatasetSimHz=48','-DatasetStride=3',"-DatasetSeed=$Seed",'-DatasetJpegQuality=85',
    '-DatasetWhiteboxJpegQuality=95','-ResX=1280','-ResY=704',
    "-DatasetAppearance=$Appearance","-DatasetAppearanceSeed=$AppearanceSeed",
    "-DatasetExposureAdd=$Exposure",'-ExecCmds=r.CustomDepth 3,r.MotionBlurQuality 0,r.AntiAliasingMethod 0')
& $Editor @argsList
if ($LASTEXITCODE -ne 0) { throw "Unreal capture exited with code $LASTEXITCODE" }
$result=Join-Path $Output 'capture_result.json'
if (-not (Test-Path $result)) { throw 'Capture produced no result manifest' }
$report=Get-Content $result -Raw | ConvertFrom-Json
if (-not $report.ok) { throw 'Capture reported failure; inspect Unreal log' }
Write-Output "Capture complete: $Output"
