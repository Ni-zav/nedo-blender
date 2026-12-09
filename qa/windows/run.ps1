param(
    [Parameter(Mandatory = $true)][string]$Mode,
    [Parameter(Mandatory = $true)][string]$Phase
)
$ErrorActionPreference = 'Stop'
$blender = Join-Path $env:RUNNER_TEMP 'blender-5.3.0-windows-x64\blender.exe'
$description = Get-CimInstance -ClassName Win32_OperatingSystem
$env:NEDO_QA_OS = "$($description.Caption) $($description.Version) build $($description.BuildNumber)"
$env:NEDO_QA_CPU = (Get-CimInstance -ClassName Win32_Processor).Name
$env:NEDO_QA_OUT = Join-Path $PWD "qa-output\$Mode-$Phase"
New-Item -ItemType Directory $env:NEDO_QA_OUT -Force | Out-Null
$script = 'qa/windows/stress.py'
switch -Regex ($Phase) {
    '^fast$' {
        $env:NEDO_QA_CASES = 'fast-collider'
        $env:NEDO_QA_SYNC_BAKE = '1'
        $env:NEDO_QA_STEP_ONCE = '1'
    }
    '^(quads|triangles)-(auto|numpy)-(pc|sk)$' {
        $env:NEDO_QA_CASES = $Matches[1]
        $env:NEDO_QA_BACKENDS = $Matches[2].ToUpper()
        $env:NEDO_QA_BAKE_MODES = if ($Matches[3] -eq 'pc') { 'POINT_CACHE' } else { 'SHAPE_KEYS' }
        $env:NEDO_QA_SYNC_BAKE = '1'
        if ($Matches[3] -eq 'sk') { $env:NEDO_QA_STEP_ONCE = '1' }
    }
    '^smoke-(auto|numpy)$' {
        $env:NEDO_QA_CASES = 'hard-pin,animated-attach,dense'
        $env:NEDO_QA_BACKENDS = $Matches[1].ToUpper()
    }
    '^retests$' { $env:NEDO_QA_CASES = '03-tears,04-plane,04-cube' }
    '^stress$' { $env:NEDO_QA_CASES = 'hard-pin,animated-attach,fast-collider,dense,layered' }
    '^layered-bake-parity$' { $script = 'qa/windows/layered_bake_parity.py' }
    '^layered-modal$' {
        $env:NEDO_QA_CASES = 'layered'
        $env:NEDO_QA_BACKENDS = 'NUMPY'
    }
    '^pin-lifecycle$' {
        $env:NEDO_QA_PIN_LIFECYCLE = '1'
        $script = 'qa/windows/viewport_edges.py'
    }
    '^viewport-edges$' { $script = 'qa/windows/viewport_edges.py' }
    '^edges$' { $script = 'qa/windows/workflow_edges.py' }
    default { throw "Unknown phase $Phase" }
}
$log = Join-Path $env:NEDO_QA_OUT "$Mode.log"
$stderr = Join-Path $env:NEDO_QA_OUT "$Mode-stderr.log"
$blenderDir = Split-Path $blender
if (Test-Path (Join-Path $blenderDir "libgallium_wgl.dll")) {
    $env:GALLIUM_DRIVER = "llvmpipe"
    $env:NEDO_QA_VIEWPORT_RENDERER = "Mesa llvmpipe"
}
if ($Mode -eq 'background') {
    & $blender --background --factory-startup --python-exit-code 2 --python $script 2>&1 | Tee-Object $log
    if ($LASTEXITCODE -ne 0) { throw "Blender exited $LASTEXITCODE" }
    exit
}

function Start-Viewport {
    $launch = Start-Process -FilePath $blender -ArgumentList "--factory-startup -noaudio --window-geometry 20 20 720 420 --python-exit-code 2 --python $script" -PassThru -RedirectStandardOutput $log -RedirectStandardError $stderr
    $started = Join-Path $env:NEDO_QA_OUT 'viewport.started'
    for ($n = 0; $n -lt 40; $n++) {
        if ($launch.HasExited -or (Test-Path $started)) { break }
        Start-Sleep -Seconds 1
    }
    if (-not (Test-Path $started)) {
        if (-not $launch.HasExited) { $launch.Kill(); $launch.WaitForExit() }
        if (Test-Path $log) { Get-Content $log | Write-Host }
        if (Test-Path $stderr) { Get-Content $stderr | Write-Host }
        return $null
    }
    return $launch
}

$process = Start-Viewport
if (-not $process) {
    # The hosted VM may provide only Microsoft's OpenGL 1.1 implementation.
    # Use pinned Mesa llvmpipe DLLs only beside this disposable Blender binary.
    $mesa = Join-Path $env:RUNNER_TEMP 'mesa.7z'
    $mesaDir = Join-Path $env:RUNNER_TEMP 'mesa'
    curl.exe --fail --location --retry 3 --silent --show-error -o $mesa https://github.com/pal1000/mesa-dist-win/releases/download/26.3.1/mesa3d-26.3.1-release-msvc.7z
    if ($LASTEXITCODE -ne 0) { throw 'Mesa download failed' }
    if ((Get-FileHash $mesa -Algorithm SHA256).Hash -ne '64e84cf13d67dd354640bf443ed0445e6a83afd06a5729f0750b3744d633b3f1') { throw 'Unexpected Mesa SHA256' }
    & 7z x $mesa "-o$mesaDir" -y | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Mesa extraction failed' }
    $gl = Get-ChildItem $mesaDir -Filter opengl32.dll -Recurse | Where-Object { $_.FullName -match 'x64' } | Select-Object -First 1
    if (-not $gl) { throw 'Mesa OpenGL x64 DLL unavailable' }
    Copy-Item (Join-Path $gl.DirectoryName '*.dll') (Split-Path $blender) -Force
    $env:GALLIUM_DRIVER = 'llvmpipe'
    $env:NEDO_QA_VIEWPORT_RENDERER = 'Mesa llvmpipe'
    $process = Start-Viewport
    if (-not $process) { throw 'Blender viewport could not start with the system OpenGL driver or Mesa' }
}
if (-not $process.WaitForExit(1500000)) {
    $process.Kill()
    $process.WaitForExit()
    throw 'Blender viewport timed out'
}
Get-Content $log -Tail 30
Get-Content $stderr -Tail 30
if (-not (Test-Path (Join-Path $env:NEDO_QA_OUT 'viewport.done'))) {
    throw "Blender viewport did not complete (exit: $($process.ExitCode))"
}
