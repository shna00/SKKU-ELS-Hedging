# Windows installer for the standalone Python 3.11 transfer environment.
# See docs/INSTALL.md. This script never updates an existing venv or conda env.
[CmdletBinding()]
param(
    [ValidateSet('venv', 'conda')]
    [string]$Environment = 'venv',
    [string]$Python = '',
    [string]$VenvPath = '.venv',
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')]
    [string]$CondaName = 'skku-els311',
    [switch]$TestedWindowsLock
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Invoke-ELSStep {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE ($Program). See docs/INSTALL.md."
    }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Environment -eq 'conda') {
        if ($Python -or $VenvPath -ne '.venv' -or $TestedWindowsLock) {
            throw 'Use -Python, -VenvPath and -TestedWindowsLock with -Environment venv.'
        }
        $Conda = 'conda'
        if ($env:CONDA_EXE) { $Conda = $env:CONDA_EXE }
        $Envs = & $Conda env list --json
        if ($LASTEXITCODE -ne 0) { throw 'Could not inspect conda environments.' }
        $Known = ($Envs | Out-String | ConvertFrom-Json).envs
        foreach ($Path in $Known) {
            if ((Split-Path -Path $Path -Leaf) -eq $CondaName) {
                throw "Existing environment $CondaName. Choose another -CondaName."
            }
        }
        if ($CondaName -eq 'base') { throw 'Choose a non-base conda environment.' }
        Invoke-ELSStep $Conda @('env', 'create', '--name', $CondaName, '--file', 'environment.yml')
        Invoke-ELSStep $Conda @('run', '--name', $CondaName, 'python', '-m', 'pip', 'check')
        Invoke-ELSStep $Conda @('run', '--name', $CondaName, 'python', '-B', 'scripts/check_env.py')
        Write-Host "Verified. Start with: conda activate $CondaName"
    }
    else {
        if (Test-Path -LiteralPath $VenvPath) {
            throw 'The venv path already exists. Choose a new -VenvPath to keep it intact.'
        }
        $Check = 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32 else 1)'
        if ($Python) {
            Invoke-ELSStep $Python @('-c', $Check)
            Invoke-ELSStep $Python @('-m', 'venv', $VenvPath)
        }
        else {
            Invoke-ELSStep 'py' @('-3.11', '-c', $Check)
            Invoke-ELSStep 'py' @('-3.11', '-m', 'venv', $VenvPath)
        }
        $VenvPython = Join-Path (Resolve-Path -LiteralPath $VenvPath).Path 'Scripts\python.exe'
        # Install the exact PyTorch build first. A plain torch==2.9.1 is not a CUDA build pin.
        $TorchArgs = @('-m', 'pip', 'install', 'torch==2.9.1+cu128', '--index-url',
                       'https://download.pytorch.org/whl/cu128')
        if ($TestedWindowsLock) {
            $TorchArgs += @('--no-deps')
            $List = 'requirements-tested.txt'
        }
        else {
            $List = 'requirements.txt'
        }
        Invoke-ELSStep $VenvPython $TorchArgs
        Invoke-ELSStep $VenvPython @('-m', 'pip', 'install', '-r', $List)
        Invoke-ELSStep $VenvPython @('-m', 'pip', 'check')
        $Verify = @('-B', 'scripts/check_env.py')
        if ($TestedWindowsLock) { $Verify += @('--require-lock') }
        Invoke-ELSStep $VenvPython $Verify
        Write-Host "Verified. Python: $VenvPython"
    }
}
finally {
    Pop-Location
}
