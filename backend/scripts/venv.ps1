Param(
    [string]$Python = "python",
    [string]$VenvDir = ".venv"
)

Write-Host "Creating venv in $VenvDir"
& $Python -m venv $VenvDir
Write-Host "To activate: `"$VenvDir\Scripts\Activate.ps1`""

