[CmdletBinding()]
param([switch]$Preview, [switch]$Public)

$ErrorActionPreference = 'Stop'
$repo = 'Neuradock/eeg101-neuradock-sleep-tutorial'
$description = 'Four sleep EEG lessons using paired two-channel NeuraDock and PSG recordings, including an interactive overnight comparison.'
$coursePaths = @(
    '.gitattributes', '.gitignore', '.vscode', 'LICENSE', 'README.md', 'requirements.txt',
    'Open-Course.cmd', 'Publish-to-GitHub.cmd', 'Publish-to-GitHub.ps1',
    'docs/assets/night5-course-banner.png',
    'docs/assets/preview-01-signals.png', 'docs/assets/preview-02-staging.png',
    'docs/assets/preview-03-microstructure.png', 'docs/assets/preview-04-comparison.png',
    'docs/assets/sleep-course-roadmap.png',
    'docs/assets/night5-video-poster.jpg',
    'lesson01_reading_sleep_eeg', 'lesson02_sleep_staging', 'lesson03_sleep_microstructure',
    'lesson04_epoch_comparison'
)
$requiredFiles = @(
    'lesson01_reading_sleep_eeg/Lesson01_Reading_Sleep_EEG.ipynb',
    'lesson01_reading_sleep_eeg/data/lesson01_samples.npz',
    'lesson02_sleep_staging/Lesson02_Sleep_Staging.ipynb',
    'lesson02_sleep_staging/data/night05_input.npz',
    'lesson02_sleep_staging/data/night05_gain5_recovered.npz',
    'lesson02_sleep_staging/data/guided_case_psg.npz',
    'lesson03_sleep_microstructure/notebooks/NeuraDock_Brain_Aging_Cognitive_Health.ipynb',
    'lesson03_sleep_microstructure/data/aligned_night05.npz',
    'lesson04_epoch_comparison/README.md',
    'lesson04_epoch_comparison/Night5_Epoch_Comparison.html',
    'lesson04_epoch_comparison/Open-Comparison.cmd'
)

function Invoke-CheckedCommand {
    param([string]$Program, [string[]]$Arguments)

    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE. See the message above."
    }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($path in $coursePaths + $requiredFiles) {
        if (-not (Test-Path -LiteralPath $path)) { throw "Missing course file or folder: $path" }
    }
    $visibility = if ($Public) { 'public' } else { 'private' }
    if ($Preview) {
        Write-Output "Repository: $repo"
        Write-Output "Visibility if created: $visibility"
        Write-Output 'Git path list (subject to .gitignore):'
        Write-Output $coursePaths
        return
    }

    Get-Command git, gh -ErrorAction Stop | Out-Null
    & gh auth status --hostname github.com *> $null
    if ($LASTEXITCODE -ne 0) {
        throw 'Sign in first with gh auth login --hostname github.com --git-protocol https.'
    }
    $account = Invoke-CheckedCommand 'gh' @('api', '--hostname', 'github.com', 'user', '--jq', '.login')

    if (-not (Test-Path -LiteralPath '.git')) {
        Invoke-CheckedCommand 'git' @('init', '--initial-branch=main')
    }
    $branch = Invoke-CheckedCommand 'git' @('branch', '--show-current')
    if ($branch -ne 'main') { throw 'Switch to the main branch before publishing.' }

    $remotes = Invoke-CheckedCommand 'git' @('remote')
    $hasOrigin = $remotes -contains 'origin'
    if ($hasOrigin) {
        $pushUrls = @(Invoke-CheckedCommand 'git' @('remote', 'get-url', '--push', '--all', 'origin'))
        $expectedUrls = @("https://github.com/$repo", "https://github.com/$repo.git", "git@github.com:$repo.git")
        if ($pushUrls.Count -ne 1 -or $pushUrls[0] -notin $expectedUrls) {
            throw "Origin must have one push destination at github.com/$repo."
        }

        $actualVisibility = Invoke-CheckedCommand 'gh' @('repo', 'view', $repo, '--json', 'visibility', '--jq', '.visibility')
        if ($Public -and $actualVisibility -ne 'public') {
            throw "GitHub reports $actualVisibility visibility for this repository. Change visibility in GitHub settings first."
        }
        Write-Output "Existing repository visibility: $actualVisibility"
    }

    Invoke-CheckedCommand 'git' (@('add', '-A', '--') + $coursePaths)
    & git diff --cached --quiet -- @coursePaths
    if ($LASTEXITCODE -eq 1) {
        $identity = @()
        $configuredName = & git config --get user.name
        $configuredEmail = & git config --get user.email
        if ([string]::IsNullOrWhiteSpace($configuredName) -or [string]::IsNullOrWhiteSpace($configuredEmail)) {
            $id = Invoke-CheckedCommand 'gh' @('api', '--hostname', 'github.com', 'user', '--jq', '.id')
            $identity = @('-c', "user.name=$account", '-c', "user.email=$id+$account@users.noreply.github.com")
        }
        Invoke-CheckedCommand 'git' ($identity + @('commit', '--only', '-m', 'Update EEG 101 Sleep course', '--') + $coursePaths)
    } elseif ($LASTEXITCODE -ne 0) {
        throw 'Git could not check the staged course files.'
    }

    if ($hasOrigin) {
        Invoke-CheckedCommand 'git' @('push', '-u', 'origin', 'HEAD:main')
    } else {
        Invoke-CheckedCommand 'gh' @('repo', 'create', $repo, "--$visibility", '--description', $description, '--source', '.', '--remote', 'origin', '--push')
    }
    Write-Output "Course repository: https://github.com/$repo"
} catch {
    Write-Error -ErrorAction Continue $_
    exit 1
} finally {
    Pop-Location
}
