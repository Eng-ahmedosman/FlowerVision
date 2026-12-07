# FlowerVision - Download 45 additional external test images
# Run this file from the FlowerVision_VSCode project root.
# It adds images to the existing class folders without overwriting anything.
# Target: 10 images per class total (including the 5 images already present).

$ErrorActionPreference = "Stop"

$projectRoot = (Get-Location).Path
$externalRoot = Join-Path $projectRoot "external_test_images"

if (-not (Test-Path $externalRoot)) {
    New-Item -ItemType Directory -Path $externalRoot -Force | Out-Null
}

$photoIds = [ordered]@{
    daisy = @(
        "AIPhq1H-Qus",
        "lpRliZABdBc",
        "nkkwGWL8j50",
        "ahZb4KQf27Y",
        "GaM3jbhaNOQ",
        "abcMgXv6bc8",
        "P8SwfhaMuxQ",
        "4fNwsGj56Xc",
        "hmgcNiuyBBs"
    )
    dandelion = @(
        "SGKQh9wNgAk",
        "YNM4KStg78I",
        "T_8JvwUkbIM",
        "a7e71c0jSgQ",
        "HMwab4dLXcg",
        "uKVs2ovR0KY",
        "Kovuf0yU8NU",
        "NTeC878RUlw",
        "XxvXRmsH860"
    )
    roses = @(
        "90srujjpqP4",
        "oEWdQsbRVZk",
        "eWrJQFRhP88",
        "dZ3YRMco4XU",
        "Gk9k7haUz-4",
        "gcWd0ts4RCo",
        "UMH92TvHEz0",
        "7uSsVEbzKmY",
        "wSMHoEt_wy4"
    )
    sunflowers = @(
        "N3JUrtX1hys",
        "cVVO9DflkRM",
        "bVzrogufRw4",
        "Be8imqQX5Ms",
        "s8Nmm-wVRT4",
        "pF_2lrjWiJE",
        "ePmc3fk6WdE",
        "eYLAzx1oBAU",
        "daL95-QbJas"
    )
    tulips = @(
        "fY1ECB1RCd0",
        "oy7NjnG-CK4",
        "Ugu-dpcmaHQ",
        "l37N7a1lL6w",
        "--uovhtvxHfs",
        "RQPNkIkFMDM",
        "QIIIv5P9a0c",
        "YXPIVqyQcp0",
        "GnoJfVLiCVc"
    )
}

$folderMap = @{
    daisy = "daisy"
    dandelion = "dandelion"
    roses = "roses"
    sunflowers = "sunflowers"
    tulips = "tulips"
}

$userAgent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
$totalDownloaded = 0
$totalFailed = 0

Write-Host ""
Write-Host "FlowerVision | External Test Image Pack" -ForegroundColor Cyan
Write-Host "Project root: $projectRoot"
Write-Host "Destination:  $externalRoot"
Write-Host "Goal: 10 images per class, counting the images already there."
Write-Host ""

foreach ($className in $photoIds.Keys) {
    $classFolder = Join-Path $externalRoot $folderMap[$className]
    New-Item -ItemType Directory -Path $classFolder -Force | Out-Null

    $existingImages = @(
        Get-ChildItem -LiteralPath $classFolder -File |
        Where-Object { $_.Extension -match '^\.(jpg|jpeg|png)$' }
    )

    $currentCount = $existingImages.Count
    Write-Host "[$className] Existing images: $currentCount"

    if ($currentCount -ge 10) {
        Write-Host "  Already has 10 or more images. Skipping." -ForegroundColor Yellow
        continue
    }

    $nextNumber = 2
    while (Test-Path (Join-Path $classFolder ("{0}_external_{1:D2}.jpg" -f $className, $nextNumber))) {
        $nextNumber++
    }

    foreach ($photoId in $photoIds[$className]) {
        $nowCount = @(
            Get-ChildItem -LiteralPath $classFolder -File |
            Where-Object { $_.Extension -match '^\.(jpg|jpeg|png)$' }
        ).Count

        if ($nowCount -ge 10) { break }

        $fileName = "{0}_external_{1:D2}.jpg" -f $className, $nextNumber
        $destination = Join-Path $classFolder $fileName
        $tempPath = "$destination.part"

        if (Test-Path $destination) {
            $nextNumber++
            continue
        }

        $downloadUrl = "https://unsplash.com/photos/$photoId/download?force=true"
        Write-Host "  Downloading $fileName ..."

        try {
            if (Test-Path $tempPath) { Remove-Item $tempPath -Force }

            & curl.exe --location --fail --silent --show-error `
                --retry 3 --retry-delay 2 --max-time 90 `
                --user-agent $userAgent `
                --referer "https://unsplash.com/" `
                --output $tempPath $downloadUrl

            if ($LASTEXITCODE -ne 0 -or -not (Test-Path $tempPath)) {
                throw "Download request failed (curl exit code $LASTEXITCODE)."
            }

            $bytes = [System.IO.File]::ReadAllBytes($tempPath)
            if ($bytes.Length -lt 10000) {
                throw "Downloaded file is too small to be a usable photo."
            }

            # Unsplash download endpoints should return JPEG files.
            if ($bytes[0] -ne 255 -or $bytes[1] -ne 216) {
                throw "The response is not a JPEG image (possibly a rate-limit or error page)."
            }

            Move-Item -LiteralPath $tempPath -Destination $destination -Force
            $totalDownloaded++
            $nextNumber++
            Write-Host "    OK ($([math]::Round($bytes.Length / 1KB)) KB)" -ForegroundColor Green
        }
        catch {
            $totalFailed++
            if (Test-Path $tempPath) { Remove-Item $tempPath -Force }
            Write-Host "    FAILED: $($_.Exception.Message)" -ForegroundColor Red
            Start-Sleep -Seconds 3
        }

        Start-Sleep -Milliseconds 1800
    }
}

# Save the source register in the external test folder.
$sourceLines = @(
    "FlowerVision - External Test Image Sources",
    "Images are downloaded from Unsplash photo pages. Each page is listed below.",
    "Use these images only for the held-out external evaluation; do not add them to training.",
    ""
)

foreach ($className in $photoIds.Keys) {
    $sourceLines += "[$className]"
    foreach ($photoId in $photoIds[$className]) {
        $sourceLines += "https://unsplash.com/photos/$photoId"
    }
    $sourceLines += ""
}

$sourcePath = Join-Path $externalRoot "SOURCES_45_ADDITIONAL.txt"
$sourceLines | Set-Content -LiteralPath $sourcePath -Encoding UTF8

Write-Host ""
Write-Host "DOWNLOAD SUMMARY" -ForegroundColor Cyan
Write-Host "New images downloaded: $totalDownloaded"
Write-Host "Failed downloads:      $totalFailed"

foreach ($className in $photoIds.Keys) {
    $classFolder = Join-Path $externalRoot $folderMap[$className]
    $count = @(
        Get-ChildItem -LiteralPath $classFolder -File |
        Where-Object { $_.Extension -match '^\.(jpg|jpeg|png)$' }
    ).Count
    Write-Host ("{0,-12} {1}/10 images" -f $className, $count)
}

Write-Host ""
if ($totalFailed -gt 0) {
    Write-Host "Some downloads failed. Run this same script again; existing files will not be overwritten." -ForegroundColor Yellow
}
else {
    Write-Host "Download pass completed." -ForegroundColor Green
}
Write-Host "Sources saved to: $sourcePath"
Write-Host ""
