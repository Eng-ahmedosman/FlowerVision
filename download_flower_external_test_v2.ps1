# FlowerVision - External inference images (Unsplash)
# Place this script in the FlowerVision project root and run it from PowerShell.
# The downloaded files stay outside data/raw and are for inference/demo only.

$ErrorActionPreference = "Stop"

$outDir = Join-Path $PSScriptRoot "external_test_images"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$images = @(
    @{
        Name = "daisy_external.jpg"
        Url  = "https://images.unsplash.com/photo-1564866979596-b04d38c149c1?fm=jpg&w=1600&q=85"
        Source = "https://unsplash.com/photos/daisy-flower-AIPhq1H-Qus"
        Author = "Annie Spratt"
    },
    @{
        Name = "dandelion_external.jpg"
        Url  = "https://images.unsplash.com/photo-1683279727926-965a92598a4f?fm=jpg&w=1600&q=85"
        Source = "https://unsplash.com/photos/a-close-up-view-of-a-dandelion-flower-W65gCZ8HTp0"
        Author = "Riot Bureau"
    },
    @{
        Name = "rose_external.jpg"
        Url  = "https://images.unsplash.com/photo-1513915479708-3e3f7f7c4637?fm=jpg&w=1600&q=85"
        Source = "https://unsplash.com/photos/close-up-photography-of-rose-flower-Cu6C65Ija9k"
        Author = "v2osk"
    },
    @{
        Name = "sunflower_external.jpg"
        Url  = "https://images.unsplash.com/photo-1540039734322-628bcfc131d7?fm=jpg&w=1600&q=85"
        Source = "https://unsplash.com/photos/sunflower-in-bloom-e5ScpXkhQO0"
        Author = "Matthias Oberholzer"
    },
    @{
        Name = "tulip_external.jpg"
        Url  = "https://images.unsplash.com/photo-1465644714440-4c572259ce2d?fm=jpg&w=1600&q=85"
        Source = "https://unsplash.com/photos/close-up-photography-of-purple-tulip-flowers-xpVWMuxqJVQ"
        Author = "Sylwia Forysińska"
    }
)

Write-Host ""
Write-Host "FlowerVision | External image download (Unsplash)" -ForegroundColor Cyan
Write-Host "Destination: $outDir"
Write-Host ""

foreach ($image in $images) {
    $destination = Join-Path $outDir $image.Name
    if (Test-Path $destination) {
        Remove-Item $destination -Force
    }

    Write-Host "Downloading $($image.Name) ..."
    & curl.exe --location --fail --silent --show-error `
        --retry 2 --retry-delay 2 `
        --user-agent "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36" `
        --output $destination $image.Url

    if ($LASTEXITCODE -ne 0 -or !(Test-Path $destination)) {
        throw "Download failed for $($image.Name). Check your internet connection and rerun the script."
    }

    $file = Get-Item $destination
    if ($file.Length -lt 10000) {
        Remove-Item $destination -Force
        throw "Downloaded file is unexpectedly small for $($image.Name)."
    }

    $stream = [System.IO.File]::OpenRead($destination)
    try {
        $header = New-Object byte[] 3
        [void]$stream.Read($header, 0, 3)
    }
    finally {
        $stream.Dispose()
    }

    if ($header[0] -ne 255 -or $header[1] -ne 216 -or $header[2] -ne 255) {
        Remove-Item $destination -Force
        throw "The server did not return a JPEG image for $($image.Name)."
    }

    Write-Host "  OK - $([math]::Round($file.Length / 1KB, 1)) KB" -ForegroundColor Green
    Start-Sleep -Milliseconds 800
}

$sourceLines = @(
    "FlowerVision - External Inference Test Images"
    "============================================="
    ""
    "These five photographs are hosted on Unsplash and are licensed under the Unsplash License."
    "They are intended only for external inference/demo testing."
    "They are not part of the original flower_photos dataset."
    ""
)

foreach ($image in $images) {
    $sourceLines += "$($image.Name) - expected class from image page: $($image.Name -replace '_external.jpg','')"
    $sourceLines += "Photographer: $($image.Author)"
    $sourceLines += "Source: $($image.Source)"
    $sourceLines += "License: Unsplash License"
    $sourceLines += ""
}

$sourceLines += @(
    "Important:"
    "- Do not copy these images into data/raw/flower_photos."
    "- Do not retrain the model using these images."
    "- Use them only through the FlowerVision application."
)

Set-Content -Path (Join-Path $outDir "SOURCES.txt") -Value $sourceLines -Encoding UTF8

Write-Host ""
Write-Host "SUCCESS: Five external images downloaded and verified as JPEG files." -ForegroundColor Green
Write-Host "Open the folder with: explorer `"$outDir`""
Write-Host ""
