# FlowerVision - External inference image downloader
# Keep this file in the FlowerVision project root.
# Downloads five Unsplash images for inference only.
# Does NOT add images to the training dataset.

$ErrorActionPreference = "Stop"

$outDir = Join-Path $PSScriptRoot "external_test_images"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$images = @(
    @{
        Name = "daisy_external.jpg"
        Url = "https://images.unsplash.com/photo-1564866979596-b04d38c149c1?auto=format&fit=crop&fm=jpg&q=85&w=1600"
        Photographer = "Annie Spratt"
        Source = "https://unsplash.com/photos/daisy-flower-AIPhq1H-Qus"
        Expected = "Daisy"
    },
    @{
        Name = "dandelion_external.jpg"
        Url = "https://images.unsplash.com/photo-1562017060-6909e12852d2?auto=format&fit=crop&fm=jpg&q=85&w=1600"
        Photographer = "Irina Iriser"
        Source = "https://unsplash.com/photos/dandelion-flower--_R05-B6u0g"
        Expected = "Dandelion"
    },
    @{
        Name = "rose_external.jpg"
        Url = "https://images.unsplash.com/photo-1513915479708-3e3f7f7c4637?auto=format&fit=crop&fm=jpg&q=85&w=1600"
        Photographer = "v2osk"
        Source = "https://unsplash.com/photos/close-up-photography-of-rose-flower-Cu6C65Ija9k"
        Expected = "Roses"
    },
    @{
        Name = "sunflower_external.jpg"
        Url = "https://images.unsplash.com/photo-1473408321535-0c235fd15254?auto=format&fit=crop&fm=jpg&q=85&w=1600"
        Photographer = "Nick Nice"
        Source = "https://unsplash.com/photos/sunflower-Be8imqQX5Ms"
        Expected = "Sunflowers"
    },
    @{
        Name = "tulip_external.jpg"
        Url = "https://images.unsplash.com/photo-1465644714440-4c572259ce2d?auto=format&fit=crop&fm=jpg&q=85&w=1600"
        Photographer = "Sylwia Forysinska"
        Source = "https://unsplash.com/photos/close-up-photography-of-purple-tulip-flowers-xpVWMuxqJVQ"
        Expected = "Tulips"
    }
)

Write-Host ""
Write-Host "FlowerVision - External image downloader" -ForegroundColor Cyan
Write-Host "Destination: $outDir"
Write-Host ""

foreach ($image in $images) {
    $destination = Join-Path $outDir $image.Name

    if (Test-Path $destination) {
        Remove-Item $destination -Force
    }

    Write-Host "Downloading $($image.Name) ..."

    $curlArgs = @(
        "--location",
        "--fail",
        "--silent",
        "--show-error",
        "--retry", "2",
        "--retry-delay", "2",
        "--user-agent", "Mozilla/5.0",
        "--output", $destination,
        $image.Url
    )

    & curl.exe @curlArgs

    if ($LASTEXITCODE -ne 0 -or !(Test-Path $destination)) {
        throw "Download failed for $($image.Name). Check internet access and run this script again."
    }

    $file = Get-Item $destination
    if ($file.Length -lt 10000) {
        Remove-Item $destination -Force
        throw "Downloaded file is too small: $($image.Name)"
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
        throw "The server did not return a valid JPEG for $($image.Name)"
    }

    Write-Host ("  OK - {0} KB" -f [math]::Round($file.Length / 1KB, 1)) -ForegroundColor Green
    Start-Sleep -Milliseconds 700
}

$sourceLines = @(
    "FlowerVision - External Inference Test Images",
    "=============================================",
    "",
    "These images are hosted on Unsplash and are free to use under the Unsplash License.",
    "They are for external inference/demo testing only.",
    "They are not part of the original flower_photos dataset.",
    ""
)

foreach ($image in $images) {
    $sourceLines += "$($image.Name) - expected class: $($image.Expected)"
    $sourceLines += "Photographer: $($image.Photographer)"
    $sourceLines += "Source: $($image.Source)"
    $sourceLines += "License: Unsplash License"
    $sourceLines += ""
}

$sourceLines += "Important:"
$sourceLines += "- Do not copy these images into data/raw/flower_photos."
$sourceLines += "- Do not retrain the model using these images."
$sourceLines += "- Use them only through the FlowerVision application."

Set-Content -Path (Join-Path $outDir "SOURCES.txt") -Value $sourceLines -Encoding UTF8

Write-Host ""
Write-Host "SUCCESS: Five external JPEG images downloaded and verified." -ForegroundColor Green
Write-Host "Open the folder with: explorer $outDir"
Write-Host ""
