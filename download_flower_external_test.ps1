# FlowerVision - Download five external flower images for inference testing.
# Run this script from your FlowerVision project root, or keep it in the project root.
# These images are NOT part of the training dataset and must NOT be added to data/raw.

$ErrorActionPreference = "Stop"

$outDir = Join-Path $PSScriptRoot "external_test_images"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$images = @(
    @{
        Name = "daisy_external.jpg"
        Url  = "https://upload.wikimedia.org/wikipedia/commons/a/a8/Flor_rara-daisy_flower_25.4.2026.jpg"
    },
    @{
        Name = "dandelion_external.jpg"
        Url  = "https://upload.wikimedia.org/wikipedia/commons/8/8a/Dandelion_flower_photo.jpg"
    },
    @{
        Name = "rose_external.jpg"
        Url  = "https://upload.wikimedia.org/wikipedia/commons/a/a0/The_Rose.jpg"
    },
    @{
        Name = "sunflower_external.jpg"
        Url  = "https://upload.wikimedia.org/wikipedia/commons/2/29/Sunflower_Public_Domain.jpg"
    },
    @{
        Name = "tulip_external.jpg"
        Url  = "https://upload.wikimedia.org/wikipedia/commons/9/9b/Flickr_-_Per_Ola_Wiberg_~_mostly_away_-_yellow_tulip.jpg"
    }
)

Write-Host ""
Write-Host "FlowerVision | Downloading external test images" -ForegroundColor Cyan
Write-Host "Destination: $outDir"
Write-Host ""

foreach ($image in $images) {
    $destination = Join-Path $outDir $image.Name
    Write-Host "Downloading $($image.Name) ..."
    Invoke-WebRequest -Uri $image.Url -OutFile $destination -Headers @{
        "User-Agent" = "Mozilla/5.0 FlowerVisionEducationalProject"
    }
    $size = (Get-Item $destination).Length
    if ($size -lt 5000) {
        throw "Downloaded file seems too small: $($image.Name) ($size bytes)"
    }
    Write-Host "  OK - $size bytes" -ForegroundColor Green
}

$sourceNotes = @'
FlowerVision - External Inference Test Images
=============================================

These five images are downloaded from Wikimedia Commons.
They are intended ONLY for inference/demo testing. They are not part of
the FlowerVision training, validation, or test splits.

1) daisy_external.jpg
   File: Flor rara-daisy flower 25.4.2026.jpg
   Author: Loki Krk
   License: CC0 1.0
   Source: https://commons.wikimedia.org/wiki/File:Flor_rara-daisy_flower_25.4.2026.jpg

2) dandelion_external.jpg
   File: Dandelion flower photo.jpg
   Author: LorelMan
   License: CC0 1.0
   Source: https://commons.wikimedia.org/wiki/File:Dandelion_flower_photo.jpg

3) rose_external.jpg
   File: The Rose.jpg
   Author: CephasOz
   License: CC0 1.0
   Source: https://commons.wikimedia.org/wiki/File:The_Rose.jpg

4) sunflower_external.jpg
   File: Sunflower Public Domain.jpg
   Author: Don McCulley
   License: CC0 1.0
   Source: https://commons.wikimedia.org/wiki/File:Sunflower_Public_Domain.jpg

5) tulip_external.jpg
   File: Flickr - Per Ola Wiberg ~ mostly away - yellow tulip.jpg
   Author: Per Ola Wiberg
   License: CC BY 2.0 (attribution required)
   Source: https://commons.wikimedia.org/wiki/File:Flickr_-_Per_Ola_Wiberg_~_mostly_away_-_yellow_tulip.jpg

The tulip image is provided under CC BY 2.0. Credit the author and link
to the source/license if you redistribute it. The other four are CC0.

Important:
- Do not move these images into data/raw/flower_photos.
- Do not retrain the model using these images.
- Use them only through the FlowerVision application to test inference
  on images that were not in the original flower_photos dataset.
'@

$sourcePath = Join-Path $outDir "SOURCES.txt"
Set-Content -Path $sourcePath -Value $sourceNotes -Encoding UTF8

Write-Host ""
Write-Host "Done! Five external images and SOURCES.txt are ready." -ForegroundColor Green
Write-Host "Open the folder with: explorer `"$outDir`""
Write-Host ""
