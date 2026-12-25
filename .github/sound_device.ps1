# Gives the Windows job a sound output, which the image has none of: VB-CABLE by VB-Audio (donationware,
# https://vb-audio.com/Cable/). devcon is Microsoft's, from the helpers of the LABSN projects. The catalog's
# certificate becomes a trusted publisher first, or Windows asks whether to install the driver.
$ErrorActionPreference = 'Stop'

$work = Join-Path $env:RUNNER_TEMP 'sound-device'
New-Item -ItemType Directory -Force -Path $work | Out-Null

$driver = Join-Path $work 'cable.zip'
curl.exe -L --fail --retry 5 -o $driver 'https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack43.zip'
if ((Get-FileHash $driver -Algorithm SHA256).Hash -ne '66fd0a4d9f4896ff41632b7e3d53892c085c4561f53e8ae8d0f0bc10eedd1cdd') { throw 'VB-CABLE hash mismatch' }

$devcon = Join-Path $work 'devcon.exe'
curl.exe -L --fail --retry 5 -o $devcon 'https://raw.githubusercontent.com/LABSN/sound-ci-helpers/20a2b9bbd21fd005d8fe89933901506dba84ea4e/windows/devcon.exe'
if ((Get-FileHash $devcon -Algorithm SHA256).Hash -ne '97cff42f8c0fe4fbdf991273159516bf78090625a933c3983ebd6f62284e329a') { throw 'devcon hash mismatch' }

$files = Join-Path $work 'cable'
Expand-Archive -LiteralPath $driver -DestinationPath $files -Force

$signer = (Get-AuthenticodeSignature (Join-Path $files 'vbaudio_cable64_win7.cat')).SignerCertificate
if ($null -eq $signer) { throw 'the driver catalog has no signer' }
$certificate = Join-Path $work 'cable.cer'
[System.IO.File]::WriteAllBytes($certificate, $signer.Export('Cert'))
certutil.exe -addstore -f TrustedPublisher $certificate
if ($LASTEXITCODE -ne 0) { throw "certutil exited with $LASTEXITCODE" }

& $devcon install (Join-Path $files 'vbMmeCable64_win7.inf') VBAudioVACWDM
if ($LASTEXITCODE -ne 0) { throw "devcon exited with $LASTEXITCODE" }

# The new output is there at once when the audio services start again; the tests say so if it is not.
Restart-Service -Name AudioEndpointBuilder -Force -ErrorAction Continue
Restart-Service -Name Audiosrv -Force -ErrorAction Continue
