$ws = New-Object -ComObject WScript.Shell
$desktop = [System.Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktop "IRIS.lnk"
$s = $ws.CreateShortcut($shortcutPath)
$s.TargetPath = "C:\Users\aakas\Documents\Agent\vision_pipeline\launch.bat"
$s.WorkingDirectory = "C:\Users\aakas\Documents\Agent\vision_pipeline"
$s.IconLocation = "C:\Users\aakas\Documents\Agent\vision_pipeline\iris_icon.ico,0"
$s.Description = "IRIS - AI Vision Pipeline"
$s.WindowStyle = 1
$s.Save()
Write-Host "Desktop shortcut created at: $shortcutPath"
