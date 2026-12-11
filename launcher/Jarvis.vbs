' Runs Start-Jarvis.ps1 with no console window (used by the Jarvis shortcut).
Set fso = CreateObject("Scripting.FileSystemObject")
here = fso.GetParentFolderName(WScript.ScriptFullName)
cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File """ & here & "\Start-Jarvis.ps1"""
CreateObject("WScript.Shell").Run cmd, 0, False
