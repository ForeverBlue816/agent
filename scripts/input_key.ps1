# Popup to enter DEEPSEEK_API_KEY and write it to .env at the repo root.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/input_key.ps1

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$form = New-Object System.Windows.Forms.Form
$form.Text = "DeepSeek API Key"
$form.Size = New-Object System.Drawing.Size(560, 190)
$form.StartPosition = "CenterScreen"
$form.TopMost = $true
$form.FormBorderStyle = "FixedDialog"
$form.MaximizeBox = $false
$form.MinimizeBox = $false

$label = New-Object System.Windows.Forms.Label
$label.Text = "Paste DEEPSEEK_API_KEY below, then click OK. Input is hidden."
$label.AutoSize = $true
$label.Location = New-Object System.Drawing.Point(20, 20)
$form.Controls.Add($label)

$textBox = New-Object System.Windows.Forms.TextBox
$textBox.Location = New-Object System.Drawing.Point(20, 50)
$textBox.Size = New-Object System.Drawing.Size(500, 28)
$textBox.UseSystemPasswordChar = $true
$form.Controls.Add($textBox)

$ok = New-Object System.Windows.Forms.Button
$ok.Text = "OK"
$ok.Location = New-Object System.Drawing.Point(330, 100)
$ok.Size = New-Object System.Drawing.Size(85, 32)
$ok.DialogResult = [System.Windows.Forms.DialogResult]::OK
$form.AcceptButton = $ok
$form.Controls.Add($ok)

$cancel = New-Object System.Windows.Forms.Button
$cancel.Text = "Cancel"
$cancel.Location = New-Object System.Drawing.Point(435, 100)
$cancel.Size = New-Object System.Drawing.Size(85, 32)
$cancel.DialogResult = [System.Windows.Forms.DialogResult]::Cancel
$form.CancelButton = $cancel
$form.Controls.Add($cancel)

$form.Add_Shown({ $form.Activate(); $textBox.Focus() })

$result = $form.ShowDialog()
if ($result -ne [System.Windows.Forms.DialogResult]::OK) {
    Write-Output "cancelled"
    exit 1
}

$key = $textBox.Text.Trim()
$key = $key -replace '^\s*DEEPSEEK_API_KEY\s*=\s*', ''
$key = $key.Trim().Trim('"').Trim("'")
if ([string]::IsNullOrWhiteSpace($key)) {
    [System.Windows.Forms.MessageBox]::Show("Key is empty.", "DeepSeek API Key")
    exit 1
}

$repo = Split-Path -Parent $PSScriptRoot
$envPath = Join-Path $repo ".env"
$lines = @()
if (Test-Path $envPath) {
    $lines = Get-Content -Path $envPath -Encoding UTF8 | Where-Object { $_ -notmatch '^\s*DEEPSEEK_API_KEY\s*=' }
}
$lines += "DEEPSEEK_API_KEY=$key"
$utf8 = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllLines($envPath, $lines, $utf8)
Write-Output "saved to $envPath"
