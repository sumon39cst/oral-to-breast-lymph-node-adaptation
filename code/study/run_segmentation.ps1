# Segment all source tiles and target patches in 8 parallel StarDist processes.
$root = "E:\JOURNAL WORK MDPI\second paper"
$py = "$root\.venv_sd\Scripts\python.exe"
$env:TF_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:TF_CPP_MIN_LOG_LEVEL = "3"; $env:CUDA_VISIBLE_DEVICES = "-1"
$jobs = @()
foreach ($spec in @(@("src",0,4),@("src",1,4),@("src",2,4),@("src",3,4),@("adapt",0,2),@("adapt",1,2),@("test",0,2),@("test",1,2))) {
    $n = "$($spec[0])_$($spec[1])"
    $jobs += Start-Process -FilePath $py -ArgumentList "`"$root\code\segment_all.py`"", "segment", $spec[0], $spec[1], $spec[2] `
        -WorkingDirectory "$root\code" -NoNewWindow -PassThru `
        -RedirectStandardOutput "$root\results\logs\seg_$n.out" -RedirectStandardError "$root\results\logs\seg_$n.err"
}
$jobs | Wait-Process
"ALL_DONE: " + (($jobs | ForEach-Object { $_.ExitCode }) -join ",")
