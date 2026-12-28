# Running Newton (foldbbox) viewer

Run from the `Newton/` folder:

```powershell
C:\Users\VICTUS\miniconda3\python.exe foldbbox/view_fold.py --params-json ../video_estimates.json
```

This opens the Newton ViewerGL window on the final folded state.

The miniconda interpreter has Warp and Newton installed. The system `py` launcher does not. The first run compiles Warp kernels (about 12 to 40 s).
