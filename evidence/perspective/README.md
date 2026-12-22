# Visible damage with the same ball and shadow

These six numerical RGB8 regions come directly from the archived 1,024 m, 14 m/s stress test at 120 Hz. The return observation has a fixed camera. The intact, full and PPT views share the moving ball and shadow. The intact renderer suppresses scene destruction. The two other renderers use their own damage states. Frame indices start at zero.

Each .rgb file has 384 × 160 pixels with packed RGB8 channels, row major from the top left. Rows are 416 through 575 and columns 336 through 719 in the original 1,280 × 720 image, indexed from zero. No resizing, color correction or interpolation is applied. The same region covers every pixel meeting the stated threshold and every nonzero full–PPT difference on both selected frames. The region was chosen retrospectively and the two frames are the first and last of the return.

Run `python3 -I -S -B verify.py`. A pixel counts as visibly changed if any channel differs by at least eight RGB8 levels from its matched intact image. Each solver changes 3,288 and 6,762 pixels in frames 1,440 and 1,799, respectively. Full and PPT have squared RGB errors of zero and one relative to each other. The latter has one differing channel at original column 368, row 544.

This test is distinct from the ball-free union in the paper. The ball-free streams used for that score were discarded after grading. These samples can verify the visible control only. The inputs are from the separate shadow_check run of the stress visibility script. Source pixel file hashes are in original.sha256.
