# Contact intervention figure

Use `contact.tex` with `contact.pdf` under the manuscript's `pdf/` directory. The vector page measures 504 × 126 points, or 7 × 1.75 inches. The PNG is a preview.

## Read the panels

The three runs differ only in the striker's launch delay. The event times in panel (a) are the first occurrence of each listed contact, using the retained event fields for district zero, row zero. The graphic omits other contacts, including later fragment–wall impacts. An event's tick can precede the request that recovers it. Only A is requested in that row through tick 64. The first multi-disk readback at tick 80 reports the earlier events. The late release at tick 124 first appears in the readback at tick 128. A zero in a withheld field is not an observed absence.

Panel (b) shows the sampled vertical coordinate of A in the chamber. Each marker uses a returned state. Solid markers require at least one pixel of the isolated foreground color for A in the raw RGB readback. Hollow markers indicate a position reported in state but outside the camera view. The two delayed cases agree on all sampled positions of A. At tick 112, A is missing from the hit frame and covers 743 pixels in each delayed frame. The short line segments connect samples within free flights. A lower-wall impact between 112 and 128 breaks the hit trace. The plot provides no interpolated positions of the other disks.

## Regenerate

Run `python3 -B build.py` here with ReportLab 4.4.10. This uses the 36 archived samples in `samples.csv` and only the accompanying font files and their licenses. No GPU or external paths are needed.

Run `python3 -B build.py --verify ../../experiments/contact/results` to compare the table against all three raw GPU readbacks. Set the directory to the corresponding results folder if using an exported archive. The three input stems are `n16_r12_c2_v0_s17_d{0,24,100}`. Each stem requires its trials file and both the demand and full CSV and RGB outputs. The verification checks agreement of every row-zero state field other than timing, exact RGB equality, trial-level state and pixel mismatch counts, release and contact order, and the RGB presence of A at each observation. Use `--extract` in place of `--verify` only to refresh the table following an experiment rerun.
