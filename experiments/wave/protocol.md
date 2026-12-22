# Online lag-one wave protocol

This is a follow-up to the serial contact benchmark. We selected the mapping after seeing imbalance in the original tests. Freeze the following plan before GPU timing. There is no claim of a new independent validation dataset.

Use contact.cu unmodified. Use the same seed, device, initial state, tick map, output camera, order, rasterizer, precision and transfer contract. Ten independent repetitions from fresh state, with within-repetition shuffles of three schedules using std::mt19937 seeded by 707 + case index. Pair the results within each repetition. Every frame returns all 64 observed Box records and 320 × 180 packed unsigned pixels. Compare all bytes against a separately solved forward run after timing. No reference input to the tested methods. Treat any discrepancy as failure.

- F. Indexed parallel forward, all chambers.
- L. In a single known district, all chambers within lag-two reach until their individual last use. For the unannounced cut, with no future districts known, L conservatively advances all chambers. It is identical in execution to F there. Show that redundancy.
- W. At each query request for district j through epoch r, raise each chamber j+d (modulo district count) to at least r−d in the same row. Preserve previous advances and signal history. With no coupling only raise j. On a cut, fill any missing epochs with successive GPU launches before rendering. No future poses or contacts. Unlike L, this requires no future root or horizon during execution.

Freeze six cases at 1,024 districts × 64 independent rows of four disks, 640 epochs (10,240 ticks), zero launch delay. Fixed district 0 uses seed 17. Late cut to district 512 at epoch 481 and back at 561 uses seed 7919. Both cameras test 0, 1 or 2 coupling. Trial order is fixed by those six indexed cases, with mode order shuffled within each trial.

Primary endpoints are exactness, successful epoch advances, paired F/W and L/W recording time. Report medians and paired ranges. Secondary endpoints include per-frame latency, worst frame, cut and return times, deadline misses, kernel intervals, explicit memory. GPU hold time may vary under external activity. Warm the CUDA runtime and every kernel on a smaller case per batch. Use the common GPU lock, one process per case. Charge device allocation, initialization, online planning including any history bookkeeping, rendering and synchronous readback, up to the return of all measured outputs. Leave loading the program, preallocating host result vectors, freeing memory and grading outside the timer. Record all repetitions, no filtering.

For fixed coupled exposure, expect W to commit 64 × (640 × 641 / 2) = 13,127,680 updates, versus 64 × 2 × (320 × 321 / 2) = 6,574,080 for L and 41,943,040 for F. W spends more advances than L to keep all sources of each frame parallel. Predict that W beats F on the fixed coupled tests and that cuts increase W latency. No expectation of dominance at all scales or over L.
