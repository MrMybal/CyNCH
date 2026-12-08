# cynch-bench

Device: NVIDIA GeForce RTX 3090 (vendor 0x10de), 20 warm-up + 120 timed frames per case, median GPU time.

### Cloth (cape), GPU ms per frame

| Vertices | Characters | XPBD 16 it | XPBD bake 8x2 | CyNCH | CyNCH network only | Speed-up vs XPBD 16 it | Host inputs (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10000 | 1 | 0.481 | 0.562 | 0.054 | 0.025 | 8.8x | 0.002 |
| 10000 | 16 | 1.73 | 2.00 | 0.112 | 0.026 | 15.5x | 0.011 |
| 50176 | 1 | 0.815 | 0.910 | 0.091 | 0.026 | 8.9x | 0.002 |
| 50176 | 16 | 8.43 | 10.49 | 0.833 | 0.026 | 10.1x | 0.011 |

### Hair, 16 points per strand, GPU ms per frame

| Strands | Characters | XPBD 16 it (every strand) | CyNCH (256 guides + strands) | CyNCH network only | Speed-up | Host inputs (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 50000 | 1 | 4.67 | 0.285 | 0.025 | 16.4x | 0.002 |
| 50000 | 16 | 70.70 | 3.41 | 0.025 | 20.7x | 0.010 |
| 100000 | 1 | 9.19 | 0.458 | 0.025 | 20.1x | 0.002 |
| 100000 | 16 | 145.08 | 6.72 | 0.025 | 21.6x | 0.012 |
[dump] cloth, validation sequence 0, frame 150: mean distance CyNCH vs XPBD 9.46 cm
[dump] hair, validation sequence 0, frame 150: mean distance CyNCH vs XPBD 2.38 cm
[dump] wrote xpbd_cape.obj, cynch_cape.obj, cynch_hair_guides.obj, xpbd_hair_guides.obj, cynch_hair_strands.obj to build/out/meshes
