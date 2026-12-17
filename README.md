# SSCATeR: 3D object detection every 10 ms on a LiDAR stream (KITTI, trained weights)

![Bird's-eye view of KITTI frame 000008 with the detected boxes](docs/kitti_000008_bev.png)

*KITTI frame 000008 (front camera view), boxes with a score of at least 0.3 after the 10 chunks of the sweep: 10 cars and 1 pedestrian. Drawn with `tools/show_boxes.py`.*

A GPU implementation of PointPillars for a LiDAR stream that arrives in **10 ms chunks**, running **OpenPCDet's trained KITTI PointPillars** (Car, Pedestrian, Cyclist) on KITTI sweeps:

* A 100 ms window is kept as 10 slots of 10 ms. A KITTI sweep is streamed as 10 azimuth sectors of 36°, one per 10 ms chunk.
* For every chunk, only the pillars that gained or lost points are recomputed, and the changes are pushed through the network **incrementally** with scatter-based sparse convolutions.
* The whole detection head runs on the GPU: head convolution, decoding, top-K and rotated BEV NMS.
* `tools/convert_openpcdet.py` turns OpenPCDet's checkpoint into weight files. The boxes are checked against an independent NumPy port of OpenPCDet's inference (`tools/openpcdet_numpy.py`) and can be compared with OpenPCDet itself (`tools/openpcdet_predict.py`).

This repository builds on [SSCATeR-PointPillars-optimized](https://github.com/Manduhu-ai/SSCATeR-PointPillars-optimized): the same pipeline and kernels (see there for the optimization steps), plus OpenPCDet's network, the conversion and comparison tools, and FP16 Tensor Cores for its wide layers.

**RTX 3080 Ti Laptop GPU**, OpenPCDet's checkpoint, KITTI frame 000008 streamed as a 20-sweep sequence (GPU time per 10 ms chunk):

| | FP32 | `--fp16` |
|---|---|---|
| busiest chunk (the sector straight ahead) | 8.2–9.7 ms | 3.4–3.6 ms |
| average over 199 chunks | 2.08 ms | 1.04 ms |
| first chunk (computes the whole map once) | 33.7 ms | 14.3 ms |
| boxes on frame 000008 | the same as the NumPy port of OpenPCDet, to 0.1 mm and 1e-5 in score | the same as FP32, to 2 mm and 0.002 in score |

## SSCATeR repositories

| repository | what it is |
|---|---|
| [SSCATeR-PointPillars-baseline](https://github.com/Manduhu-ai/SSCATeR-PointPillars-baseline) | the complete streaming pipeline: receive and grid queues, incremental scatter-based sparse convolution (gather → cuBLAS GEMM → scatter-add), SSD detection head on the GPU |
| [SSCATeR-PointPillars-optimized](https://github.com/Manduhu-ai/SSCATeR-PointPillars-optimized) | the same network and results, 2.4× faster in FP32 and 4.3× faster with FP16 Tensor Cores (3.06 / 1.74 ms per 10 ms chunk on an RTX 3080 Ti Laptop GPU) |
| **SSCATeR-PointPillars-KITTI** (this repository) | OpenPCDet's trained KITTI PointPillars (Car, Pedestrian, Cyclist) on KITTI sweeps: the same boxes as OpenPCDet's network, the busiest 10 ms chunk in 3.6 ms with FP16 |

## Paper

This work is related to the paper:

A. Dow, M. Manduhu, M. Santos, B. Bartlett, G. Dooly and J. Riordan, "SSCATeR: Sparse Scatter-Based Convolution Algorithm with Temporal Data Recycling for Real-Time 3D Object Detection in LiDAR Point Clouds," *IEEE Sensors Journal*, vol. 26, no. 6, pp. 7853–7874, Mar. 2026.
[doi:10.1109/JSEN.2026.3658228](https://doi.org/10.1109/JSEN.2026.3658228) · [arXiv:2512.08557](https://arxiv.org/abs/2512.08557)

## Results on KITTI (RTX 3080 Ti Laptop GPU)

**Setup.** NVIDIA GeForce RTX 3080 Ti Laptop GPU (sm_86, 58 SMs), Linux under WSL2. Network: OpenPCDet's PointPillars for KITTI (`tools/cfgs/kitti_models/pointpillar.yaml`) with its checkpoint `pointpillar_7728.pth` from the OpenPCDet model zoo, converted with `tools/convert_openpcdet.py`. Data: KITTI frame 000008, the copy in mmdetection3d's demo data (17,238 points, cut to the front camera's view, so only about 4 of the 10 chunks of a sweep contain points). For timing, `tools/make_sequence.py` turned it into 20 sweeps, each moved 0.5 m further than the last (driving at 5 m/s), so every chunk does realistic work: 200 chunks. Times are GPU times from CUDA events.

### Detections

24 boxes above OpenPCDet's score threshold of 0.1, 11 of them with a score of at least 0.3: 10 cars and 1 pedestrian. The highest-scoring boxes are the nearby cars, at 0.93–0.97 (picture above).

### Same boxes as OpenPCDet's network

With `--kitti-file-order`, the window at the end of the sweep holds the same first 32 points of every pillar as OpenPCDet's voxel generator. The 24 boxes are then the same as those of `tools/openpcdet_numpy.py`, an independent NumPy port of OpenPCDet's inference that works in OpenPCDet's own layouts: largest differences 0.1 mm in position and 1e-5 in score. The same check on a randomly initialised checkpoint at the full KITTI size (54,090 candidates, 356 boxes after NMS) gives all 356 boxes on the GPU (`SIZE=kitti tools/cpu_emulator/test_openpcdet.sh ./cuda_pp`).

### Time per chunk

| chunk of the 200-chunk sequence | FP32 | `--fp16` |
|---|---|---|
| first chunk: the whole map once (582,552 sites) | 33.7 ms | 14.3 ms |
| busiest sector of each sweep (20 chunks, 75–79k changed sites) | 8.2–9.7 ms (mean 8.8) | 3.4–3.6 ms (mean 3.6) |
| other chunks with points (87) | 1.4–4.0 ms | 0.8–1.7 ms |
| chunks with nothing in range (92) | 0.32–0.52 ms | 0.29–0.89 ms |
| **average (199 chunks)** | **2.08 ms** | **1.04 ms** |

After the first chunk, every chunk stays within the 10 ms budget, with a margin of 2.7× in FP16. The network is dense (see [How OpenPCDet's network runs here](#how-openpcdets-network-runs-here)), so a change reaches far: in the busiest chunk, 2.6–4.3k changed pillars update about a third of block 3 and half of the concatenated map.

**Where the time goes** (`--profile`, kernel by kernel, average per chunk). FP32: block 3 (256 channels) about 0.8 ms of 2.58 ms, the head conv on the 384-channel concatenated map 0.22 ms. FP16: block 3 0.33 ms; the fixed work for each of the 18 layers (compacting the changed sites and gathering their changes) about 0.8 ms of 2.0 ms. That fixed work is why a chunk without points still costs about 0.3 ms.

**FP16 accuracy.** Over the 20 sweeps, every box with a score of at least 0.3 in FP32 has an FP16 partner, to 0.8 mm in position, 0.015 rad in yaw and 0.002 in score. Only two far cars, scoring 0.300 and 0.302 in FP32, fall just below 0.3 in FP16; `tools/compare_boxes.py` lists such pairs as crossing the score cut.

**Refresh.** A refresh recomputes the whole map (about 34 ms in FP32), by default every 1000 chunks. For real-time runs use `--refresh 0` or a long period: without refresh, a small version of this network drifted by 5e-6 relative after 300 chunks in the CPU emulator, with identical boxes.

### Default network (synthetic stream)

Without `--openpcdet` the program runs the Keras-style PointPillars of the original code (504 × 504 pillars, 64 channels, 21 anchors) on a built-in synthetic scanning LiDAR. On the same GPU a 10 ms chunk takes 3.06 ms in FP32 and 1.74 ms with `--fp16`; [SSCATeR-PointPillars-optimized](https://github.com/Manduhu-ai/SSCATeR-PointPillars-optimized) explains how those numbers were reached.

## How to test

### Build

```
# Linux (also WSL2)
nvcc -O3 -std=c++17 -arch=native -o cuda_pp cuda_pp.cu        # CUDA >= 11.6 for -arch=native
#   (older CUDA: -arch=sm_75 / sm_86 / sm_87 (Orin) / sm_89 ... for your GPU)

# Windows (MSVC as the host compiler)
nvcc -O3 -std=c++17 -arch=native -o cuda_pp cuda_pp.cu -ccbin "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC\14.36.32532\bin\Hostx64\x64"

# or CMake (3.18+)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release
```

Only one translation unit is involved: `cuda_pp.cu` includes all the `.cuh` files. No library besides the CUDA runtime is needed. CUDA 11.4 or newer is recommended. The Python tools need numpy, `show_boxes.py` also matplotlib, and reading an OpenPCDet `.pth` needs PyTorch (a CPU build is enough).

### 1. Self-checks, no data needed

```
./cuda_pp --small --frames 40 --dump d && python3 tools/check_reference.py d
SIZE=kitti tools/cpu_emulator/test_openpcdet.sh ./cuda_pp
```

The first recomputes the whole network from scratch with dense NumPy convolutions for every chunk and compares every feature map, the head output and the boxes with what the GPU computed incrementally (`RESULT: PASS`, worst relative error about 1e-6). The second makes a random checkpoint in OpenPCDet's layout and a synthetic 64-beam sweep, converts the checkpoint, runs `--openpcdet` and compares the boxes with the NumPy port of OpenPCDet: identical with `--kitti-file-order`, agreement reports for `--fp16` and azimuth chunks.

### 2. OpenPCDet's trained weights on a KITTI sweep

```
# the checkpoint: pointpillar_7728.pth from the OpenPCDet model zoo (KITTI, PointPillar)
python3 tools/convert_openpcdet.py pointpillar_7728.pth weights_opc

# a KITTI sweep: training/velodyne/000008.bin of the KITTI 3D object dataset, or mmdetection3d's demo copy:
#   wget https://github.com/open-mmlab/mmdetection3d/raw/main/demo/data/kitti/000008.bin
./cuda_pp --openpcdet --weights weights_opc --kitti 000008.bin --save-boxes out

# bird's-eye view (KITTI ground truth in green if you have label_2 and calib)
python3 tools/show_boxes.py 000008.bin out/000008.txt -o 000008.png \
        --label training/label_2/000008.txt --calib training/calib/000008.txt
```

The sweep is split into 10 chunks of 36° and streamed through the pipeline. After the 10th chunk the 100 ms window holds the whole sweep, and its boxes are written to `out/000008.txt`, one per line: `class x y z l w h yaw score` (LiDAR frame, like OpenPCDet's `pred_boxes`). The program prints a summary line of the form `saved out/000008.txt: N boxes, M with score >= 0.3 (Car a, Pedestrian b, Cyclist c)`. Several files run one after another (`--kitti a.bin b.bin ...`, one result per sweep). `convert_openpcdet.py` also writes `flags.txt` with the options for a model trained with another YAML (pass it with `--cfg`).

### 3. Compare with OpenPCDet

```
# OpenPCDet itself (in its environment, from OpenPCDet/tools)
python /path/to/tools/openpcdet_predict.py --cfg_file cfgs/kitti_models/pointpillar.yaml \
       --ckpt pointpillar_7728.pth --data 000008.bin --out /path/to/out_opc

# or the NumPy port of OpenPCDet's inference (no PyTorch, no CUDA; a few seconds per sweep)
python3 tools/openpcdet_numpy.py weights_opc 000008.bin -o out_ref

./cuda_pp --openpcdet --weights weights_opc --kitti 000008.bin --kitti-file-order --save-boxes out_fo
python3 tools/compare_boxes.py out_fo out_ref --strict          # or: out_fo out_opc
python3 tools/show_boxes.py 000008.bin out_fo/000008.txt --other out_ref/000008.txt -o cmp.png
```

`compare_boxes.py` matches every box with the box of the same class that overlaps it most, in both directions, and reports the differences and the boxes without a partner (`--min-score` to look only at confident boxes, `--agree F` or `--strict` for a pass / fail result). With `--kitti-file-order` the sweep is cut into 10 runs of consecutive points instead of 10 azimuth sectors, so the window keeps exactly the same first 32 points of every pillar as OpenPCDet. With azimuth chunks (the default, a spinning LiDAR), a pillar with more than 32 points that lies on a chunk border can keep other points, which moves a few low-score boxes slightly. Other differences to expect against OpenPCDet itself:

* OpenPCDet drops voxels beyond 40,000 per sweep; this code keeps them (KITTI sweeps usually have far fewer in this range).
* OpenPCDet runs in float32 with its own summation order and its own rotated IoU, so expect score differences around 1e-5 and, rarely, a different NMS decision between two boxes whose overlap is right at the threshold.
* Before NMS, the top 4096 candidates are selected with two levels of score histograms, which equals a sort except between scores closer than about 1e-8.

### 4. Speed of a stream

```
python3 tools/make_sequence.py 000008.bin seq --sweeps 20
./cuda_pp --openpcdet --weights weights_opc --kitti seq/*.bin --print-every 1 --refresh 0
./cuda_pp --openpcdet --weights weights_opc --kitti seq/*.bin --print-every 1 --refresh 0 --fp16
./cuda_pp --openpcdet --weights weights_opc --kitti seq/*.bin --print-every 0 --profile --fp16
```

With `--print-every 1` every chunk prints its own GPU time. The first chunk computes the whole map, so it is reported on its own line and left out of the averages (and of `--profile`). `make_sequence.py` moves one sweep a little further for every 100 ms; consecutive sweeps of KITTI raw or tracking sequences give a fuller picture, because their scenes really change. To check FP16 against FP32 on your data, add `--save-boxes out32` and `--save-boxes out16` to the two runs and compare: `python3 tools/compare_boxes.py out16 out32 --min-score 0.3 --agree 0.95`.

### 5. Without a GPU

`tools/cpu_emulator/` runs the same kernels on a CPU (Linux x86-64, g++ 12 or newer). It emulates block and warp barriers, warp ballot and shuffle, atomics, WMMA, streams, events and CUDA Graph capture / replay, and fills newly allocated memory with NaN so that missing initialisation shows up.

```
bash tools/cpu_emulator/run_tests.sh
```

checks 24 cases:

* the default network: 40 chunks including a full refresh, 150 chunks without refresh, top-K overflow, per-class NMS, OpenPCDet-style deconvs, TF "same" padding, 21 anchors / 1 class, another seed: worst relative error about 1e-6
* `--no-graph`: bit-identical to the graph replay; `--overlap`: identical results; `--deep-every 3`: exact on every chunk that updates block 3
* `--fp16` over 40 and 150 chunks, and `--deep-every 3` on every chunk: accuracy report
* `--openpcdet` on a small grid (dense-equivalent convs, 10 PFN features, the first 32 points of a pillar, cls / box / dir head), also with many overflowing pillars, with `--sparse` and with `--fp16`
* `--openpcdet` with its real widths in block 3 (256 channels) and the concatenated map (384), in FP32 (exact) and FP16
* `test_openpcdet.sh`: converter and `--openpcdet` against the NumPy port of OpenPCDet on a random checkpoint: identical boxes with `--kitti-file-order`; agreement for `--fp16` and azimuth chunks

`SIZE=mid tools/cpu_emulator/test_openpcdet.sh` runs the converter test with KITTI's channel widths on a small grid (a few minutes in the emulator).

## How OpenPCDet's network runs here

`--openpcdet` sets up OpenPCDet's PointPillars for KITTI:

| | OpenPCDet KITTI model (`--openpcdet`) |
|---|---|
| range, pillars | x 0 … 69.12 m, y −39.68 … 39.68 m, z −3 … 1 m; 0.16 m pillars → 432 × 496 |
| points per pillar | the first 32 in input order (like its voxel generator) |
| PFN | 10 features (x, y, z, r, offsets to the pillar mean, offsets to the pillar centre x, y, z) → 64 |
| backbone | 64 / 128 / 256 channels, 3 + 5 + 5 convs; deconvs with kernel = stride (1, 2, 4) → 3 × 128 |
| head | `conv_cls` (6 anchors × 3 classes), `conv_box` (6 × 7), `conv_dir_cls` (6 × 2) |
| decoding | ResidualCoder, direction classifier, anchors from the range ends (`align_center: False`) |
| post-processing | score ≥ 0.1, top 4096, class-agnostic rotated BEV NMS at IoU 0.01, at most 500 boxes |

That network was trained on a **dense** BEV map: an empty location is not zero after the first conv but ReLU(BN shift), and those values reach every box. So this mode runs the convolutions **dense-equivalent**: every site is active, the first chunk computes the whole map once, and after that each chunk updates only the sites its changes reach, with the same scatter kernels. `--sparse` keeps the sparse semantics of the paper instead (inactive sites are exactly 0): faster, but the network was not trained for it.

With `--weights`, every weight file must be present (a missing one is an error). `--fp16` uses Tensor Cores on every layer; block 3 (256 channels) and the concatenated map (384) are staged in shared memory in chunks of 192 channels. The device memory used is about 860 MB.

## Options

| option | exact? | what it does |
|---|---|---|
| *(default)* | yes | CUDA Graphs, FP32 sparse-conv kernels, the default (Keras-style) network |
| `--openpcdet` | yes | OpenPCDet's KITTI PointPillars (see above) |
| `--weights DIR` | yes | trained weights (`tools/convert_openpcdet.py`) |
| `--kitti f1.bin ...` | yes | KITTI sweeps, each split into 10 azimuth chunks |
| `--kitti-file-order` | yes | cut each sweep into runs of consecutive points instead of azimuth sectors |
| `--save-boxes DIR` | yes | write the boxes as text: once per sweep with `--kitti` (`DIR/<sweep>.txt`), else every `--save-every N` chunks |
| `--fp16` | no | FP16 deltas and weights on Tensor Cores, FP32 sums (sm_70 or newer) |
| `--deep-every N` | no | update block 3 (and its deconv) every N chunks only |
| `--delta-eps E` | no | hold back activation changes smaller than E |
| `--overlap` | yes | decode + NMS of chunk t on a second stream while chunk t+1 runs through the backbone |
| `--pre-max K` | yes | candidates kept before NMS (`--openpcdet`: 4096, the maximum) |
| `--refresh N` | yes | full recompute every N chunks (default 1000, 0 = never) |
| `--dense` / `--sparse` | yes | dense-equivalent convolutions (every site active) / sparse semantics; `--openpcdet` uses `--dense` |
| `--no-graph` | yes | launch kernel by kernel (same results bit for bit) |
| `--stage-times` | yes | split the update / PFN / backbone times in graph mode |
| `--profile` | yes | GPU time of every step, kernel by kernel |
| `--print-every N` | yes | status line every N chunks, with the chunk's GPU time |
| `--debug` | yes | synchronise and check after every kernel (slow) |

`./cuda_pp --help` lists all options, including the network shape (`--channels`, `--block-channels`, `--up-channels`, `--layers`, `--pfn-features`, `--anchors`, `--classes`, `--range`, `--voxel`, padding and deconv settings) and the dump options.

## Pipeline (per 10 ms chunk)

| step | file | what |
|---|---|---|
| 1 | `grid_queue.cuh`, `recv_queue.cuh` | Expire the chunk that leaves the window (`slot_cnt = 0`), copy the new chunk into the recv ring, append its points to their pillars and mark changed pillars (with `--openpcdet`: the first 32 points of a pillar in input order) |
| 2 | `scan.cuh` | Compaction: byte mask → 32-bit ballot words → single-block prefix sum that also writes the ordered list of changed sites. The count stays on the GPU |
| 3 | `pillar_feature_net.cuh` | PFN for the changed pillars: 9-d features (10-d with `--openpcdet`) → linear → BN → ReLU → max, written straight into the pseudo image (the scatter) |
| 4 | `sparse_conv.cuh` | Backbone: per level a gather kernel and a multiply + scatter kernel. Block 1 is a stride-2 conv plus 3 subM; blocks 2 and 3 are a stride-2 conv plus 5 subM each. Three deconvs (strides 1/2/4) write into one concatenated map (192 channels, 384 with `--openpcdet`) |
| 5 | `sparse_conv.cuh` | Head: one 1×1 conv with `A*(9+NC)` outputs (occ, loc, size, angle, heading, clf), or with `--openpcdet` `A*(NC+7+2)` (cls, box, dir), using the same kernels |
| 6 | `detection_head.cuh`, `nms.cuh` | Decode, then select the top-K without a full sort (two levels of score histograms). Then sort and run rotated-BEV NMS (64×64 bitmask tiles with a bounding-box and area-ratio test before the exact rotated IoU, then a greedy pass that reads the mask rows from shared memory while the next rows are being loaded) |

Each chunk is replayed as four CUDA Graphs: A (steps 1–4), B (head conv), D (decode + top-K) and N (sort + NMS + copy back). The host only copies the new points and a small `FrameState` (frame number, slot, number of points) to the GPU, launches the graphs and waits once for the boxes. All launch sizes are fixed and every kernel reads its own count from device memory, so nothing in a graph changes from one chunk to the next. With `--overlap`, D and N run on a second stream: chunk t+1 goes through A while chunk t is decoded, and B of chunk t+1 waits only until D of chunk t has read the head map.

### How the incremental sparse conv works (`sparse_conv.cuh`)

Every level stores `z` (the linear conv output, which is what the scatter-adds accumulate into) and `a` (the activation last sent to the next layer). Both are NHWC (`[site][C]`).

For the changed sites of a level (the list comes from the compaction):

```
gather kernel, all changed rows in parallel:
  a_new = active ? ReLU(bn_s*z + bn_t) : 0 ;   d = a_new - a_old ;   a_old = a_new    -> d into a [row][C] buffer
multiply + scatter kernel, one block per item = (up to 64 rows) x (64 outputs, i.e. one tap) x (consumer layer):
  dY = d · W                        (registers: FP32 FMA, or FP16 Tensor Cores with FP32 accumulation)
  z_out[target(site, tap)] += dY    (scatter-add, atomicAdd straight from registers) ; target marked "changed"
```

Because convolution is linear, `z` stays exact without recomputing the unchanged sites: sending `d = a_new − a_old` removes the contribution of the previous input and adds the new one in one step. Cutting the work into many small items keeps all SMs busy even when only a few hundred sites changed, and when a level feeds two layers (the last level of block 1 and 2 feeds its deconv and the next block), both consumers' items run side by side. Activity follows spconv semantics:

* A stride-2 conv or deconv output is active if at least one input in its receptive field is active. This is tracked with counts that are updated when an input switches on or off.
* A subM output has the same active set as its input.
* Inactive sites are exactly 0.

With `--dense` (used by `--openpcdet`) every site of the backbone is active and stays active, so every output that a change reaches is updated; only the pillar level keeps "has points" as its active set, as in a dense BEV pseudo image.

## Weights (`weights.cuh`)

Without `--weights`, the network uses deterministic random weights. They are identical on Windows and Linux, which is good for timing and for the reference check.

`--weights DIR` loads raw little-endian float32 files in **PyTorch layout** (`tools/convert_openpcdet.py` writes them from an OpenPCDet checkpoint):

| file | shape |
|---|---|
| `pfn.weight.bin` | `[C][9]` (`nn.Linear(9, C, bias=False)`; `[C][10]` with `--openpcdet`) |
| `pfn.bn_scale.bin`, `pfn.bn_shift.bin` | `[C]` folded BN: `s = γ/√(var+ε)`, `t = β − mean·s` |
| `block{1,2,3}.conv0.weight.bin`, `block{b}.subm{i}.weight.bin` | `[Cout][Cin][3][3]` (`nn.Conv2d`) |
| `deconv{1,2,3}.weight.bin` | `[Cin][Cout][K][K]` (`nn.ConvTranspose2d`) |
| `<layer>.bn_scale.bin`, `<layer>.bn_shift.bin` | `[Cout]` folded BN (add `s·bias` to the shift if the conv has a bias) |
| `head.weight.bin`, `head.bias.bin` | `[A*(9+NC)][3C][1][1]`, `[A*(9+NC)]`: occ, loc, size, angle, heading, clf concatenated in this order (`--openpcdet`: `conv_cls`, `conv_box`, `conv_dir_cls`) |
| `anchors.bin` | `[A][5]`: length, width, height, z_center, yaw |

Two conventions to check against your training code:

* **Grid orientation.** The BEV grid here is x-major (`site = ix*ny + iy`, as in the Keras PointPillars implementation). If you trained on a `[C][y][x]` tensor (OpenPCDet and most PyTorch code), add `--kernel-yx` (`--openpcdet` sets it).
* **Padding.** Use `i = S·o + k − P` for convs and `o = S·i + k − P` for deconvs. With PyTorch `padding=1`, P = 1 (the default). With TensorFlow `"same"` on a stride-2 layer, P = 0 (`--conv-pad 0`). For OpenPCDet-style up-sampling, use `--deconv-kernel 1 2 4 --deconv-pad 0 0 0`.

**Decoding** of the default network follows the Keras PointPillars convention for its occ / loc / size / angle / heading / clf heads (`x = loc·diag + x_a`, `z = loc·h_a + z_a`, `l = exp(size)·l_a`, `yaw = yaw_a − asin(angle)`, anchor centre at `(ix + 0.5)·2·voxel + min`). Its default anchor table (7 sizes × 3 yaws) is a placeholder, so pass your own with `anchors.bin`.

## Performance notes

**Memory.** The default network uses about 725 MB of device memory, `--openpcdet` about 860 MB. The grid queue stores a 4-byte index into the receive ring for every point instead of the point itself. The delta buffer of the conv levels is sized for a chunk in which every site changes.

**Why deep levels change a lot.** Changes spread through the receptive field. One chunk changes a wedge of pillars, but block 3 (1/8 resolution with five 3×3 layers), after up-sampling, touches a large part of the concatenated map, and much more so in a dense network. The high-resolution block-1 layers are where the incremental update saves the most.

**`--delta-eps E` (default 0, exact).** Activation changes with `|d| ≤ E` are held back. The residual is kept and sent once it grows, so the error stays bounded and does not drift.

**`--refresh N` (default 1000).** A full recompute every N chunks, which flushes float rounding drift. With `--openpcdet` it recomputes the whole map, so use `--refresh 0` or a long period for real-time runs (the drift is small, see above).

**`--deep-every N`.** Block 3 reads a second copy of the last block-2 level that remembers what was last sent to it, and its changed mask collects every change since the last block-3 update. On the update chunk the whole accumulated difference is sent at once, so block 3 is exact again there; in between it is up to N−1 chunks old.

**`--fp16`.** The deltas are rounded to FP16 before the Tensor Core multiply and `a_old` is advanced by exactly what was sent, so the rounding error of one update goes out with the next update of that site instead of accumulating. The weights are rounded once (a fixed error of about 5e-4 relative). Needs channel counts that are multiples of 16 (otherwise that level falls back to FP32). A level with more than 192 channels is staged in shared memory in chunks of 192 channels; the Tensor Core sums simply run on across the chunks.

**One host wait per chunk.** The host waits once, for the boxes. With `--overlap` it waits for chunk t only after chunk t+1 has been launched.

## Files

| file | contents |
|---|---|
| `cuda_pp.cu` | pipeline and `main` (command line, timing, dumps, box files) |
| `params.cuh` | configuration, error checking, shared helpers |
| `recv_queue.cuh`, `grid_queue.cuh` | the 100 ms window: receive ring and per-pillar point slots |
| `scan.cuh` | changed-site compaction on the GPU (ballot, prefix sum, ordered site list) |
| `pillar_feature_net.cuh` | pillar feature net and scatter to the pseudo image |
| `sparse_conv.cuh` | incremental sparse convolution: gather and multiply → scatter-add kernels (FP32 and FP16) |
| `detection_head.cuh`, `nms.cuh` | decoding (default and OpenPCDet heads), top-K, rotated BEV NMS |
| `weights.cuh` | weight initialisation and loading |
| `lidar_input.cuh` | synthetic scanning LiDAR and KITTI input |
| `tools/convert_openpcdet.py` | OpenPCDet PointPillars checkpoint → `--weights` folder |
| `tools/openpcdet_numpy.py` | independent NumPy port of OpenPCDet's PointPillars inference |
| `tools/openpcdet_predict.py` | runs OpenPCDet itself on `.bin` sweeps, same box format |
| `tools/show_boxes.py`, `tools/compare_boxes.py` | bird's-eye-view PNG with boxes (and KITTI ground truth); box-by-box comparison |
| `tools/make_sequence.py` | one sweep → a moving sequence, for timing the stream |
| `tools/check_reference.py` | dense NumPy reference of the whole network |
| `tools/openpcdet_common.py`, `tools/make_openpcdet_test.py` | shared helpers; random OpenPCDet checkpoint and synthetic sweeps for the tests |
| `tools/cpu_emulator/` | CPU emulation for testing without a GPU |
| `docs/kitti_000008_bev.png` | the picture above |
| `LICENSE`, `CITATION.cff` | Apache License 2.0; citation data for GitHub's "Cite this repository" |

## Citation

If you use this code, please cite:

```bibtex
@article{dow2026sscater,
  title   = {{SSCATeR}: Sparse Scatter-Based Convolution Algorithm with Temporal Data Recycling for Real-Time {3D} Object Detection in {LiDAR} Point Clouds},
  author  = {Dow, Alexander and Manduhu, Manduhu and Santos, Matheus and Bartlett, Ben and Dooly, Gerard and Riordan, James},
  journal = {IEEE Sensors Journal},
  volume  = {26},
  number  = {6},
  pages   = {7853--7874},
  year    = {2026},
  doi     = {10.1109/JSEN.2026.3658228}
}
```

## License

Copyright 2026 Manduhu. The code is licensed under the [Apache License 2.0](LICENSE). The picture `docs/kitti_000008_bev.png` is drawn from KITTI data, which its authors publish under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), so the Apache License does not cover it.
