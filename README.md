# KytyPS5-NHL27

A working fork of [KytyPS5](https://github.com/KytyPS5/KytyPS5) focused exclusively on getting
**EA Sports NHL 27** (`PPSA34063`, v01.003.001) running accurately and smoothly. The active branch
is `nhl27`, rebased onto upstream KytyPS5 `main` (through `d3e32515`) and the
[pengui07/KytyPS5-nhl](https://github.com/pengui07/KytyPS5-nhl) performance/rendering base.

> [!IMPORTANT]
> Not affiliated with Sony Interactive Entertainment, PlayStation, or Electronic Arts. No game files
> or copyrighted system software are distributed. Use only game files that you have obtained legally.

## Current Status (2026-12)

| Area | NHL 27 (`PPSA34063`) |
| --- | --- |
| Boots to menus | Yes |
| Franchise / Play Now / ONES menus | Yes |
| Loads into full matches & periods | Yes (~50–54 s warm startup with pipeline cache) |
| Player / arena lighting & strand hair | Working (front-face encoding, HTile/stencil & hair fixes; ONES outdoor exposure fixed with `--readback-linear-images true`) |
| Commentary audio | Working (AJM Opus multistream); minor volume normalization / occasional garbled lines |
| Save / profile & multi-controller | Working |

## Performance

Measured in warm Period 1 CPU-vs-CPU gameplay (1080p output in a 1280 × 720 Mailbox window,
60 Hz vblank, DLSS off, Clang 22.1.8 ThinLTO + PGO, Windows 11, Ryzen 5 7600X, RTX 3060 Ti 8 GB,
NVIDIA driver 621.47):

| Build / Stage | Measurement | 60 Hz Mean | P50 | P5 | `<50 FPS` | `>=60 FPS` | Median GPU Util |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 1 (`0f38baae`) — BDA wide loads + `LaneDemand` | Warm P1, timing off (`237 s`) | 59.0 | 58.9 | 48.0 | 8.44% | 42.62% | 84% |
| Phase 2 (`5e6ba07b`) — `Thread_GpuResolve` CPU pass | Warm P1, timing off (`227 s`) | 66.7 | 64.0 | 53.0 | 3.08% | 65.64% | 94% |
| Phase 2B + Phase 3 (`6526199d` base) — CPU polish + Wave32/DPP/Early-Z | Warm P1 (`174 s`, **with `KYTY_PERF_GPU_TIMING=2` on**) | 66.0 | 65.9 | 56.6 | 0.57% | 81.61% | 94% |

- `6526199d` additionally gates cross-warp `wg_vote` Wave64 demotion behind `KYTY_WAVE64_CS_WGVOTE=1`
  (off by default), keeping multi-vote 64-thread compute shaders in faster dual-half mode while
  preserving the Early-Z, pixel-quad DPP, and zero-barrier Wave32 compute gains.
- Warm gameplay is now primarily GPU-bound (`94%+` RTX 3060 Ti utilization); a clean timing-off
  Period 1 benchmark on `6526199d` is pending.

## Known Issues

- **Jersey cloth clipping**
- **Intermittent View 2 / goal-celebration tiled RGB static**
- **In-game instant-replay glitches** (deferred)
- **Volume normalization / occasional garbled commentary lines**

## Notable Fixes & Optimizations in This Fork

- **Rendering & lighting:**
  - Front-face input follows `SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS` (integer `1/0` instead of float `±1`), fixing dark direct lighting on players and ice (found by Cryan).
  - Readback of GPU-written linear images (`--readback-linear-images true`) fixes ONES outdoor overexposure.
  - Strand-hair, HTile/stencil ownership, transient GC pool clobber, DCC/CMASK color-clear fallback (`KYTY_GPU_COLOR_CLEAR=0`), and single-wave Workgroup LDS synchronization fixes.
  - D16 depth sampled as R16, D32 depth-compare placeholders, BC6H storage-write redirect, and optional FSR1/FSR3 presentation hooks.
- **Commentary audio:**
  - AJM Opus (codec 24) with 2-byte LE length prefix; 2-channel instances decoded as two uncoupled self-delimited mono streams with independent TOC configs.
- **Shader recompiler:**
  - Step A F16 load/pack optimizations (`KYTY_F16_LOAD_OPT=1`, `KYTY_NATIVE_PKRTZ=1`).
  - Decoupled 128-bit `v4uint` grouped BDA loads (`KYTY_BDA_LOAD_GROUPS=1`, `KYTY_BDA_TWO_LOOKUPS=1`, `KYTY_BDA_GROUP_COALESCE=1`, `KYTY_BDA_GROUP_WIDE=1`) and sound `KYTY_LANE_DEMAND=1` half-lane demand tracking (`spirvHalfLanes.cpp`).
  - Zero-barrier Wave64 → native Wave32 compute demotion (`KYTY_WAVE64_CS_NATIVE=1`; cross-warp 2-warp vote path opt-in via `KYTY_WAVE64_CS_WGVOTE=1`).
  - Specialized pixel-quad DPP permutes (`KYTY_PIXEL_QUAD_OPT=1`) with pre-permute EXEC zero-masking and conditional `gl_FragCoord` hoisting.
  - Read-only depth/stencil `EarlyFragmentTests` (`KYTY_EARLY_Z_RO_DEPTH=1`) for `EARLY_Z_THEN_LATE_Z` draws with no occlusion queries or guest writes.
  - Partial-wave reductions, DPP/permlane inactive-lane preservation, workgroup buffer sync, bounded `S_SETPC` jump tables, runtime sample texel offsets, and `KYTY_DBG_LOOP_CAP` runaway-loop protection.
- **Host GPU & CPU pipeline:**
  - Zero-scatter direct SRT refresh (`DirectReadRun` / `SrtWalker`), epoch-versioned thread-local guest-backing and unsafe-page caches, `GetProgramAhead` 2-way MRU + specialization cache, cached static shader codegen key words, and trimmed `Thread_GpuExecute` binding paths.
  - Native indirect draws, read-only buffer and BDA dirty-region caches, `KYTY_GC_KEEP_TILED=1`, deferred readback queues, direct EOP interrupts, and SEH-guarded `RtlVirtualUnwind` in the opt-in CPU stack sampler.

## Running NHL 27

Build `kyty_emulator` (see [Building](#building)), then run from your emulator folder:

```powershell
kyty_emulator.exe --game "D:\PS5_GAMES\NHL27\NHL27_PPSA34063.zar" --screen-width 1280 --screen-height 720 --present-mode Mailbox --vblank-frequency 60 --shader-cache --redzone
```

- You can pass either a `.zar` dump or a directory / `eboot.bin` path to `--game`.
- Add `--readback-linear-images true` when playing **ONES** outdoor mode (defaults to `false` in
  `src/common/emulatorConfig.h`; disabling readback leaves ONES outdoor exposure severely washed out).
- Disable third-party overlay layers if they interfere with Vulkan timing or stability:
  `VK_LOADER_LAYERS_DISABLE=VK_LAYER_RTSS,VK_LAYER_OBS_HOOK`.

### Recommended Environment Variables

Core stability & rendering defaults for NHL 27:

```bat
set KYTY_OUTPUT_1080P=1
set KYTY_DBG_LOOP_CAP=16384
set KYTY_DBG_SKIP_BAD_SHADERS=1
set KYTY_PIPELINE_CACHE_DIRTY=1
set KYTY_SHADER_PREGEN=1
set KYTY_PIXEL_QUAD_CORRECT=1
set KYTY_ROBUST_LOADS=1
set KYTY_ROBUST_ALIGN_RANGE=1
set KYTY_GPU_COLOR_CLEAR=0
set KYTY_FCE_MATERIALIZE=1
set KYTY_NAN_CLAMP=1
set KYTY_SAMPLE_RUNTIME_OFFSETS=1
set KYTY_UNDEF_VGPRS=1
set KYTY_PARTIAL_WAVE_REDUCTION=1
set KYTY_DPP_PRESERVE_INACTIVE=1
set KYTY_WORKGROUP_BUFFER_SYNC=1
set KYTY_UNIFORM_ATOMIC_LOOPS=1
```

> Keep `KYTY_DBG_LOOP_CAP=16384` enabled (do not set to `0`): NHL 27 can occasionally read stale
> transient buffer data during scene transitions, and the loop cap prevents runaway shaders from
> triggering a GPU TDR.

Performance & shader optimization switches (see `docs/claude-nhl27.md` for older flag details):

```bat
set KYTY_NATIVE_FP16=1
set KYTY_F16_LOAD_OPT=1
set KYTY_NATIVE_PKRTZ=1
set KYTY_NATIVE_F16_OPS=0
set KYTY_BDA_LOAD_GROUPS=1
set KYTY_BDA_TWO_LOOKUPS=1
set KYTY_BDA_GROUP_COALESCE=1
set KYTY_BDA_GROUP_WIDE=1
set KYTY_BDA_GROUP_HELPERS=0
set KYTY_LANE_DEMAND=1
set KYTY_FAST_DENORM=1
set KYTY_WAVE64_CS_NATIVE=1
set KYTY_WAVE64_CS_WGVOTE=0
set KYTY_PIXEL_QUAD_OPT=1
set KYTY_EARLY_Z_RO_DEPTH=1
set KYTY_EOP_DIRECT_LABELS=1
set KYTY_NATIVE_INDIRECT=1
set KYTY_READONLY_BUFFERS=1
set KYTY_CLEAR_REGISTER_WIDE=1
set KYTY_BDA_DIRTY_CACHE=1
set KYTY_BDA_DIRTY_REGIONS=1
set KYTY_PROGRAM_RESOURCE_CACHE=1
set KYTY_RESOURCE_MULTI_CACHE=1
set KYTY_RESOURCE_DYNAMIC_DEPS=1
set KYTY_RESOURCE_MEMO_BYPASS=1
set KYTY_SRT_CFG_GATHER=1
set KYTY_SRT_CFG_TRACE=1
set KYTY_SRT_TAPE=1
set KYTY_SRT_CFG_TAPE=1
set KYTY_SRT_CFG_SCHEDULE=1
set KYTY_PM4_CLEAN_BACKING=1
set KYTY_PM4_CLEAN_METADATA=1
set KYTY_PM4_WRITE_DATA_FAST=1
set KYTY_PERF_NO_SYNC_READBACK=1
set KYTY_LDS_NO_READBACK=1
set KYTY_LAZY_SHARED_WRITES=1
set KYTY_PROTECT_SHARED_LOCK=1
set KYTY_CLOCK_WAIT_PREDICT=1
set KYTY_CP_CLEAN_REG_READS=1
set KYTY_CP_SKIP_IDLE_SPIN=1
set KYTY_FALSE_SHARE_ANY_THREAD=1
set KYTY_SPECULATE_DIRTY_READS=0
set KYTY_LABEL_UNCACHED_DIRECT=1
set KYTY_FAST_MINMAX=0
set KYTY_SKIP_BOUNDS_CHECKS=0
set KYTY_LONG_BUFFER_GC_AGE=1
set KYTY_GC_KEEP_TILED=1
set KYTY_READBACK_QUEUE=1
set KYTY_DIRECT_EOP_INTERRUPTS=1
set KYTY_SPARSE_BUFFER_GC=1
set KYTY_FAULT_PARSE_GATE=1
set KYTY_WRITE_COVER_SKIP=1
set KYTY_AGED_WRITEBACK=1
set KYTY_COMPUTE_RESOLVE_AHEAD=1
```

### Useful Diagnostic & Profiling Options

| Variable | What it does |
| --- | --- |
| `KYTY_PERF_GPU_TIMING=2` | Per-shader GPU timing (`NHL27GPU` / `NHL27GPUKINDS` summaries); adds overhead — keep `0` for gameplay |
| `KYTY_PERF_SAMPLE=1` | 1000 Hz host CPU stack sampler (SEH-guarded); pair with `KYTY_DBG_STAGE_STATS=1` |
| `KYTY_DBG_STAGE_STATS=1` | Logs per-stage CPU/GPU pipeline busy & idle breakdown (`NHL27EXECIDLE`) |
| `KYTY_DBG_WAVE64_NATIVE=1` | Logs Wave64 → Wave32 compute demotion decisions (`NHL27W64NATIVE`) |
| `KYTY_DBG_FRAME_DUMP=1` | Press **F2** or **Ctrl+Shift+G** to dump the next frame (command list, image stats, buffers) |
| `KYTY_DBG_FRAME_DUMP_BUF_PS=<hashes>` | Also dump buffers, 3D images, SRT, and push constants for listed pixel shaders |
| `KYTY_DBG_TRACE_CS=<hashes>` | Log bindings for listed compute dispatches |
| `KYTY_DBG_TRACE_WRITES=<addrs>` | Log GPU writes to listed guest addresses |
| `KYTY_DBG_DUMP_SHADERS=<hashes>` | Dump shader binaries and SPIR-V |
| `KYTY_DBG_SKIP_CS` / `KYTY_DBG_SKIP_PS=<hashes>` | Skip shaders for A/B diagnostics |
| `KYTY_SHADER_STORE_STAMP=<tag>` | Namespace the `_PipelineCache` shader store when A/B testing shader changes |

## Building

Builds the same way as upstream KytyPS5: Windows with `clang-cl` + Ninja (Qt 6 is only required if
building the GUI launcher; pass `-DKYTY_BUILD_LAUNCHER=OFF` for `kyty_emulator` and tests alone).
See the [upstream KytyPS5 README](https://github.com/KytyPS5/KytyPS5#building) for Linux, macOS,
and full dependency setup.

Quick Windows CLI build (from an **x64 Native Tools Command Prompt for Visual Studio 2022**):

```powershell
git submodule update --init --recursive
cmake -S . -B _Build/windows -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl -DKYTY_BUILD_LAUNCHER=OFF
cmake --build _Build/windows --target kyty_emulator
```

For maximum gameplay performance, build with Clang 22 + ThinLTO + `-DKYTY_PGO=use` using an NHL 27
gameplay `.profdata` profile (see [`tools/pgo/README.md`](tools/pgo/README.md)).

Run the regression tests:

```powershell
cmake --build _Build/windows --target kyty_tests
ctest --test-dir _Build/windows --output-on-failure
```

## Credits

- [KytyPS5](https://github.com/KytyPS5/KytyPS5) and the original [Kyty](https://github.com/InoriRus/Kyty).
- [pengui07/KytyPS5-nhl](https://github.com/pengui07/KytyPS5-nhl) — NHL 27 performance and rendering foundation.
- Cryan ([GitColeS](https://github.com/GitColeS)) — front-face lighting fix and testing.
- Petr ([petrmolek](https://github.com/petrmolek)) — performance development.
- Toucann ([MrToucann](https://github.com/MrToucann)) — performance development.
- AnyPS5 developers — comparison data on the lighting defect.
- AI-assisted development & verification (OpenAI Codex, Antigravity / Google DeepMind), reviewed and tested by `fozter`.

## License

KytyPS5 is licensed under the [GNU General Public License version 2](LICENSE) (`GPL-2.0-only`).
It is based on the original [Kyty](https://github.com/InoriRus/Kyty) (MIT). Kyty's notice is
preserved in [`LICENSES/Kyty-MIT.txt`](LICENSES/Kyty-MIT.txt). Third-party components remain under
their own licenses.
