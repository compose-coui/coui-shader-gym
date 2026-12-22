# coui-shader-gym

An open, deterministic Apache-2.0 benchmark and verification harness for **joint GPU fragment shader and host render-graph co-synthesis** on tile-based mobile GPUs (TBR on Adreno/Mali, TBDR on Apple) and cross-platform Skia backends (Android, iOS, macOS, JVM Desktop, JsCanvas, WasmJs).

Extracted from the rendering stack of [COUI](https://github.com/suqi8/coui) (`io.github.suqi8.coui.kmp`, Maven Central `v2.3.0`), this repository isolates the embedded AGSL/SkSL shader modules (`coui-shader`, `coui-blur`, `coui-squircle`) and pairs them with a single-command headless verifier (`./gradlew gymVerify`).

---

## Why This Benchmark Exists

Standard shader compilers (`spirv-opt`, driver backends) optimize one fragment kernel in isolation and cannot see or rewrite the stateful host render graph. Achieving 120Hz (8.33 ms/frame) material rendering across heterogeneous platforms requires co-optimizing both together:

1. **Divergent platform API topologies**: Skiko's `ImageFilter.makeRuntimeShader` binds four child inputs (`clearChild`, `blur0..2`) in a single progressive composite pass, whereas Android's `RenderEffect.createRuntimeShaderEffect` accepts only one upstream shader input—forcing a multi-pass `BlendMode.SRC_OVER` DAG (`PROGRESSIVE_LEVEL_MASK_SHADER` + `UNPREMUL_SHADER`), `sigmaToBlurRadius` inversion, and smoothstep complementarity `s(1 - x) = 1 - s(x)`.
2. **Tile-based GPU bandwidth, occupancy & PSO trade-offs**: Fusing multi-scale progressive blur, ramp masks, and CIE Lab color blending into fewer offscreen passes while balancing shader variant count (PSO jank) against register pressure.
3. **Mobile FP16 / FTZ numerical soundness**: Desktop Skia executes SkSL `half` in FP32, hiding mobile `RelaxedPrecision` / binary16 flush-to-zero failures.
4. **Host runtime invariants**: Preventing mutable `RuntimeShaderCache` uniform clobbering across H/V and downscale cross-fade passes and enforcing single-capture / no-self-sampling `LayerBackdrop` rules.

---

## Quickstart (Headless Inner Loop)

Requires JDK 21+. Runs cleanly on headless Linux, macOS, or Windows with no physical GPU or Android emulator required:

```bash
./gradlew gymVerify
```

What `gymVerify` runs:
- Desktop compilation of `:coui-shader`, `:coui-blur`, `:coui-squircle`
- `BlurShaderRenderTest` (headless Skia `Surface.makeRasterN32Premul` raster readback):
  - Separable Gaussian blur vs. FP64 analytical convolution (`max ΔRGB <= 2/255`, `PSNR >= 50 dB`), **gradient-energy conservation gate** (`[0.90, 1.10]` blocking sigma-shrinking shortcuts), and transparent-rim unpremul integrity
  - Noise-disabled (`in_noise = 0`) progressive blur monotonicity & second-derivative anti-banding gate (`max |d²I/dy²| <= 0.035`)
  - Dual-backend progressive stack parity: Skiko 4-input `PROGRESSIVE_COMPOSITE_SHADER` vs. Skia emulation of Android's single-input `BlendMode.SRC_OVER` DAG (`max ΔRGB <= 1/255` across `curve ∈ {0.8, 1.0, 1.8}`)
  - Standard `SrcOver` (`max ΔRGB <= 1/255`) and extended CIE Lab mode `107` (`ΔE2000 P99 < 0.5`) against FP64 D65 reference
  - **v0.2.0 End-to-end `createProgressiveStackEffect + postBlend` CIE Lab fidelity gate** (`exp ∈ {0, 1}`, `curve ∈ {0.8, 1.0, 1.8}`): `ΔE2000 P99 < 0.50` vs. frozen two-pass Skia reference and `P99 < 0.60` vs. independent FP64 D65 oracle (blocking 8-bit N32 rounding hacks)
  - Mutable `RuntimeShaderCache` key isolation across H/V and downscale levels
- **`ShaderVariantBudgetTest` (v0.2.0)**: hard PSO & memory bounds across the full `exp ∈ {0..4}` × `curve` × standard/Lab `postBlend` sweep (`<= 8` distinct shader keys, `<= 28 KiB` single kernel source, `<= 64 KiB` total workload source, `<= 256` texels for auxiliary CPU LUTs)
- `Fp16FtzNumericalAuditTest`: IEEE-754 binary16+FTZ audit (run `-PstrictTaskT1=true` to grade Task T1 fail-closed)
- **`SkslLoweringCheckTest` (v0.2.0)**: Deterministic SkSL -> Vulkan GLSL 450 lowering for 8 core kernels (`build/lowered-glsl/*.frag`), `glslangValidator -V` + `spirv-val` + `spirv-opt -O` + `spirv-dis` IR metrics, and Arm `malioc` (`Mali-G710`) static register/cycle/spill analysis exported to `build/lowered-glsl/static-cost-report.md` (published directly to GitHub Actions Step Summary)
- Existing `SquircleShaderRenderTest` (4,000-sample `AnalyticCorner` coverage `< 0.15` + 60-step diagonal bisection `< 0.25 px`), `LayerBackdropRecordingTest`, and `LayerBackdropSelfSamplingTest`

---

## Benchmark Tasks, Baselines & Static Mali-G710 Profile

- Frozen starter tasks (`T1`–`T4`, `v0.2.0`): see [`tasks/TASKS.md`](./tasks/TASKS.md) and [`tasks/tasks.json`](./tasks/tasks.json)
- Locked `gpt-6.3-astra` baseline evaluation: see [`baselines/gpt-6.3-astra-baseline.md`](./baselines/gpt-6.3-astra-baseline.md)

Baseline static SPIR-V (`glslangValidator` + `spirv-opt -O`) & Arm `malioc v2026.5.0` (`Mali-G710 r0p0`, Valhall, Driver `r56p1-00rel0`) profile measured directly in `ubuntu-latest` CI:

| Kernel | Opt SPIR-V | Insts | Tex | SFU | Branches | Work Regs | Uniform Regs | Stack Use | Total Cycles (`A / LS / V / T / Bound`) |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| `blur_t4` | 2,172 B | 125 | 2 | 0 | 3 | 32 (100%) | 22 (17%) | `false` | `1.76 / 1.00 / 0.00 / 1.00 (A)` |
| `progressive_blur_t12` | 4,564 B | 247 | 4 | 3 | 6 | 32 (100%) | 54 (42%) | `false` | `5.68 / 1.00 / 0.00 / 1.75 (A)` |
| `progressive_composite` | 3,056 B | 174 | 6 | 1 | 4 | 18 (56%) | 24 (18%) | `false` | `0.89 / 1.00 / 0.00 / 0.75 (LS)` |
| `progressive_level_mask` | 2,164 B | 119 | 1 | 1 | 1 | 12 (37%) | 18 (14%) | `false` | `0.61 / 1.00 / 0.00 / 0.12 (LS)` |
| `unpremul` | 1,276 B | 78 | 1 | 0 | 2 | 8 (25%) | 8 (6%) | `false` | `0.30 / 1.00 / 0.00 / 0.12 (LS)` |
| `blend_standard` | 24,952 B | 1,407 | 1 | 3 | 63 | 32 (100%) | 18 (14%) | `false` | `12.81 / 3.00 / 0.00 / 0.12 (A)` |
| `blend_extended` | 75,952 B | 4,295 | 1 | 60 | 216 | 32 (100%) | 114 (89%) | `false` | `25.72 / 3.00 / 0.00 / 0.12 (A)` |
| `blend_extended_ramp` | 76,564 B | 4,323 | 1 | 61 | 216 | 32 (100%) | **122 (95%)** | `false` | **`27.03 / 3.00 / 0.00 / 0.12 (A)`** |

## Architecture Split: Inner Loop vs. Outer Loop

- **Headless Linux Inner Loop** (runnable single-command inside CI or an internal research sandbox): `gymVerify` (Skia raster readback, orthogonal anti-banding/blur-energy/ΔE2000 gates, software binary16+FTZ checks, `skslc`/Vulkan-GLSL -> `glslangValidator` -> `malioc` static cross-vendor tiled-GPU proxy).
- **Asynchronous Hardware Outer Loop** (validated on physical hardware for winning candidates): Android API 33+ real `RenderEffect` vs. Skiko pixel-diff, Snapdragon 8 Gen 2 (Adreno 740) Macrobenchmark `FrameTimingMetric` + Perfetto GPU render slices, and a standalone on-device Vulkan probe (`VK_KHR_pipeline_executable_properties` + explicit `float16_t`).

## License

Apache License 2.0. See [`LICENSE`](./LICENSE).
