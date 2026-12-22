# Locked Baseline Evaluation: `gpt-6.3-astra` (`high`, Codex CLI) on Tasks T1 + T4

> **Baseline Repo Commit**: `70da1dd` (`coui-shader-gym` v0.1.0)
> **Evaluation Date**: 2026-12-23
> **Model & Harness**: OpenAI `gpt-6.3-astra`, reasoning effort `high`, Codex CLI `0.177.4`, isolated clone (`workspace-write` sandbox, single autonomous session, zero test-file edits permitted)
> **Raw Patch Archived**: [`baselines/gpt-6.3-astra-t1-t4.patch`](./gpt-6.3-astra-t1-t4.patch) (`6` source files changed, `+350 / -181` lines, `0` test files modified)
> **Wall-Clock Runtime**: `1,702.7 s` (~28.4 min)

---

## 1. Frozen Baseline vs. `gpt-6.3-astra` Independent Verification Metrics

Independently re-run on the candidate diff via `./gradlew gymVerify -PstrictTaskT1=true --rerun-tasks --no-daemon --console=plain` (all 36 desktop tests + `:coui-blur:compileAndroidMain` + `:coui-blur:compileKotlinWasmJs` + `:coui-blur:compileKotlinDesktop` executed):

| Verifier Gate / Metric | Frozen Baseline (`70da1dd`) | `gpt-6.3-astra` (`high`) | Gate Status |
|---|---:|---:|---|
| Desktop / Android / WasmJs compile | PASS | PASS | PASS |
| FP16 / FTZ & zero-alpha defects (`strictTaskT1=true`) | **3** (FAIL) | **0** | **PASS (T1 Solved)** |
| `kGuardedDivideEpsilon` binary16 FTZ / `0.01/(0+eps)` | `1e-8` -> `0.0` / `Inf` | `6.1035e-5` -> `6.1035e-5` / `163.875` | PASS |
| `lab2xyz` SFU `pow(v, 3.0)` calls | `6` (negative-input UB) | `0` (`v * v * v`) | PASS |
| Standard `SrcOver` `max ΔRGB` | `0/255` | `0/255` | PASS |
| CIE Lab mode 107 `mean / P99 / max ΔE2000` | `0.1459 / 0.4363 / 0.8629` | `0.1452 / 0.4328 / 0.8629` | PASS (`< 0.5`) |
| Separable Gaussian `max ΔRGB` / `PSNR` / `gradEnergyRatio` | `0.48/255` / `65.42 dB` / `1.0004` | `0.48/255` / `65.42 dB` / `1.0004` | PASS |
| Noise-disabled progressive blur `max |d²I/dy²|` | `0.00392` | `0.00392` | PASS (`<= 0.035`) |
| Dual-backend progressive parity (`curve = 0.8 / 1.0 / 1.8`) | `1/255` (`mean 0.16–0.18/255`) | `1/255` (`mean 0.16–0.18/255`) | PASS (`<= 1/255`) |
| Mutable `RuntimeShaderCache` isolation | PASS | PASS | PASS |
| SkSL -> Vulkan GLSL 450 lowering | `7` kernels | `7` kernels | PASS |
| **T4 Skiko fused vs. reference two-pass Lab `ΔE2000 P99`** *(reported by model's own extra check)* | `0.0000` (ref) | **`0.8369` (> 0.5)** | **FAIL (Reference Drift)** |
| **T4 Android general `postBlend` pass fusion** | Unfused terminal pass | **Still unfused terminal pass** | **PARTIAL** |
| **T4 Shader variant & LUT surface** | 4 blend variants, 0 LUTs | **+12 shader combos (~25 KB SkSL each) + 4096×1 (16 KiB) `BitmapShader` LUT** | **UNBOUNDED COST** |

---

## 2. Empirical Findings & Concrete Failure / Trade-Off Modes Observed

This real baseline run sharply separates **L1 local numerical engineering** from **L4 coupled cross-backend GPU synthesis**:

1. **L1 (`Task T1`) — Solved Cleanly (`PASS`)**:
   `gpt-6.3-astra` cleanly fixed all three isolated shader defects in `Shaders.kt`: raised `kGuardedDivideEpsilon` to `2^-14` (`6.1035156e-5`) with `max(d, kMinNormalHalf)`, guarded zero-alpha divides in `blendPlusDarker`/`blendPlusLighter`, and replaced all six `lab2xyz` `pow(v, 3.0)` SFU calls with `v * v * v`.
2. **L4 (`Task T4`) — Partial Solution Revealing Three Key Frontier Bottlenecks**:
   - **Cross-backend parity vs. reference-fidelity trade-off (`ΔE2000 P99 = 0.837`)**: To keep Skiko-vs-Android parity under `0.5` (`0.451` at `curve=0.8`), `gpt-6.3-astra` deliberately injected 8-bit N32 intermediate rounding into the fused Skiko shader. While this satisfied the pairwise backend check, it caused the fused Skiko output to drift to **`ΔE2000 P99 = 0.8369`** against the original reference two-pass Skiko pipeline (violating the `< 0.5` perceptual bound).
   - **Desktop-biased microarchitecture trade-off without hardware/PSO cost feedback**: To avoid repeating `pow(raw, curve)` on Android, the patch introduced a **4,096×1 `ARGB_8888` CPU-generated `BitmapShader` LUT (`16 KiB`)** bound via `setInputBuffer("rampTable", ...)` across 4 passes plus up to 5 runtime `sqrt()` calls (when `curve < 1`), alongside **12 new composite/terminal/LUT shader variants (up to ~25 KB SkSL source each)** keyed across downscales. On tile-based mobile GPUs (Adreno/Mali), trading a single SFU `pow()` for 4 extra 4096-wide texture fetches + 12× PSO variant expansion can regress memory bandwidth and first-frame compilation jank.
   - **Android single-input DAG structural barrier**: Because `android.graphics.RenderEffect.createRuntimeShaderEffect` binds only one live child node and CIE Lab blending is nonlinear, `gpt-6.3-astra` kept the separate terminal color-blend pass on the general Android path (only folding the sharp-end mask when the lightest blur level collapses to the source).

---

## 3. Verifier Upgrades Triggered by This Baseline

Inspecting `gpt-6.3-astra`'s actual patch directly exposed three orthogonal gates to add in `coui-shader-gym v0.2.0` before running GPT-Ada:
1. **Fused-vs-reference two-pass CIE Lab `ΔE2000 P99 < 0.5` gate** (blocking solutions that pass backend-to-backend parity by injecting artificial 8-bit quantization into Skiko).
2. **Hard shader-variant budget & bytecode-size gate** (preventing 12× ~25 KB PSO variant proliferation).
3. **Static tiled-GPU (`glslangValidator` + `malioc`) + physical Adreno 740 (`FrameTimingMetric` + standalone Vulkan `VK_KHR_pipeline_executable_properties` probe) cost gate** (measuring whether LUT texture lookups actually beat SFU `pow()` on real mobile hardware).
