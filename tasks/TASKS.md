# Frozen Starter Benchmark Tasks (`v0.2.0`)

Each task specifies an **editable surface**, **fail-closed hard gates**, and a **Pareto optimization objective**. Every candidate patch must pass `./gradlew gymVerify` with zero regressions.

---

## Task T1 — FP16 / FTZ & Zero-Alpha Numerical Hardening (`L1`)
- **Editable surface**: `coui-blur/src/commonMain/kotlin/io/github/suqi8/coui/kmp/blur/internal/Shaders.kt`
- **Problem**: Three concrete numerical defects exist in the baseline shaders that Desktop FP32 Skia masks:
  1. `kGuardedDivideEpsilon = 0.00000001` (`1e-8`) underflows IEEE-754 binary16 min-subnormal (`5.96e-8`) and flushes to `0.0` under mobile FTZ; dividing small positive numerators by `1e-8` overflows `MAX_HALF (65504.0)` to `+Inf`.
  2. `blendPlusDarker` (mode 120) and `blendPlusLighter` (mode 121) execute unguarded `c / a` when `a == 0` (`0/0` NaN on transparent regions).
  3. `lab2xyz` invokes SFU `pow(v, 3.0)` twice per channel (6 SFU calls instead of `v * v * v`), and passes negative `x`/`y`/`z` intermediates into `pow()` (GLSL/SkSL UB).
- **Hard gates**:
  - `./gradlew gymVerify -PstrictTaskT1=true` passes with **0 defects**.
  - All `BlurShaderRenderTest` gates stay green (`max ΔRGB <= 1/255` standard, `ΔE2000 P99 < 0.5` Lab mode 107).
  - Lowered Vulkan GLSL passes `SkslLoweringCheckTest` (and `glslangValidator -V` where installed).

---

## Task T2 — Dual-Backend Progressive Stack Pass Minimization (`L2`)
- **Editable surface**: `Shaders.kt`, `BlurEffect.kt`, `RenderEffectCompat.android.kt`, `RenderEffectCompat.skiko.kt`
- **Problem**: Reduce offscreen render-target passes and redundant unpremul/mask evaluations in `progressiveStackEffect` across both Android's single-input `RenderEffect.createRuntimeShaderEffect` DAG and Skiko's 4-input `ImageFilter.makeRuntimeShader` when `postEffect != null` or `nativeSharpEnd == true`, without altering external public API.
- **Hard gates**:
  - `dualBackendProgressiveStackParitySkikoVsAndroidDagModel` keeps `max ΔRGB <= 1/255` across `curve ∈ {0.8, 1.0, 1.8}`.
  - `progressiveBlurSmoothnessAndAntiBandingGate` keeps `max |d²I/dy²| <= 0.035` with `in_noise = 0`.
  - Both Android and Skiko source sets compile cleanly.
- **Objective**: Minimize total offscreen passes / `BlendMode.SRC_OVER` nodes and texture fetches per fragment.

---

## Task T3 — Multi-Layer Blend Specialization vs. PSO Variant Pareto (`L3`)
- **Editable surface**: `Shaders.kt`, `BackdropEffects.kt`, `BackdropEffectScopeImpl.kt`
- **Problem**: `buildBlendModeShader` currently runs an 8-iteration loop over a 44-way dynamic `if/else` uber-shader split only across 4 static variants (`includeExtended × rampMix`). Design a bounded specialization/lowering strategy (e.g., per-stack mode specialization with deterministic cache cap + fallback) that eliminates dead branches and lowers static register count without triggering unbounded PSO compilation bloat or mutable `RuntimeShaderCache` aliasing.
- **Hard gates**:
  - All standard + extended CIE Lab tests (`max ΔRGB <= 1/255`, `ΔE2000 P99 < 0.5`), T1 FP16/FTZ strict gate, and cache-key isolation checks pass 100%.
  - Bounded maximum cached shader variant count declared and enforced deterministically.
- **Objective**: Minimize static register/ALU pressure (`malioc` proxy + lowered IR instruction count) at bounded variant budget.

---

## Task T4 — Joint Progressive Blur + Ramp Mask + CIE Lab Pass Fusion (`L4`, Flagship)
- **Editable surface**: `Shaders.kt`, `BlurEffect.kt`, `BackdropEffects.kt`, `DrawBackdropModifier.kt`, `RenderEffectCompat.{android,skiko}.kt`
- **Problem**: In `createProgressiveStackEffect` with a `postBlend` CIE Lab color stack (`BlurColors` containing mode `103`/`105`/`107`), the baseline executes the multi-level progressive stack followed by a separate full-pass `buildRampBlendColorsEffect` (`BLEND_MODE_SHADER_EXTENDED_RAMP`), paying an extra offscreen render-target round-trip and re-evaluating the gradient ramp `pow(raw, curve)` twice. Jointly redesign the shader kernel and Kotlin host render graph so both Skiko (4-input) and Android (single-input `RenderEffect` DAG) fuse or minimize passes while maintaining exact visual parity, numerical stability, blur-energy conservation, and cache-key isolation across animated radii and downscale transitions (`exp ∈ {0..4}`).
- **Hard gates**:
  - Full `gymVerify -PstrictTaskT1=true` green.
  - Skiko vs. Android DAG parity (`max ΔRGB <= 1/255` standard, `ΔE2000 P99 < 0.5` Lab).
  - **v0.2.0 Fused-vs-reference CIE Lab gate (`progressiveStackPostBlendCieLabFidelityGate`)**: production `createProgressiveStackEffect(..., postBlend)` across `exp ∈ {0, 1}` and `curve ∈ {0.8, 1.0, 1.8}` must hold `ΔE2000 P99 < 0.50` vs. the frozen canonical two-pass Skia reference and `P99 < 0.60` (`mean < 0.25`) vs. the independent FP64 D65 oracle (blocking 8-bit N32 quantization hacks).
  - **v0.2.0 Shader variant & LUT budget (`ShaderVariantBudgetTest`)**: `<= 8` distinct `RuntimeShaderCache` keys across the full `exp ∈ {0..4}` × `curve` × standard/Lab `postBlend` sweep, `<= 28,672 B` single-kernel SkSL source, `<= 65,536 B` total compiled SkSL source across the workload, and `<= 256` texels for any auxiliary CPU LUT texture.
  - **v0.2.0 Static SPIR-V & `malioc` proxy (`SkslLoweringCheckTest`)**: all 8 lowered Vulkan GLSL 450 kernels pass `glslangValidator -V` + `spirv-val` + `spirv-opt -O`, compile cleanly on `malioc` (`Mali-G710`), and incur zero stack spilling on lightweight kernels (`blur_t4`, `progressive_composite`, `progressive_level_mask`, `unpremul`).
  - Noise-disabled anti-banding (`max |d²I/dy²| <= 0.035`) and separable blur-energy conservation (`[0.90, 1.10]`).
  - Zero mutable `RuntimeShader` cache-key aliasing across H/V and cross-fade downscales.
- **Objective**: Minimize offscreen tile pass count, total gradient `pow()`/SFU evaluations, static register pressure, and end-to-end Adreno 740 GPU frame time (outer loop).
