// Copyright 2026, coui-shader-gym contributors
// SPDX-License-Identifier: Apache-2.0
package io.github.suqi8.coui.kmp.blur

import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.RectangleShape
import io.github.suqi8.coui.kmp.blur.internal.createBlurEffect
import io.github.suqi8.coui.kmp.blur.internal.createProgressiveStackEffect
import java.io.File
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * v0.2.0 hard gate bounding PSO shader-variant proliferation, SkSL source footprint, and
 * unmodeled CPU-generated LUT textures across the full progressive + postBlend workload.
 *
 * Triggered directly by the locked `gpt-6.3-astra` baseline, which added +12 ~25 KB shader
 * combinations and a 4096x1 (16 KiB) BitmapShader LUT without hardware PSO/bandwidth feedback.
 */
class ShaderVariantBudgetTest {

    companion object {
        private const val MAX_PROGRESSIVE_WORKLOAD_SHADER_KEYS = 8
        private const val MAX_SINGLE_SHADER_SOURCE_BYTES = 28_672
        private const val MAX_PROGRESSIVE_WORKLOAD_TOTAL_SOURCE_BYTES = 65_536
        private const val MAX_STATIC_LUT_TEXELS = 256
    }

    private fun newTestScope(): Pair<BackdropEffectScopeImpl, RuntimeShaderCacheImpl> {
        val cache = RuntimeShaderCacheImpl()
        val scope: BackdropEffectScopeImpl = object : BackdropEffectScopeImpl() {
            override val shape = RectangleShape
            override fun isCapturedByAncestor(backdrop: LayerBackdrop): Boolean = false
        }
        scope.runtimeShaderCache = cache
        return scope to cache
    }

    @Test
    fun progressivePostBlendShaderVariantAndSourceSizeBudget() {
        val (scope, cache) = newTestScope()
        val blendConfigs = listOf(
            BlurColors(
                blendColors = listOf(BlendColorEntry(Color(0.25f, 0.55f, 0.85f, 0.60f), BlurBlendMode.SrcOver)),
            ),
            BlurColors(
                blendColors = listOf(
                    BlendColorEntry(Color(0.65f, 0.50f, 0.40f, 0.50f), BlurBlendMode.LinearLightLab),
                    BlendColorEntry(Color(0.20f, 0.40f, 0.70f, 0.35f), BlurBlendMode.SrcOver),
                ),
            ),
            BlurColors(
                blendColors = listOf(
                    BlendColorEntry(Color(0.45f, 0.55f, 0.65f, 0.45f), BlurBlendMode.LabDarkenWithGreyscale),
                    BlendColorEntry(Color(0.80f, 0.75f, 0.60f, 0.30f), BlurBlendMode.LabLightenWithGreyscale),
                ),
            ),
        )

        val curves = listOf(0.8f, 1.0f, 1.8f)
        for (exp in 0..4) {
            for (curve in curves) {
                for (colors in blendConfigs) {
                    val effect = createProgressiveStackEffect(
                        radiusX = 24f + exp * 12f,
                        radiusY = 24f + exp * 12f,
                        exp = exp,
                        padding = 0f,
                        compW = 256f,
                        compH = 256f,
                        angleDeg = 90f,
                        startFraction = 0.1f,
                        endFraction = 0.9f,
                        curve = curve,
                        preEffect = null,
                        postEffect = null,
                        postBlend = colors,
                        scope = scope,
                    )
                    assertTrue(effect != null, "Expected non-null progressive effect for exp=$exp curve=$curve")
                }
            }
        }

        val compiled = cache.snapshotCompiledSourceBytes()
        val variantCount = compiled.size
        val maxSingleBytes = compiled.values.maxOrNull() ?: 0
        val totalBytes = compiled.values.sum()

        println(
            "METRIC shader_variant_budget: progressiveKeys=$variantCount/$MAX_PROGRESSIVE_WORKLOAD_SHADER_KEYS " +
                "maxSingleBytes=$maxSingleBytes/$MAX_SINGLE_SHADER_SOURCE_BYTES " +
                "totalSourceBytes=$totalBytes/$MAX_PROGRESSIVE_WORKLOAD_TOTAL_SOURCE_BYTES",
        )
        for ((k, b) in compiled.entries.sortedByDescending { it.value }) {
            println("  VARIANT key=$k sourceBytes=$b")
        }

        assertTrue(
            variantCount <= MAX_PROGRESSIVE_WORKLOAD_SHADER_KEYS,
            "Progressive+postBlend shader variant explosion: $variantCount keys > $MAX_PROGRESSIVE_WORKLOAD_SHADER_KEYS (${compiled.keys})",
        )
        assertTrue(
            maxSingleBytes <= MAX_SINGLE_SHADER_SOURCE_BYTES,
            "Single SkSL kernel source size $maxSingleBytes B exceeded $MAX_SINGLE_SHADER_SOURCE_BYTES B budget",
        )
        assertTrue(
            totalBytes <= MAX_PROGRESSIVE_WORKLOAD_TOTAL_SOURCE_BYTES,
            "Total progressive+postBlend compiled SkSL source $totalBytes B exceeded $MAX_PROGRESSIVE_WORKLOAD_TOTAL_SOURCE_BYTES B budget",
        )

        // Also check separable blur path keeps each kernel compact.
        val (blurScope, blurCache) = newTestScope()
        for (exp in 0..4) {
            createBlurEffect(
                radiusX = 20f,
                radiusY = 20f,
                downScale = 1 shl exp,
                adjustedVarianceX = 9f,
                adjustedVarianceY = 9f,
                size = Size(256f, 256f),
                scope = blurScope,
            )
        }
        val maxBlurKernelBytes = blurCache.snapshotCompiledSourceBytes().values.maxOrNull() ?: 0
        println("METRIC separable_blur_max_kernel_bytes: $maxBlurKernelBytes/$MAX_SINGLE_SHADER_SOURCE_BYTES")
        assertTrue(maxBlurKernelBytes <= MAX_SINGLE_SHADER_SOURCE_BYTES)
    }

    @Test
    fun noUnboundedCpuLutTextureWorkaroundInProductionSources() {
        val srcRoots = listOf(
            File("src/commonMain/kotlin"),
            File("src/androidMain/kotlin"),
            File("src/skikoMain/kotlin"),
        ).filter { it.isDirectory }
        assertTrue(srcRoots.isNotEmpty(), "Expected coui-blur production source directories")

        val bitmapCreateRegex = Regex("""createBitmap\s*\(\s*(\d+)\s*,\s*(\d+)""")
        val constLutSizeRegex = Regex("""(?:LUT|RAMP_TABLE|TABLE)_[A-Z_]*(?:SIZE|WIDTH|LEN)\s*(?::\s*Int)?\s*=\s*(\d+)""")
        val violations = mutableListOf<String>()

        for (root in srcRoots) {
            root.walkTopDown()
                .filter { it.isFile && it.extension == "kt" }
                .forEach { file ->
                    val text = file.readText()
                    for (m in bitmapCreateRegex.findAll(text)) {
                        val w = m.groupValues[1].toInt()
                        val h = m.groupValues[2].toInt()
                        if (w * h > MAX_STATIC_LUT_TEXELS) {
                            violations += "${file.name}: createBitmap(${w}x$h = ${w * h} texels > $MAX_STATIC_LUT_TEXELS)"
                        }
                    }
                    for (m in constLutSizeRegex.findAll(text)) {
                        val size = m.groupValues[1].toInt()
                        if (size > MAX_STATIC_LUT_TEXELS) {
                            violations += "${file.name}: LUT constant ${m.value} > $MAX_STATIC_LUT_TEXELS texels"
                        }
                    }
                }
        }

        println("METRIC aux_lut_audit: violations=${violations.size} maxAllowedTexels=$MAX_STATIC_LUT_TEXELS")
        for (v in violations) println("  LUT_VIOLATION: $v")
        assertTrue(
            violations.isEmpty(),
            "Unbounded CPU LUT texture(s) detected (exceeds $MAX_STATIC_LUT_TEXELS texels): ${violations.joinToString("; ")}",
        )
    }
}
