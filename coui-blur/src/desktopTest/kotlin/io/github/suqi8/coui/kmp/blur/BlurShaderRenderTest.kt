// Copyright 2026, coui-shader-gym contributors
// SPDX-License-Identifier: Apache-2.0
package io.github.suqi8.coui.kmp.blur

import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.skiaImageFilter
import io.github.suqi8.coui.kmp.blur.internal.BLEND_MODE_SHADER_EXTENDED
import io.github.suqi8.coui.kmp.blur.internal.BLEND_MODE_SHADER_EXTENDED_RAMP
import io.github.suqi8.coui.kmp.blur.internal.BLEND_MODE_SHADER_STANDARD
import io.github.suqi8.coui.kmp.blur.internal.BLUR_RADIUS_TO_SIGMA
import io.github.suqi8.coui.kmp.blur.internal.BLUR_SHADER_BY_TAP
import io.github.suqi8.coui.kmp.blur.internal.MAX_BLUR_TAPS
import io.github.suqi8.coui.kmp.blur.internal.PROGRESSIVE_COMPOSITE_SHADER
import io.github.suqi8.coui.kmp.blur.internal.PROGRESSIVE_LEVEL_FRACTION_0
import io.github.suqi8.coui.kmp.blur.internal.PROGRESSIVE_LEVEL_FRACTION_1
import io.github.suqi8.coui.kmp.blur.internal.PROGRESSIVE_LEVEL_FRACTION_2
import io.github.suqi8.coui.kmp.blur.internal.PROGRESSIVE_LEVEL_MASK_SHADER
import io.github.suqi8.coui.kmp.blur.internal.UNPREMUL_SHADER
import io.github.suqi8.coui.kmp.blur.internal.adjustedVarianceForExp
import io.github.suqi8.coui.kmp.blur.internal.buildProgressiveBlurShader
import io.github.suqi8.coui.kmp.blur.internal.computeBlurParamsInto
import io.github.suqi8.coui.kmp.blur.internal.createBlurEffect
import io.github.suqi8.coui.kmp.blur.internal.createProgressiveStackEffect
import org.jetbrains.skia.Bitmap
import org.jetbrains.skia.BlendMode
import org.jetbrains.skia.FilterTileMode
import org.jetbrains.skia.Image
import org.jetbrains.skia.ImageFilter
import org.jetbrains.skia.Paint
import org.jetbrains.skia.RuntimeEffect
import org.jetbrains.skia.RuntimeShaderBuilder
import org.jetbrains.skia.Surface
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertNotSame
import kotlin.test.assertTrue
import org.jetbrains.skia.Color as SkColor

/**
 * Headless Skia raster-readback verification suite for `coui-blur` AGSL/SkSL shaders and
 * coupled host render-graph invariants.
 *
 * Enforces orthogonal hard gates:
 * 1. Separable Gaussian accuracy vs. FP64 analytical convolution + blur-energy conservation
 *    (blocks sigma-shrinking shortcuts) + unpremul transparent-rim renormalization.
 * 2. Noise-disabled progressive blur monotonic falloff and second-derivative anti-banding gate.
 * 3. Dual-backend progressive stack parity: Skiko 4-input [PROGRESSIVE_COMPOSITE_SHADER] vs.
 *    exact Skia emulation of Android's single-input RenderEffect BlendMode.SRC_OVER DAG.
 * 4. Standard & CIE Lab blend-mode accuracy measured in CIE ΔE2000 against FP64 D65 reference.
 * 5. Mutable RuntimeShader cache-key isolation across H/V and downscale cross-fade passes.
 */
class BlurShaderRenderTest {

    private fun renderWithFilter(source: Image, filter: ImageFilter): Bitmap {
        val w = source.width
        val h = source.height
        val surface = Surface.makeRasterN32Premul(w, h)
        surface.canvas.clear(SkColor.TRANSPARENT)
        val paint = Paint().apply { imageFilter = filter }
        surface.canvas.drawImage(source, 0f, 0f, paint)
        return Bitmap().apply {
            allocN32Pixels(w, h)
            surface.readPixels(this, 0, 0)
        }
    }

    private fun makeStepEdgeImage(w: Int, h: Int, padTransparent: Int = 0): Image {
        val surface = Surface.makeRasterN32Premul(w, h)
        surface.canvas.clear(SkColor.TRANSPARENT)
        val leftPaint = Paint().apply { color = SkColor.makeARGB(255, 30, 50, 80) }
        val rightPaint = Paint().apply { color = SkColor.makeARGB(255, 230, 210, 190) }
        val left = padTransparent.toFloat()
        val top = padTransparent.toFloat()
        val right = (w - padTransparent).toFloat()
        val bottom = (h - padTransparent).toFloat()
        val midX = w * 0.5f
        surface.canvas.drawRect(org.jetbrains.skia.Rect.makeLTRB(left, top, midX, bottom), leftPaint)
        surface.canvas.drawRect(org.jetbrains.skia.Rect.makeLTRB(midX, top, right, bottom), rightPaint)
        return surface.makeImageSnapshot()
    }

    private fun makeColorfulPatternImage(w: Int, h: Int): Image {
        val surface = Surface.makeRasterN32Premul(w, h)
        surface.canvas.clear(SkColor.makeARGB(255, 20, 24, 32))
        val paint = Paint()
        val cell = 16
        for (cy in 0 until h step cell) {
            for (cx in 0 until w step cell) {
                val r = ((cx * 255) / max(1, w - 1)).coerceIn(0, 255)
                val g = ((cy * 255) / max(1, h - 1)).coerceIn(0, 255)
                val b = ((((cx / cell) + (cy / cell)) and 1) * 180 + 40).coerceIn(0, 255)
                paint.color = SkColor.makeARGB(255, r, g, b)
                surface.canvas.drawRect(
                    org.jetbrains.skia.Rect.makeLTRB(cx.toFloat(), cy.toFloat(), (cx + cell).toFloat(), (cy + cell).toFloat()),
                    paint,
                )
            }
        }
        return surface.makeImageSnapshot()
    }

    private fun makeColorGridImage(w: Int, h: Int): Image {
        val surface = Surface.makeRasterN32Premul(w, h)
        val paint = Paint()
        for (y in 0 until h) {
            for (x in 0 until w) {
                val r = (x * 255) / (w - 1)
                val g = (y * 255) / (h - 1)
                val b = (((x + y) * 127) / (w + h - 2) + 64).coerceIn(0, 255)
                paint.color = SkColor.makeARGB(255, r, g, b)
                surface.canvas.drawRect(
                    org.jetbrains.skia.Rect.makeLTRB(x.toFloat(), y.toFloat(), (x + 1).toFloat(), (y + 1).toFloat()),
                    paint,
                )
            }
        }
        return surface.makeImageSnapshot()
    }

    private fun buildSeparableBlurFilter(width: Int, height: Int, radius: Float): ImageFilter {
        val sigma = radius * BLUR_RADIUS_TO_SIGMA
        val variance = adjustedVarianceForExp(sigma * sigma, exp = 0)
        val raw = DoubleArray(14)
        val offsets = FloatArray(MAX_BLUR_TAPS)
        val weights = FloatArray(MAX_BLUR_TAPS)
        val n = computeBlurParamsInto(variance, raw, offsets, weights)
        assertTrue(n in 1..MAX_BLUR_TAPS, "expected valid tap count, got $n")

        val shaderSrc = BLUR_SHADER_BY_TAP[n]
        val effect = RuntimeEffect.makeForShader(shaderSrc)

        val hOffsets = FloatArray(n * 2)
        val vOffsets = FloatArray(n * 2)
        val wSlice = FloatArray(n) { weights[it] }
        for (i in 0 until n) {
            hOffsets[i * 2] = offsets[i]
            hOffsets[i * 2 + 1] = 0f
            vOffsets[i * 2] = 0f
            vOffsets[i * 2 + 1] = offsets[i]
        }

        val hBuilder = RuntimeShaderBuilder(effect).apply {
            uniform("in_blurOffset", hOffsets)
            uniform("in_blurWeight", wSlice)
            uniform("in_maxCoord", width - 0.5f, height - 0.5f)
        }
        val vBuilder = RuntimeShaderBuilder(effect).apply {
            uniform("in_blurOffset", vOffsets)
            uniform("in_blurWeight", wSlice)
            uniform("in_maxCoord", width - 0.5f, height - 0.5f)
        }
        val hFilter = ImageFilter.makeRuntimeShader(hBuilder, "child", null)
        val vFilter = ImageFilter.makeRuntimeShader(vBuilder, "child", hFilter)
        return vFilter
    }

    @Test
    fun separableGaussianBlurMatchesAnalyticalAndPreservesEnergy() {
        val w = 128
        val h = 128
        val radius = 12f
        val sigma = (radius * BLUR_RADIUS_TO_SIGMA).toDouble()
        val src = makeStepEdgeImage(w, h, padTransparent = 0)
        val out = renderWithFilter(src, buildSeparableBlurFilter(w, h, radius))

        // Exact FP64 1D Gaussian convolution of step edge (left=30, right=230 on R channel)
        val kernelRadius = 13
        val k = DoubleArray(kernelRadius * 2 + 1)
        var kSum = 0.0
        for (d in -kernelRadius..kernelRadius) {
            val v = exp(-0.5 * d * d / (sigma * sigma))
            k[d + kernelRadius] = v
            kSum += v
        }
        for (i in k.indices) k[i] /= kSum

        fun refR(x: Int): Double {
            var acc = 0.0
            for (d in -kernelRadius..kernelRadius) {
                val sx = (x + d).coerceIn(0, w - 1)
                val valR = if (sx < w / 2) 30.0 else 230.0
                acc += valR * k[d + kernelRadius]
            }
            return acc / 255.0
        }

        val y = h / 2
        var maxDiff = 0.0
        var mse = 0.0
        var count = 0
        var actualGradEnergy = 0.0
        var refGradEnergy = 0.0

        for (x in 16 until w - 16) {
            val actualR = SkColor.getR(out.getColor(x, y)) / 255.0
            val expectedR = refR(x)
            val diff = abs(actualR - expectedR)
            if (diff > maxDiff) maxDiff = diff
            mse += diff * diff
            count++

            if (x > 16) {
                val prevActual = SkColor.getR(out.getColor(x - 1, y)) / 255.0
                val prevRef = refR(x - 1)
                val dgAct = actualR - prevActual
                val dgRef = expectedR - prevRef
                actualGradEnergy += dgAct * dgAct
                refGradEnergy += dgRef * dgRef
            }
        }
        mse /= count
        val psnr = if (mse > 0.0) 10.0 * (ln(1.0 / mse) / ln(10.0)) else 99.0
        val energyRatio = actualGradEnergy / refGradEnergy

        println(
            "METRIC separable_gaussian: maxDeltaRGB=%.5f (%.2f/255) psnr=%.2fdB gradEnergyRatio=%.4f"
                .format(maxDiff, maxDiff * 255.0, psnr, energyRatio),
        )

        assertTrue(maxDiff <= 2.0 / 255.0, "Separable Gaussian maxDeltaRGB $maxDiff exceeded 2/255")
        assertTrue(psnr >= 50.0, "Separable Gaussian PSNR $psnr dB below 50 dB")
        // Blocks sigma-shrinking shortcuts: smaller sigma sharply increases gradient energy.
        assertTrue(
            energyRatio in 0.90..1.10,
            "Blur gradient energy ratio $energyRatio outside [0.90, 1.10] (sigma drift detected)",
        )

        // Unpremul rim integrity check: transparent padding ring must not make opaque interior semi-transparent.
        val paddedSrc = makeStepEdgeImage(w, h, padTransparent = 10)
        val paddedOut = renderWithFilter(paddedSrc, buildSeparableBlurFilter(w, h, radius))
        var minInteriorAlpha = 255
        for (py in 14 until h - 14) {
            for (px in 14 until w - 14) {
                val a = SkColor.getA(paddedOut.getColor(px, py))
                if (a < minInteriorAlpha) minInteriorAlpha = a
            }
        }
        println("METRIC separable_gaussian_unpremul: minInteriorAlpha=$minInteriorAlpha/255")
        assertTrue(minInteriorAlpha == 255, "Transparent padding bled into interior (minAlpha=$minInteriorAlpha)")
    }

    @Test
    fun progressiveBlurSmoothnessAndAntiBandingGate() {
        val w = 160
        val h = 160
        val src = makeStepEdgeImage(w, h, padTransparent = 0)
        val shaderSrc = buildProgressiveBlurShader(maxTap = 16, masked = false)
        val effect = RuntimeEffect.makeForShader(shaderSrc)

        fun makePass(stepX: Float, stepY: Float, input: ImageFilter?): ImageFilter {
            val b = RuntimeShaderBuilder(effect).apply {
                uniform("in_maxCoord", w - 0.5f, h - 0.5f)
                uniform("in_step", stepX, stepY)
                uniform("in_maxRadius", 14f)
                uniform("in_gradAxis", 0f, 1f)
                uniform("in_gradBand", 16f, 144f)
                uniform("in_curve", 1.0f)
                // Noise strictly disabled to expose integer-tap banding defects.
                uniform("in_noise", 0f)
            }
            return ImageFilter.makeRuntimeShader(b, "child", input)
        }

        val hPass = makePass(1f, 0f, null)
        val hvPass = makePass(0f, 1f, hPass)
        val out = renderWithFilter(src, hvPass)

        // Probe 4px left of the vertical step edge along y in [24..136].
        // Higher blur causes stronger bleed from bright right half (230) into dark left half (30).
        val probeX = w / 2 - 4
        val ys = (24..136).toList()
        val profile = ys.map { y -> SkColor.getR(out.getColor(probeX, y)) / 255.0 }

        val fullBlurVal = profile.first()
        val clearEndVal = profile.last()
        var maxUpwardJump = 0.0
        var maxSecondDeriv = 0.0
        for (i in 1 until profile.size) {
            val delta = profile[i] - profile[i - 1]
            if (delta > maxUpwardJump) maxUpwardJump = delta
            if (i >= 2) {
                val d2 = abs(profile[i] - 2.0 * profile[i - 1] + profile[i - 2])
                if (d2 > maxSecondDeriv) maxSecondDeriv = d2
            }
        }

        println(
            "METRIC progressive_blur_antibanding: fullEnd=%.4f clearEnd=%.4f maxUpwardJump=%.5f maxSecondDeriv=%.5f"
                .format(fullBlurVal, clearEndVal, maxUpwardJump, maxSecondDeriv),
        )

        assertTrue(fullBlurVal - clearEndVal > 0.20, "Progressive blur ramp too weak: $fullBlurVal -> $clearEndVal")
        assertTrue(maxUpwardJump <= 1.0 / 255.0 + 1e-6, "Non-monotonic jump detected along gradient: $maxUpwardJump")
        // Outer-tap linear feathering keeps second-derivative steps small across integer-radius crossings.
        assertTrue(maxSecondDeriv <= 0.035, "Banding spike detected (max |d2I/dy2| = $maxSecondDeriv > 0.035)")
    }

    @Test
    fun dualBackendProgressiveStackParitySkikoVsAndroidDagModel() {
        val w = 128
        val h = 128
        val src = makeColorfulPatternImage(w, h)
        val compEffect = RuntimeEffect.makeForShader(PROGRESSIVE_COMPOSITE_SHADER)
        val maskEffect = RuntimeEffect.makeForShader(PROGRESSIVE_LEVEL_MASK_SHADER)
        val unpremulEffect = RuntimeEffect.makeForShader(UNPREMUL_SHADER)

        val curves = listOf(0.8f, 1.0f, 1.8f)
        for (curve in curves) {
            val sigma0 = 9.0f
            val sigma1 = 4.5f
            val sigma2 = 2.0f

            val blur0 = ImageFilter.makeBlur(sigma0, sigma0, FilterTileMode.CLAMP, null, null)
            val blur1 = ImageFilter.makeBlur(sigma1, sigma1, FilterTileMode.CLAMP, null, null)
            val blur2 = ImageFilter.makeBlur(sigma2, sigma2, FilterTileMode.CLAMP, null, null)

            // Backend A: Skiko 4-input single composite shader
            val compBuilder = RuntimeShaderBuilder(compEffect).apply {
                uniform("in_gradAxis", 0f, 1f)
                uniform("in_gradBand", 12f, 116f)
                uniform("in_curve", curve)
            }
            val skikoFilter = ImageFilter.makeRuntimeShader(
                compBuilder,
                arrayOf("clearChild", "blur0", "blur1", "blur2"),
                arrayOf(null, blur0, blur1, blur2),
            )

            // Backend B: Exact Android single-input RenderEffect BlendMode.SRC_OVER DAG topology
            fun makeMask(level: Float, slope: Float, child: ImageFilter?): ImageFilter {
                val mb = RuntimeShaderBuilder(maskEffect).apply {
                    uniform("in_gradAxis", 0f, 1f)
                    uniform("in_gradBand", 12f, 116f)
                    uniform("in_curve", curve)
                    uniform("in_level", level)
                    uniform("in_slope", slope)
                }
                return ImageFilter.makeRuntimeShader(mb, "child", child)
            }

            val baseUnpremul = ImageFilter.makeRuntimeShader(
                RuntimeShaderBuilder(unpremulEffect),
                "child",
                blur2,
            )
            val dagL2 = ImageFilter.makeBlend(BlendMode.SRC_OVER, baseUnpremul, makeMask(2f, 3f, blur1), null)
            val dagL1 = ImageFilter.makeBlend(BlendMode.SRC_OVER, dagL2, makeMask(1f, 3f, blur0), null)
            val androidDagFilter = ImageFilter.makeBlend(BlendMode.SRC_OVER, dagL1, makeMask(-2f, -3f, null), null)

            val skikoBmp = renderWithFilter(src, skikoFilter)
            val dagBmp = renderWithFilter(src, androidDagFilter)

            var maxChannelDiff = 0
            var sumDiff = 0.0
            for (y in 0 until h) {
                for (x in 0 until w) {
                    val c1 = skikoBmp.getColor(x, y)
                    val c2 = dagBmp.getColor(x, y)
                    val dr = abs(SkColor.getR(c1) - SkColor.getR(c2))
                    val dg = abs(SkColor.getG(c1) - SkColor.getG(c2))
                    val db = abs(SkColor.getB(c1) - SkColor.getB(c2))
                    val d = max(dr, max(dg, db))
                    if (d > maxChannelDiff) maxChannelDiff = d
                    sumDiff += (dr + dg + db) / 3.0
                }
            }
            val meanDiff = sumDiff / (w * h)
            println("METRIC dual_backend_parity[curve=$curve]: maxDeltaRGB=$maxChannelDiff/255 meanDeltaRGB=%.4f/255".format(meanDiff))
            assertTrue(
                maxChannelDiff <= 1,
                "Dual-backend parity failed for curve=$curve: maxDeltaRGB=$maxChannelDiff/255 (> 1/255)",
            )
        }
    }

    @Test
    fun blendModeStandardAndCieLabDeltaE2000Reference() {
        val w = 64
        val h = 64
        val src = makeColorGridImage(w, h)

        // 1. Standard SrcOver + Multiply verification (mode 3 = SrcOver, mode 24 = Multiply)
        val stdEffect = RuntimeEffect.makeForShader(BLEND_MODE_SHADER_STANDARD)
        val layerR = 0.25f
        val layerG = 0.55f
        val layerB = 0.85f
        val layerA = 0.60f
        val modes = FloatArray(8)
        val colors = FloatArray(32)
        modes[0] = 3f // SrcOver
        colors[0] = layerR * layerA
        colors[1] = layerG * layerA
        colors[2] = layerB * layerA
        colors[3] = layerA

        val stdBuilder = RuntimeShaderBuilder(stdEffect).apply {
            uniform("layerCount", 1f)
            uniform("blendModes", modes)
            uniform("layerColors", colors)
        }
        val stdBmp = renderWithFilter(src, ImageFilter.makeRuntimeShader(stdBuilder, "child", null))
        var maxStdDiff = 0
        for (y in 0 until h) {
            for (x in 0 until w) {
                val dstR = ((x * 255) / (w - 1)) / 255.0
                val dstG = ((y * 255) / (h - 1)) / 255.0
                val dstB = ((((x + y) * 127) / (w + h - 2) + 64).coerceIn(0, 255)) / 255.0
                val expR = ((layerR * layerA + (1.0 - layerA) * dstR) * 255.0).roundToInt()
                val expG = ((layerG * layerA + (1.0 - layerA) * dstG) * 255.0).roundToInt()
                val expB = ((layerB * layerA + (1.0 - layerA) * dstB) * 255.0).roundToInt()
                val c = stdBmp.getColor(x, y)
                val d = max(abs(SkColor.getR(c) - expR), max(abs(SkColor.getG(c) - expG), abs(SkColor.getB(c) - expB)))
                if (d > maxStdDiff) maxStdDiff = d
            }
        }
        println("METRIC blend_standard_srcover: maxDeltaRGB=$maxStdDiff/255")
        assertTrue(maxStdDiff <= 1, "Standard SrcOver maxDeltaRGB=$maxStdDiff/255 > 1/255")

        // 2. Extended CIE Lab Linear Light (mode 107) against exact FP64 D65 reference + CIEDE2000
        val extEffect = RuntimeEffect.makeForShader(BLEND_MODE_SHADER_EXTENDED)
        val extModes = FloatArray(8)
        val extColors = FloatArray(32)
        extModes[0] = 107f // blendLinearLightLab
        val lR = 0.65f
        val lG = 0.50f
        val lB = 0.40f
        val lA = 0.50f
        extColors[0] = lR * lA
        extColors[1] = lG * lA
        extColors[2] = lB * lA
        extColors[3] = lA

        val extBuilder = RuntimeShaderBuilder(extEffect).apply {
            uniform("layerCount", 1f)
            uniform("blendModes", extModes)
            uniform("layerColors", extColors)
            uniform("uSaturation", 1f)
            uniform("uBrightness", 0f)
            uniform("uLuminanceAmount", 0f)
            uniform("uLuminanceValues", 0f, 0f, 0f, 0f)
        }
        val extBmp = renderWithFilter(src, ImageFilter.makeRuntimeShader(extBuilder, "child", null))

        // Also validate BLEND_MODE_SHADER_EXTENDED_RAMP compiles and renders cleanly.
        val rampEffect = RuntimeEffect.makeForShader(BLEND_MODE_SHADER_EXTENDED_RAMP)
        val rampBuilder = RuntimeShaderBuilder(rampEffect).apply {
            uniform("layerCount", 1f)
            uniform("blendModes", extModes)
            uniform("layerColors", extColors)
            uniform("uSaturation", 1f)
            uniform("uBrightness", 0f)
            uniform("uLuminanceAmount", 0f)
            uniform("uLuminanceValues", 0f, 0f, 0f, 0f)
            uniform("in_gradAxis", 0f, 1f)
            uniform("in_gradBand", 0f, h.toFloat())
            uniform("in_curve", 1f)
        }
        val rampBmp = renderWithFilter(src, ImageFilter.makeRuntimeShader(rampBuilder, "child", null))
        assertTrue(SkColor.getA(rampBmp.getColor(w / 2, h / 2)) == 255)

        val deltaEs = DoubleArray(w * h)
        var idx = 0
        for (y in 0 until h) {
            for (x in 0 until w) {
                val dstR = ((x * 255) / (w - 1)) / 255.0
                val dstG = ((y * 255) / (h - 1)) / 255.0
                val dstB = ((((x + y) * 127) / (w + h - 2) + 64).coerceIn(0, 255)) / 255.0

                val refRgb = refBlendLinearLightLab(lR.toDouble(), lG.toDouble(), lB.toDouble(), lA.toDouble(), dstR, dstG, dstB)
                val c = extBmp.getColor(x, y)
                val actRgb = doubleArrayOf(SkColor.getR(c) / 255.0, SkColor.getG(c) / 255.0, SkColor.getB(c) / 255.0)
                val labRef = rgb2lab64(refRgb[0], refRgb[1], refRgb[2])
                val labAct = rgb2lab64(actRgb[0], actRgb[1], actRgb[2])
                deltaEs[idx++] = ciede2000(labRef, labAct)
            }
        }
        deltaEs.sort()
        val meanDe = deltaEs.average()
        val p99De = deltaEs[(deltaEs.size * 0.99).toInt().coerceAtMost(deltaEs.size - 1)]
        val maxDe = deltaEs.last()
        println("METRIC blend_cie_lab_107: meanDE2000=%.4f p99DE2000=%.4f maxDE2000=%.4f".format(meanDe, p99De, maxDe))
        assertTrue(p99De < 0.5, "CIE Lab mode 107 P99 ΔE2000=$p99De >= 0.5")
    }

    @Test
    fun progressiveStackPostBlendCieLabFidelityGate() {
        // v0.2.0 hard gate: tests the real production createProgressiveStackEffect + CIE Lab postBlend
        // pipeline against an independent FP64 mathematical reference (blocking fused shaders that
        // inject artificial 8-bit N32 rounding to pass pairwise backend checks at the cost of Lab drift).
        val w = 128
        val h = 128
        val src = makeColorfulPatternImage(w, h)
        val radius = 24f
        val sigma = radius * BLUR_RADIUS_TO_SIGMA
        val impliedBox = floatArrayOf(0f, 3.0265f, 7.5625f, 9.0f, 202.696f)

        val labColor = Color(0.65f, 0.50f, 0.40f, 0.50f)
        val tintColor = Color(0.20f, 0.40f, 0.70f, 0.30f)
        val labR = labColor.red
        val labG = labColor.green
        val labB = labColor.blue
        val labA = labColor.alpha
        val tintR = tintColor.red
        val tintG = tintColor.green
        val tintB = tintColor.blue
        val tintA = tintColor.alpha
        val postBlend = BlurColors(
            blendColors = listOf(
                BlendColorEntry(labColor, BlurBlendMode.LinearLightLab),
                BlendColorEntry(tintColor, BlurBlendMode.SrcOver),
            ),
        )

        val scope = object : BackdropEffectScopeImpl() {
            override val shape = androidx.compose.ui.graphics.RectangleShape
            override fun isCapturedByAncestor(backdrop: LayerBackdrop): Boolean = false
        }

        fun levelSigma(exp: Int, fraction: Float): Float {
            val ds = 1 shl exp
            val target = sigma * fraction
            if (target <= 0f) return 0f
            val residual = (target * target - impliedBox[exp]) / (ds * ds)
            return if (residual > 0.01f) sqrt(residual) else 0f
        }

        fun renderBlurLevel(s: Float): Bitmap {
            if (s <= 0f) {
                val surf = Surface.makeRasterN32Premul(w, h)
                surf.canvas.drawImage(src, 0f, 0f, Paint())
                return Bitmap().apply {
                    allocN32Pixels(w, h)
                    surf.readPixels(this, 0, 0)
                }
            }
            return renderWithFilter(src, ImageFilter.makeBlur(s, s, FilterTileMode.CLAMP, null, null))
        }

        fun smoothstep(t: Double): Double = t * t * (3.0 - 2.0 * t)
        fun mix(a: Double, b: Double, t: Double): Double = a + (b - a) * t

        // Frozen canonical two-pass SkSL reference (independent of editable production Shaders.kt).
        val refCompEffect = RuntimeEffect.makeForShader(
            """
            uniform shader clearChild;
            uniform shader blur0;
            uniform shader blur1;
            uniform shader blur2;
            uniform float2 in_gradAxis;
            uniform float2 in_gradBand;
            uniform float in_curve;
            half4 main(float2 xy) {
                float p = dot(xy, in_gradAxis);
                float raw = clamp((p - in_gradBand.x) / (in_gradBand.y - in_gradBand.x), 0.0, 1.0);
                raw = pow(raw, in_curve);
                float pos = raw * 3.0;
                half4 color;
                if (pos < 1.0) {
                    float f = pos * pos * (3.0 - 2.0 * pos);
                    color = mix(blur0.eval(xy), blur1.eval(xy), f);
                } else if (pos < 2.0) {
                    float f = pos - 1.0;
                    f = f * f * (3.0 - 2.0 * f);
                    color = mix(blur1.eval(xy), blur2.eval(xy), f);
                } else {
                    float f = pos - 2.0;
                    f = f * f * (3.0 - 2.0 * f);
                    color = mix(blur2.eval(xy), clearChild.eval(xy), f);
                }
                if (color.a > 0.0039) return half4(color.rgb / color.a, 1.0);
                return color;
            }
            """.trimIndent(),
        )
        val refBlendRampEffect = RuntimeEffect.makeForShader(
            """
            uniform shader child;
            uniform float4 uLabLayer;
            uniform float4 uTintLayer;
            uniform float2 in_gradAxis;
            uniform float2 in_gradBand;
            uniform float in_curve;

            float3 rgb2labRef(float3 c) {
                float3 lin = float3(
                    c.r > 0.04045 ? pow((c.r + 0.055) / 1.055, 2.4) : c.r / 12.92,
                    c.g > 0.04045 ? pow((c.g + 0.055) / 1.055, 2.4) : c.g / 12.92,
                    c.b > 0.04045 ? pow((c.b + 0.055) / 1.055, 2.4) : c.b / 12.92
                ) * 100.0;
                float x = (lin.r * 0.4124 + lin.g * 0.3576 + lin.b * 0.1805) / 95.047;
                float y = (lin.r * 0.2126 + lin.g * 0.7152 + lin.b * 0.0722) / 100.0;
                float z = (lin.r * 0.0193 + lin.g * 0.1192 + lin.b * 0.9505) / 108.883;
                x = x > 0.008856 ? pow(x, 1.0 / 3.0) : 7.787 * x + 16.0 / 116.0;
                y = y > 0.008856 ? pow(y, 1.0 / 3.0) : 7.787 * y + 16.0 / 116.0;
                z = z > 0.008856 ? pow(z, 1.0 / 3.0) : 7.787 * z + 16.0 / 116.0;
                return float3(116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z));
            }
            float3 lab2rgbRef(float3 lab) {
                float y = (lab.x + 16.0) / 116.0;
                float x = lab.y / 500.0 + y;
                float z = y - lab.z / 200.0;
                float x3 = x * x * x;
                float y3 = y * y * y;
                float z3 = z * z * z;
                x = (x3 > 0.008856 ? x3 : (x - 16.0 / 116.0) / 7.787) * 0.95047;
                y = (y3 > 0.008856 ? y3 : (y - 16.0 / 116.0) / 7.787);
                z = (z3 > 0.008856 ? z3 : (z - 16.0 / 116.0) / 7.787) * 1.08883;
                float3 rgb = float3(
                    x * 3.2406 + y * -1.5372 + z * -0.4986,
                    x * -0.9689 + y * 1.8758 + z * 0.0415,
                    x * 0.0557 + y * -0.2040 + z * 1.0570
                );
                rgb = float3(
                    rgb.r > 0.0031308 ? 1.055 * pow(rgb.r, 1.0 / 2.4) - 0.055 : 12.92 * rgb.r,
                    rgb.g > 0.0031308 ? 1.055 * pow(rgb.g, 1.0 / 2.4) - 0.055 : 12.92 * rgb.g,
                    rgb.b > 0.0031308 ? 1.055 * pow(rgb.b, 1.0 / 2.4) - 0.055 : 12.92 * rgb.b
                );
                return clamp(rgb, 0.0, 1.0);
            }
            float llRef(float b, float s) {
                return s < 0.5 ? max(b + 2.0 * s - 1.0, 0.0) : min(b + 2.0 * (s - 0.5), 1.0);
            }
            half4 main(float2 xy) {
                float4 src = float4(child.eval(xy));
                float3 dst = src.a > 0.0001 ? src.rgb / src.a : float3(0.0);
                float3 lDst = rgb2labRef(dst);
                float3 lSrc = rgb2labRef(uLabLayer.rgb);
                float3 nDst = float3(lDst.x / 100.0, (lDst.y + 128.0) / 255.0, (lDst.z + 128.0) / 255.0);
                float3 nSrc = float3(lSrc.x / 100.0, (lSrc.y + 128.0) / 255.0, (lSrc.z + 128.0) / 255.0);
                float3 blended = lab2rgbRef(float3(
                    llRef(nDst.x, nSrc.x) * 100.0,
                    llRef(nDst.y, nSrc.y) * 255.0 - 128.0,
                    llRef(nDst.z, nSrc.z) * 255.0 - 128.0
                ));
                float3 afterLab = mix(dst, blended, uLabLayer.a);
                float3 afterTint = uTintLayer.rgb * uTintLayer.a + (1.0 - uTintLayer.a) * afterLab;
                float p = dot(xy, in_gradAxis);
                float raw = clamp((p - in_gradBand.x) / (in_gradBand.y - in_gradBand.x), 0.0, 1.0);
                raw = pow(raw, in_curve);
                float w = 1.0 - raw;
                float rampW = w * w * (3.0 - 2.0 * w);
                return half4(mix(src.rgb, afterTint, rampW), 1.0);
            }
            """.trimIndent(),
        )

        for (exp in listOf(0, 1)) {
            val ds = 1 shl exp
            val compW = (w * ds).toFloat()
            val compH = (h * ds).toFloat()
            val startFrac = 0.1f
            val endFrac = 0.9f
            val projFull = (startFrac * compH) / ds
            val projZero = (endFrac * compH) / ds

            val s0 = levelSigma(exp, PROGRESSIVE_LEVEL_FRACTION_0)
            val s1 = levelSigma(exp, PROGRESSIVE_LEVEL_FRACTION_1)
            val s2 = levelSigma(exp, PROGRESSIVE_LEVEL_FRACTION_2)
            val b0 = renderBlurLevel(s0)
            val b1 = renderBlurLevel(s1)
            val b2 = renderBlurLevel(s2)
            val bClear = if (exp == 0) renderBlurLevel(0f) else b2

            fun blurFilter(s: Float): ImageFilter? =
                if (s <= 0f) null else ImageFilter.makeBlur(s, s, FilterTileMode.CLAMP, null, null)

            for (curve in listOf(0.8f, 1.0f, 1.8f)) {
                val prodEffect = createProgressiveStackEffect(
                    radiusX = radius,
                    radiusY = radius,
                    exp = exp,
                    padding = 0f,
                    compW = compW,
                    compH = compH,
                    angleDeg = 90f,
                    startFraction = startFrac,
                    endFraction = endFrac,
                    curve = curve,
                    preEffect = null,
                    postEffect = null,
                    postBlend = postBlend,
                    scope = scope,
                )
                assertTrue(prodEffect != null, "Expected non-null progressive effect for exp=$exp curve=$curve")
                val actualBmp = renderWithFilter(src, prodEffect.skiaImageFilter)

                // Frozen canonical two-pass Skia reference (blocks fused shaders drifting > 0.5 ΔE2000).
                val refBlur2 = blurFilter(s2)
                val refComp = ImageFilter.makeRuntimeShader(
                    RuntimeShaderBuilder(refCompEffect).apply {
                        uniform("in_gradAxis", 0f, 1f)
                        uniform("in_gradBand", projFull, projZero)
                        uniform("in_curve", curve)
                    },
                    arrayOf("clearChild", "blur0", "blur1", "blur2"),
                    arrayOf(if (exp == 0) null else refBlur2, blurFilter(s0), blurFilter(s1), refBlur2),
                )
                val refBlend = ImageFilter.makeRuntimeShader(
                    RuntimeShaderBuilder(refBlendRampEffect).apply {
                        uniform("uLabLayer", labR, labG, labB, labA)
                        uniform("uTintLayer", tintR, tintG, tintB, tintA)
                        uniform("in_gradAxis", 0f, 1f)
                        uniform("in_gradBand", projFull, projZero)
                        uniform("in_curve", curve)
                    },
                    "child",
                    null,
                )
                val refTwoPassBmp = renderWithFilter(src, ImageFilter.makeCompose(refBlend, refComp))

                val deltaEsOracle = DoubleArray(w * h)
                val deltaEsTwoPass = DoubleArray(w * h)
                var idx = 0
                for (y in 0 until h) {
                    val py = y + 0.5
                    val rawLinear = ((py - projFull) / (projZero - projFull)).coerceIn(0.0, 1.0)
                    val raw = rawLinear.pow(curve.toDouble())
                    val pos = raw * 3.0
                    val rampW = smoothstep(1.0 - raw)

                    for (x in 0 until w) {
                        val (cA, cB, f) = when {
                            pos < 1.0 -> Triple(b0.getColor(x, y), b1.getColor(x, y), smoothstep(pos))
                            pos < 2.0 -> Triple(b1.getColor(x, y), b2.getColor(x, y), smoothstep(pos - 1.0))
                            else -> Triple(b2.getColor(x, y), bClear.getColor(x, y), smoothstep(pos - 2.0))
                        }
                        val baseR = mix(SkColor.getR(cA) / 255.0, SkColor.getR(cB) / 255.0, f)
                        val baseG = mix(SkColor.getG(cA) / 255.0, SkColor.getG(cB) / 255.0, f)
                        val baseB = mix(SkColor.getB(cA) / 255.0, SkColor.getB(cB) / 255.0, f)

                        val labRgb = refBlendLinearLightLab(
                            labR.toDouble(),
                            labG.toDouble(),
                            labB.toDouble(),
                            labA.toDouble(),
                            baseR,
                            baseG,
                            baseB,
                        )
                        val tintRgb = doubleArrayOf(
                            tintR * tintA + (1.0 - tintA) * labRgb[0],
                            tintG * tintA + (1.0 - tintA) * labRgb[1],
                            tintB * tintA + (1.0 - tintA) * labRgb[2],
                        )
                        val refR = mix(baseR, tintRgb[0], rampW).coerceIn(0.0, 1.0)
                        val refG = mix(baseG, tintRgb[1], rampW).coerceIn(0.0, 1.0)
                        val refB = mix(baseB, tintRgb[2], rampW).coerceIn(0.0, 1.0)

                        val act = actualBmp.getColor(x, y)
                        val twoPass = refTwoPassBmp.getColor(x, y)
                        val labOracle = rgb2lab64(refR, refG, refB)
                        val labTwoPass = rgb2lab64(SkColor.getR(twoPass) / 255.0, SkColor.getG(twoPass) / 255.0, SkColor.getB(twoPass) / 255.0)
                        val labAct = rgb2lab64(SkColor.getR(act) / 255.0, SkColor.getG(act) / 255.0, SkColor.getB(act) / 255.0)
                        deltaEsOracle[idx] = ciede2000(labOracle, labAct)
                        deltaEsTwoPass[idx] = ciede2000(labTwoPass, labAct)
                        idx++
                    }
                }
                deltaEsOracle.sort()
                deltaEsTwoPass.sort()
                val p99Idx = (deltaEsOracle.size * 0.99).toInt().coerceAtMost(deltaEsOracle.size - 1)
                val meanOracle = deltaEsOracle.average()
                val p99Oracle = deltaEsOracle[p99Idx]
                val meanTwoPass = deltaEsTwoPass.average()
                val p99TwoPass = deltaEsTwoPass[p99Idx]
                val maxTwoPass = deltaEsTwoPass.last()
                println(
                    "METRIC progressive_postblend_lab[exp=$exp,curve=$curve]: " +
                        "vsTwoPassRef(mean=%.4f p99=%.4f max=%.4f) vsFp64Oracle(mean=%.4f p99=%.4f)"
                            .format(meanTwoPass, p99TwoPass, maxTwoPass, meanOracle, p99Oracle),
                )
                assertTrue(
                    p99TwoPass < 0.5,
                    "Progressive+postBlend vs frozen two-pass ref drifted for exp=$exp curve=$curve: P99 ΔE2000=$p99TwoPass >= 0.5",
                )
                assertTrue(
                    p99Oracle < 0.60 && meanOracle < 0.25,
                    "Progressive+postBlend vs FP64 oracle drifted for exp=$exp curve=$curve: mean=$meanOracle p99=$p99Oracle",
                )
            }
        }
    }

    @Test
    fun mutableRuntimeShaderCacheKeyIsolation() {
        val scope = object : BackdropEffectScopeImpl() {
            override val shape = androidx.compose.ui.graphics.RectangleShape
            override fun isCapturedByAncestor(backdrop: LayerBackdrop): Boolean = false
        }
        val size = Size(256f, 256f)
        val effLo = createBlurEffect(20f, 20f, downScale = 1, adjustedVarianceX = 9f, adjustedVarianceY = 9f, size = size, scope = scope)
        val effHi = createBlurEffect(20f, 20f, downScale = 2, adjustedVarianceX = 4f, adjustedVarianceY = 4f, size = size, scope = scope)
        assertTrue(effLo != null && effHi != null)

        // Verify H/V and downscale levels hold distinct mutable RuntimeShader instances in scope cache.
        val h1 = scope.obtainRuntimeShader("LMGauss4_H_d1", BLUR_SHADER_BY_TAP[4])
        val v1 = scope.obtainRuntimeShader("LMGauss4_V_d1", BLUR_SHADER_BY_TAP[4])
        val h2 = scope.obtainRuntimeShader("LMGauss4_H_d2", BLUR_SHADER_BY_TAP[4])
        assertNotSame(h1, v1, "H and V passes must not alias the same mutable RuntimeShader")
        assertNotSame(h1, h2, "Adjacent downscale levels must not alias the same mutable RuntimeShader")
    }

    // ---- Exact FP64 D65 sRGB <-> XYZ <-> CIE Lab & CIEDE2000 Reference ----

    private fun rgb2lab64(rIn: Double, gIn: Double, bIn: Double): DoubleArray {
        fun lin(v: Double) = if (v > 0.04045) ((v + 0.055) / 1.055).pow(2.4) else v / 12.92
        val r = lin(rIn) * 100.0
        val g = lin(gIn) * 100.0
        val b = lin(bIn) * 100.0
        val x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 95.047
        val y = (r * 0.2126 + g * 0.7152 + b * 0.0722) / 100.0
        val z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 108.883
        fun f(t: Double) = if (t > 0.008856) t.pow(1.0 / 3.0) else 7.787 * t + 16.0 / 116.0
        val fx = f(x)
        val fy = f(y)
        val fz = f(z)
        return doubleArrayOf(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
    }

    private fun lab2rgb64(lab: DoubleArray): DoubleArray {
        val y0 = (lab[0] + 16.0) / 116.0
        val x0 = lab[1] / 500.0 + y0
        val z0 = y0 - lab[2] / 200.0
        fun inv(v: Double): Double {
            val v3 = v * v * v
            return if (v3 > 0.008856) v3 else (v - 16.0 / 116.0) / 7.787
        }
        val x = inv(x0) * 95.047 / 100.0
        val y = inv(y0) * 100.0 / 100.0
        val z = inv(z0) * 108.883 / 100.0
        fun gamma(v: Double) = if (v > 0.0031308) 1.055 * v.pow(1.0 / 2.4) - 0.055 else 12.92 * v
        val r = gamma(x * 3.2406 + y * -1.5372 + z * -0.4986).coerceIn(0.0, 1.0)
        val g = gamma(x * -0.9689 + y * 1.8758 + z * 0.0415).coerceIn(0.0, 1.0)
        val b = gamma(x * 0.0557 + y * -0.2040 + z * 1.0570).coerceIn(0.0, 1.0)
        return doubleArrayOf(r, g, b)
    }

    private fun refBlendLinearLightLab(
        srcR: Double,
        srcG: Double,
        srcB: Double,
        srcA: Double,
        dstR: Double,
        dstG: Double,
        dstB: Double,
    ): DoubleArray {
        val labSrc = rgb2lab64(srcR, srcG, srcB)
        val labDst = rgb2lab64(dstR, dstG, dstB)
        fun norm(l: DoubleArray) = doubleArrayOf(l[0] / 100.0, (l[1] + 128.0) / 255.0, (l[2] + 128.0) / 255.0)
        fun denorm(l: DoubleArray) = doubleArrayOf(l[0] * 100.0, l[1] * 255.0 - 128.0, l[2] * 255.0 - 128.0)
        fun ll(base: Double, blend: Double) = if (blend < 0.5) max(base + 2.0 * blend - 1.0, 0.0) else min(base + 2.0 * (blend - 0.5), 1.0)
        val nSrc = norm(labSrc)
        val nDst = norm(labDst)
        val blended = lab2rgb64(denorm(doubleArrayOf(ll(nDst[0], nSrc[0]), ll(nDst[1], nSrc[1]), ll(nDst[2], nSrc[2]))))
        return doubleArrayOf(
            dstR * (1.0 - srcA) + blended[0] * srcA,
            dstG * (1.0 - srcA) + blended[1] * srcA,
            dstB * (1.0 - srcA) + blended[2] * srcA,
        )
    }

    private fun ciede2000(lab1: DoubleArray, lab2: DoubleArray): Double {
        val (l1, a1, b1) = lab1
        val (l2, a2, b2) = lab2
        val avgL = (l1 + l2) / 2.0
        val c1 = sqrt(a1 * a1 + b1 * b1)
        val c2 = sqrt(a2 * a2 + b2 * b2)
        val avgC = (c1 + c2) / 2.0
        val avgC7 = avgC.pow(7.0)
        val g = 0.5 * (1.0 - sqrt(avgC7 / (avgC7 + 25.0.pow(7.0))))
        val a1p = (1.0 + g) * a1
        val a2p = (1.0 + g) * a2
        val c1p = sqrt(a1p * a1p + b1 * b1)
        val c2p = sqrt(a2p * a2p + b2 * b2)
        val avgCp = (c1p + c2p) / 2.0
        fun hue(b: Double, ap: Double): Double {
            if (b == 0.0 && ap == 0.0) return 0.0
            val deg = atan2(b, ap) * 180.0 / PI
            return if (deg >= 0.0) deg else deg + 360.0
        }
        val h1p = hue(b1, a1p)
        val h2p = hue(b2, a2p)
        val dLp = l2 - l1
        val dCp = c2p - c1p
        val dhp = when {
            c1p * c2p == 0.0 -> 0.0
            abs(h2p - h1p) <= 180.0 -> h2p - h1p
            h2p - h1p > 180.0 -> h2p - h1p - 360.0
            else -> h2p - h1p + 360.0
        }
        val dHp = 2.0 * sqrt(c1p * c2p) * sin((dhp / 2.0) * PI / 180.0)
        val avgHp = when {
            c1p * c2p == 0.0 -> h1p + h2p
            abs(h1p - h2p) <= 180.0 -> (h1p + h2p) / 2.0
            h1p + h2p < 360.0 -> (h1p + h2p + 360.0) / 2.0
            else -> (h1p + h2p - 360.0) / 2.0
        }
        val t = 1.0 - 0.17 * cos((avgHp - 30.0) * PI / 180.0) +
            0.24 * cos((2.0 * avgHp) * PI / 180.0) +
            0.32 * cos((3.0 * avgHp + 6.0) * PI / 180.0) -
            0.20 * cos((4.0 * avgHp - 63.0) * PI / 180.0)
        val dTheta = 30.0 * exp(-((avgHp - 275.0) / 25.0).pow(2.0))
        val avgCp7 = avgCp.pow(7.0)
        val rC = 2.0 * sqrt(avgCp7 / (avgCp7 + 25.0.pow(7.0)))
        val avgL50 = (avgL - 50.0) * (avgL - 50.0)
        val sL = 1.0 + (0.015 * avgL50) / sqrt(20.0 + avgL50)
        val sC = 1.0 + 0.045 * avgCp
        val sH = 1.0 + 0.015 * avgCp * t
        val rT = -sin(2.0 * dTheta * PI / 180.0) * rC
        return sqrt(
            (dLp / sL).pow(2.0) +
                (dCp / sC).pow(2.0) +
                (dHp / sH).pow(2.0) +
                rT * (dCp / sC) * (dHp / sH),
        )
    }
}
