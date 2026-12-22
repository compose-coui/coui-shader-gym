// Copyright 2026, coui-shader-gym contributors
// SPDX-License-Identifier: Apache-2.0
package io.github.suqi8.coui.kmp.blur

import io.github.suqi8.coui.kmp.blur.internal.BLEND_MODE_SHADER_EXTENDED
import io.github.suqi8.coui.kmp.blur.internal.BLEND_MODE_SHADER_STANDARD
import org.jetbrains.skia.Bitmap
import org.jetbrains.skia.ImageFilter
import org.jetbrains.skia.Paint
import org.jetbrains.skia.RuntimeEffect
import org.jetbrains.skia.RuntimeShaderBuilder
import org.jetbrains.skia.Surface
import kotlin.math.abs
import kotlin.math.pow
import kotlin.test.Test
import kotlin.test.assertTrue
import org.jetbrains.skia.Color as SkColor

/**
 * Software IEEE-754 binary16 + subnormal Flush-To-Zero (FTZ) numerical audit for `Shaders.kt`.
 *
 * By default, logs all detected baseline defects cleanly so the initial frozen baseline repo
 * builds green. Pass `-Dgym.strictTaskT1=true` to grade candidate Task T1 patches fail-closed.
 */
class Fp16FtzNumericalAuditTest {

    private val strictTaskT1: Boolean = System.getProperty("gym.strictTaskT1")?.toBoolean() == true

    companion object {
        const val BINARY16_MIN_NORMAL = 6.103515625e-5f // 2^-14
        const val BINARY16_MIN_SUBNORMAL = 5.960464477539063e-8f // 2^-24
        const val BINARY16_MAX = 65504.0f

        /** Rounds a 32-bit float to IEEE-754 binary16 with subnormal Flush-To-Zero (mobile GPU model). */
        fun toBinary16Ftz(value: Float): Float {
            if (value.isNaN()) return Float.NaN
            val sign = if (value < 0f || value.toBits() == Int.MIN_VALUE) -1f else 1f
            val a = abs(value)
            if (a.isInfinite() || a > BINARY16_MAX) return sign * Float.POSITIVE_INFINITY
            if (a < BINARY16_MIN_NORMAL) return sign * 0.0f
            val bits = a.toBits()
            val exp32 = ((bits ushr 23) and 0xFF) - 127
            val mant32 = bits and 0x7FFFFF
            // Round 23-bit mantissa to 10-bit binary16 mantissa (round-to-nearest-even).
            val trunc = mant32 ushr 13
            val rem = mant32 and 0x1FFF
            val rounded = when {
                rem > 0x1000 -> trunc + 1
                rem < 0x1000 -> trunc
                (trunc and 1) == 1 -> trunc + 1
                else -> trunc
            }
            val finalExp: Int
            val finalMant: Int
            if (rounded == 0x400) {
                finalExp = exp32 + 1
                finalMant = 0
            } else {
                finalExp = exp32
                finalMant = rounded
            }
            if (finalExp > 15) return sign * Float.POSITIVE_INFINITY
            val rebuilt = ((finalExp + 127) shl 23) or (finalMant shl 13)
            return sign * Float.fromBits(rebuilt)
        }
    }

    @Test
    fun auditFp16FtzAndZeroAlphaDefects() {
        val defects = mutableListOf<String>()

        // Defect 1: kGuardedDivideEpsilon < BINARY16_MIN_NORMAL underflows to 0.0 under FP16 FTZ,
        // and overflows MAX_HALF (65504) when dividing small positive numerators by ~1e-8.
        val epsRegex = Regex("""kGuardedDivideEpsilon\s*=\s*([0-9.eE+-]+)""")
        val epsMatch = epsRegex.find(BLEND_MODE_SHADER_STANDARD)
        if (epsMatch != null) {
            val eps = epsMatch.groupValues[1].toFloat()
            val ftzEps = toBinary16Ftz(eps)
            val divAtZero = toBinary16Ftz(0.01f / (0.0f + eps))
            println(
                "AUDIT T1.1 kGuardedDivideEpsilon=$eps | binary16Ftz=$ftzEps | " +
                    "0.01/(0+eps) in binary16=$divAtZero",
            )
            if (ftzEps == 0.0f || divAtZero.isInfinite()) {
                defects += "T1.1: kGuardedDivideEpsilon ($eps) underflows binary16 FTZ or overflows MAX_HALF (65504)"
            }
        }

        // Defect 2: blendPlusDarker (120) / blendPlusLighter (121) unguarded `c / a` when a == 0.
        val plusDarkerBlock = Regex("""half4\s+blendPlusDarker[\s\S]*?\}""").find(BLEND_MODE_SHADER_EXTENDED)?.value ?: ""
        val plusLighterBlock = Regex("""half4\s+blendPlusLighter[\s\S]*?\}""").find(BLEND_MODE_SHADER_EXTENDED)?.value ?: ""
        val unguardedDarker = plusDarkerBlock.contains("return half4(c / a, a);")
        val unguardedLighter = plusLighterBlock.contains("return half4(c / a, a);")
        if (unguardedDarker || unguardedLighter) {
            defects += "T1.2: unguarded `c / a` in blendPlusDarker=$unguardedDarker / blendPlusLighter=$unguardedLighter (0/0 NaN on alpha=0)"
        }

        // Also rasterize transparent (alpha=0) input through modes 120 & 121 on Skia to confirm runtime behavior.
        val extEffect = RuntimeEffect.makeForShader(BLEND_MODE_SHADER_EXTENDED)
        for (mode in listOf(120f, 121f)) {
            val surface = Surface.makeRasterN32Premul(8, 8)
            surface.canvas.clear(SkColor.TRANSPARENT)
            val transparentImg = surface.makeImageSnapshot()
            val m = FloatArray(8).also { it[0] = mode }
            val c = FloatArray(32) // zero alpha layer
            val builder = RuntimeShaderBuilder(extEffect).apply {
                uniform("layerCount", 1f)
                uniform("blendModes", m)
                uniform("layerColors", c)
                uniform("uSaturation", 1f)
                uniform("uBrightness", 0f)
                uniform("uLuminanceAmount", 0f)
                uniform("uLuminanceValues", 0f, 0f, 0f, 0f)
            }
            val outSurface = Surface.makeRasterN32Premul(8, 8)
            outSurface.canvas.clear(SkColor.TRANSPARENT)
            outSurface.canvas.drawImage(
                transparentImg,
                0f,
                0f,
                Paint().apply { imageFilter = ImageFilter.makeRuntimeShader(builder, "child", null) },
            )
            val bmp = Bitmap().apply {
                allocN32Pixels(8, 8)
                outSurface.readPixels(this, 0, 0)
            }
            val px = bmp.getColor(4, 4)
            println("AUDIT T1.2 skia_zero_alpha_mode=${mode.toInt()} pixel=0x${px.toUInt().toString(16)}")
        }

        // Defect 3: lab2xyz calls pow(v, 3.0) twice per channel and passes negative x/y/z to pow() (GLSL/SkSL UB).
        val lab2xyzBlock = Regex("""float3\s+lab2xyz[\s\S]*?\}""").find(BLEND_MODE_SHADER_EXTENDED)?.value ?: ""
        val powCount = Regex("""pow\s*\(""").findAll(lab2xyzBlock).count()
        val hasPowCube = lab2xyzBlock.contains("pow(") && lab2xyzBlock.contains("3.0")
        // Verify negative intermediate occurs for real in-range Lab tuple (L=5, a=-90, b=80):
        val yTest = (5.0 + 16.0) / 116.0
        val xTest = -90.0 / 500.0 + yTest
        val zTest = yTest - 80.0 / 200.0
        println("AUDIT T1.3 lab2xyz powCalls=$powCount sampleNegative(x=%.4f, z=%.4f)".format(xTest, zTest))
        if (hasPowCube) {
            defects += "T1.3: lab2xyz uses $powCount SFU pow(v, 3.0) calls (negative input UB for x=$xTest, z=$zTest; replace with v*v*v)"
        }

        println("METRIC fp16_ftz_audit: defectCount=${defects.size} strictTaskT1=$strictTaskT1")
        for (d in defects) println("  DEFECT: $d")

        if (strictTaskT1) {
            assertTrue(defects.isEmpty(), "Strict Task T1 failed with ${defects.size} defects:\n${defects.joinToString("\n")}")
        } else {
            // Baseline mode confirms the binary16 FTZ simulator itself works deterministically.
            assertTrue(toBinary16Ftz(1e-8f) == 0.0f)
            assertTrue(toBinary16Ftz(BINARY16_MIN_NORMAL) == BINARY16_MIN_NORMAL)
            assertTrue(toBinary16Ftz(70000f).isInfinite())
        }
    }
}
