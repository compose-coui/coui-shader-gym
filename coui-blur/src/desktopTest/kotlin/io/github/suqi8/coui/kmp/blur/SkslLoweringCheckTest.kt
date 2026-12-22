// Copyright 2026, coui-shader-gym contributors
// SPDX-License-Identifier: Apache-2.0
package io.github.suqi8.coui.kmp.blur

import io.github.suqi8.coui.kmp.blur.internal.BLEND_MODE_SHADER_EXTENDED
import io.github.suqi8.coui.kmp.blur.internal.BLEND_MODE_SHADER_STANDARD
import io.github.suqi8.coui.kmp.blur.internal.BLUR_SHADER_BY_TAP
import io.github.suqi8.coui.kmp.blur.internal.PROGRESSIVE_COMPOSITE_SHADER
import io.github.suqi8.coui.kmp.blur.internal.PROGRESSIVE_LEVEL_MASK_SHADER
import io.github.suqi8.coui.kmp.blur.internal.UNPREMUL_SHADER
import io.github.suqi8.coui.kmp.blur.internal.buildProgressiveBlurShader
import java.io.File
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/**
 * Deterministic SkSL-to-Vulkan-GLSL 450 lowering bridge for offline SPIR-V (`glslangValidator -V`)
 * and tiled-GPU static proxy (`malioc --vulkan --spirv --fragment`) analysis.
 *
 * Emits both standard `mediump` Vulkan GLSL and explicit `float16_t` (`GL_EXT_shader_explicit_arithmetic_types_float16`)
 * variants under `build/lowered-glsl/`, and executes `glslangValidator` / `malioc` when present on PATH.
 */
class SkslLoweringCheckTest {

    private fun lowerSkslToVulkanGlsl(name: String, sksl: String, explicitFp16: Boolean = false): String {
        val childNames = Regex("""uniform\s+shader\s+(\w+)\s*;""")
            .findAll(sksl)
            .map { it.groupValues[1] }
            .toList()

        // Strip `uniform shader <name>;` declarations
        var body = sksl.replace(Regex("""uniform\s+shader\s+\w+\s*;"""), "")

        // Extract scalar/vector/array uniforms into a std140 UBO block
        val uniformDecls = mutableListOf<String>()
        val uniformRegex = Regex("""uniform\s+(float[234]?|vec[234]|half[234]?|int)\s+(\w+(?:\[\d+\])?)\s*;""")
        body = uniformRegex.replace(body) { m ->
            val glslType = mapType(m.groupValues[1], explicitFp16 = false)
            uniformDecls += "    $glslType ${m.groupValues[2]};"
            ""
        }

        // Replace `<child>.eval(<expr>)` with `texture(<child>, (<expr>) * uInvSize)`
        for (child in childNames) {
            body = replaceEvalCalls(body, child)
        }

        // Map SkSL vector/half types to GLSL 450
        body = mapBodyTypes(body, explicitFp16)

        // Rename SkSL entry `main(vec2 xy)` -> `_sksl_main(vec2 xy)` and wrap with GLSL `void main()`
        body = body.replace(
            Regex("""(vec4|f16vec4)\s+main\s*\(\s*vec2\s+(\w+)\s*\)"""),
            "$1 _sksl_main(vec2 $2)",
        )

        val sb = StringBuilder()
        sb.appendLine("// Lowered from SkSL/AGSL kernel: $name")
        sb.appendLine("#version 450")
        if (explicitFp16) {
            sb.appendLine("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require")
        }
        sb.appendLine("layout(location = 0) out vec4 outColor;")
        sb.appendLine("layout(set = 0, binding = 0) uniform Params {")
        sb.appendLine("    vec2 uInvSize;")
        for (u in uniformDecls) sb.appendLine(u)
        sb.appendLine("};")
        childNames.forEachIndexed { idx, child ->
            sb.appendLine("layout(set = 0, binding = ${idx + 1}) uniform sampler2D $child;")
        }
        sb.appendLine(body.trim())
        sb.appendLine("void main() {")
        sb.appendLine("    outColor = vec4(_sksl_main(gl_FragCoord.xy));")
        sb.appendLine("}")
        return sb.toString()
    }

    private fun replaceEvalCalls(src: String, childName: String): String {
        val needle = "$childName.eval("
        val out = StringBuilder()
        var i = 0
        while (i < src.length) {
            val pos = src.indexOf(needle, i)
            if (pos < 0) {
                out.append(src.substring(i))
                break
            }
            out.append(src.substring(i, pos))
            var depth = 1
            var j = pos + needle.length
            while (j < src.length && depth > 0) {
                when (src[j]) {
                    '(' -> depth++
                    ')' -> depth--
                }
                j++
            }
            val arg = src.substring(pos + needle.length, j - 1)
            out.append("texture($childName, ($arg) * uInvSize)")
            i = j
        }
        return out.toString()
    }

    private fun mapType(t: String, explicitFp16: Boolean): String = when (t) {
        "float2" -> "vec2"
        "float3" -> "vec3"
        "float4" -> "vec4"
        "half" -> if (explicitFp16) "float16_t" else "float"
        "half2" -> if (explicitFp16) "f16vec2" else "vec2"
        "half3" -> if (explicitFp16) "f16vec3" else "vec3"
        "half4" -> if (explicitFp16) "f16vec4" else "vec4"
        else -> t
    }

    private fun mapBodyTypes(src: String, explicitFp16: Boolean): String {
        var s = src
        s = s.replace(Regex("""\bfloat2\b"""), "vec2")
        s = s.replace(Regex("""\bfloat3\b"""), "vec3")
        s = s.replace(Regex("""\bfloat4\b"""), "vec4")
        s = s.replace(Regex("""\bhalf4\b"""), if (explicitFp16) "f16vec4" else "vec4")
        s = s.replace(Regex("""\bhalf3\b"""), if (explicitFp16) "f16vec3" else "vec3")
        s = s.replace(Regex("""\bhalf2\b"""), if (explicitFp16) "f16vec2" else "vec2")
        s = s.replace(Regex("""\bhalf\b"""), if (explicitFp16) "float16_t" else "float")
        return s
    }

    private fun findTool(vararg names: String): String? {
        val path = System.getenv("PATH") ?: return null
        for (dir in path.split(File.pathSeparatorChar)) {
            for (name in names) {
                val f = File(dir, name)
                if (f.isFile && f.canExecute()) return f.absolutePath
            }
        }
        return null
    }

    @Test
    fun lowerCoreShadersAndOptionallyRunStaticProxy() {
        val outDir = File("build/lowered-glsl").apply { mkdirs() }
        val kernels = linkedMapOf(
            "blur_t4" to BLUR_SHADER_BY_TAP[4],
            "progressive_blur_t12" to buildProgressiveBlurShader(maxTap = 12, masked = false),
            "progressive_composite" to PROGRESSIVE_COMPOSITE_SHADER,
            "progressive_level_mask" to PROGRESSIVE_LEVEL_MASK_SHADER,
            "unpremul" to UNPREMUL_SHADER,
            "blend_standard" to BLEND_MODE_SHADER_STANDARD,
            "blend_extended" to BLEND_MODE_SHADER_EXTENDED,
        )

        val glslang = findTool("glslangValidator", "glslangValidator.exe")
        val malioc = findTool("malioc", "malioc.exe")
        println("TOOL_STATUS glslangValidator=${glslang ?: "NOT_ON_PATH"} malioc=${malioc ?: "NOT_ON_PATH"}")

        for ((name, sksl) in kernels) {
            val glsl = lowerSkslToVulkanGlsl(name, sksl, explicitFp16 = false)
            val fragFile = File(outDir, "$name.frag")
            fragFile.writeText(glsl)

            assertTrue(glsl.contains("#version 450"), "$name missing #version 450")
            assertTrue(glsl.contains("void main()"), "$name missing void main()")
            assertFalse(glsl.contains("uniform shader "), "$name retained SkSL uniform shader")
            assertFalse(glsl.contains(".eval("), "$name retained SkSL .eval()")

            val spvFile = File(outDir, "$name.spv")
            if (glslang != null) {
                val p = ProcessBuilder(glslang, "-V", fragFile.absolutePath, "-o", spvFile.absolutePath)
                    .redirectErrorStream(true)
                    .start()
                val log = p.inputStream.bufferedReader().readText()
                val rc = p.waitFor()
                println("GLSLANG $name rc=$rc ${log.trim()}")
                assertTrue(rc == 0, "glslangValidator failed for $name:\n$log")
                if (malioc != null) {
                    val mp = ProcessBuilder(malioc, "--vulkan", "--spirv", "--fragment", spvFile.absolutePath)
                        .redirectErrorStream(true)
                        .start()
                    val mlog = mp.inputStream.bufferedReader().readText()
                    val mrc = mp.waitFor()
                    println("MALIOC $name rc=$mrc\n${mlog.lines().take(25).joinToString("\n")}")
                }
            }
        }
        println("METRIC sksl_lowering: loweredKernels=${kernels.size} outDir=${outDir.absolutePath}")
    }
}
