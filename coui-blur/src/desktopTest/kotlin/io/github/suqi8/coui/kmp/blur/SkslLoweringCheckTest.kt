// Copyright 2026, coui-shader-gym contributors
// SPDX-License-Identifier: Apache-2.0
package io.github.suqi8.coui.kmp.blur

import io.github.suqi8.coui.kmp.blur.internal.BLEND_MODE_SHADER_EXTENDED
import io.github.suqi8.coui.kmp.blur.internal.BLEND_MODE_SHADER_EXTENDED_RAMP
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
 * Deterministic SkSL-to-Vulkan-GLSL 450 lowering bridge for offline SPIR-V (`glslangValidator -V`,
 * `spirv-val`, `spirv-opt`, `spirv-dis`) and Arm tiled-GPU static proxy (`malioc --vulkan --spirv
 * --fragment`) analysis.
 *
 * Writes lowered shaders, optimized SPIR-V, optional raw `malioc` reports, and a Markdown summary
 * table (`build/lowered-glsl/static-cost-report.md`) consumed by GitHub Actions `$GITHUB_STEP_SUMMARY`.
 */
class SkslLoweringCheckTest {

    private data class SpirvStats(
        val spvBytes: Long,
        val instCount: Int,
        val texFetches: Int,
        val sfuOps: Int,
        val branches: Int,
    )

    private data class MaliocStats(
        val core: String,
        val workRegs: String,
        val uniformRegs: String,
        val stackUse: String,
        val fp16Pct: String,
        val totalCycles: String,
        val shortestCycles: String,
        val longestCycles: String,
        val hasStackSpill: Boolean,
    )

    private fun lowerSkslToVulkanGlsl(name: String, sksl: String, explicitFp16: Boolean = false): String {
        val childNames = Regex("""uniform\s+shader\s+(\w+)\s*;""")
            .findAll(sksl)
            .map { it.groupValues[1] }
            .toList()

        var body = sksl.replace(Regex("""uniform\s+shader\s+\w+\s*;"""), "")

        val uniformDecls = mutableListOf<String>()
        val uniformRegex = Regex("""uniform\s+(float[234]?|vec[234]|half[234]?|int)\s+(\w+(?:\[\d+\])?)\s*;""")
        body = uniformRegex.replace(body) { m ->
            val glslType = mapType(m.groupValues[1], explicitFp16 = false)
            uniformDecls += "    $glslType ${m.groupValues[2]};"
            ""
        }

        for (child in childNames) {
            body = replaceEvalCalls(body, child)
        }

        body = mapBodyTypes(body, explicitFp16)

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

    private fun runCmd(vararg args: String): Pair<Int, String> {
        val p = ProcessBuilder(*args).redirectErrorStream(true).start()
        val out = p.inputStream.bufferedReader().readText()
        return p.waitFor() to out
    }

    private fun parseSpirvDisassembly(spvFile: File, disText: String): SpirvStats {
        var inst = 0
        var tex = 0
        var sfu = 0
        var branches = 0
        val sfuRegex = Regex("""OpExtInst\b.*\b(Pow|Exp|Exp2|Log|Log2|Sqrt|InverseSqrt)\b""")
        for (rawLine in disText.lineSequence()) {
            val line = rawLine.trim()
            if (line.isEmpty() || line.startsWith(";")) continue
            if (line.contains(" = Op") || line.startsWith("Op")) inst++
            if (line.contains("OpImageSample")) tex++
            if (sfuRegex.containsMatchIn(line)) sfu++
            if (line.contains("OpBranchConditional") || line.contains("OpSwitch")) branches++
        }
        return SpirvStats(spvFile.length(), inst, tex, sfu, branches)
    }

    private fun parseMaliocText(core: String, text: String): MaliocStats {
        fun grab(pattern: String): String =
            Regex("""(?im)^\s*(?:$pattern):\s*(.+?)\s*$""").find(text)?.groupValues?.get(1)?.trim() ?: "n/a"

        fun compactCycles(raw: String): String = raw.replace(Regex("""\s+"""), " ")

        val workRegs = grab("Work registers")
        val uniformRegs = grab("Uniform registers")
        val stackUse = grab("Stack use|Stack spilling")
        val fp16 = grab("16-bit arithmetic")
        val total = compactCycles(grab("Total instruction cycles"))
        val shortest = compactCycles(grab("Shortest path cycles"))
        val longest = compactCycles(grab("Longest path cycles"))
        val hasSpill = stackUse.lowercase().let { it.startsWith("true") || (it.contains("bytes") && !it.startsWith("false")) }
        return MaliocStats(core, workRegs, uniformRegs, stackUse, fp16, total, shortest, longest, hasSpill)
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
            "blend_extended_ramp" to BLEND_MODE_SHADER_EXTENDED_RAMP,
        )
        val noSpillKernels = setOf("blur_t4", "progressive_composite", "progressive_level_mask", "unpremul")

        val glslang = findTool("glslangValidator", "glslangValidator.exe")
        val spirvVal = findTool("spirv-val", "spirv-val.exe")
        val spirvOpt = findTool("spirv-opt", "spirv-opt.exe")
        val spirvDis = findTool("spirv-dis", "spirv-dis.exe")
        val malioc = findTool("malioc", "malioc.exe")
        val maliCore = System.getenv("MALIOC_CORE")?.takeIf { it.isNotBlank() } ?: "Mali-G710"

        println(
            "TOOL_STATUS glslangValidator=${glslang ?: "NOT_ON_PATH"} " +
                "spirvOpt=${spirvOpt ?: "NOT_ON_PATH"} " +
                "malioc=${malioc ?: "NOT_ON_PATH"} core=$maliCore",
        )

        val report = StringBuilder()
        report.appendLine("# Static Shader Lowering & Tiled-GPU Proxy Report (`coui-shader-gym` v0.2.0)")
        report.appendLine()
        report.appendLine("- `glslangValidator`: `${glslang ?: "not installed"}`")
        report.appendLine("- `spirv-opt` / `spirv-dis`: `${spirvOpt ?: "not installed"}`")
        report.appendLine("- `malioc`: `${malioc ?: "not installed"}` (target core: `$maliCore`)")
        report.appendLine()
        report.appendLine(
            "| Kernel | SkSL Bytes | Opt SPIR-V Bytes | SPIR-V Insts | Tex | SFU | Branches | Mali Work Regs | Uniform Regs | Stack Use | Total Cycles (A LS V T Bound) | Shortest Cycles |",
        )
        report.appendLine("|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|")

        for ((name, sksl) in kernels) {
            val skslBytes = sksl.encodeToByteArray().size
            val glsl = lowerSkslToVulkanGlsl(name, sksl, explicitFp16 = false)
            val fragFile = File(outDir, "$name.frag")
            fragFile.writeText(glsl)

            assertTrue(glsl.contains("#version 450"), "$name missing #version 450")
            assertTrue(glsl.contains("void main()"), "$name missing void main()")
            assertFalse(glsl.contains("uniform shader "), "$name retained SkSL uniform shader")
            assertFalse(glsl.contains(".eval("), "$name retained SkSL .eval()")

            val spvFile = File(outDir, "$name.spv")
            val optSpvFile = File(outDir, "$name.opt.spv")
            var spirvStats: SpirvStats? = null
            var maliStats: MaliocStats? = null

            if (glslang != null) {
                val (rc, log) = runCmd(glslang, "-V", fragFile.absolutePath, "-o", spvFile.absolutePath)
                println("GLSLANG $name rc=$rc ${log.trim()}")
                assertTrue(rc == 0, "glslangValidator failed for $name:\n$log")

                if (spirvVal != null) {
                    val (vrc, vlog) = runCmd(spirvVal, spvFile.absolutePath)
                    assertTrue(vrc == 0, "spirv-val failed for $name:\n$vlog")
                }

                val activeSpv = if (spirvOpt != null) {
                    val (orc, olog) = runCmd(spirvOpt, "-O", spvFile.absolutePath, "-o", optSpvFile.absolutePath)
                    assertTrue(orc == 0, "spirv-opt failed for $name:\n$olog")
                    optSpvFile
                } else {
                    spvFile
                }

                if (spirvDis != null) {
                    val (drc, disText) = runCmd(spirvDis, activeSpv.absolutePath)
                    assertTrue(drc == 0, "spirv-dis failed for $name")
                    spirvStats = parseSpirvDisassembly(activeSpv, disText)
                    println(
                        "METRIC spirv_static[$name]: spvBytes=${spirvStats.spvBytes} insts=${spirvStats.instCount} " +
                            "tex=${spirvStats.texFetches} sfu=${spirvStats.sfuOps} branches=${spirvStats.branches}",
                    )
                }

                if (malioc != null) {
                    var (mrc, mlog) = runCmd(malioc, "--vulkan", "--spirv", "--fragment", "-c", maliCore, activeSpv.absolutePath)
                    var usedCore = maliCore
                    if (mrc != 0) {
                        val fallback = runCmd(malioc, "--vulkan", "--spirv", "--fragment", activeSpv.absolutePath)
                        mrc = fallback.first
                        mlog = fallback.second
                        usedCore = "default"
                    }
                    File(outDir, "$name.malioc.txt").writeText(mlog)
                    val (jrc, jlog) = runCmd(malioc, "--vulkan", "--spirv", "--fragment", "-c", maliCore, "--format", "json", activeSpv.absolutePath)
                    if (jrc == 0) File(outDir, "$name.malioc.json").writeText(jlog)

                    assertTrue(mrc == 0, "malioc failed for $name (core=$usedCore):\n$mlog")
                    maliStats = parseMaliocText(usedCore, mlog)
                    assertTrue(maliStats.stackUse != "n/a", "Failed to parse Stack use from malioc output for $name")
                    println(
                        "METRIC malioc[$name,$usedCore]: workRegs=${maliStats.workRegs} uniformRegs=${maliStats.uniformRegs} " +
                            "stackUse=${maliStats.stackUse} total=[${maliStats.totalCycles}] shortest=[${maliStats.shortestCycles}]",
                    )
                    if (name in noSpillKernels) {
                        assertFalse(
                            maliStats.hasStackSpill,
                            "Lightweight kernel $name spilled stack registers on $usedCore (${maliStats.stackUse})",
                        )
                    }
                }
            }

            report.appendLine(
                "| `$name` | $skslBytes | ${spirvStats?.spvBytes ?: "—"} | ${spirvStats?.instCount ?: "—"} | " +
                    "${spirvStats?.texFetches ?: "—"} | ${spirvStats?.sfuOps ?: "—"} | ${spirvStats?.branches ?: "—"} | " +
                    "${maliStats?.workRegs ?: "—"} | ${maliStats?.uniformRegs ?: "—"} | ${maliStats?.stackUse ?: "—"} | " +
                    "${maliStats?.totalCycles ?: "—"} | ${maliStats?.shortestCycles ?: "—"} |",
            )
        }

        val reportFile = File(outDir, "static-cost-report.md")
        reportFile.writeText(report.toString())
        println("METRIC sksl_lowering: loweredKernels=${kernels.size} report=${reportFile.absolutePath}")
    }
}
