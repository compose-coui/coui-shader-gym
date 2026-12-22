// Copyright 2026, coui-shader-gym contributors
// SPDX-License-Identifier: Apache-2.0

val strictT1Prop: String =
    (findProperty("strictTaskT1")?.toString() ?: System.getProperty("gym.strictTaskT1") ?: "false")

allprojects {
    tasks.withType<Test>().configureEach {
        testLogging {
            showStandardStreams = true
            events("passed", "failed", "skipped")
        }
        systemProperty("gym.strictTaskT1", strictT1Prop)
    }
}

tasks.register("gymVerify") {
    group = "verification"
    description = "Runs the headless inner-loop shader verification suite (multi-target compile + Skia raster/numerical/lowering tests)."
    dependsOn(
        ":coui-shader:compileKotlinDesktop",
        ":coui-blur:compileKotlinDesktop",
        ":coui-squircle:compileKotlinDesktop",
        ":coui-blur:compileKotlinWasmJs",
        ":coui-blur:desktopTest",
        ":coui-squircle:desktopTest",
    )
    if (file("local.properties").exists() || System.getenv("ANDROID_HOME") != null || System.getenv("ANDROID_SDK_ROOT") != null) {
        dependsOn(":coui-blur:compileAndroidMain")
    }
}
