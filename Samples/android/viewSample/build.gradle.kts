plugins {
    // AGP 9's built-in Kotlin support compiles .kt sources without the separate
    // org.jetbrains.kotlin.android plugin — applying it fails against the new AGP 9 DSL
    // (see https://kotl.in/gradle/agp-built-in-kotlin). Mirrors the conditional guard in
    // the reused :osmtileengine library module's build.gradle.kts.
    alias(libs.plugins.android.application)
}

android {
    namespace = "yegor.cheprasov.osmsample"
    compileSdk = 36

    defaultConfig {
        applicationId = "yegor.cheprasov.osmsample"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
}

dependencies {
    implementation(libs.androidx.appcompat)
    implementation(project(":osmtileengine"))
}
