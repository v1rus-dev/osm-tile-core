import java.util.Properties

plugins {
    // AGP 9's built-in Kotlin support compiles .kt sources without the separate
    // org.jetbrains.kotlin.android plugin — applying it fails against the new AGP 9 DSL
    // (see https://kotl.in/gradle/agp-built-in-kotlin). Mirrors the conditional guard in
    // the reused :osmtileengine library module's build.gradle.kts.
    alias(libs.plugins.android.application)
}

// Release signing credentials are local-only (see keystore.properties, gitignored) so the
// build stays functional — falling back to an unsigned release build — when the file is absent.
val keystorePropertiesFile = rootProject.file("keystore.properties")
val keystoreProperties = Properties().apply {
    if (keystorePropertiesFile.exists()) {
        keystorePropertiesFile.inputStream().use { load(it) }
    }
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

    signingConfigs {
        if (keystorePropertiesFile.exists()) {
            create("release") {
                storeFile = rootProject.file(keystoreProperties.getProperty("storeFile"))
                storePassword = keystoreProperties.getProperty("storePassword")
                keyAlias = keystoreProperties.getProperty("keyAlias")
                keyPassword = keystoreProperties.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            if (keystorePropertiesFile.exists()) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }
}

dependencies {
    implementation(libs.androidx.appcompat)
    implementation(project(":osmtileengine"))
}
