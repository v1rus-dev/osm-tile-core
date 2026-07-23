pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "osm-tile-core-android-samples"

include(":viewSample")
include(":osmtileengine")
project(":osmtileengine").projectDir = file("../../mobile/android")
