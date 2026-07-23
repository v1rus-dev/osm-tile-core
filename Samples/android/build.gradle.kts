plugins {
    // Declared here (apply false) so the plugin version resolves for :viewSample and for the
    // reused :osmtileengine library module, which applies "com.android.library" (and
    // conditionally "org.jetbrains.kotlin.android") without pinning a version itself.
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.android.library) apply false
    alias(libs.plugins.kotlin.android) apply false
}
