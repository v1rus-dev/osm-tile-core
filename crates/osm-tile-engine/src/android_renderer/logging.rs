#[cfg(target_os = "android")]
use std::ffi::{CString, c_char, c_int};

// Android logcat tag + priority levels — only referenced by the Android log sink.
#[cfg(target_os = "android")]
const LOG_TAG: &str = "OsmTileEngine";
#[cfg(target_os = "android")]
const ANDROID_LOG_DEBUG: c_int = 3;
#[cfg(target_os = "android")]
const ANDROID_LOG_INFO: c_int = 4;
#[cfg(target_os = "android")]
const ANDROID_LOG_WARN: c_int = 5;
#[cfg(target_os = "android")]
const ANDROID_LOG_ERROR: c_int = 6;

#[cfg(target_os = "android")]
#[link(name = "log")]
unsafe extern "C" {
    fn __android_log_write(prio: c_int, tag: *const c_char, text: *const c_char) -> c_int;
}

#[cfg(target_os = "android")]
fn log_android(priority: c_int, message: impl AsRef<str>) {
    let Ok(tag) = CString::new(LOG_TAG) else {
        return;
    };
    let text = message.as_ref().replace('\0', "\\0");
    let Ok(text) = CString::new(text) else {
        return;
    };

    unsafe {
        __android_log_write(priority, tag.as_ptr(), text.as_ptr());
    }
}

// Logging shim: on Android these route to logcat via `__android_log_write`
// (original behavior); off-Android they route to the `log` crate facade.
pub(crate) fn log_debug(message: impl AsRef<str>) {
    #[cfg(target_os = "android")]
    log_android(ANDROID_LOG_DEBUG, message);
    #[cfg(not(target_os = "android"))]
    log::debug!("{}", message.as_ref());
}

pub(crate) fn log_info(message: impl AsRef<str>) {
    #[cfg(target_os = "android")]
    log_android(ANDROID_LOG_INFO, message);
    #[cfg(not(target_os = "android"))]
    log::info!("{}", message.as_ref());
}

pub(crate) fn log_warn(message: impl AsRef<str>) {
    #[cfg(target_os = "android")]
    log_android(ANDROID_LOG_WARN, message);
    #[cfg(not(target_os = "android"))]
    log::warn!("{}", message.as_ref());
}

pub(crate) fn log_error(message: impl AsRef<str>) {
    #[cfg(target_os = "android")]
    log_android(ANDROID_LOG_ERROR, message);
    #[cfg(not(target_os = "android"))]
    log::error!("{}", message.as_ref());
}
