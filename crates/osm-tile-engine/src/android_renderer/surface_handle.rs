#[cfg(target_os = "android")]
use std::ffi::c_void;
#[cfg(target_os = "android")]
use std::ptr::NonNull;

#[cfg(target_os = "android")]
use jni::JNIEnv;
#[cfg(target_os = "android")]
use jni::objects::JObject;
// Off-Android the desktop surface is built from any raw-window-handle provider.
#[cfg(not(target_os = "android"))]
use wgpu::rwh::{HasDisplayHandle, HasWindowHandle};

// ---------------------------------------------------------------------------
// Android FFI — only compiled when targeting Android. The `#[link]` blocks
// reference libandroid/liblog, which do not exist on desktop, so they must be
// gated by `target_os` (not by feature): a Linux smoke build of
// `--features android-renderer` excludes them and links the GPU core alone.
// ---------------------------------------------------------------------------
#[cfg(target_os = "android")]
type ANativeWindow = c_void;

#[cfg(target_os = "android")]
#[link(name = "android")]
unsafe extern "C" {
    fn ANativeWindow_fromSurface(
        env: *mut jni::sys::JNIEnv,
        surface: jni::sys::jobject,
    ) -> *mut ANativeWindow;
    fn ANativeWindow_release(window: *mut ANativeWindow);
}

#[cfg(target_os = "android")]
#[derive(Debug)]
pub(crate) struct NativeWindow {
    ptr: NonNull<ANativeWindow>,
}

#[cfg(target_os = "android")]
unsafe impl Send for NativeWindow {}

#[cfg(target_os = "android")]
impl NativeWindow {
    pub(crate) fn from_surface(env: &JNIEnv<'_>, surface: &JObject<'_>) -> Option<Self> {
        let ptr =
            unsafe { ANativeWindow_fromSurface(env.get_native_interface(), surface.as_raw()) };
        NonNull::new(ptr).map(|ptr| Self { ptr })
    }

    pub(crate) fn raw_handle(&self) -> NonNull<c_void> {
        self.ptr.cast()
    }
}

#[cfg(target_os = "android")]
impl Drop for NativeWindow {
    fn drop(&mut self) {
        unsafe { ANativeWindow_release(self.ptr.as_ptr()) };
    }
}

// ---------------------------------------------------------------------------
// Window-handle seam: the wgpu surface is created from a platform-specific
// source. On Android that is the `NativeWindow` built from the JNI Surface; off
// Android it is any raw-window-handle provider (a winit `Window` is plugged in
// by the desktop harness in T-2 — no desktop constructor exists yet).
// ---------------------------------------------------------------------------
#[cfg(not(target_os = "android"))]
pub trait DesktopWindowHandle: HasWindowHandle + HasDisplayHandle + Send {}

#[cfg(not(target_os = "android"))]
impl<T> DesktopWindowHandle for T where T: HasWindowHandle + HasDisplayHandle + Send {}

pub(crate) enum SurfaceSource {
    #[cfg(target_os = "android")]
    Android(NativeWindow),
    #[cfg(not(target_os = "android"))]
    Desktop(Box<dyn DesktopWindowHandle>),
}

impl std::fmt::Debug for SurfaceSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(target_os = "android")]
            SurfaceSource::Android(window) => f.debug_tuple("Android").field(window).finish(),
            #[cfg(not(target_os = "android"))]
            SurfaceSource::Desktop(_) => f.debug_tuple("Desktop").finish(),
        }
    }
}
