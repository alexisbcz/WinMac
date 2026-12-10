//! The shader translator as a library that a running title loads again (`WINMAC_HOT`, `winmac-gpu`'s
//! `metal::hot`): build this crate after changing the translator, and the title's pipelines are translated
//! anew and swapped in while it runs, without a restart and without the shader cache.
//!
//! What crosses: the console container's bytes and the translation's options in, the translation encoded as
//! the shader cache encodes it ([`codec`]) out. The options go by pointer, so both sides must have the same
//! `Options`; [`abi`] says what this build has, and the title refuses a library whose text differs from its own.

pub mod codec;

use winmac_shader::emit::Options;

/// What the title and the library must agree on: the encoding's fields and the options' fields as `Debug`
/// prints them.
pub fn abi() -> String {
    format!("{}|{:?}", codec::FIELDS, Options::default())
}

/// [`abi`] into `out` (up to `cap` bytes); its full length.
///
/// # Safety
/// `out` is writable for `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn winmac_hot_abi(out: *mut u8, cap: usize) -> usize {
    let text = abi();
    let n = text.len().min(cap);
    // SAFETY: the caller's buffer holds `cap` bytes, and `n` is at most that.
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), out, n) };
    text.len()
}

/// The translation of the container at `container` (`len` bytes) with `*options`, encoded
/// ([`codec::encode`]); the bytes are this library's to free with [`winmac_hot_free`].
///
/// # Safety
/// `container` is readable for `len` bytes, `options` points at an `Options` of this build's layout (the
/// caller checked [`winmac_hot_abi`]), and `out` and `out_len` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn winmac_hot_translate(
    container: *const u8,
    len: usize,
    options: *const Options,
    out: *mut *mut u8,
    out_len: *mut usize,
) {
    // SAFETY: as the caller promises.
    let (container, options) = unsafe { (std::slice::from_raw_parts(container, len), *options) };
    let made = std::panic::catch_unwind(|| winmac_shader::emit::translate_with(container, options))
        .map_err(|_| "the translator panicked".to_owned())
        .and_then(|r| r.map_err(|e| e.to_string()));
    let bytes = codec::encode(&made).into_boxed_slice();
    // SAFETY: the caller's places are writable.
    unsafe {
        *out_len = bytes.len();
        *out = Box::into_raw(bytes).cast::<u8>();
    }
}

/// Frees what [`winmac_hot_translate`] handed out.
///
/// # Safety
/// `bytes` and `len` are what one call of [`winmac_hot_translate`] gave, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn winmac_hot_free(bytes: *mut u8, len: usize) {
    // SAFETY: a box this library made of `len` bytes.
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(bytes, len)) });
}
