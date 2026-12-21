//! The JNI bridge from `com.rawmechatronics.easyscanner.NativeLib` to
//! EasyScanner's engine (`easyscanner-engine`): it only translates Java
//! arguments to the engine's API and its answers back.
//!
//! The app owns one engine handle and calls every function on the same
//! processing thread. Camera planes arrive as direct `ByteBuffer`s and are
//! read in place; the result is written into a caller-owned `float[]`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use easyscanner_engine::{Engine, FrameMeta, YuvFrame};
use jni::JNIEnv;
use jni::objects::{JByteBuffer, JClass, JFloatArray, JLongArray, JString};
use jni::sys::{jint, jlong, jstring};

/// Run `f`, turning an `Err` or a panic into a Java `RuntimeException`.
fn guard<'l, R>(env: &mut JNIEnv<'l>, fallback: R, f: impl FnOnce(&mut JNIEnv<'l>) -> Result<R, String>) -> R {
    let msg = match catch_unwind(AssertUnwindSafe(|| f(&mut *env))) {
        Ok(Ok(v)) => return v,
        Ok(Err(m)) => m,
        Err(p) => p
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "native panic".into()),
    };
    log::error!("{msg}");
    let _ = env.throw_new("java/lang/RuntimeException", msg);
    fallback
}

/// # Safety
/// `handle` must come from `nativeCreate` and not yet be destroyed.
unsafe fn engine<'a>(handle: jlong) -> Result<&'a mut Engine, String> {
    unsafe { (handle as *mut Engine).as_mut() }.ok_or_else(|| "engine handle is null".to_string())
}

fn string_arg(env: &mut JNIEnv, s: &JString) -> Result<String, String> {
    if s.is_null() {
        return Ok(String::new());
    }
    env.get_string(s).map(Into::into).map_err(|e| e.to_string())
}

fn new_string(env: &mut JNIEnv, s: &str) -> Result<jstring, String> {
    env.new_string(s).map(|j| j.into_raw()).map_err(|e| e.to_string())
}

fn buffer<'b>(env: &mut JNIEnv, buf: &JByteBuffer) -> Result<&'b [u8], String> {
    let ptr = env.get_direct_buffer_address(buf).map_err(|e| e.to_string())?;
    let len = env.get_direct_buffer_capacity(buf).map_err(|e| e.to_string())?;
    // SAFETY: a direct buffer's memory stays valid while the Java caller holds
    // the Image it belongs to, i.e. for the duration of this call.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeCreate<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    files_dir: JString<'l>,
) -> jlong {
    #[cfg(target_os = "android")]
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("EasyScanner"));
    guard(&mut env, 0, |env| {
        let dir = PathBuf::from(string_arg(env, &files_dir)?);
        let e = Engine::new(dir)?;
        Ok(Box::into_raw(Box::new(e)) as jlong)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeDestroy<'l>(
    _env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
) {
    if handle != 0 {
        // SAFETY: the handle came from Box::into_raw in nativeCreate.
        drop(unsafe { Box::from_raw(handle as *mut Engine) });
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeConfigure<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    json: JString<'l>,
) {
    guard(&mut env, (), |env| {
        let json = string_arg(env, &json)?;
        unsafe { engine(handle) }?.configure(&json)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeCommand<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    code: jint,
    arg: JString<'l>,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let arg = string_arg(env, &arg)?;
        let msg = unsafe { engine(handle) }?.command(code, &arg);
        new_string(env, &msg)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeMessages<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let msg = unsafe { engine(handle) }?.messages();
        new_string(env, &msg)
    })
}

/// Inertial samples of one `kind` (1 gyroscope rad/s, 2 accelerometer m/s²):
/// `n` timestamps (ns, `SensorEvent.timestamp`) and `3n` floats x, y, z. The
/// app collects them on its sensor thread and hands them over here, on the
/// processing thread, before each frame — the engine is never shared.
#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeImu<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    kind: jint,
    n: jint,
    ts: JLongArray<'l>,
    xyz: JFloatArray<'l>,
) {
    guard(&mut env, (), |env| {
        let n = n.max(0) as usize;
        let have_t = env.get_array_length(&ts).map_err(|e| e.to_string())? as usize;
        let have_v = env.get_array_length(&xyz).map_err(|e| e.to_string())? as usize;
        if have_t < n || have_v < 3 * n {
            return Err(format!("imu batch of {n} in arrays of {have_t} / {have_v}"));
        }
        let mut t = vec![0i64; n];
        let mut v = vec![0f32; 3 * n];
        env.get_long_array_region(&ts, 0, &mut t).map_err(|e| e.to_string())?;
        env.get_float_array_region(&xyz, 0, &mut v).map_err(|e| e.to_string())?;
        unsafe { engine(handle) }?.imu_samples(kind, &t, &v);
        Ok(())
    })
}

/// Process one YUV_420_888 frame (`timestamp_ns`: its sensor timestamp) with
/// what its capture result reported: `exposure_ns` (`SENSOR_EXPOSURE_TIME`),
/// `skew_ns` (`SENSOR_ROLLING_SHUTTER_SKEW`), `duration_ns`
/// (`SENSOR_FRAME_DURATION`), each −1 when not reported
/// (`FrameMeta::from_ns`); with three −1s the frame runs on its timestamp
/// alone, as `Engine::process` runs it. Returns the number of floats
/// written to `out`, or `-needed` when `out` is too small (nothing written).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeProcess<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    y: JByteBuffer<'l>,
    y_stride: jint,
    u: JByteBuffer<'l>,
    v: JByteBuffer<'l>,
    uv_stride: jint,
    uv_pixel_stride: jint,
    width: jint,
    height: jint,
    timestamp_ns: jlong,
    exposure_ns: jlong,
    skew_ns: jlong,
    duration_ns: jlong,
    out: JFloatArray<'l>,
) -> jint {
    guard(&mut env, 0, |env| {
        // negative ints become huge sizes, which the engine refuses
        let frame = YuvFrame {
            width: width as usize,
            height: height as usize,
            y: buffer(env, &y)?,
            y_stride: y_stride as usize,
            u: buffer(env, &u)?,
            v: buffer(env, &v)?,
            uv_stride: uv_stride as usize,
            uv_pixel_stride: uv_pixel_stride as usize,
        };
        let meta = FrameMeta::from_ns(exposure_ns, skew_ns, duration_ns);
        let data = unsafe { engine(handle) }?.process_with(&frame, timestamp_ns, &meta, "analysis")?;
        let cap = env.get_array_length(&out).map_err(|e| e.to_string())? as usize;
        if data.len() > cap {
            return Ok(-(data.len() as jint));
        }
        let n = data.len() as jint;
        env.set_float_array_region(&out, 0, data).map_err(|e| e.to_string())?;
        unsafe { engine(handle) }?.clear_events();
        Ok(n)
    })
}
