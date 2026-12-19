// The web page does everything except one thing a web page cannot do on a Mac: look at ANOTHER app's window.
// Two commands, both local only: list the windows, and take a picture of one window.
// Nothing is saved to disk and nothing is sent anywhere; the picture goes straight to the page as bytes.
use serde::Serialize;
use std::io::Cursor;
use tauri::ipc::Response;
use xcap::Window;

#[derive(Serialize)]
struct WinInfo {
    id: u32,
    title: String,
    app: String,
    width: u32,
    height: u32,
}

#[derive(Serialize)]
struct WinList {
    windows: Vec<WinInfo>,
    total: usize,
    allowed: bool,
}

/// macOS only shows other apps' windows to an app that has the Screen Recording permission. Ask for it (the system shows its own dialog).
#[cfg(target_os = "macos")]
fn screen_allowed(ask: bool) -> bool {
    use core_graphics::access::ScreenCaptureAccess;
    let a = ScreenCaptureAccess;
    a.preflight() || (ask && a.request())
}
#[cfg(not(target_os = "macos"))]
fn screen_allowed(_ask: bool) -> bool {
    true
}

#[tauri::command]
fn list_windows() -> Result<WinList, String> {
    let allowed = screen_allowed(true);
    let all = Window::all().map_err(|e| e.to_string())?;
    let total = all.len();
    let mut out = Vec::new();
    for w in all {
        if w.is_minimized().unwrap_or(false) {
            continue;
        }
        let (width, height) = (w.width().unwrap_or(0), w.height().unwrap_or(0));
        if width < 200 || height < 150 {
            continue;
        }
        out.push(WinInfo {
            id: w.id().unwrap_or(0),
            title: w.title().unwrap_or_default(),
            app: w.app_name().unwrap_or_default(),
            width,
            height,
        });
    }
    Ok(WinList { windows: out, total, allowed })
}

/// One picture of one window, as JPEG bytes, no wider than `max_width`.
#[tauri::command]
fn capture_window(id: u32, max_width: u32) -> Result<Response, String> {
    let all = Window::all().map_err(|e| e.to_string())?;
    let w = all
        .into_iter()
        .find(|w| w.id().map(|i| i == id).unwrap_or(false))
        .ok_or_else(|| "window closed".to_string())?;
    let img = w.capture_image().map_err(|e| e.to_string())?;
    let (iw, ih) = (img.width(), img.height());
    if iw == 0 || ih == 0 {
        return Err("empty picture (is Screen Recording allowed for this app?)".into());
    }
    let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
    let rgb = if max_width > 0 && iw > max_width {
        let nh = (ih as f32 * max_width as f32 / iw as f32).round().max(1.0) as u32;
        image::imageops::resize(&rgb, max_width, nh, image::imageops::FilterType::Triangle)
    } else {
        rgb
    };
    let mut buf = Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 85)
        .encode_image(&rgb)
        .map_err(|e| e.to_string())?;
    Ok(Response::new(buf.into_inner()))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![list_windows, capture_window])
        .run(tauri::generate_context!())
        .expect("error while running Face Detect Overlay");
}
