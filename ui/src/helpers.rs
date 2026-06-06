//! Small DOM / browser helpers shared by all views.

/// `window.location.host`, or `localhost:8080` if we can't
/// reach the DOM (e.g. during SSR or in tests).
pub fn location_host() -> String {
    web_sys::window()
        .and_then(|w| w.location().host().ok())
        .unwrap_or_else(|| "localhost:8080".into())
}
