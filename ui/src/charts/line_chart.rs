//! Tiny inline-SVG line chart components.
//!
//! `LineChart` plots a series of `(value1, value2)` pairs as
//! two lines on a 600x200 canvas. No external chart crate —
//! the SVG is built with `yew::html`.

use yew::prelude::*;

/// Tiny inline-SVG line chart. `series` is a vector of
/// `(value1, value2)` pairs; the first is plotted in blue and
/// the second in orange on a single 600x200 canvas.
#[function_component(LineChart)]
pub fn line_chart(props: &Props) -> Html {
    let Props { series } = props;
    let w = 600.0_f64;
    let h = 200.0_f64;
    if series.is_empty() {
        return html! { <svg viewBox={format!("0 0 {w} {h}")} width={w.to_string()} height={h.to_string()}><text x="20" y="100" fill="#888">{"no data yet"}</text></svg> };
    }
    let max_v = series
        .iter()
        .map(|&(a, b)| a.max(b))
        .fold(f64::NEG_INFINITY, f64::max)
        .max(1e-3);
    let n = series.len();
    let dx = if n > 1 { w / (n as f64 - 1.0) } else { w };
    let to_path = |pick: fn(&(f64, f64)) -> f64| -> String {
        let mut s = String::new();
        for (i, p) in series.iter().enumerate() {
            let x = (i as f64) * dx;
            let y = h - (pick(p) / max_v) * h;
            s.push_str(&format!("{}{:.1},{:.1}", if i == 0 { "M" } else { " L" }, x, y));
        }
        s
    };
    let path_a = to_path(|p| p.0);
    let path_b = to_path(|p| p.1);
    html! {
        <svg viewBox={format!("0 0 {w} {h}")} width={w.to_string()} height={h.to_string()}>
            <path d={path_a} fill="none" stroke="#88c0d0" stroke-width="2" />
            <path d={path_b} fill="none" stroke="#ebcb8b" stroke-width="2" />
        </svg>
    }
}

/// Props for [`LineChart`].
#[derive(Properties, Clone, PartialEq)]
pub struct Props {
    /// Pairs to plot. The first value is plotted in blue, the
    /// second in orange.
    pub series: Vec<(f64, f64)>,
}
