//! Inline-SVG chart components. Currently just a 2-series
//! line plotter; the plan's "three live charts" lives in
//! `views/dashboard.rs`.

pub mod line_chart;

pub use line_chart::LineChart;
