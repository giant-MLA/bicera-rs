//! The six views of the SPA.
//!
//! Each view is a `#[function_component]` that owns its
//! local state, talks to the server via the helpers in
//! `crate::api`, and (where relevant) subscribes to the
//! WebSocket event hub.

pub mod dashboard;
pub mod leaderboard;
pub mod match_view;
pub mod memory;
pub mod models;
pub mod pareto;
pub mod runtime;

pub use dashboard::Dashboard;
pub use leaderboard::Leaderboard;
pub use match_view::MatchView;
pub use memory::MemoryInspector;
pub use models::ModelsList;
pub use pareto::ParetoView;
pub use runtime::RuntimeView;
