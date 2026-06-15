//! Top-level `App` component — left nav + main panel +
//! status bar.

use crate::api::get_text;
use crate::views::{Dashboard, Leaderboard, MatchView, MemoryInspector, ModelsList, ParetoView, RuntimeView};
use yew::prelude::*;

/// The seven views the user can switch between.
#[derive(Clone, Debug, PartialEq)]
pub enum View {
    /// Training dashboard.
    Dashboard,
    /// Swarm / match view.
    Match,
    /// Per-agent leaderboard.
    Leaderboard,
    /// NSGA-II Pareto front (fitness vs novelty).
    Pareto,
    /// Memory graph inspector.
    Memory,
    /// Saved models.
    Models,
    /// Runtime sandbox status (`GET /api/runtime/status`).
    Runtime,
}

#[function_component(App)]
pub fn app() -> Html {
    let view = use_state(|| View::Dashboard);
    let on_select = {
        let view = view.clone();
        Callback::from(move |v: View| view.set(v))
    };
    let health = use_state(|| "?".to_string());

    {
        let health = health.clone();
        use_effect_with((), move |_| {
            wasm_bindgen_futures::spawn_local(async move {
                match get_text("/api/health").await {
                    Ok(s) => health.set(s),
                    Err(e) => health.set(format!("err: {e}")),
                }
            });
            || ()
        });
    }

    html! {
        <div class="app">
            <aside class="nav">
                <h1>{ "BICERA" }</h1>
                <button class={class_for(View::Dashboard, &view)} onclick={let cb = on_select.clone(); Callback::from(move |_| cb.emit(View::Dashboard))}>{ "Dashboard" }</button>
                <button class={class_for(View::Match, &view)} onclick={let cb = on_select.clone(); Callback::from(move |_| cb.emit(View::Match))}>{ "Swarm / Match" }</button>
                <button class={class_for(View::Leaderboard, &view)} onclick={let cb = on_select.clone(); Callback::from(move |_| cb.emit(View::Leaderboard))}>{ "Leaderboard" }</button>
                <button class={class_for(View::Pareto, &view)} onclick={let cb = on_select.clone(); Callback::from(move |_| cb.emit(View::Pareto))}>{ "Pareto" }</button>
                <button class={class_for(View::Memory, &view)} onclick={let cb = on_select.clone(); Callback::from(move |_| cb.emit(View::Memory))}>{ "Memory" }</button>
                <button class={class_for(View::Models, &view)} onclick={let cb = on_select.clone(); Callback::from(move |_| cb.emit(View::Models))}>{ "Models" }</button>
                <button class={class_for(View::Runtime, &view)} onclick={let cb = on_select.clone(); Callback::from(move |_| cb.emit(View::Runtime))}>{ "Runtime" }</button>
                <div style="margin-top: 24px; font-size: 12px; color: #888;">
                    { format!("health: {}", *health) }
                </div>
            </aside>
            <main class="main">
                { match &*view {
                    View::Dashboard => html!{ <Dashboard /> },
                    View::Match => html!{ <MatchView /> },
                    View::Leaderboard => html!{ <Leaderboard /> },
                    View::Pareto => html!{ <ParetoView /> },
                    View::Memory => html!{ <MemoryInspector /> },
                    View::Models => html!{ <ModelsList /> },
                    View::Runtime => html!{ <RuntimeView /> },
                } }
            </main>
        </div>
    }
}

fn class_for(v: View, current: &View) -> String {
    if v == *current { "active".into() } else { "".into() }
}
