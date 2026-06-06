//! Models view — list the saved checkpoint files in the
//! server's `models/` directory.

use crate::api::list_models;
use yew::prelude::*;

#[function_component(ModelsList)]
pub fn models_list() -> Html {
    let models = use_state(Vec::<String>::new);
    let status = use_state(|| "loading...".to_string());

    {
        let models = models.clone();
        let status = status.clone();
        use_effect_with((), move |_| {
            wasm_bindgen_futures::spawn_local(async move {
                match list_models().await {
                    Ok(m) => {
                        status.set(format!("{} checkpoint(s)", m.len()));
                        models.set(m);
                    }
                    Err(e) => status.set(format!("err: {e}")),
                }
            });
            || ()
        });
    }

    html! {
        <div class="panel">
            <h2>{ "Saved checkpoints" }</h2>
            <p style="color: #888; font-size: 12px;">{ "Files in the server's model directory." }</p>
            <div class="status">
                <span class="badge">{ (*status).clone() }</span>
            </div>
            <ul>
                { for (*models).iter().map(|m| html!{ <li><code>{ m }</code></li> }) }
            </ul>
        </div>
    }
}
