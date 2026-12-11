//! MiniMax provider (`minimax::provider()`).

use crate::provider::{AuthSource, Provider};

pub const DEFAULT_BASE_URL: &str = "https://api.minimax.io/v1";

/// Build the MiniMax provider targeting `https://api.minimax.io/v1` (images) and `https://api.minimax.io` (video)
/// with `MINIMAX_API_KEY`.
pub fn provider() -> Provider {
    let builder = Provider::builder("minimax")
        .base_url(DEFAULT_BASE_URL)
        .auth(AuthSource::bearer_env(["MINIMAX_API_KEY"]));

    #[cfg(feature = "image")]
    let builder = builder.api(crate::protocols::minimax_images::api());

    #[cfg(feature = "video")]
    let builder = builder.api(crate::protocols::minimax_video::api().with(|o| {
        o.base_url = Some(crate::protocols::minimax_video::DEFAULT_BASE_URL.to_owned());
    }));

    builder
        .build()
        .expect("minimax provider definition is valid")
}
