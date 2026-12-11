//! Media modalities (`image`, `video`), asset I/O, multipart encoding, and shared media protocol plumbing.

#[cfg(feature = "image")]
pub mod image;
pub mod io;
pub mod multipart;
#[cfg(any(feature = "image", feature = "video"))]
pub mod protocol;
#[cfg(feature = "video")]
pub mod video;
