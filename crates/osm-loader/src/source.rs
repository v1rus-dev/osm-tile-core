use async_trait::async_trait;
use reqwest::header::{ACCEPT, HeaderValue};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Notify, futures::OwnedNotified};

use crate::{FileTileCache, TileError, TileFormat, TileId};

const TILE_USER_AGENT: &str = "osm-tile-engine/0.1";
const TILE_HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const TILE_HTTP_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

#[async_trait]
pub trait TileSource: Send + Sync {
    async fn load_tile(&self, id: TileId) -> Result<Vec<u8>, TileError>;
}

#[derive(Debug, Clone)]
pub struct HttpTileSource {
    url_template: String,
    client: reqwest::Client,
    // Accept header sent per request; chosen by tile format (raster image/* vs
    // vector application/x-protobuf).
    accept: &'static str,
}

impl HttpTileSource {
    /// Creates a raster tile source (raster is the default format).
    pub fn new(url_template: impl Into<String>) -> Result<Self, TileError> {
        Self::with_format(url_template, TileFormat::Raster)
    }

    /// Creates a tile source whose `Accept` header matches the given format.
    pub fn with_format(
        url_template: impl Into<String>,
        format: TileFormat,
    ) -> Result<Self, TileError> {
        let url_template = url_template.into();

        if !url_template.contains("{z}")
            || !url_template.contains("{x}")
            || !url_template.contains("{y}")
        {
            return Err(TileError::InvalidTemplate);
        }

        Ok(Self {
            url_template,
            client: reqwest::Client::builder()
                .user_agent(TILE_USER_AGENT)
                .connect_timeout(TILE_HTTP_CONNECT_TIMEOUT)
                .timeout(TILE_HTTP_REQUEST_TIMEOUT)
                .build()?,
            accept: format.accept_header(),
        })
    }

    pub fn url_template(&self) -> &str {
        &self.url_template
    }

    pub fn tile_url(&self, id: TileId) -> String {
        self.url_template
            .replace("{z}", &id.z.to_string())
            .replace("{x}", &id.x.to_string())
            .replace("{y}", &id.y.to_string())
    }
}

#[async_trait]
impl TileSource for HttpTileSource {
    async fn load_tile(&self, id: TileId) -> Result<Vec<u8>, TileError> {
        let id = id.validate()?;
        let response = self
            .client
            .get(self.tile_url(id))
            .header(ACCEPT, HeaderValue::from_static(self.accept))
            .send()
            .await?;
        let status = response.status();

        if !status.is_success() {
            return Err(TileError::HttpStatus(status));
        }

        Ok(response.bytes().await?.to_vec())
    }
}

#[derive(Debug, Clone)]
pub struct CachedTileSource<S> {
    source: S,
    cache: FileTileCache,
    in_flight: Arc<Mutex<HashMap<TileId, Arc<Notify>>>>,
}

impl<S> CachedTileSource<S> {
    pub fn new(source: S, cache: FileTileCache) -> Self {
        Self {
            source,
            cache,
            in_flight: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn cache(&self) -> &FileTileCache {
        &self.cache
    }

    pub fn source(&self) -> &S {
        &self.source
    }
}

#[async_trait]
impl<S> TileSource for CachedTileSource<S>
where
    S: TileSource,
{
    async fn load_tile(&self, id: TileId) -> Result<Vec<u8>, TileError> {
        let id = id.validate()?;

        if let Some(bytes) = self.cache.get(id).await? {
            return Ok(bytes);
        }

        loop {
            let load_state = self.begin_tile_load(id);
            match load_state {
                // `_guard` cleans up the in-flight entry on Drop, so cancel-safety
                // holds: whether this branch returns normally OR the future is
                // dropped/aborted mid-flight, the entry is removed and followers
                // are woken. (A manual finish call would be skipped on abort,
                // leaking the entry and hanging every later load of this tile.)
                TileLoadState::Leader(_guard) => {
                    let result = async {
                        if let Some(bytes) = self.cache.get(id).await? {
                            return Ok(bytes);
                        }

                        let bytes = self.source.load_tile(id).await?;
                        self.cache.put(id, &bytes).await?;

                        Ok(bytes)
                    }
                    .await;

                    return result;
                }
                TileLoadState::Follower(notified) => {
                    notified.await;
                    if let Some(bytes) = self.cache.get(id).await? {
                        return Ok(bytes);
                    }
                }
            }
        }
    }
}

enum TileLoadState {
    Leader(LeaderGuard),
    Follower(OwnedNotified),
}

/// RAII cleanup for the in-flight coalescing entry held by a Leader load.
///
/// `Drop` runs synchronously on both normal completion and abort/drop of the
/// Leader future, removing the map entry and waking any followers. This is what
/// makes coalescing cancel-safe: without it, an aborted Leader would leak its
/// `in_flight` entry and never call `notify_waiters()`, so every later load of
/// the same tile would become a follower waiting on a notification that never
/// fires.
struct LeaderGuard {
    in_flight: Arc<Mutex<HashMap<TileId, Arc<Notify>>>>,
    id: TileId,
    notify: Arc<Notify>,
}

impl Drop for LeaderGuard {
    fn drop(&mut self) {
        // Tiny critical section (a single map removal), no await under the lock.
        if let Ok(mut in_flight) = self.in_flight.lock() {
            in_flight.remove(&self.id);
        }
        self.notify.notify_waiters();
    }
}

impl<S> CachedTileSource<S> {
    fn begin_tile_load(&self, id: TileId) -> TileLoadState {
        let mut in_flight = self.in_flight.lock().expect("in_flight mutex poisoned");
        if let Some(notify) = in_flight.get(&id) {
            return TileLoadState::Follower(notify.clone().notified_owned());
        }

        let notify = Arc::new(Notify::new());
        in_flight.insert(id, notify.clone());
        TileLoadState::Leader(LeaderGuard {
            in_flight: self.in_flight.clone(),
            id,
            notify,
        })
    }
}

#[cfg(test)]
mod tests;
