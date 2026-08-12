use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use tokio::fs;

use super::*;

#[derive(Debug)]
struct CountingTileSource {
    calls: Arc<AtomicUsize>,
    bytes: Vec<u8>,
}

#[async_trait]
impl TileSource for CountingTileSource {
    async fn load_tile(&self, _id: TileId) -> Result<Vec<u8>, TileError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.bytes.clone())
    }
}

#[derive(Debug)]
struct SlowCountingTileSource {
    calls: Arc<AtomicUsize>,
    bytes: Vec<u8>,
    delay: Duration,
}

#[async_trait]
impl TileSource for SlowCountingTileSource {
    async fn load_tile(&self, _id: TileId) -> Result<Vec<u8>, TileError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(self.delay);
        Ok(self.bytes.clone())
    }
}

#[derive(Debug)]
struct AsyncSlowCountingTileSource {
    calls: Arc<AtomicUsize>,
    bytes: Vec<u8>,
    delay: Duration,
}

#[async_trait]
impl TileSource for AsyncSlowCountingTileSource {
    async fn load_tile(&self, _id: TileId) -> Result<Vec<u8>, TileError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        // Async sleep (not thread::sleep) so an aborted leader is dropped
        // while parked at this await point, exercising cancel-safety.
        tokio::time::sleep(self.delay).await;
        Ok(self.bytes.clone())
    }
}

fn temp_cache_dir(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("osm-tile-engine-{}-{}", name, std::process::id()))
}

#[test]
fn builds_tile_url_from_template() {
    let source = HttpTileSource::new("http://localhost/tile/{z}/{x}/{y}.png").unwrap();
    let id = TileId::new(12, 2382, 1305).unwrap();

    assert_eq!(
        source.tile_url(id),
        "http://localhost/tile/12/2382/1305.png"
    );
}

#[test]
fn rejects_template_without_placeholders() {
    assert!(matches!(
        HttpTileSource::new("http://localhost/tile/{z}/{x}.png"),
        Err(TileError::InvalidTemplate)
    ));
}

#[tokio::test]
async fn cached_source_returns_cache_hit_without_calling_source() {
    let root = temp_cache_dir("cache-hit");
    let _ = fs::remove_dir_all(&root).await;

    let cache = FileTileCache::new(&root);
    let id = TileId::new(3, 4, 5).unwrap();
    cache.put(id, b"cached tile").await.unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let source = CountingTileSource {
        calls: calls.clone(),
        bytes: b"network tile".to_vec(),
    };
    let cached_source = CachedTileSource::new(source, cache);

    assert_eq!(
        cached_source.load_tile(id).await.unwrap(),
        b"cached tile".to_vec()
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let _ = fs::remove_dir_all(&root).await;
}

#[tokio::test]
async fn cached_source_downloads_and_stores_cache_miss() {
    let root = temp_cache_dir("cache-miss");
    let _ = fs::remove_dir_all(&root).await;

    let calls = Arc::new(AtomicUsize::new(0));
    let source = CountingTileSource {
        calls: calls.clone(),
        bytes: b"downloaded tile".to_vec(),
    };
    let cache = FileTileCache::new(&root);
    let cached_source = CachedTileSource::new(source, cache.clone());
    let id = TileId::new(4, 7, 9).unwrap();

    assert_eq!(
        cached_source.load_tile(id).await.unwrap(),
        b"downloaded tile".to_vec()
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        cache.get(id).await.unwrap(),
        Some(b"downloaded tile".to_vec())
    );

    let _ = fs::remove_dir_all(&root).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cached_source_coalesces_concurrent_misses_for_same_tile() {
    let root = temp_cache_dir("coalesced-miss");
    let _ = fs::remove_dir_all(&root).await;

    let calls = Arc::new(AtomicUsize::new(0));
    let source = SlowCountingTileSource {
        calls: calls.clone(),
        bytes: b"downloaded once".to_vec(),
        delay: Duration::from_millis(50),
    };
    let cache = FileTileCache::new(&root);
    let cached_source = Arc::new(CachedTileSource::new(source, cache));
    let id = TileId::new(6, 10, 11).unwrap();

    let mut handles = Vec::new();
    for _ in 0..8 {
        let cached_source = cached_source.clone();
        handles.push(tokio::spawn(async move {
            cached_source.load_tile(id).await.unwrap()
        }));
    }

    for handle in handles {
        assert_eq!(handle.await.unwrap(), b"downloaded once".to_vec());
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let _ = fs::remove_dir_all(&root).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cached_source_recovers_after_leader_abort() {
    let root = temp_cache_dir("leader-abort");
    let _ = fs::remove_dir_all(&root).await;

    let calls = Arc::new(AtomicUsize::new(0));
    let source = AsyncSlowCountingTileSource {
        calls: calls.clone(),
        bytes: b"downloaded once".to_vec(),
        delay: Duration::from_millis(300),
    };
    let cache = FileTileCache::new(&root);
    let cached_source = Arc::new(CachedTileSource::new(source, cache));
    let id = TileId::new(6, 10, 11).unwrap();

    // A leader begins the (slow) load and registers the in-flight entry.
    let leader = {
        let cached_source = cached_source.clone();
        tokio::spawn(async move { cached_source.load_tile(id).await })
    };

    // Wait until the leader has actually entered the source load (in-flight).
    let started = std::time::Instant::now();
    while calls.load(Ordering::SeqCst) == 0 {
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "leader never entered the source load"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // Abort the leader mid-flight: its future is dropped at the sleep await.
    leader.abort();
    assert!(leader.await.unwrap_err().is_cancelled());

    // A fresh load of the SAME tile must NOT hang (the aborted leader's
    // in-flight entry must have been cleaned up) and must re-invoke source.
    let bytes = tokio::time::timeout(Duration::from_secs(5), cached_source.load_tile(id))
        .await
        .expect("fresh load hung after leader abort — in-flight entry leaked")
        .expect("fresh load failed");
    assert_eq!(bytes, b"downloaded once".to_vec());
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    let _ = fs::remove_dir_all(&root).await;
}
