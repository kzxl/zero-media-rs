use crate::decoder::{decode_file, DecodedImage};
use parking_lot::Mutex;
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Cross-platform thread-safe LRU image cache with dual item-count and memory-budget eviction.
/// Ready for direct use by Linux/macOS/Windows Rust frontends.
pub struct ImageLruCache {
    inner: Mutex<CacheInner>,
}

struct CacheInner {
    capacity: usize,
    max_memory_bytes: usize,
    current_memory_bytes: usize,
    map: HashMap<PathBuf, Arc<DecodedImage>>,
    lru_order: VecDeque<PathBuf>,
}

impl ImageLruCache {
    pub fn new(capacity: usize, max_memory_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(CacheInner {
                capacity: capacity.max(2),
                max_memory_bytes: max_memory_bytes.max(1024),
                current_memory_bytes: 0,
                map: HashMap::new(),
                lru_order: VecDeque::new(),
            }),
        }
    }

    pub fn get(&self, path: &Path) -> Option<Arc<DecodedImage>> {
        let mut inner = self.inner.lock();
        if let Some(img) = inner.map.get(path).cloned() {
            if let Some(pos) = inner.lru_order.iter().position(|p| p == path) {
                inner.lru_order.remove(pos);
            }
            inner.lru_order.push_front(path.to_path_buf());
            return Some(img);
        }
        None
    }

    pub fn put(&self, path: PathBuf, image: Arc<DecodedImage>) {
        let size = image.buffer.bgra_pixels.len();
        let mut inner = self.inner.lock();

        if let Some(old) = inner.map.insert(path.clone(), image) {
            inner.current_memory_bytes = inner
                .current_memory_bytes
                .saturating_sub(old.buffer.bgra_pixels.len());
            if let Some(pos) = inner.lru_order.iter().position(|p| p == &path) {
                inner.lru_order.remove(pos);
            }
        }

        inner.lru_order.push_front(path);
        inner.current_memory_bytes += size;
        Self::trim(&mut inner);
    }

    pub fn remove(&self, path: &Path) -> bool {
        let mut inner = self.inner.lock();
        let Some(old) = inner.map.remove(path) else {
            return false;
        };
        inner.current_memory_bytes = inner
            .current_memory_bytes
            .saturating_sub(old.buffer.bgra_pixels.len());
        if let Some(pos) = inner.lru_order.iter().position(|p| p == path) {
            inner.lru_order.remove(pos);
        }
        true
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn memory_usage_bytes(&self) -> usize {
        self.inner.lock().current_memory_bytes
    }

    pub fn prefetch_parallel(&self, paths: &[PathBuf]) {
        let missing: Vec<PathBuf> = {
            let inner = self.inner.lock();
            paths
                .iter()
                .filter(|p| !inner.map.contains_key(*p))
                .cloned()
                .collect()
        };

        missing.into_par_iter().for_each(|p| {
            if let Ok(decoded) = decode_file(&p, true, true) {
                self.put(p, Arc::new(decoded));
            }
        });
    }

    fn trim(inner: &mut CacheInner) {
        while (inner.map.len() > inner.capacity
            || inner.current_memory_bytes > inner.max_memory_bytes)
            && inner.lru_order.len() > 1
        {
            if let Some(evicted_path) = inner.lru_order.pop_back() {
                if let Some(old) = inner.map.remove(&evicted_path) {
                    inner.current_memory_bytes = inner
                        .current_memory_bytes
                        .saturating_sub(old.buffer.bgra_pixels.len());
                }
            } else {
                break;
            }
        }
    }
}
