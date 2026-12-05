//! Embeddings kept on disk, so the same text is never encoded twice.
//!
//! A pinned encoder is a pure function: the same text, under the same profile, always produces the
//! same vector. Recomputing one is therefore never necessary — only expensive. Indexing a graph of
//! a few thousand nodes cost more than a minute of forward passes, every start, for vectors that
//! had already been computed and thrown away; at a million nodes it would never finish.
//!
//! Content-addressed rather than element-addressed. The key is the hash of the text, so an edit
//! misses and re-encodes, an unchanged node hits, and two nodes that happen to say the same thing
//! share one entry. Nothing here needs to know about graphs, projects or revisions — which is what
//! lets it sit under the encoder and serve every caller rather than just the index builder.
//!
//! The profile hash is part of the path, so changing encoder cannot serve vectors from the old one.

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Mutex,
};

use sha2::{Digest as _, Sha256};

use crate::{Error, ErrorCode, Result};

/// One record: the key that identifies the text, then the vector itself.
///
/// Fixed width so the file is a flat array. A partial trailing record — a crash mid-append — is
/// discarded on load rather than treated as data.
const KEY_BYTES: usize = 32;

/// Bump only when the semantic embedding recipe changes without changing the public profile.
/// CPU and GPU implement the same raw-text, masked-mean, normalized recipe. Device selection
/// does not change the cache namespace; the model profile identifies the encoder revision.
const ENCODING_RECIPE_REVISION: &[u8] = b"bekko-a8m-raw-text-masked-mean-normalized384-v1";

/// Vectors the file may hold before the oldest are dropped.
///
/// Nothing here knows which graph elements are alive, and it deliberately does not: keys are
/// content, so a vector is useful to anyone who encodes that text again, in any project. Without a
/// bound the file grows forever, because an edited node leaves its old vector behind and nothing
/// ever comes back for it.
///
/// Insertion order is the eviction order. It is not a claim about which vectors matter — it is the
/// one ordering the file already has, and it costs a rewrite rather than an index. At this size the
/// file is about a gigabyte and a half, which is a reasonable ceiling for a cache that exists to
/// avoid hours of encoding.
const MAX_CACHED_VECTORS: usize = 1_000_000;

/// Vectors on disk beside the model weights, keyed by what was encoded.
///
/// The file is mapped rather than read. Holding a million 384-float vectors in a map would be about
/// a gigabyte and a half of resident memory for data that is already sitting on disk in exactly the
/// layout it is wanted in; mapped, the process holds a key and an offset per entry — around forty
/// megabytes at that size — and the kernel pages the vectors in as they are touched and evicts them
/// under pressure. Vectors appended during this run retain only their file offsets; reads use the
/// kernel page cache until the next open maps the complete file. This keeps a long-lived ingest
/// from duplicating up to 1.5 GB of already-durable vector values in a HashMap.
pub(super) struct EmbeddingCache {
    path: PathBuf,
    width: usize,
    /// The file as it stood when opened, plus where each key's vector begins in it.
    mapped: Option<memmap2::Mmap>,
    offsets: HashMap<[u8; KEY_BYTES], usize>,
    /// Written during this run, not yet in `mapped`; values are absolute vector byte offsets.
    fresh_offsets: Mutex<HashMap<[u8; KEY_BYTES], usize>>,
    /// Serializes complete append batches so records from concurrent encoders cannot interleave.
    append: Mutex<()>,
}

impl EmbeddingCache {
    /// Open the cache for one encoder profile, reading whatever it already holds.
    ///
    /// A cache that cannot be opened or parsed is not an error: the encoder still works, it is
    /// merely slower, and refusing to start because a cache file is unreadable would trade a
    /// performance feature for availability.
    /// Open a cache in a named directory.
    ///
    /// The location is an argument so each application can select its own storage.
    pub(super) fn open_in(directory: &Path, profile_hash: &str, width: usize) -> Option<Self> {
        // Vectors are partly invertible representations of graph text, so the cache is private
        // to the user like the model files beside it.
        std::fs::create_dir_all(directory).ok()?;
        let _ = super::install::set_private_directory_mode(directory);
        let path = directory.join(format!("{profile_hash}.vectors"));
        Self::compact_if_oversized(&path, width);
        // Every process and instance sharing this file appends under the same OS lock. Mapping
        // under it guarantees the mapping never covers an append that is still being written or
        // a failed append that is about to be rolled back.
        let file = lock_cache_file(&path).ok()?;
        let record = KEY_BYTES + width * 4;
        if let Ok(metadata) = file.metadata() {
            let complete = metadata.len() / record as u64 * record as u64;
            // A partial tail is a crash mid-append; holding the lock proves nobody is writing it.
            if complete != metadata.len() {
                let _ = file.set_len(complete);
            }
        }
        let (mapped, offsets) = Self::map_existing(&path, width);
        drop(file);
        Some(Self {
            path,
            width,
            mapped,
            offsets,
            fresh_offsets: Mutex::new(HashMap::new()),
            append: Mutex::new(()),
        })
    }

    /// Map the file and record where each key's vector starts.
    ///
    /// One pass over the keys, which is the only part that has to be resident. A trailing partial
    /// record — a crash mid-append — is ignored rather than treated as data.
    fn map_existing(
        path: &Path,
        width: usize,
    ) -> (Option<memmap2::Mmap>, HashMap<[u8; KEY_BYTES], usize>) {
        let Ok(mapped) = irongraph_artifact_loader::map_owned_file(path) else {
            return (None, HashMap::new());
        };
        let record = KEY_BYTES + width * 4;
        let mut offsets = HashMap::new();
        let mut at = 0usize;
        while at + record <= mapped.len() {
            let mut key = [0_u8; KEY_BYTES];
            key.copy_from_slice(&mapped[at..at + KEY_BYTES]);
            offsets.insert(key, at + KEY_BYTES);
            at += record;
        }
        (Some(mapped), offsets)
    }

    /// Drop the oldest records when the file has outgrown its bound.
    ///
    /// Done at open, under the append lock. The newest records are streamed to a sibling file
    /// that is renamed over the original, so an interrupted compaction leaves the previous cache
    /// intact and the whole file is never held in memory.
    ///
    /// Failure is silent by design: a cache that cannot be compacted is a cache that is too big,
    /// which is slow, and refusing to start over it would be worse.
    fn compact_if_oversized(path: &Path, width: usize) {
        let record = KEY_BYTES + width * 4;
        let Ok(mut source) = lock_cache_file(path) else {
            return;
        };
        let Ok(metadata) = source.metadata() else {
            return;
        };
        let held = metadata.len() as usize / record;
        if held <= MAX_CACHED_VECTORS {
            return;
        }
        // Keep the newest, which are at the end: the file is append-ordered.
        let keep_from = (held - MAX_CACHED_VECTORS) * record;
        let keep = (MAX_CACHED_VECTORS * record) as u64;
        let temporary = path.with_extension("compacting");
        let copied = (|| -> std::io::Result<()> {
            let mut target = private_create(&temporary)?;
            source.seek(SeekFrom::Start(keep_from as u64))?;
            let written = std::io::copy(&mut (&mut source).take(keep), &mut target)?;
            if written != keep {
                return Err(std::io::Error::other("cache shrank during compaction"));
            }
            target.sync_all()?;
            std::fs::rename(&temporary, path)
        })();
        if copied.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
    }

    /// The key for one text. Includes the width so a profile change cannot alias.
    pub(super) fn key(text: &str, width: usize) -> [u8; KEY_BYTES] {
        let mut hasher = Sha256::new();
        hasher.update(ENCODING_RECIPE_REVISION);
        hasher.update(width.to_le_bytes());
        hasher.update(text.as_bytes());
        hasher.finalize().into()
    }

    /// The vector recorded for `key`, if any.
    ///
    /// Every read checks the key stored in front of the vector. An offset that no longer
    /// describes this key (a concurrent compaction replaced the file, for example) is a miss,
    /// never another text's vector.
    pub(super) fn get(&self, key: &[u8; KEY_BYTES]) -> Option<Vec<f32>> {
        let decode = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .chunks_exact(4)
                .map(|value| f32::from_le_bytes([value[0], value[1], value[2], value[3]]))
                .collect()
        };
        if let (Some(mapped), Some(offset)) = (self.mapped.as_ref(), self.offsets.get(key)) {
            let end = offset + self.width * 4;
            if *offset >= KEY_BYTES
                && end <= mapped.len()
                && mapped[offset - KEY_BYTES..*offset] == key[..]
            {
                return Some(decode(&mapped[*offset..end]));
            }
        }
        let offset = *self.fresh_offsets.lock().ok()?.get(key)?;
        let record_start = offset.checked_sub(KEY_BYTES)?;
        let mut file = OpenOptions::new().read(true).open(&self.path).ok()?;
        file.seek(SeekFrom::Start(record_start as u64)).ok()?;
        let mut bytes = vec![0_u8; KEY_BYTES + self.width * 4];
        file.read_exact(&mut bytes).ok()?;
        (bytes[..KEY_BYTES] == key[..]).then(|| decode(&bytes[KEY_BYTES..]))
    }

    /// Record newly computed vectors on disk and retain only their offsets.
    ///
    /// Appended in one write under the shared OS lock, which every process and instance using
    /// this file takes, so offsets computed from the file length stay exact. A failed write is
    /// rolled back to the previous end of file and otherwise dropped: the vectors are already
    /// correct in memory, and the only cost of losing them is encoding them again.
    pub(super) fn put(&self, batch: &[([u8; KEY_BYTES], Vec<f32>)]) -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        let _append = self.append.lock().map_err(|_| {
            Error::new(
                ErrorCode::Internal,
                "the embedding cache append lock was poisoned",
            )
        })?;
        let Ok(mut file) = lock_cache_file(&self.path) else {
            return Ok(());
        };
        let record = KEY_BYTES + self.width * 4;
        let Ok(length) = file.metadata().map(|metadata| metadata.len()) else {
            return Ok(());
        };
        // A partial tail can only be a crash leftover while the lock is held; appending after it
        // would shift every later record.
        let complete = length / record as u64 * record as u64;
        if complete != length && file.set_len(complete).is_err() {
            return Ok(());
        }
        let start = complete as usize;
        let valid = batch
            .iter()
            .filter(|(_, vector)| vector.len() == self.width)
            .count();
        let mut encoded = Vec::with_capacity(valid.saturating_mul(record));
        let mut appended = Vec::with_capacity(valid);
        for (key, vector) in batch {
            if vector.len() != self.width {
                continue;
            }
            let offset = start + encoded.len() + KEY_BYTES;
            encoded.extend_from_slice(key);
            for value in vector {
                encoded.extend_from_slice(&value.to_le_bytes());
            }
            appended.push((*key, offset));
        }
        if encoded.is_empty() {
            return Ok(());
        }
        let written = file
            .seek(SeekFrom::Start(complete))
            .and_then(|_| file.write_all(&encoded))
            .and_then(|()| file.flush());
        if written.is_err() {
            // Keep the file a flat array of whole records.
            let _ = file.set_len(complete);
            return Ok(());
        }
        let mut fresh = self.fresh_offsets.lock().map_err(|_| {
            Error::new(
                ErrorCode::Internal,
                "the embedding cache offset lock was poisoned",
            )
        })?;
        fresh.extend(appended);
        Ok(())
    }

    #[cfg(test)]
    fn fresh_resident_value_bytes(&self) -> usize {
        self.fresh_offsets.lock().map_or(usize::MAX, |offsets| {
            offsets.len() * (KEY_BYTES + size_of::<usize>())
        })
    }
}

/// Opens (creating it privately if needed) and exclusively locks the cache file at `path`.
///
/// A compaction may rename a new file over the path while this call waits for the lock, so the
/// lock is retried until the locked file is the one the path names.
fn lock_cache_file(path: &Path) -> std::io::Result<File> {
    loop {
        let file = private_open(path)?;
        file.lock()?;
        if names_same_file(&file, path)? {
            return Ok(file);
        }
    }
}

fn private_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options
            .mode(0o600)
            .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW);
    }
    options
}

fn private_open(path: &Path) -> std::io::Result<File> {
    let file = private_options().open(path)?;
    let _ = super::install::set_private_file_mode(path);
    Ok(file)
}

fn private_create(path: &Path) -> std::io::Result<File> {
    let mut options = private_options();
    options.truncate(true);
    options.open(path)
}

#[cfg(unix)]
fn names_same_file(file: &File, path: &Path) -> std::io::Result<bool> {
    use std::os::unix::fs::MetadataExt as _;
    let held = file.metadata()?;
    let named = std::fs::metadata(path)?;
    Ok(held.dev() == named.dev() && held.ino() == named.ino())
}

#[cfg(not(unix))]
fn names_same_file(_: &File, _: &Path) -> std::io::Result<bool> {
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::EmbeddingCache;

    #[test]
    fn application_paths_keep_vector_caches_separate_and_durable() {
        let root = tempfile::tempdir().expect("temporary application roots");
        let app_a = crate::EmbeddingStorage {
            model_dir: Some(root.path().join("app-a/models")),
            cache_dir: Some(root.path().join("app-a/cache")),
        };
        let app_b = crate::EmbeddingStorage {
            model_dir: Some(root.path().join("app-b/models")),
            cache_dir: Some(root.path().join("app-b/cache")),
        };
        let key = EmbeddingCache::key("same passage", 4);
        let a_dir = app_a
            .cache_directory()
            .expect("application A cache directory");
        let b_dir = app_b
            .cache_directory()
            .expect("application B cache directory");
        let a = EmbeddingCache::open_in(&a_dir, "same-profile", 4).expect("A opens");
        let b = EmbeddingCache::open_in(&b_dir, "same-profile", 4).expect("B opens");
        a.put(&[(key, vec![0.5, -0.25, 0.125, 1.0])])
            .expect("A writes");
        assert_eq!(b.get(&key), None);
        b.put(&[(key, vec![1.0, 0.0, 0.0, 0.0])]).expect("B writes");
        drop((a, b));
        let a = EmbeddingCache::open_in(&a_dir, "same-profile", 4).expect("A reopens");
        let b = EmbeddingCache::open_in(&b_dir, "same-profile", 4).expect("B reopens");
        assert_eq!(a.get(&key), Some(vec![0.5, -0.25, 0.125, 1.0]));
        assert_eq!(b.get(&key), Some(vec![1.0, 0.0, 0.0, 0.0]));
        assert!(!app_a.model_directory().expect("model directory").exists());
        assert!(!app_b.model_directory().expect("model directory").exists());
    }

    /// The key must change with the text and with the width, and not otherwise.
    #[test]
    fn keys_identify_text_and_width() {
        let a = EmbeddingCache::key("hello", 384);
        assert_eq!(a, EmbeddingCache::key("hello", 384));
        assert_ne!(a, EmbeddingCache::key("hello ", 384));
        assert_ne!(a, EmbeddingCache::key("hello", 512));
    }

    /// Written, then read back through the mapping on the next open — the path that matters.
    #[test]
    fn vectors_survive_a_reopen_through_the_mapping() {
        let home = tempfile::tempdir().expect("temp directory");
        let profile = "test-profile-roundtrip";

        let written = {
            let cache = EmbeddingCache::open_in(home.path(), profile, 4).expect("cache opens");
            let key = EmbeddingCache::key("a message", 4);
            cache
                .put(&[(key, vec![0.5, -0.25, 0.125, 1.0])])
                .expect("put succeeds");
            // Before any reopen it comes from the just-appended file offset.
            assert_eq!(cache.get(&key), Some(vec![0.5, -0.25, 0.125, 1.0]));
            key
        };

        let reopened = EmbeddingCache::open_in(home.path(), profile, 4).expect("cache reopens");
        assert_eq!(
            reopened.get(&written),
            Some(vec![0.5, -0.25, 0.125, 1.0]),
            "the mapped read must return exactly what was appended"
        );
        assert_eq!(
            reopened.get(&EmbeddingCache::key("never written", 4)),
            None,
            "an unknown key must miss rather than return a neighbour's vector"
        );
    }

    /// The file is bounded: past the ceiling, the oldest records go and the newest survive.
    #[test]
    fn embedding_cache_residency_is_bounded() {
        let home = tempfile::tempdir().expect("temp directory");
        let profile = "test-profile-compaction";
        let width = 2;
        // Write more than the bound allows, in order, so "oldest" is unambiguous.
        {
            let cache = EmbeddingCache::open_in(home.path(), profile, width).expect("opens");
            for start in (0..super::MAX_CACHED_VECTORS + 8).step_by(4_096) {
                let end = (start + 4_096).min(super::MAX_CACHED_VECTORS + 8);
                let records = (start..end)
                    .map(|index| {
                        (
                            EmbeddingCache::key(&format!("text {index}"), width),
                            vec![index as f32, 0.0],
                        )
                    })
                    .collect::<Vec<_>>();
                cache.put(&records).expect("put");
            }
            assert!(
                cache.fresh_resident_value_bytes()
                    <= (super::MAX_CACHED_VECTORS + 8) * (super::KEY_BYTES + size_of::<usize>()),
                "new vectors retain keys and offsets, never a second copy of vector coordinates"
            );
            let newest =
                EmbeddingCache::key(&format!("text {}", super::MAX_CACHED_VECTORS + 7), width);
            assert_eq!(
                cache.get(&newest),
                Some(vec![(super::MAX_CACHED_VECTORS + 7) as f32, 0.0]),
                "an offset-backed vector is readable before reopen"
            );
        }

        let reopened = EmbeddingCache::open_in(home.path(), profile, width).expect("reopens");
        let oldest = EmbeddingCache::key("text 0", width);
        let newest = EmbeddingCache::key(&format!("text {}", super::MAX_CACHED_VECTORS + 7), width);
        assert_eq!(reopened.get(&oldest), None, "the oldest record was dropped");
        assert!(
            reopened.get(&newest).is_some(),
            "the newest record survived compaction"
        );
    }

    /// A truncated trailing record is a crash mid-append, not data.
    #[test]
    fn a_partial_trailing_record_is_ignored() {
        let home = tempfile::tempdir().expect("temp directory");
        let profile = "test-profile-partial";
        let key = EmbeddingCache::key("complete", 4);
        {
            let cache = EmbeddingCache::open_in(home.path(), profile, 4).expect("cache opens");
            cache.put(&[(key, vec![1.0, 2.0, 3.0, 4.0])]).expect("put");
        }
        let path = home.path().join(format!("{profile}.vectors"));
        // Append half a record, as an interrupted write would leave behind.
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open for append");
        std::io::Write::write_all(&mut file, &[7_u8; 20]).expect("partial append");
        drop(file);

        let reopened = EmbeddingCache::open_in(home.path(), profile, 4).expect("cache reopens");
        assert_eq!(reopened.get(&key), Some(vec![1.0, 2.0, 3.0, 4.0]));
    }

    /// Two instances sharing one file (two embedded databases, or a server and an SDK process)
    /// append concurrently. Every read must return the vector written for that key.
    #[test]
    fn concurrent_instances_never_read_each_others_vectors() {
        let home = tempfile::tempdir().expect("temp directory");
        let profile = "test-profile-shared";
        let width = 4;
        let writer = |name: &'static str| {
            let directory = home.path().to_path_buf();
            std::thread::spawn(move || {
                let cache = EmbeddingCache::open_in(&directory, profile, width).expect("opens");
                let mut written = Vec::new();
                for batch in 0..200 {
                    let records = (0..3)
                        .map(|item| {
                            let text = format!("{name} {batch} {item}");
                            let value = (batch * 3 + item) as f32;
                            let vector = vec![value, value + 0.5, -value, 1.0];
                            (EmbeddingCache::key(&text, width), vector)
                        })
                        .collect::<Vec<_>>();
                    cache.put(&records).expect("put");
                    written.extend(records);
                }
                for (key, vector) in &written {
                    assert_eq!(
                        cache.get(key).as_ref(),
                        Some(vector),
                        "{name} read a vector that was not written for its key"
                    );
                }
                written
            })
        };
        let first = writer("first");
        let second = writer("second");
        let mut all = first.join().expect("first writer");
        all.extend(second.join().expect("second writer"));
        let reopened = EmbeddingCache::open_in(home.path(), profile, width).expect("reopens");
        for (key, vector) in &all {
            assert_eq!(reopened.get(key).as_ref(), Some(vector));
        }
    }

    #[cfg(unix)]
    #[test]
    fn cache_files_are_private_to_the_user() {
        use std::os::unix::fs::PermissionsExt as _;
        let home = tempfile::tempdir().expect("temp directory");
        let directory = home.path().join("embeddings");
        std::fs::create_dir_all(&directory).expect("directory");
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o755))
            .expect("loosen directory");
        let cache = EmbeddingCache::open_in(&directory, "test-profile-private", 4).expect("opens");
        cache
            .put(&[(EmbeddingCache::key("secret", 4), vec![1.0, 2.0, 3.0, 4.0])])
            .expect("put");
        let mode = |path: &std::path::Path| {
            std::fs::metadata(path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777
        };
        assert_eq!(mode(&directory), 0o700);
        assert_eq!(mode(&directory.join("test-profile-private.vectors")), 0o600);
    }
}
