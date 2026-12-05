//! Canonical temporal samples with individually guarded publication and reclamation.
use super::*;
use arc_swap::ArcSwap;
use ordered_float::OrderedFloat;
use papaya::{Guard, HashMap};
use serde::{
    Deserialize, Serialize,
    ser::{SerializeMap, SerializeSeq, SerializeStruct},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering},
    },
};

type Key = (u8, u64, PropertyId);

#[path = "temporal_persistence.rs"]
mod persistence;
pub use persistence::TemporalPersistenceSelection;

/// One entity's samples in append order, as `(event time, sequence, row)` entries.
///
/// Written only under the temporal writer lock and read concurrently: an entry is fully stored
/// before `len` publishes it. A full or mostly-expired block is replaced by a compacted copy in
/// the column's entity map; readers keep the block they pinned. Expired rows stay listed until
/// then and are skipped because their canonical sample is gone.
#[derive(Debug)]
struct EntityHistory {
    entries: Box<[HistoryEntry]>,
    len: AtomicUsize,
    /// Every entry's `(time, sequence)` is at least its predecessor's, so time ranges can be
    /// found by binary search. Cleared, before `len` publishes it, by an out-of-order append.
    ordered: AtomicBool,
    /// Listed rows whose samples have since expired.
    removed: AtomicUsize,
}

#[derive(Debug, Default)]
struct HistoryEntry {
    time: AtomicI64,
    sequence: AtomicU64,
    row: AtomicU64,
}

impl EntityHistory {
    fn with_entries(entries: &[(i64, u64, u64)]) -> Self {
        let capacity = entries.len().saturating_mul(2).max(2);
        let history = Self {
            entries: (0..capacity).map(|_| HistoryEntry::default()).collect(),
            len: AtomicUsize::new(0),
            ordered: AtomicBool::new(true),
            removed: AtomicUsize::new(0),
        };
        for &(time, sequence, row) in entries {
            history.try_push(time, sequence, row);
        }
        history
    }

    /// The published length and order flag, read in that order so the flag covers every entry
    /// the length publishes.
    fn snapshot(&self) -> (usize, bool) {
        let len = self.len.load(Ordering::Acquire);
        (len, self.ordered.load(Ordering::Relaxed))
    }

    fn entry(&self, index: usize) -> (i64, u64, u64) {
        let entry = &self.entries[index];
        (
            entry.time.load(Ordering::Relaxed),
            entry.sequence.load(Ordering::Relaxed),
            entry.row.load(Ordering::Relaxed),
        )
    }

    /// Writer only. False when the block is full.
    fn try_push(&self, time: i64, sequence: u64, row: u64) -> bool {
        let len = self.len.load(Ordering::Relaxed);
        let Some(entry) = self.entries.get(len) else {
            return false;
        };
        if let Some(previous) = len.checked_sub(1).map(|last| self.entry(last))
            && (time, sequence) < (previous.0, previous.1)
        {
            self.ordered.store(false, Ordering::Relaxed);
        }
        entry.time.store(time, Ordering::Relaxed);
        entry.sequence.store(sequence, Ordering::Relaxed);
        entry.row.store(row, Ordering::Relaxed);
        self.len.store(len + 1, Ordering::Release);
        true
    }

    /// Writer only: the live entries, in append order, plus an optional new one.
    fn compacted(&self, live: impl Fn(u64) -> bool, push: Option<(i64, u64, u64)>) -> Self {
        let (len, _) = self.snapshot();
        let mut entries = (0..len)
            .map(|index| self.entry(index))
            .filter(|(_, _, row)| live(*row))
            .collect::<Vec<_>>();
        entries.extend(push);
        Self::with_entries(&entries)
    }

    /// Index of the first entry whose time is not below `time`; valid only when ordered.
    fn first_at_or_after(&self, len: usize, time: i64) -> usize {
        let (mut low, mut high) = (0, len);
        while low < high {
            let middle = low + (high - low) / 2;
            if self.entry(middle).0 < time {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }
}

#[derive(Debug)]
struct Column {
    declaration: ArcSwap<TemporalDeclaration>,
    rows: HashMap<u64, TemporalSample>,
    entities: HashMap<u64, EntityHistory>,
    current: HashMap<u64, u64>,
    expiry: Mutex<BTreeMap<(i64, u64), ()>>,
    rollups: HashMap<String, ()>,
    next_row: AtomicU64,
}

impl Column {
    fn new(declaration: TemporalDeclaration) -> Self {
        Self {
            declaration: ArcSwap::from_pointee(declaration),
            rows: HashMap::new(),
            entities: HashMap::new(),
            current: HashMap::new(),
            expiry: Mutex::new(BTreeMap::new()),
            rollups: HashMap::new(),
            next_row: AtomicU64::new(0),
        }
    }
    fn sample(&self, row: u64) -> Option<TemporalSample> {
        self.rows.pin().get(&row).cloned()
    }
    fn keys(&self) -> Vec<u64> {
        let mut keys = self
            .rows
            .pin()
            .iter()
            .map(|(row, _)| *row)
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys
    }
    /// Rows of the entity's live samples, in append order.
    fn entity_rows(&self, entity: u64) -> Vec<u64> {
        let entities = self.entities.pin();
        let Some(history) = entities.get(&entity) else {
            return Vec::new();
        };
        let rows = self.rows.pin();
        let (len, _) = history.snapshot();
        (0..len)
            .map(|index| history.entry(index).2)
            .filter(|row| rows.contains_key(row))
            .collect()
    }
    /// Records one expired row of an entity, compacting its history once most rows expired.
    fn note_expired(&self, entity: u64) {
        let entities = self.entities.pin();
        let Some(history) = entities.get(&entity) else {
            return;
        };
        let removed = history.removed.fetch_add(1, Ordering::Relaxed) + 1;
        let (len, _) = history.snapshot();
        if len >= 8 && removed.saturating_mul(2) > len {
            let rows = self.rows.pin();
            entities.insert(
                entity,
                history.compacted(|row| rows.contains_key(&row), None),
            );
        }
    }
    fn samples(&self) -> impl Iterator<Item = TemporalSample> + '_ {
        self.keys().into_iter().filter_map(|row| self.sample(row))
    }
    fn insert(&self, sample: TemporalSample) -> Result<()> {
        let row = self
            .next_row
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |row| {
                row.checked_add(1)
            })
            .map_err(|_| {
                Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "temporal row identity exhausted",
                )
            })?;
        let entity = sample.entity_id;
        let time = sample.event_time_nanos;
        let newest = self
            .current
            .pin()
            .get(&entity)
            .copied()
            .and_then(|row| self.sample(row))
            .is_none_or(|previous| {
                (time, sample.sequence_index) > (previous.event_time_nanos, previous.sequence_index)
            });
        let sequence = sample.sequence_index;
        self.rows.pin().insert(row, sample);
        {
            let entities = self.entities.pin();
            match entities.get(&entity) {
                Some(history) if history.try_push(time, sequence, row) => {}
                Some(history) => {
                    // Full: grow into a compacted copy holding only live rows.
                    let rows = self.rows.pin();
                    let grown = history
                        .compacted(|row| rows.contains_key(&row), Some((time, sequence, row)));
                    entities.insert(entity, grown);
                }
                None => {
                    entities.insert(
                        entity,
                        EntityHistory::with_entries(&[(time, sequence, row)]),
                    );
                }
            }
        }
        self.expiry
            .lock()
            .map_err(|_| Error::internal("temporal expiry writer poisoned"))?
            .insert((time, row), ());
        if newest {
            self.current.pin().insert(entity, row);
        }
        Ok(())
    }
    fn rebuild_current(&self, entity: u64) {
        let newest = self
            .entity_rows(entity)
            .into_iter()
            .filter_map(|row| {
                self.sample(row)
                    .map(|sample| (sample.event_time_nanos, sample.sequence_index, row))
            })
            .max();
        if let Some((_, _, row)) = newest {
            self.current.pin().insert(entity, row);
        } else {
            self.current.pin().remove(&entity);
            self.entities.pin().remove(&entity);
        }
    }
}

/// A declared rollup. Its buckets are computed from the canonical samples when read; nothing is
/// maintained on append or expiry, so writes pay nothing for an accelerator no query reads.
#[derive(Debug)]
struct Rollup {
    definition: TemporalRollupDefinition,
}

#[derive(Debug, Default)]
struct State {
    columns: HashMap<Key, Arc<Column>>,
    rollups: HashMap<String, Arc<Rollup>>,
    writer: Mutex<()>,
}

/// Cloning shares the same canonical store; mutation never detaches a graph generation.
#[derive(Clone, Debug, Default)]
pub struct TemporalStore {
    state: Arc<State>,
}

impl TemporalStore {
    fn key(kind: EntityKind, target: u64, property: PropertyId) -> Key {
        (kind as u8, target, property)
    }
    fn column(&self, key: Key) -> Option<Arc<Column>> {
        self.state.columns.pin().get(&key).cloned()
    }
    fn columns(&self) -> Vec<(Key, Arc<Column>)> {
        let mut columns = self
            .state
            .columns
            .pin()
            .iter()
            .map(|(key, column)| (*key, Arc::clone(column)))
            .collect::<Vec<_>>();
        columns.sort_by_key(|(key, _)| *key);
        columns
    }
    pub fn is_empty(&self) -> bool {
        self.state.columns.is_empty() && self.state.rollups.is_empty()
    }
    pub fn is_declared(&self, kind: EntityKind, target: u64, property: PropertyId) -> bool {
        self.state
            .columns
            .pin()
            .contains_key(&Self::key(kind, target, property))
    }
    pub fn declares_property(&self, property: PropertyId) -> bool {
        self.state
            .columns
            .pin()
            .iter()
            .any(|(key, _)| key.2 == property)
    }
    pub fn declared_type(
        &self,
        kind: EntityKind,
        target: u64,
        property: PropertyId,
    ) -> Option<TemporalType> {
        self.column(Self::key(kind, target, property))
            .map(|column| column.declaration.load().value_type)
    }
    pub fn resolve_target(
        &self,
        kind: EntityKind,
        targets: &[u64],
        property: PropertyId,
    ) -> Result<Option<u64>> {
        let mut matches = targets
            .iter()
            .copied()
            .filter(|target| self.is_declared(kind, *target, property));
        let first = matches.next();
        if matches.next().is_some() {
            return Err(Error::new(
                ErrorCode::QueryType,
                "temporal property matches more than one entity target",
            ));
        }
        Ok(first)
    }
    /// Pure pre-application validation; never publishes schema or expires samples.
    pub fn validate_declare(&self, declaration: &TemporalDeclaration) -> Result<()> {
        if declaration.retention_nanos <= 0 {
            return Err(Error::new(
                ErrorCode::TemporalRange,
                "retention must be positive",
            ));
        }
        let key = Self::key(
            declaration.entity_kind,
            declaration.target,
            declaration.property,
        );
        if let Some(column) = self.column(key) {
            if column.declaration.load().value_type != declaration.value_type
                && !column.rows.is_empty()
            {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "a populated temporal property cannot change scalar type",
                ));
            }
        }
        Ok(())
    }
    pub fn declare(&self, declaration: TemporalDeclaration, now: i64) -> Result<()> {
        let _writer = self
            .state
            .writer
            .lock()
            .map_err(|_| Error::internal("temporal writer poisoned"))?;
        self.validate_declare(&declaration)?;
        let key = Self::key(
            declaration.entity_kind,
            declaration.target,
            declaration.property,
        );
        if let Some(column) = self.column(key) {
            column.declaration.store(Arc::new(declaration));
        } else {
            self.state
                .columns
                .pin()
                .insert(key, Arc::new(Column::new(declaration)));
        }
        self.expire(key, now)
    }
    pub fn validate_append(
        &self,
        kind: EntityKind,
        target: u64,
        sample: &TemporalSample,
        now: i64,
    ) -> Result<()> {
        let column = self
            .column(Self::key(kind, target, sample.property))
            .ok_or_else(|| Error::new(ErrorCode::QueryType, "property is not declared temporal"))?;
        let declaration = column.declaration.load();
        if sample.value.is_document() {
            return Err(Error::new(
                ErrorCode::QueryType,
                "temporal properties accept scalar values only; LIST and MAP are non-temporal",
            ));
        }
        if !declaration.value_type.accepts(&sample.value) {
            return Err(Error::new(
                ErrorCode::QueryType,
                "temporal sample has the wrong scalar type",
            ));
        }
        if sample.event_time_nanos < now.saturating_sub(declaration.retention_nanos) {
            return Err(Error::new(
                ErrorCode::RetentionExpired,
                "temporal sample is older than the canonical retention horizon",
            ));
        }
        // Rollup boundaries must be valid before publishing the canonical sample.
        let rollups = self.state.rollups.pin();
        for (name, ()) in column.rollups.pin().iter() {
            if let Some(rollup) = rollups.get(name) {
                let end = sample.event_time_nanos.checked_add(1).ok_or_else(|| {
                    Error::new(
                        ErrorCode::TemporalRange,
                        "sample timestamp cannot form a range",
                    )
                })?;
                Self::window_boundaries(sample.event_time_nanos, end, &rollup.definition.window)?;
            }
        }
        Ok(())
    }
    pub fn append(
        &self,
        kind: EntityKind,
        target: u64,
        sample: TemporalSample,
        now: i64,
    ) -> Result<()> {
        let _writer = self
            .state
            .writer
            .lock()
            .map_err(|_| Error::internal("temporal writer poisoned"))?;
        self.validate_append(kind, target, &sample, now)?;
        let key = Self::key(kind, target, sample.property);
        let column = self
            .column(key)
            .ok_or_else(|| Error::internal("temporal column disappeared"))?;
        column.insert(sample)?;
        self.expire(key, now)
    }
    fn expire(&self, key: Key, now: i64) -> Result<()> {
        let column = self
            .column(key)
            .ok_or_else(|| Error::internal("temporal column disappeared"))?;
        let oldest = now.saturating_sub(column.declaration.load().retention_nanos);
        let mut affected_entities = std::collections::BTreeSet::new();
        loop {
            let expired = {
                let mut expiry = column
                    .expiry
                    .lock()
                    .map_err(|_| Error::internal("temporal expiry poisoned"))?;
                match expiry.first_key_value() {
                    Some((key, ())) if key.0 < oldest => {
                        let key = *key;
                        expiry.remove(&key);
                        Some(key.1)
                    }
                    _ => None,
                }
            };
            let Some(row) = expired else {
                break;
            };
            let sample = column.sample(row);
            if let Some(sample) = sample {
                column.rows.pin().remove(&row);
                column.note_expired(sample.entity_id);
                if column.current.pin().get(&sample.entity_id) == Some(&row) {
                    affected_entities.insert(sample.entity_id);
                }
            }
        }
        for entity in affected_entities {
            column.rebuild_current(entity);
        }
        // Do not leave large retired scalar payloads in a thread-local batch until later work.
        // Every returned read value owns only its currently borrowed scalar allocation.
        column.rows.guard().flush();
        Ok(())
    }
    /// Oldest event time a sample of this column may have and still be served at `now`.
    ///
    /// Expiry physically removes samples only when the column is written, so an idle column can
    /// still hold samples past retention. Readers apply this horizon so expired samples are never
    /// returned, whether or not they have been removed yet.
    pub fn retention_horizon(
        &self,
        kind: EntityKind,
        target: u64,
        property: PropertyId,
        now: i64,
    ) -> Option<i64> {
        let column = self.column(Self::key(kind, target, property))?;
        Some(now.saturating_sub(column.declaration.load().retention_nanos))
    }
    pub fn current(
        &self,
        kind: EntityKind,
        target: u64,
        entity: u64,
        property: PropertyId,
    ) -> Option<TemporalSample> {
        let column = self.column(Self::key(kind, target, property))?;
        let row = column.current.pin().get(&entity).copied()?;
        column.sample(row)
    }
    pub fn at_time(
        &self,
        kind: EntityKind,
        target: u64,
        entity: u64,
        property: PropertyId,
        when: i64,
        bookmark: u64,
    ) -> Option<TemporalSample> {
        let column = self.column(Self::key(kind, target, property))?;
        let entities = column.entities.pin();
        let history = entities.get(&entity)?;
        let rows = column.rows.pin();
        let (len, ordered) = history.snapshot();
        let visible = |(time, sequence, _): (i64, u64, u64)| time <= when && sequence <= bookmark;
        if ordered {
            // Newest first from the last entry at or before `when`: the first visible live entry
            // is the maximum. Equal keys resolve to the later append, as the scan below does.
            let end = when
                .checked_add(1)
                .map_or(len, |after| history.first_at_or_after(len, after));
            return (0..end).rev().find_map(|index| {
                let entry = history.entry(index);
                visible(entry)
                    .then(|| rows.get(&entry.2).cloned())
                    .flatten()
            });
        }
        (0..len)
            .map(|index| history.entry(index))
            .filter(|entry| visible(*entry))
            .filter_map(|entry| rows.get(&entry.2).cloned())
            .max_by_key(|sample| (sample.event_time_nanos, sample.sequence_index))
    }
    pub fn history(
        &self,
        kind: EntityKind,
        target: u64,
        entity: u64,
        property: PropertyId,
        from: i64,
        to: i64,
        bookmark: u64,
    ) -> Result<Vec<TemporalSample>> {
        if from >= to {
            return Err(Error::new(
                ErrorCode::TemporalRange,
                "HISTORY range must be non-empty",
            ));
        }
        let column = self
            .column(Self::key(kind, target, property))
            .ok_or_else(|| Error::new(ErrorCode::QueryType, "property is not declared temporal"))?;
        let entities = column.entities.pin();
        let Some(history) = entities.get(&entity) else {
            return Ok(Vec::new());
        };
        let rows = column.rows.pin();
        let (len, ordered) = history.snapshot();
        // Ordered histories read only the requested range; samples are cloned only once they
        // match. Either way the result is sorted by (time, sequence), ties in append order.
        let start = if ordered {
            history.first_at_or_after(len, from)
        } else {
            0
        };
        let mut samples = Vec::new();
        for index in start..len {
            let (time, sequence, row) = history.entry(index);
            if ordered && time >= to {
                break;
            }
            if time >= from
                && time < to
                && sequence <= bookmark
                && let Some(sample) = rows.get(&row)
            {
                samples.push(sample.clone());
            }
        }
        if !ordered {
            samples.sort_by_key(|sample| (sample.event_time_nanos, sample.sequence_index));
        }
        Ok(samples)
    }
    pub fn compact(&self, now: i64) -> Result<()> {
        let _writer = self
            .state
            .writer
            .lock()
            .map_err(|_| Error::internal("temporal writer poisoned"))?;
        for (key, _) in self.columns() {
            self.expire(key, now)?;
        }
        Ok(())
    }
    /// Pure pre-application validation; never registers or fills a derived rollup.
    pub fn validate_create_rollup(&self, definition: &TemporalRollupDefinition) -> Result<()> {
        if definition.name.is_empty()
            || definition.name.len() > 255
            || definition.aggregates.is_empty()
        {
            return Err(Error::new(
                ErrorCode::QueryType,
                "rollup name and aggregate set must be nonempty",
            ));
        }
        definition.window.validate()?;
        let key = Self::key(
            definition.entity_kind,
            definition.target,
            definition.property,
        );
        let column = self.column(key).ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "rollup property is not declared temporal for its target",
            )
        })?;
        if self.state.rollups.pin().contains_key(&definition.name) {
            return Err(Error::new(
                ErrorCode::TransactionConflict,
                "rollup already exists",
            ));
        }
        for sample in column.samples() {
            let end = sample.event_time_nanos.checked_add(1).ok_or_else(|| {
                Error::new(
                    ErrorCode::TemporalRange,
                    "sample timestamp cannot form a range",
                )
            })?;
            Self::window_boundaries(sample.event_time_nanos, end, &definition.window)?;
        }
        Ok(())
    }
    pub fn create_rollup(&self, mut definition: TemporalRollupDefinition) -> Result<()> {
        let _writer = self
            .state
            .writer
            .lock()
            .map_err(|_| Error::internal("temporal writer poisoned"))?;
        self.validate_create_rollup(&definition)?;
        let key = Self::key(
            definition.entity_kind,
            definition.target,
            definition.property,
        );
        let column = self
            .column(key)
            .ok_or_else(|| Error::internal("rollup column disappeared"))?;
        definition.window.aggregates = definition.aggregates;
        let name = definition.name.clone();
        let rollup = Arc::new(Rollup { definition });
        self.state.rollups.pin().insert(name.clone(), rollup);
        column.rollups.pin().insert(name, ());
        Ok(())
    }
    /// Rollup buckets are computed from canonical samples on every read, so there is nothing
    /// to rebuild; this only confirms the rollup exists.
    pub fn rebuild_rollup(&self, name: &str) -> Result<()> {
        if self.state.rollups.pin().contains_key(name) {
            Ok(())
        } else {
            Err(Error::new(
                ErrorCode::IndexUnavailable,
                "rollup does not exist",
            ))
        }
    }
    /// Buckets of one entity overlapping `[from, to)`, in start order. Each bucket aggregates the
    /// entity's current samples whose window placement falls in it, in append order.
    pub fn rollup_buckets(
        &self,
        name: &str,
        entity: u64,
        from: i64,
        to: i64,
    ) -> Result<Vec<RollupBucket>> {
        if from >= to {
            return Err(Error::new(
                ErrorCode::TemporalRange,
                "rollup range must be non-empty",
            ));
        }
        let rollup = self
            .state
            .rollups
            .pin()
            .get(name)
            .cloned()
            .ok_or_else(|| Error::new(ErrorCode::IndexUnavailable, "rollup does not exist"))?;
        let definition = &rollup.definition;
        let Some(column) = self.column(Self::key(
            definition.entity_kind,
            definition.target,
            definition.property,
        )) else {
            return Ok(Vec::new());
        };
        // start -> (end, numeric values in append order)
        let mut buckets = BTreeMap::<i64, (i64, Vec<f64>)>::new();
        for row in column.entity_rows(entity) {
            let Some(sample) = column.sample(row) else {
                continue;
            };
            let number = match sample.value {
                ScalarValue::Integer(value) => Some(value as f64),
                ScalarValue::Float(value) => Some(value.into_inner()),
                _ => None,
            };
            let end = sample.event_time_nanos.checked_add(1).ok_or_else(|| {
                Error::new(
                    ErrorCode::TemporalRange,
                    "sample timestamp cannot form a range",
                )
            })?;
            for (start, end) in
                Self::window_boundaries(sample.event_time_nanos, end, &definition.window)?
            {
                let bucket = buckets.entry(start).or_insert_with(|| (end, Vec::new()));
                bucket.1.extend(number);
            }
        }
        Ok(buckets
            .into_iter()
            .filter(|(start, (end, _))| *end > from && *start < to)
            .map(|(start, (end, numbers))| {
                let count = numbers.len() as u64;
                let sum = (count > 0).then(|| numbers.iter().fold(0.0, |sum, value| sum + value));
                RollupBucket {
                    start_nanos: start,
                    end_nanos: end,
                    count,
                    sum,
                    min: numbers
                        .iter()
                        .copied()
                        .map(OrderedFloat)
                        .min()
                        .map(|v| v.into_inner()),
                    max: numbers
                        .iter()
                        .copied()
                        .map(OrderedFloat)
                        .max()
                        .map(|v| v.into_inner()),
                    avg: sum.map(|sum| sum / count as f64),
                }
            })
            .collect())
    }
    pub fn rollup_definitions(&self) -> impl Iterator<Item = TemporalRollupDefinition> {
        let mut definitions = self
            .state
            .rollups
            .pin()
            .iter()
            .map(|(_, rollup)| rollup.definition.clone())
            .collect::<Vec<_>>();
        definitions.sort_by(|a, b| a.name.cmp(&b.name));
        definitions.into_iter()
    }
    pub fn compatible_rollup(
        &self,
        kind: EntityKind,
        target: u64,
        property: PropertyId,
        window: &WindowSpec,
        aggregates: AggregateSet,
    ) -> Option<TemporalRollupDefinition> {
        self.rollup_definitions().find(|d| {
            d.entity_kind == kind
                && d.target == target
                && d.property == property
                && d.window.kind == window.kind
                && d.window.align_nanos == window.align_nanos
                && d.window.timezone == window.timezone
                && d.aggregates.contains(aggregates)
        })
    }
    pub fn window(
        samples: &[TemporalSample],
        from: i64,
        to: i64,
        spec: &WindowSpec,
    ) -> Result<Vec<RollupBucket>> {
        InactiveTemporalStore::window(samples, from, to, spec)
    }
    pub fn window_boundaries(from: i64, to: i64, spec: &WindowSpec) -> Result<Vec<(i64, i64)>> {
        InactiveTemporalStore::window_boundaries(from, to, spec)
    }
    pub fn optimizer_statistics(&self) -> Vec<TemporalOptimizerColumnStatistics> {
        self.columns()
            .into_iter()
            .map(|(_, column)| {
                let declaration = column.declaration.load();
                let mut minimum = None;
                let mut maximum = None;
                for sample in column.samples() {
                    minimum = Some(minimum.map_or(sample.event_time_nanos, |min: i64| {
                        min.min(sample.event_time_nanos)
                    }));
                    maximum = Some(maximum.map_or(sample.event_time_nanos, |max: i64| {
                        max.max(sample.event_time_nanos)
                    }));
                }
                let count = column.rows.len() as u64;
                TemporalOptimizerColumnStatistics {
                    entity_kind: declaration.entity_kind,
                    target: declaration.target,
                    property: declaration.property,
                    segment_count: u64::from(count != 0),
                    sample_count: count,
                    minimum_event_time_nanos: minimum,
                    maximum_event_time_nanos: maximum,
                    compatible_rollups: column.rollups.len() as u64,
                    resident_bytes: count.saturating_mul(48),
                }
            })
            .collect()
    }
}

// Preserve the existing snapshot field layout while streaming canonical rows only once. Current
// pointers and derived buckets are rebuilt on recovery and encoded as empty maps.
struct Samples<'a>(&'a Column);
impl Serialize for Samples<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let keys = self.0.keys();
        let mut sequence = serializer.serialize_seq(Some(keys.len()))?;
        // Snapshot serialization is sequenced with mutations by the database snapshot writer.
        for row in keys {
            let sample = self
                .0
                .sample(row)
                .ok_or_else(|| serde::ser::Error::custom("temporal row removed during snapshot"))?;
            sequence.serialize_element(&sample)?;
        }
        sequence.end()
    }
}
struct PersistColumn<'a>(&'a Column);
impl Serialize for PersistColumn<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let mut state = serializer.serialize_struct("PersistedTemporalColumn", 3)?;
        state.serialize_field("base", &Samples(self.0))?;
        state.serialize_field("delta", &Vec::<TemporalSample>::new())?;
        state.serialize_field("current", &BTreeMap::<u128, TemporalSample>::new())?;
        state.end()
    }
}
struct PersistColumns<'a>(&'a TemporalStore);
impl Serialize for PersistColumns<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let columns = self.0.columns();
        let mut map = serializer.serialize_map(Some(columns.len()))?;
        for (key, column) in columns {
            map.serialize_entry(&key, &PersistColumn(&column))?;
        }
        map.end()
    }
}
struct PersistDeclarations<'a>(&'a TemporalStore);
impl Serialize for PersistDeclarations<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let columns = self.0.columns();
        let mut map = serializer.serialize_map(Some(columns.len()))?;
        for (key, column) in columns {
            map.serialize_entry(&key, &**column.declaration.load())?;
        }
        map.end()
    }
}
#[derive(Serialize)]
struct PersistRollup<'a> {
    definition: &'a TemporalRollupDefinition,
    buckets: BTreeMap<(u64, i64), RollupBucket>,
}
struct PersistRollups<'a>(&'a TemporalStore);
impl Serialize for PersistRollups<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let definitions = self.0.rollup_definitions().collect::<Vec<_>>();
        let mut map = serializer.serialize_map(Some(definitions.len()))?;
        for d in definitions {
            map.serialize_entry(
                &d.name,
                &PersistRollup {
                    definition: &d,
                    buckets: BTreeMap::new(),
                },
            )?;
        }
        map.end()
    }
}
impl Serialize for TemporalStore {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let _writer = self
            .state
            .writer
            .lock()
            .map_err(|_| serde::ser::Error::custom("temporal writer poisoned"))?;
        let mut state = serializer.serialize_struct("TemporalStore", 3)?;
        state.serialize_field("declarations", &PersistDeclarations(self))?;
        state.serialize_field("columns", &PersistColumns(self))?;
        state.serialize_field("rollups", &PersistRollups(self))?;
        state.end()
    }
}
#[derive(Deserialize)]
struct DecodedColumn {
    base: Vec<TemporalSample>,
    delta: Vec<TemporalSample>,
    current: BTreeMap<u128, TemporalSample>,
}
#[derive(Deserialize)]
struct DecodedRollup {
    definition: TemporalRollupDefinition,
    buckets: BTreeMap<(u64, i64), RollupBucket>,
}
#[derive(Deserialize)]
struct DecodedStore {
    declarations: BTreeMap<Key, TemporalDeclaration>,
    columns: BTreeMap<Key, DecodedColumn>,
    rollups: BTreeMap<String, DecodedRollup>,
}
impl<'de> Deserialize<'de> for TemporalStore {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let decoded = DecodedStore::deserialize(deserializer)?;
        if decoded.declarations.len() != decoded.columns.len() {
            return Err(serde::de::Error::custom(
                "temporal declarations and columns differ",
            ));
        }
        let store = Self::default();
        for (key, column) in decoded.columns {
            let d = decoded
                .declarations
                .get(&key)
                .ok_or_else(|| serde::de::Error::custom("temporal declaration missing"))?;
            if key != Self::key(d.entity_kind, d.target, d.property) || d.retention_nanos <= 0 {
                return Err(serde::de::Error::custom("invalid temporal declaration"));
            }
            let canonical = Arc::new(Column::new(d.clone()));
            for sample in column.base.into_iter().chain(column.delta) {
                if sample.property != d.property || !d.value_type.accepts(&sample.value) {
                    return Err(serde::de::Error::custom("invalid temporal sample"));
                }
                canonical.insert(sample).map_err(serde::de::Error::custom)?;
            }
            drop(column.current);
            store.state.columns.pin().insert(key, canonical);
        }
        for (name, rollup) in decoded.rollups {
            if name != rollup.definition.name
                || rollup.definition.window.aggregates != rollup.definition.aggregates
            {
                return Err(serde::de::Error::custom(
                    "invalid temporal rollup declaration",
                ));
            }
            drop(rollup.buckets);
            store
                .create_rollup(rollup.definition)
                .map_err(serde::de::Error::custom)?;
        }
        Ok(store)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};

    fn declaration(
        property: PropertyId,
        value_type: TemporalType,
        retention: i64,
    ) -> TemporalDeclaration {
        TemporalDeclaration {
            entity_kind: EntityKind::Node,
            target: 7,
            property,
            value_type,
            retention_nanos: retention,
        }
    }
    fn sample(
        property: PropertyId,
        entity: u64,
        time: i64,
        sequence: u64,
        value: ScalarValue,
    ) -> TemporalSample {
        TemporalSample {
            entity_id: entity,
            property,
            event_time_nanos: time,
            sequence_index: sequence,
            value,
        }
    }
    fn numeric(property: PropertyId, time: i64, value: i64) -> TemporalSample {
        sample(property, 9, time, time as u64, ScalarValue::Integer(value))
    }
    fn rollup(property: PropertyId) -> TemporalRollupDefinition {
        TemporalRollupDefinition {
            name: "hourly".into(),
            entity_kind: EntityKind::Node,
            target: 7,
            property,
            window: WindowSpec::tumbling(100),
            aggregates: AggregateSet::all(),
        }
    }

    /// Brute-force reference over every live sample of one entity.
    fn reference_at(
        live: &[TemporalSample],
        when: i64,
        bookmark: u64,
    ) -> Option<(i64, u64, ScalarValue)> {
        live.iter()
            .filter(|s| s.event_time_nanos <= when && s.sequence_index <= bookmark)
            .map(|s| (s.event_time_nanos, s.sequence_index, s.value.clone()))
            .max_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)))
    }

    #[test]
    fn entity_history_reads_match_a_full_scan_in_and_out_of_order() -> Result<()> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for round in 0..6_u64 {
            let store = TemporalStore::default();
            let property = PropertyId(3);
            store.declare(declaration(property, TemporalType::Integer, 400), 0)?;
            store.create_rollup(rollup(property))?;
            let mut now = 0_i64;
            let mut sequence = 0_u64;
            for step in 0..600_u64 {
                // Round 0-2 append in time order; later rounds also append late samples.
                let late = round >= 3 && next(4) == 0;
                now += 1 + next(3) as i64;
                let time = if late { now - next(300) as i64 } else { now };
                sequence += 1;
                let entity = 1 + next(3);
                let _ = store.append(
                    EntityKind::Node,
                    7,
                    sample(
                        property,
                        entity,
                        time,
                        sequence,
                        ScalarValue::Integer(step as i64),
                    ),
                    now,
                );
                if step % 97 == 0 {
                    for entity in 1..=3 {
                        let column = store
                            .column(TemporalStore::key(EntityKind::Node, 7, property))
                            .ok_or_else(|| Error::internal("column absent"))?;
                        let live = column
                            .samples()
                            .filter(|s| s.entity_id == entity)
                            .collect::<Vec<_>>();
                        for _ in 0..40 {
                            let when = now - next(500) as i64;
                            let bookmark = sequence.saturating_sub(next(sequence + 1));
                            let actual = store
                                .at_time(EntityKind::Node, 7, entity, property, when, bookmark)
                                .map(|s| (s.event_time_nanos, s.sequence_index, s.value));
                            assert_eq!(actual, reference_at(&live, when, bookmark));
                            let from = now - next(500) as i64;
                            let to = from + 1 + next(300) as i64;
                            let history = store
                                .history(EntityKind::Node, 7, entity, property, from, to, bookmark)?
                                .into_iter()
                                .map(|s| (s.event_time_nanos, s.sequence_index))
                                .collect::<Vec<_>>();
                            let mut expected = live
                                .iter()
                                .filter(|s| {
                                    s.event_time_nanos >= from
                                        && s.event_time_nanos < to
                                        && s.sequence_index <= bookmark
                                })
                                .map(|s| (s.event_time_nanos, s.sequence_index))
                                .collect::<Vec<_>>();
                            expected.sort_unstable();
                            assert_eq!(history, expected);
                        }
                        // Rollups computed on read equal a window over the same live samples.
                        let mut ordered = live.clone();
                        ordered.sort_by_key(|s| (s.event_time_nanos, s.sequence_index));
                        let windowed = TemporalStore::window(
                            &ordered,
                            now - 400,
                            now + 1,
                            &WindowSpec::tumbling(100),
                        )?
                        .into_iter()
                        .filter(|bucket| bucket.count > 0)
                        .map(|bucket| (bucket.start_nanos, bucket.count, bucket.min, bucket.max))
                        .collect::<Vec<_>>();
                        let rolled = store
                            .rollup_buckets("hourly", entity, now - 400, now + 1)?
                            .into_iter()
                            .filter(|bucket| bucket.count > 0)
                            .map(|bucket| {
                                (bucket.start_nanos, bucket.count, bucket.min, bucket.max)
                            })
                            .collect::<Vec<_>>();
                        assert_eq!(
                            rolled, windowed,
                            "round {round} step {step} entity {entity}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn a_single_sample_entity_costs_a_small_block() -> Result<()> {
        let store = TemporalStore::default();
        let property = PropertyId(5);
        store.declare(declaration(property, TemporalType::Integer, 1_000_000), 0)?;
        for entity in 0..1_000_u64 {
            store.append(
                EntityKind::Node,
                7,
                sample(property, entity, 10, 1, ScalarValue::Integer(1)),
                10,
            )?;
        }
        let column = store
            .column(TemporalStore::key(EntityKind::Node, 7, property))
            .ok_or_else(|| Error::internal("column absent"))?;
        let entities = column.entities.pin();
        for (_, history) in entities.iter() {
            assert_eq!(history.snapshot().0, 1);
            assert!(
                history.entries.len() <= 2,
                "one sample must not reserve a large block"
            );
        }
        assert!(std::mem::size_of::<EntityHistory>() <= 64);
        Ok(())
    }

    #[test]
    fn temporal_reads_complete_while_writer_is_paused() -> Result<()> {
        let store = TemporalStore::default();
        let property = PropertyId(2);
        store.declare(declaration(property, TemporalType::Integer, 1000), 0)?;
        store.append(EntityKind::Node, 7, numeric(property, 10, 42), 10)?;
        store.create_rollup(rollup(property))?;
        let writer_store = store.clone();
        let reader_store = store.clone();
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let writer = std::thread::spawn(move || -> Result<()> {
            let _writer = writer_store
                .state
                .writer
                .lock()
                .map_err(|_| Error::internal("writer poisoned"))?;
            locked_tx
                .send(())
                .map_err(|_| Error::internal("pause channel closed"))?;
            release_rx
                .recv()
                .map_err(|_| Error::internal("resume channel closed"))?;
            Ok(())
        });
        locked_rx
            .recv_timeout(Duration::from_secs(2))
            .map_err(|_| Error::internal("writer failed to pause"))?;
        let (done_tx, done_rx) = mpsc::channel();
        let reader = std::thread::spawn(move || -> Result<()> {
            assert_eq!(
                reader_store
                    .current(EntityKind::Node, 7, 9, property)
                    .map(|s| s.value),
                Some(ScalarValue::Integer(42))
            );
            assert!(
                reader_store
                    .at_time(EntityKind::Node, 7, 9, property, 10, 10)
                    .is_some()
            );
            let history = reader_store.history(EntityKind::Node, 7, 9, property, 0, 100, 10)?;
            assert_eq!(history.len(), 1);
            assert_eq!(
                TemporalStore::window(&history, 0, 100, &WindowSpec::tumbling(100))?[0].sum,
                Some(42.0)
            );
            assert_eq!(
                reader_store.rollup_buckets("hourly", 9, 0, 100)?[0].sum,
                Some(42.0)
            );
            assert_eq!(reader_store.optimizer_statistics()[0].sample_count, 1);
            done_tx
                .send(())
                .map_err(|_| Error::internal("read completion channel closed"))?;
            Ok(())
        });
        let completion = done_rx.recv_timeout(Duration::from_secs(2));
        release_tx
            .send(())
            .map_err(|_| Error::internal("writer resume failed"))?;
        writer
            .join()
            .map_err(|_| Error::internal("writer panicked"))??;
        reader
            .join()
            .map_err(|_| Error::internal("reader panicked"))??;
        assert!(completion.is_ok(), "reads waited for paused writer");
        Ok(())
    }

    #[test]
    fn temporal_retention_reclaims_large_payloads_without_detaching_shared_store() -> Result<()> {
        let store = TemporalStore::default();
        let property = PropertyId(4);
        store.declare(declaration(property, TemporalType::String, 4), 0)?;
        let reader = store.clone();
        let mut allocations = Vec::new();
        for tick in 0..2048_i64 {
            let text: Arc<str> = Arc::from(format!("{tick}:{}", "x".repeat(32768)));
            allocations.push(Arc::downgrade(&text));
            store.append(
                EntityKind::Node,
                7,
                sample(property, 9, tick, tick as u64, ScalarValue::String(text)),
                tick,
            )?;
        }
        assert_eq!(
            reader
                .current(EntityKind::Node, 7, 9, property)
                .map(|s| s.event_time_nanos),
            Some(2047)
        );
        let column = store
            .column(TemporalStore::key(EntityKind::Node, 7, property))
            .ok_or_else(|| Error::internal("column absent"))?;
        assert_eq!(column.rows.len(), 5);
        assert_eq!(column.entity_rows(9).len(), 5);
        assert_eq!(
            column
                .expiry
                .lock()
                .map_err(|_| Error::internal("expiry poisoned"))?
                .len(),
            5
        );
        assert!(
            allocations
                .iter()
                .filter(|weak| weak.upgrade().is_some())
                .count()
                <= 16,
            "expired payloads accumulate beyond live rows and bounded reclamation batch"
        );
        assert!(Arc::ptr_eq(&store.state, &reader.state));
        Ok(())
    }

    #[test]
    fn temporal_null_only_rollup_bucket_survives_until_its_last_source_row_expires() -> Result<()> {
        let store = TemporalStore::default();
        let property = PropertyId(8);
        store.declare(declaration(property, TemporalType::Integer, 100), 0)?;
        store.create_rollup(rollup(property))?;
        let mut null = numeric(property, 90, 0);
        null.value = ScalarValue::Null;
        store.append(EntityKind::Node, 7, null, 90)?;
        store.append(EntityKind::Node, 7, numeric(property, 30, 3), 90)?;
        store.compact(150)?;
        let bucket = store.rollup_buckets("hourly", 9, 0, 100)?.remove(0);
        assert_eq!(
            (bucket.count, bucket.sum, bucket.min, bucket.max),
            (0, None, None, None)
        );
        store.compact(191)?;
        assert!(store.rollup_buckets("hourly", 9, 0, 100)?.is_empty());
        Ok(())
    }

    #[test]
    fn temporal_late_samples_retention_and_restart_preserve_rollups_and_history() -> Result<()> {
        let store = TemporalStore::default();
        let property = PropertyId(8);
        store.declare(declaration(property, TemporalType::Integer, 100), 0)?;
        store.create_rollup(rollup(property))?;
        for (time, value) in [(30, 3), (10, 1), (20, 2), (90, 9)] {
            store.append(EntityKind::Node, 7, numeric(property, time, value), 90)?;
        }
        assert_eq!(
            store
                .current(EntityKind::Node, 7, 9, property)
                .map(|s| s.event_time_nanos),
            Some(90)
        );
        assert_eq!(
            store
                .at_time(EntityKind::Node, 7, 9, property, 25, 20)
                .map(|s| s.value),
            Some(ScalarValue::Integer(2))
        );
        assert_eq!(
            store.rollup_buckets("hourly", 9, 0, 100)?[0].sum,
            Some(15.0)
        );
        store.compact(125)?;
        let bucket = store.rollup_buckets("hourly", 9, 0, 100)?.remove(0);
        assert_eq!(
            (bucket.count, bucket.sum, bucket.min, bucket.max),
            (2, Some(12.0), Some(3.0), Some(9.0))
        );
        let mut wire = Vec::new();
        ciborium::ser::into_writer(&store, &mut wire)
            .map_err(|e| Error::internal(e.to_string()))?;
        let recovered: TemporalStore = ciborium::de::from_reader(wire.as_slice())
            .map_err(|e| Error::internal(e.to_string()))?;
        assert_eq!(
            recovered.history(EntityKind::Node, 7, 9, property, 0, 100, u64::MAX)?,
            store.history(EntityKind::Node, 7, 9, property, 0, 100, u64::MAX)?
        );
        assert_eq!(
            recovered.rollup_buckets("hourly", 9, 0, 100)?,
            store.rollup_buckets("hourly", 9, 0, 100)?
        );
        let mut legacy: InactiveTemporalStore = ciborium::de::from_reader(wire.as_slice())
            .map_err(|e| Error::internal(e.to_string()))?;
        let mut legacy_wire = Vec::new();
        ciborium::ser::into_writer(&legacy, &mut legacy_wire)
            .map_err(|e| Error::internal(e.to_string()))?;
        let compatible: TemporalStore = ciborium::de::from_reader(legacy_wire.as_slice())
            .map_err(|e| Error::internal(e.to_string()))?;
        assert_eq!(
            compatible.current(EntityKind::Node, 7, 9, property),
            store.current(EntityKind::Node, 7, 9, property)
        );
        let declaration = Arc::get_mut(&mut legacy.declarations)
            .ok_or_else(|| Error::internal("legacy corruption fixture unexpectedly shared"))?
            .get_mut(&TemporalStore::key(EntityKind::Node, 7, property))
            .ok_or_else(|| Error::internal("test declaration absent"))?;
        declaration.retention_nanos = 0;
        let mut corrupt = Vec::new();
        ciborium::ser::into_writer(&legacy, &mut corrupt)
            .map_err(|e| Error::internal(e.to_string()))?;
        assert!(ciborium::de::from_reader::<TemporalStore, _>(corrupt.as_slice()).is_err());
        Ok(())
    }

    #[test]
    fn temporal_point_append_touches_only_its_column_and_affected_buckets() -> Result<()> {
        let store = TemporalStore::default();
        let property = PropertyId(3);
        let other = PropertyId(5);
        store.declare(declaration(property, TemporalType::Integer, i64::MAX), 0)?;
        store.declare(declaration(other, TemporalType::String, i64::MAX), 0)?;
        store.create_rollup(rollup(property))?;
        for entity in 0..4096_u64 {
            store.append(
                EntityKind::Node,
                7,
                sample(
                    other,
                    entity,
                    1,
                    1,
                    ScalarValue::String(Arc::from(format!("{entity}:{}", "x".repeat(4096)))),
                ),
                1,
            )?;
        }
        let unrelated = store
            .column(TemporalStore::key(EntityKind::Node, 7, other))
            .ok_or_else(|| Error::internal("column absent"))?;
        let guard = unrelated.rows.pin();
        let before = guard.get(&0).ok_or_else(|| Error::internal("row absent"))?;
        for tick in 0..256 {
            store.append(EntityKind::Node, 7, numeric(property, tick, 1), tick)?;
        }
        let same = guard.get(&0).ok_or_else(|| Error::internal("row absent"))?;
        assert!(std::ptr::eq(before, same));
        assert_eq!(unrelated.rows.len(), 4096);
        assert_eq!(
            store
                .rollup_buckets("hourly", 9, 0, 300)?
                .iter()
                .map(|b| b.count)
                .sum::<u64>(),
            256
        );
        Ok(())
    }

    #[test]
    fn temporal_concurrent_append_retention_never_returns_torn_samples() -> Result<()> {
        let store = TemporalStore::default();
        let property = PropertyId(6);
        store.declare(declaration(property, TemporalType::String, 32), 0)?;
        let writer_store = store.clone();
        let writer = std::thread::spawn(move || -> Result<()> {
            for tick in 0..2000_i64 {
                writer_store.append(
                    EntityKind::Node,
                    7,
                    sample(
                        property,
                        9,
                        tick,
                        tick as u64,
                        ScalarValue::String(Arc::from(format!("{tick}:{}", "x".repeat(4096)))),
                    ),
                    tick,
                )?;
            }
            Ok(())
        });
        let mut reads = 0;
        while !writer.is_finished() {
            for sample in store.history(EntityKind::Node, 7, 9, property, 0, i64::MAX, u64::MAX)? {
                let ScalarValue::String(text) = sample.value else {
                    return Err(Error::internal("torn sample type"));
                };
                assert!(text.starts_with(&format!("{}:", sample.event_time_nanos)));
                assert_eq!(sample.event_time_nanos as u64, sample.sequence_index);
                assert_eq!(sample.entity_id, 9);
                assert_eq!(sample.property, property);
            }
            reads += 1;
        }
        writer
            .join()
            .map_err(|_| Error::internal("writer panicked"))??;
        assert!(reads > 0);
        assert_eq!(
            store
                .current(EntityKind::Node, 7, 9, property)
                .map(|s| s.event_time_nanos),
            Some(1999)
        );
        Ok(())
    }
}
