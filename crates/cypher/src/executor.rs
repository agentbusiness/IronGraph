//! Canonical mixed-visibility execution, typed batches, and dependency validation for writes.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering as AtomicOrdering},
    },
    time::Instant,
};

use chrono::{Datelike, Offset, TimeZone, Timelike};
use ordered_float::OrderedFloat;
use rand::Rng as _;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use tokio_util::sync::CancellationToken;

use crate::{
    Bookmark, EdgeId, Error, ErrorCode, Layer, NodeId, ProjectId, Result, ScalarValue,
    execution::TextEmbedding,
    execution::{
        CompareOp, ExecutionBackend, ResidentMultiwayIntersectionRequest, ResidentTemporalAccessor,
        ResidentVectorAccess, ResidentVectorQuery, resident_range_budget_error,
        resident_range_step_error, resident_range_type_error,
    },
    graph::{
        AdjacencyRead, EdgeInput, GraphMutation, GraphStore, IndexCatalog, IvfPqIndex, NodeInput,
        PageRankConfig, StatisticsSnapshot, TemporalSample, TemporalStore, VectorIndex,
        bfs_cancellable, clustering_coefficients_cancellable,
        clustering_coefficients_into_cancellable, dfs_cancellable, dijkstra_cancellable,
        k_core_cancellable, louvain_communities_cancellable, page_rank_cancellable,
        shortest_path_cancellable, strongly_connected_components_cancellable,
        triangle_count_cancellable, triangle_count_range_cancellable,
        weakly_connected_components_cancellable,
    },
    types::{EntityKind, LabelId, PropertyId, RelationshipTypeId},
};

use super::{
    BindCapabilities, ColumnType, DependencyStamp, ExecutionStreamItem, OptimizerInput,
    PhysicalOperator, PhysicalPlan, QueryResult, ResultBatch, ResultColumn, ResultEdge, ResultNode,
    ResultValue, ScanAccessPath, Statement, StatementStats, VectorAccessPath,
    ast::*,
    bind_with_parameters, bind_with_procedures,
    equality_key::{
        append_list_header, append_node_identity, append_relationship_identity,
        append_value as append_equality_value, value_key,
    },
    expression::{contains_aggregate, is_aggregate_function, reads_property_where},
    optimize, parse, plan,
    plan_cache::{self, EarlyPlanCacheKey, PlanCacheKey},
    planner::{MatchGroupId, plan_existential_subquery},
    procedure::{
        ProcedureCatalog, ProcedureDefinition, ProcedureSignature, ResolvedProcedure, validate_call,
    },
    value::{Truth, compare_predicate, contains as list_contains, equal, total_compare, truth},
    view::{GraphReadView, TemporalReadView},
};

#[cfg(feature = "legacy-graph")]
#[path = "executor_resident.rs"]
mod resident_execution;
#[cfg(feature = "legacy-graph")]
use resident_execution::*;
#[cfg(feature = "legacy-graph")]
pub(crate) use resident_execution::{
    evaluate_explicit_duration_constructor, evaluate_explicit_temporal_constructor,
};

#[derive(Clone, Copy, Debug)]
pub struct VectorSearchSource<'a> {
    pub property: PropertyId,
    pub exact: &'a VectorIndex,
    pub approximate: Option<&'a IvfPqIndex>,
    pub profile_hash: [u8; 32],
}

/// Scored owner evidence emitted by one physical SEARCH execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorSearchTrace {
    pub index_name: String,
    pub profile_hash: [u8; 32],
    pub access: ResidentVectorAccess,
    pub candidate_budget: u32,
    pub build_generation: [u8; 32],
    pub bookmark: Bookmark,
    pub hits: Vec<crate::graph::VectorHit>,
    /// Explicit candidate strategy; `access` records the final canonical scoring boundary.
    #[serde(default)]
    pub retrieval_method: super::SearchMethod,
    /// Hybrid scores are reciprocal rank fusion values, not raw vector similarities.
    #[serde(default)]
    pub hybrid: bool,
}

/// Execution inputs resolved by the protocol/transaction layer.
pub struct ExecutionContext<'a> {
    pub project_id: ProjectId,
    pub graph: &'a GraphStore,
    /// Small transaction-local name dictionary including prior statement declarations.
    pub binding_catalog: &'a crate::graph::NameCatalog,
    /// Prior uncommitted statements, applied as a sparse read-own-writes overlay.
    pub prior_graph_mutations: &'a [GraphMutation],
    pub temporal: Option<&'a TemporalStore>,
    /// Prior uncommitted temporal samples in the same explicit transaction.
    pub prior_temporal_mutations: &'a [PreparedTemporalMutation],
    pub vector_indexes: BTreeMap<String, VectorSearchSource<'a>>,
    /// ONLINE scalar indexes from the same immutable project snapshot.
    pub scalar_indexes: Option<&'a IndexCatalog>,
    pub text_embedding: Option<&'a dyn TextEmbedding>,
    pub parameters: BTreeMap<String, ResultValue>,
    pub bookmark: Bookmark,
    pub mutation_revision: u64,
    pub resolved_time_nanos: i64,
    /// Explicit transaction start time; autocommit uses the resolved statement time.
    pub transaction_time_nanos: Option<i64>,
    pub next_node_id: u64,
    pub next_edge_id: u64,
    pub predicate_versions: BTreeMap<DependencyStamp, u64>,
    pub capabilities: BindCapabilities,
    pub max_result_rows: usize,
    pub max_batch_rows: usize,
    /// Rebuildable statistics generation cached by the owning project snapshot when available.
    pub optimizer_statistics: Option<&'a StatisticsSnapshot>,
    /// Complete resident execution image for this project, when its bookmark matches exactly.
    pub backend: Option<&'a dyn ExecutionBackend>,
    pub cancellation: CancellationToken,
    pub deadline: Option<Instant>,
    /// Engine-owned value resolved only from the query's parsed `AT TIME` preamble.
    pub resolved_query_at_time_nanos: Option<i64>,
}

/// A normal query execution context scoped to one immutable ephemeral procedure catalog.
/// Keeping this as a short-lived wrapper avoids process-global registration and prevents fixture
/// procedures from leaking into unrelated queries or projects.
pub struct ProcedureExecutionContext<'scope, 'graph> {
    context: &'scope mut ExecutionContext<'graph>,
    procedures: &'scope ProcedureCatalog,
}

impl<'graph> ExecutionContext<'graph> {
    pub fn with_procedures<'scope>(
        &'scope mut self,
        procedures: &'scope ProcedureCatalog,
    ) -> ProcedureExecutionContext<'scope, 'graph> {
        ProcedureExecutionContext {
            context: self,
            procedures,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EntityDependency {
    Node(NodeId),
    Relationship(EdgeId),
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TransactionDependencies {
    pub entities: BTreeMap<EntityDependency, u64>,
    pub predicates: BTreeMap<DependencyStamp, u64>,
    pub write_targets: BTreeSet<EntityDependency>,
}

#[derive(Clone, Debug)]
pub struct PreparedTemporalMutation {
    pub entity_kind: EntityKind,
    /// Stable label ID for a node or relationship-type ID for a relationship.
    pub target: u64,
    pub sample: TemporalSample,
    /// The event timestamp is provisional until the sequencer resolves commit time.
    pub uses_commit_time: bool,
}

#[derive(Clone, Debug)]
pub struct ExecutionOutput {
    pub result: QueryResult,
    pub graph_mutations: Vec<GraphMutation>,
    pub temporal_mutations: Vec<PreparedTemporalMutation>,
    pub dependencies: TransactionDependencies,
    pub administrative: Option<Statement>,
    /// Bounded engine-owned physical evidence; never encoded into semantic model content.
    pub vector_searches: Vec<VectorSearchTrace>,
    /// Ephemeral internal diagnostic; a legal execution can restart at most once.
    pub runtime_replans: u8,
}

/// Stateless query pipeline. Transaction ownership and canonical publication happen above it.
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryEngine;

impl QueryEngine {
    /// Checks the existing direct scalar read path before acquiring resident execution access.
    pub fn uses_direct_node_scan(&self, bound: super::BoundQuery) -> Result<bool> {
        let mut physical = plan(bound)?;
        // Logical lowering leaves access unspecified; test the canonical scan shape before
        // the optimizer chooses its label or property access path.
        if let Some(PhysicalOperator::ScanPattern { access, .. }) = physical.operators.first_mut()
            && matches!(access, ScanAccessPath::Unspecified)
        {
            *access = ScanAccessPath::AllNodes;
        }
        Ok(plan_direct_node_scan(&physical).is_some())
    }

    pub fn execute(
        &self,
        source: &str,
        context: &mut ExecutionContext<'_>,
    ) -> Result<ExecutionOutput> {
        check_execution(context)?;
        let (plan, force_host_adaptive) = prepared_plan(source, context, None)?;
        execute_plan(plan, context, None, None, force_host_adaptive)
    }

    /// Executes with procedures visible only for this scoped execution.
    pub fn execute_with_procedures(
        &self,
        source: &str,
        scoped: ProcedureExecutionContext<'_, '_>,
    ) -> Result<ExecutionOutput> {
        let ProcedureExecutionContext {
            context,
            procedures,
        } = scoped;
        check_execution(context)?;
        let (plan, force_host_adaptive) = prepared_plan(source, context, Some(procedures))?;
        execute_plan(plan, context, Some(procedures), None, force_host_adaptive)
    }

    /// Executes a query while synchronously yielding schema and bounded columnar batches.
    /// The returned result contains only terminal metadata and never duplicates yielded batches.
    pub fn execute_streaming(
        &self,
        source: &str,
        context: &mut ExecutionContext<'_>,
        emit: &mut dyn FnMut(ExecutionStreamItem) -> Result<()>,
    ) -> Result<ExecutionOutput> {
        check_execution(context)?;
        let (plan, force_host_adaptive) = prepared_plan(source, context, None)?;
        if !plan.read_only {
            return Err(Error::new(
                ErrorCode::QueryType,
                "stream-before-commit execution is restricted to read-only queries",
            ));
        }
        execute_plan(plan, context, None, Some(emit), force_host_adaptive)
    }

    #[cfg(test)]
    pub fn execute_unoptimized(
        &self,
        source: &str,
        context: &mut ExecutionContext<'_>,
    ) -> Result<ExecutionOutput> {
        check_execution(context)?;
        let query = parse(source)?;
        let bound = bind_with_parameters(
            query,
            context.binding_catalog,
            context.capabilities,
            &context.parameters,
        )?;
        execute_plan(
            std::sync::Arc::new(plan(bound)?),
            context,
            None,
            None,
            false,
        )
    }
}

fn prepared_plan(
    source: &str,
    context: &ExecutionContext<'_>,
    procedures: Option<&ProcedureCatalog>,
) -> Result<(std::sync::Arc<PhysicalPlan>, bool)> {
    let backend = context
        .backend
        .map_or(crate::execution::BackendKind::Cpu, ExecutionBackend::kind);
    let scratch_budget_bytes = context
        .backend
        .map_or(usize::MAX, ExecutionBackend::available_query_scratch_bytes);
    let index_generation = context
        .scalar_indexes
        .map_or([0_u8; 32], IndexCatalog::optimizer_generation);
    // Plans are keyed by the statistics epoch, not the graph revision: an ordinary write must
    // not invalidate every cached plan. Without a published snapshot, statistics are collected
    // per plan, so the revision is the only safe key.
    let statistics_revision = context.optimizer_statistics.map_or_else(
        || context.graph.revision(),
        |statistics| statistics.optimizer_epoch,
    );
    let runtime_checkpoint_eligible =
        context.prior_graph_mutations.is_empty() && context.prior_temporal_mutations.is_empty();
    check_execution(context)?;
    let early_key = procedures
        .is_none()
        .then(|| {
            EarlyPlanCacheKey::new(
                context.project_id,
                source,
                context.binding_catalog,
                index_generation,
                &context.parameters,
                statistics_revision,
                backend,
                super::optimizer::backend_capability_bits(backend),
                context.capabilities,
                runtime_checkpoint_eligible,
                scratch_budget_bytes,
                context.max_result_rows,
            )
        })
        .transpose()?;
    if let Some(early_key) = early_key.as_ref() {
        if let Some(plan) = plan_cache::get_early(early_key, &context.parameters) {
            return Ok(plan);
        }
    }
    let query = parse(source)?;
    check_execution(context)?;
    let bound = match procedures {
        Some(procedures) => bind_with_procedures(
            query,
            context.binding_catalog,
            context.capabilities,
            procedures,
            &context.parameters,
        )?,
        None => bind_with_parameters(
            query,
            context.binding_catalog,
            context.capabilities,
            &context.parameters,
        )?,
    };
    let physical = plan(bound)?;
    let collected;
    let statistics = if let Some(statistics) = context.optimizer_statistics {
        statistics
    } else {
        collected = StatisticsSnapshot::collect(context.graph);
        &collected
    };
    // Broad query classes stay on the admitted resident backend. Only a Metal-optimized plan can
    // prove the selective/direct host shapes below, after which it is re-planned once with CPU
    // costs and both the plan and route bit are cached.
    let optimizer_backend = backend;
    // An explicitly admitted CPU backend has a real resident scratch limit too. Preserve that
    // admission contract here; only the detached selective host replan below receives unbounded
    // backend scratch because it does not execute against the resident backend at all.
    let optimizer_scratch_budget_bytes = scratch_budget_bytes;
    let mut force_host_adaptive = false;
    let host_replan_candidate = (backend == crate::execution::BackendKind::Metal
        && !context.capabilities.require_native_execution
        && context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && optimizer_backend != crate::execution::BackendKind::Cpu)
        .then(|| physical.clone());
    let temporal_mode = plan_temporal_mode(&physical);
    let key = procedures
        .is_none()
        .then(|| {
            PlanCacheKey::new(
                context.project_id,
                source,
                context.binding_catalog,
                index_generation,
                &context.parameters,
                statistics_revision,
                backend,
                super::optimizer::backend_capability_bits(backend),
                context.capabilities,
                physical.read_layers,
                temporal_mode,
                runtime_checkpoint_eligible,
                scratch_budget_bytes,
                context.max_result_rows,
            )
        })
        .transpose()?;
    if let Some(key) = &key
        && let Some(plan) = plan_cache::get(key, &context.parameters)
    {
        return Ok(plan);
    }
    let (mut plan, mut profile) = optimize(
        physical,
        OptimizerInput {
            statistics,
            catalog: context.binding_catalog,
            indexes: context.scalar_indexes,
            parameters: &context.parameters,
            backend: optimizer_backend,
            scratch_budget_bytes: optimizer_scratch_budget_bytes,
            max_result_rows: context.max_result_rows,
            runtime_feedback: None,
            allow_runtime_checkpoint: runtime_checkpoint_eligible,
        },
    );
    if let Some(cpu_physical) = host_replan_candidate
        && (plan_is_host_fast_read(&plan)
            || plan_is_host_indexed_seek_read(&plan)
            || plan_direct_node_scan(&plan).is_some())
    {
        // The Metal optimizer has now proved a selective seek or direct node scan. Re-plan from
        // the unoptimized IR with CPU costs instead of executing a Metal-costed access path on the
        // host. This happens only on a cold cache miss; the plan and route bit are cached together.
        (plan, profile) = optimize(
            cpu_physical,
            OptimizerInput {
                statistics,
                catalog: context.binding_catalog,
                indexes: context.scalar_indexes,
                parameters: &context.parameters,
                backend: crate::execution::BackendKind::Cpu,
                scratch_budget_bytes: usize::MAX,
                max_result_rows: context.max_result_rows,
                runtime_feedback: None,
                allow_runtime_checkpoint: runtime_checkpoint_eligible,
            },
        );
        force_host_adaptive = true;
    }
    if context.backend.is_some() && !profile.scratch_feasible {
        return Err(Error::retryable(
            ErrorCode::GpuAdmissionFailure,
            format!(
                "query plan requires an estimated {} scratch bytes but only {} are available",
                profile.estimated_peak_scratch_bytes, scratch_budget_bytes
            ),
            Some(10),
        ));
    }
    let plan = std::sync::Arc::new(plan);
    if let Some(key) = key {
        let early_key = early_key
            .ok_or_else(|| Error::internal("cacheable physical plan has no exact-source key"))?;
        plan_cache::insert(
            early_key,
            key,
            std::sync::Arc::clone(&plan),
            force_host_adaptive,
            profile.specialized_parameters.clone(),
        );
    }
    Ok((plan, force_host_adaptive))
}

fn plan_temporal_mode(plan: &PhysicalPlan) -> u8 {
    let mut mode = u8::from(plan.at_time.is_some());
    if plan
        .operators
        .iter()
        .chain(
            plan.unions
                .iter()
                .flat_map(|(_, operators)| operators.iter()),
        )
        .any(|operator| {
            matches!(
                operator,
                PhysicalOperator::TemporalHistory(_)
                    | PhysicalOperator::TemporalWindow(_)
                    | PhysicalOperator::TemporalHistoryWindow { .. }
            )
        })
    {
        mode |= 1 << 1;
    }
    mode
}

/// A statement-owned list shared between the rows that carry it.
///
/// Cloning copies a pointer. Reads go through `Deref`; the first write through `DerefMut`
/// copies the elements if another row still holds them, so a change is never visible
/// elsewhere. Consuming iteration takes the elements without copying when unshared.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(transparent)]
struct SharedList(Arc<Vec<BindingValue>>);

/// A statement-owned map with the same sharing and copy-on-write rules as [`SharedList`].
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[serde(transparent)]
struct SharedMap(Arc<BTreeMap<String, BindingValue>>);

macro_rules! shared_container {
    ($shared:ident, $inner:ty, $item:ty, $borrowed:ty) => {
        impl std::ops::Deref for $shared {
            type Target = $inner;
            fn deref(&self) -> &$inner {
                &self.0
            }
        }
        impl std::ops::DerefMut for $shared {
            fn deref_mut(&mut self) -> &mut $inner {
                Arc::make_mut(&mut self.0)
            }
        }
        impl From<$inner> for $shared {
            fn from(values: $inner) -> Self {
                Self(Arc::new(values))
            }
        }
        impl FromIterator<$item> for $shared {
            fn from_iter<I: IntoIterator<Item = $item>>(values: I) -> Self {
                Self(Arc::new(values.into_iter().collect()))
            }
        }
        impl IntoIterator for $shared {
            type Item = $item;
            type IntoIter = <$inner as IntoIterator>::IntoIter;
            fn into_iter(self) -> Self::IntoIter {
                Arc::unwrap_or_clone(self.0).into_iter()
            }
        }
        impl<'a> IntoIterator for &'a $shared {
            type Item = $borrowed;
            type IntoIter = <&'a $inner as IntoIterator>::IntoIter;
            fn into_iter(self) -> Self::IntoIter {
                self.0.iter()
            }
        }
        impl $shared {
            /// The elements, without copying unless another row shares them.
            fn into_inner(self) -> $inner {
                Arc::unwrap_or_clone(self.0)
            }
        }
    };
}
shared_container!(
    SharedList,
    Vec<BindingValue>,
    BindingValue,
    &'a BindingValue
);
shared_container!(
    SharedMap,
    BTreeMap<String, BindingValue>,
    (String, BindingValue),
    (&'a String, &'a BindingValue)
);

#[derive(Clone, Debug, PartialEq, Serialize)]
enum BindingValue {
    Node(u32),
    Relationship(u32),
    Path {
        nodes: Vec<u32>,
        relationships: Vec<u32>,
    },
    /// Statement-owned containers retain entity bindings without exposing mutation authority in
    /// the public `ResultValue` representation. Values originating outside this execution are
    /// recursively wrapped with untrusted leaves instead.
    ///
    /// Containers are shared: copying a row that carries a list or map copies a pointer, not
    /// the elements. A writer that changes one first takes a private copy (`Arc::make_mut`),
    /// so no other row ever observes the change.
    List(SharedList),
    Map(SharedMap),
    Value(ResultValue),
    Null,
}

/// Compact deterministic binding row. Typical graph pipelines stay inline and avoid one tree
/// allocation plus one node allocation per bound symbol.
#[derive(Clone, Debug, Default, Serialize)]
struct Row {
    values: SmallVec<[(String, BindingValue); 2]>,
    /// Dense relationship identities already selected by patterns in the current MATCH clause.
    /// This is execution metadata, not a Cypher binding: projections, equality, and result
    /// serialization must never expose it. A different `MatchGroupId` clears the set.
    #[serde(skip)]
    match_group: Option<MatchGroupId>,
    #[serde(skip)]
    match_relationships: BTreeSet<u32>,
}

impl PartialEq for Row {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl Row {
    fn new() -> Self {
        Self::default()
    }

    fn get(&self, name: &str) -> Option<&BindingValue> {
        self.values
            .binary_search_by(|(candidate, _)| candidate.as_str().cmp(name))
            .ok()
            .and_then(|position| self.values.get(position).map(|(_, value)| value))
    }

    fn contains_key(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    fn remove(&mut self, name: &str) -> Option<BindingValue> {
        self.values
            .binary_search_by(|(candidate, _)| candidate.as_str().cmp(name))
            .ok()
            .map(|position| self.values.remove(position).1)
    }

    fn insert(&mut self, name: String, value: BindingValue) -> Option<BindingValue> {
        match self
            .values
            .binary_search_by(|(candidate, _)| candidate.as_str().cmp(name.as_str()))
        {
            Ok(position) => Some(std::mem::replace(&mut self.values[position].1, value)),
            Err(position) => {
                self.values.insert(position, (name, value));
                None
            }
        }
    }

    fn insert_if_absent(&mut self, name: String, value: BindingValue) {
        if let Err(position) = self
            .values
            .binary_search_by(|(candidate, _)| candidate.as_str().cmp(name.as_str()))
        {
            self.values.insert(position, (name, value));
        }
    }

    fn keys(&self) -> impl Iterator<Item = &String> {
        self.values.iter().map(|(name, _)| name)
    }

    fn values(&self) -> impl Iterator<Item = &BindingValue> {
        self.values.iter().map(|(_, value)| value)
    }

    fn enter_match_group(&mut self, match_group: MatchGroupId) {
        if self.match_group != Some(match_group) {
            self.match_group = Some(match_group);
            self.match_relationships.clear();
        }
    }

    fn reset_match_group(&mut self) {
        self.match_group = None;
        self.match_relationships.clear();
    }
}

impl<'a> IntoIterator for &'a Row {
    type Item = &'a (String, BindingValue);
    type IntoIter = std::slice::Iter<'a, (String, BindingValue)>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl<const N: usize> From<[(String, BindingValue); N]> for Row {
    fn from(values: [(String, BindingValue); N]) -> Self {
        let mut row = Self::new();
        for (name, value) in values {
            row.insert(name, value);
        }
        row
    }
}

const INTERNAL_WINDOW_EMPTY: &str = "\0window_empty";

fn check_execution(context: &ExecutionContext<'_>) -> Result<()> {
    if context.cancellation.is_cancelled() {
        return Err(Error::new(
            ErrorCode::Cancelled,
            "query execution cancelled",
        ));
    }
    if context
        .deadline
        .is_some_and(|deadline| Instant::now() >= deadline)
    {
        return Err(Error::new(
            ErrorCode::DeadlineExceeded,
            "query execution deadline exceeded",
        ));
    }
    Ok(())
}

fn current_backend<'a>(
    state: &'a ExecutionState<'_>,
    context: &'a ExecutionContext<'_>,
) -> Option<&'a dyn ExecutionBackend> {
    let backend = state.resident_backend.as_deref().or_else(|| {
        state
            .allow_context_backend
            .then_some(context.backend)
            .flatten()
    })?;
    (backend.resident_bookmark(context.project_id) == Some(context.bookmark)
        && backend.resident_graph_revision(context.project_id) == Some(state.graph.revision()))
    .then_some(backend)
}

fn execute_plan(
    plan: std::sync::Arc<PhysicalPlan>,
    context: &mut ExecutionContext<'_>,
    procedures: Option<&ProcedureCatalog>,
    stream: Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
    force_host_adaptive: bool,
) -> Result<ExecutionOutput> {
    if !force_host_adaptive {
        return execute_plan_with_selected_backend(plan, context, procedures, stream, false);
    }
    // The CPU route is an execution boundary, not a hint. Temporarily hiding the accelerator from
    // the whole executor prevents an opportunistic sort/group/path helper from re-entering Metal
    // mid-plan. Option<&dyn ExecutionBackend> is copied, no query data or graph bytes are cloned,
    // and restoration happens for both success and error results.
    let accelerator = context.backend;
    context.backend = None;
    let result = execute_plan_with_selected_backend(plan, context, procedures, stream, true);
    context.backend = accelerator;
    result
}

fn execute_plan_with_selected_backend(
    mut plan: std::sync::Arc<PhysicalPlan>,
    context: &mut ExecutionContext<'_>,
    procedures: Option<&ProcedureCatalog>,
    stream: Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
    force_host_adaptive: bool,
) -> Result<ExecutionOutput> {
    let prior_at_time = context.resolved_query_at_time_nanos;
    let graph = transaction_graph_view(context)?;
    let temporal = transaction_temporal_view(context)?;
    context.resolved_query_at_time_nanos = match &plan.at_time {
        Some(expression) => Some(timestamp_nanos(&evaluate_with_temporal(
            expression,
            &Row::new(),
            &graph,
            context,
            Some(&temporal),
            context.bookmark.index,
        )?)?),
        None => None,
    };
    // Cached plans are shared. Only a plan whose runtime values must be substituted into it is
    // copied first; every other execution reads the cached plan directly.
    let result = if plan_requires_runtime_rewrite(&plan) {
        let owned = std::sync::Arc::make_mut(&mut plan);
        resolve_plan_row_counts(owned, &graph, &temporal, context).and_then(|()| {
            preflight_context_free_runtime_expressions(owned, &graph, &temporal, context)
        })
    } else {
        Ok(())
    }
    .and_then(|()| execute_plan_inner(plan, context, procedures, stream, force_host_adaptive));
    context.resolved_query_at_time_nanos = prior_at_time;
    result
}

/// Whether `resolve_plan_row_counts` or `preflight_context_free_runtime_expressions` could change
/// (or reject) the plan: a SKIP/LIMIT that is not already a non-negative integer literal, a MERGE
/// whose property values may be substituted, or a percentile aggregate.
fn plan_requires_runtime_rewrite(plan: &PhysicalPlan) -> bool {
    fn mentions_percentile(expression: &Expression) -> bool {
        if let Expression::Function { name, .. } = expression
            && name.last().is_some_and(|name| {
                name.eq_ignore_ascii_case("percentilecont")
                    || name.eq_ignore_ascii_case("percentiledisc")
            })
        {
            return true;
        }
        super::expression::children(expression)
            .into_iter()
            .any(mentions_percentile)
    }
    plan.operators
        .iter()
        .chain(plan.unions.iter().flat_map(|(_, operators)| operators))
        .any(|operator| match operator {
            PhysicalOperator::Skip(expression) | PhysicalOperator::Limit(expression) => !matches!(
                expression,
                Expression::Literal(ScalarValue::Integer(count)) if *count >= 0
            ),
            PhysicalOperator::MergePattern { .. } => true,
            PhysicalOperator::Project { projection, .. } => projection
                .items
                .iter()
                .any(|item| mentions_percentile(&item.expression)),
            PhysicalOperator::Sort(items) | PhysicalOperator::TopK { items, .. } => items
                .iter()
                .any(|item| mentions_percentile(&item.expression)),
            _ => false,
        })
}

fn resolve_plan_row_counts(
    plan: &mut PhysicalPlan,
    graph: &GraphReadView<'_>,
    temporal: &TemporalReadView<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    for operators in std::iter::once(&mut plan.operators)
        .chain(plan.unions.iter_mut().map(|(_, operators)| operators))
    {
        for operator in operators {
            let expression = match operator {
                PhysicalOperator::Skip(expression) | PhysicalOperator::Limit(expression) => {
                    expression
                }
                _ => continue,
            };
            let value = evaluate_with_temporal(
                expression,
                &Row::new(),
                graph,
                context,
                Some(temporal),
                context.bookmark.index,
            )?;
            let count = evaluate_row_count_value(value)?;
            let count = i64::try_from(count).map_err(|_| {
                Error::new(
                    ErrorCode::QueryType,
                    "SKIP/LIMIT value exceeds the supported row-count range",
                )
            })?;
            *expression = Expression::Literal(ScalarValue::Integer(count));
        }
    }
    Ok(())
}

/// Resolves the small set of runtime values which are deterministic and need no row, entity, or
/// graph binding. This remains an executor preflight so semantic failures keep their runtime
/// phase, but it runs before resident admission so CPU and GPU report the same semantic error.
/// Successful values replace their original expression, ensuring the normal execution path never
/// evaluates the original expression a second time.
fn preflight_context_free_runtime_expressions(
    plan: &mut PhysicalPlan,
    graph: &GraphReadView<'_>,
    temporal: &TemporalReadView<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    for operators in std::iter::once(&mut plan.operators)
        .chain(plan.unions.iter_mut().map(|(_, operators)| operators))
    {
        for operator in operators {
            match operator {
                PhysicalOperator::MergePattern { pattern, .. } => {
                    preflight_merge_pattern_properties(pattern, graph, temporal, context)?;
                }
                PhysicalOperator::Project { projection, .. } => {
                    for item in &mut projection.items {
                        preflight_percentile_arguments(
                            &mut item.expression,
                            graph,
                            temporal,
                            context,
                        )?;
                    }
                }
                PhysicalOperator::Sort(items) | PhysicalOperator::TopK { items, .. } => {
                    for item in items {
                        preflight_percentile_arguments(
                            &mut item.expression,
                            graph,
                            temporal,
                            context,
                        )?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn preflight_merge_pattern_properties(
    pattern: &mut Pattern,
    graph: &GraphReadView<'_>,
    temporal: &TemporalReadView<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    preflight_merge_property_entries(&mut pattern.start.properties, graph, temporal, context)?;
    for step in &mut pattern.steps {
        preflight_merge_property_entries(
            &mut step.relationship.properties,
            graph,
            temporal,
            context,
        )?;
        preflight_merge_property_entries(&mut step.node.properties, graph, temporal, context)?;
    }
    Ok(())
}

fn preflight_merge_property_entries(
    entries: &mut [(String, Expression)],
    graph: &GraphReadView<'_>,
    temporal: &TemporalReadView<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    for (name, expression) in entries {
        if !preflight_expression_is_context_free(expression, &context.parameters) {
            continue;
        }
        let value = evaluate_with_temporal(
            expression,
            &Row::new(),
            graph,
            context,
            Some(temporal),
            context.bookmark.index,
        )?;
        let value = scalar(value)?;
        if matches!(value, ScalarValue::Null) {
            return Err(merge_null_property_error(name));
        }
        *expression = Expression::Literal(value);
    }
    Ok(())
}

fn preflight_percentile_arguments(
    expression: &mut Expression,
    graph: &GraphReadView<'_>,
    temporal: &TemporalReadView<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    if expression.existential_subquery_parts().is_some()
        || expression.pattern_predicate_pattern().is_some()
        || expression.pattern_comprehension_parts().is_some()
    {
        return Ok(());
    }

    if let Expression::Function {
        name, arguments, ..
    } = expression
        && matches!(
            name.join(".").to_ascii_lowercase().as_str(),
            "percentilecont" | "percentiledisc"
        )
        && let Some(percentile_expression) = arguments.get_mut(1)
        && preflight_expression_is_context_free(percentile_expression, &context.parameters)
    {
        let preserve_parameter = matches!(percentile_expression, Expression::Parameter(_));
        let value = evaluate_with_temporal(
            percentile_expression,
            &Row::new(),
            graph,
            context,
            Some(temporal),
            context.bookmark.index,
        )?;
        let percentile = numeric(&value)?;
        validate_percentile_argument(percentile)?;
        if !preserve_parameter {
            *percentile_expression = Expression::Literal(scalar(value)?);
        }
    }

    match expression {
        Expression::Property(source, _)
        | Expression::Unary {
            operand: source, ..
        }
        | Expression::IsNull {
            expression: source, ..
        } => preflight_percentile_arguments(source, graph, temporal, context)?,
        Expression::List(values)
        | Expression::Function {
            arguments: values, ..
        } => {
            for value in values {
                preflight_percentile_arguments(value, graph, temporal, context)?;
            }
        }
        Expression::Map(values) => {
            for (_, value) in values {
                preflight_percentile_arguments(value, graph, temporal, context)?;
            }
        }
        Expression::MapProjection { source, items } => {
            preflight_percentile_arguments(source, graph, temporal, context)?;
            for item in items {
                if let MapProjectionItem::Entry(_, value) = item {
                    preflight_percentile_arguments(value, graph, temporal, context)?;
                }
            }
        }
        Expression::Case {
            operand,
            alternatives,
            default,
        } => {
            if let Some(operand) = operand {
                preflight_percentile_arguments(operand, graph, temporal, context)?;
            }
            for alternative in alternatives {
                preflight_percentile_arguments(&mut alternative.when, graph, temporal, context)?;
                preflight_percentile_arguments(&mut alternative.then, graph, temporal, context)?;
            }
            if let Some(default) = default {
                preflight_percentile_arguments(default, graph, temporal, context)?;
            }
        }
        Expression::ListComprehension {
            list,
            predicate,
            projection,
            ..
        } => {
            preflight_percentile_arguments(list, graph, temporal, context)?;
            if let Some(predicate) = predicate {
                preflight_percentile_arguments(predicate, graph, temporal, context)?;
            }
            if let Some(projection) = projection {
                preflight_percentile_arguments(projection, graph, temporal, context)?;
            }
        }
        Expression::Reduce {
            initial,
            list,
            expression,
            ..
        } => {
            preflight_percentile_arguments(initial, graph, temporal, context)?;
            preflight_percentile_arguments(list, graph, temporal, context)?;
            preflight_percentile_arguments(expression, graph, temporal, context)?;
        }
        Expression::ListPredicate {
            list, predicate, ..
        }
        | Expression::Binary {
            left: list,
            right: predicate,
            ..
        }
        | Expression::Index {
            expression: list,
            index: predicate,
        } => {
            preflight_percentile_arguments(list, graph, temporal, context)?;
            preflight_percentile_arguments(predicate, graph, temporal, context)?;
        }
        Expression::Slice {
            expression,
            start,
            end,
        } => {
            preflight_percentile_arguments(expression, graph, temporal, context)?;
            if let Some(start) = start {
                preflight_percentile_arguments(start, graph, temporal, context)?;
            }
            if let Some(end) = end {
                preflight_percentile_arguments(end, graph, temporal, context)?;
            }
        }
        Expression::Literal(_)
        | Expression::Parameter(_)
        | Expression::Variable(_)
        | Expression::ExistentialSubquery(_)
        | Expression::Star => {}
    }
    Ok(())
}

fn preflight_expression_is_context_free(
    expression: &Expression,
    parameters: &BTreeMap<String, ResultValue>,
) -> bool {
    if expression.existential_subquery_parts().is_some()
        || expression.pattern_predicate_pattern().is_some()
        || expression.pattern_comprehension_parts().is_some()
        || expression.entity_label_predicate_parts().is_some()
    {
        return false;
    }
    match expression {
        Expression::Literal(_) => true,
        Expression::Parameter(name) => parameters
            .get(name)
            .is_some_and(preflight_value_is_context_free),
        Expression::Property(source, _)
        | Expression::Unary {
            operand: source, ..
        }
        | Expression::IsNull {
            expression: source, ..
        } => preflight_expression_is_context_free(source, parameters),
        Expression::List(values) => values
            .iter()
            .all(|value| preflight_expression_is_context_free(value, parameters)),
        Expression::Map(values) => values
            .iter()
            .all(|(_, value)| preflight_expression_is_context_free(value, parameters)),
        Expression::MapProjection { source, items } => {
            preflight_expression_is_context_free(source, parameters)
                && items.iter().all(|item| match item {
                    MapProjectionItem::AllProperties | MapProjectionItem::Property(_) => true,
                    MapProjectionItem::Variable(_) => false,
                    MapProjectionItem::Entry(_, value) => {
                        preflight_expression_is_context_free(value, parameters)
                    }
                })
        }
        Expression::Case {
            operand,
            alternatives,
            default,
        } => {
            operand
                .as_deref()
                .is_none_or(|value| preflight_expression_is_context_free(value, parameters))
                && alternatives.iter().all(|alternative| {
                    preflight_expression_is_context_free(&alternative.when, parameters)
                        && preflight_expression_is_context_free(&alternative.then, parameters)
                })
                && default
                    .as_deref()
                    .is_none_or(|value| preflight_expression_is_context_free(value, parameters))
        }
        Expression::Function {
            name, arguments, ..
        } => {
            !(name.len() == 1 && name[0].eq_ignore_ascii_case("rand"))
                && !is_aggregate_function(name)
                && arguments
                    .iter()
                    .all(|argument| preflight_expression_is_context_free(argument, parameters))
        }
        Expression::Binary { left, right, .. }
        | Expression::Index {
            expression: left,
            index: right,
        } => {
            preflight_expression_is_context_free(left, parameters)
                && preflight_expression_is_context_free(right, parameters)
        }
        Expression::Slice {
            expression,
            start,
            end,
        } => {
            preflight_expression_is_context_free(expression, parameters)
                && start
                    .as_deref()
                    .is_none_or(|value| preflight_expression_is_context_free(value, parameters))
                && end
                    .as_deref()
                    .is_none_or(|value| preflight_expression_is_context_free(value, parameters))
        }
        Expression::Variable(_)
        | Expression::ListComprehension { .. }
        | Expression::Reduce { .. }
        | Expression::ListPredicate { .. }
        | Expression::ExistentialSubquery(_)
        | Expression::Star => false,
    }
}

fn preflight_value_is_context_free(value: &ResultValue) -> bool {
    match value {
        ResultValue::Scalar(_) | ResultValue::Vector(_) => true,
        ResultValue::List(values) => values.iter().all(preflight_value_is_context_free),
        ResultValue::Map(values) => values.values().all(preflight_value_is_context_free),
        ResultValue::Node(_) | ResultValue::Relationship(_) | ResultValue::Path { .. } => false,
    }
}

fn execute_plan_inner(
    mut plan: std::sync::Arc<PhysicalPlan>,
    context: &mut ExecutionContext<'_>,
    procedures: Option<&ProcedureCatalog>,
    mut stream: Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
    force_host_adaptive: bool,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    if let Some(output) = stream_canonical_relationship_rows(&plan, context, &mut stream)? {
        return Ok(output);
    }
    // Bare cardinality reads the maintained live counter without materializing node rows.
    if !context.capabilities.require_native_execution
        && context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && let Some((label_name, output_name)) = plan_is_label_count(&plan)
    {
        let count = match &label_name {
            Some(name) => context.graph.catalog().label(name).map_or(0, |label| {
                context.graph.label_node_count(label, plan.read_layers)
            }),
            None => context.graph.node_count_in_layers(plan.read_layers),
        };
        return emit_scalar_count(count, &output_name, &plan, context, stream);
    }
    // Relationship counts: `MATCH ()-[r]->() RETURN count(r)` / `count(*)` (optionally `[r:TYPE]`)
    // reduce to the graph's O(1) live edge counters, the same way label counts do for nodes.
    if !context.capabilities.require_native_execution
        && context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && let Some((type_name, output_name)) = plan_is_relationship_count(&plan)
    {
        let count = match &type_name {
            Some(name) => {
                context
                    .graph
                    .catalog()
                    .relationship_type(name)
                    .map_or(0, |relationship_type| {
                        context
                            .graph
                            .relationship_count(relationship_type, plan.read_layers)
                    })
            }
            None => context.graph.edge_count_in_layers(plan.read_layers),
        };
        return emit_scalar_count(count, &output_name, &plan, context, stream);
    }
    if let Some(output) = stream_bounded_integer_nodes(&plan, context, &mut stream)? {
        return Ok(output);
    }
    if let Some(output) = stream_integer_node_aggregates(&plan, context, &mut stream)? {
        return Ok(output);
    }
    // `count(DISTINCT n.<int property>)` over a bare label scan: the answer is the number of distinct
    // non-null integer values of that column. Collect them in one column pass into a set instead of
    // the segmented cell-materialization path (which reduces one cell per node). count() ignores
    // NULL, so rows missing the property contribute nothing.
    if !context.capabilities.require_native_execution
        && context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && let Some((label_name, property_name, output_name)) =
            plan_is_property_distinct_count(&plan)
        && let Some(property) = context.binding_catalog.property(&property_name)
        && context.graph.node_property_is_integer(property)
        && !context
            .temporal
            .is_some_and(|temporal| temporal.declares_property(property))
    {
        let view = GraphReadView::new(context.graph);
        // A named label that does not exist matches no nodes, so the distinct count is zero.
        let label = label_name.as_deref().map(|name| view.label(name));
        if label != Some(None) {
            let label = label.flatten();
            let mut distinct = std::collections::HashSet::<i64>::new();
            for node in context.graph.scan_nodes(label, plan.read_layers) {
                if let Some(ScalarValue::Integer(value)) = node.property(property) {
                    distinct.insert(value);
                }
            }
            return emit_scalar_count(distinct.len() as u64, &output_name, &plan, context, stream);
        }
    }
    // Variable-length reachability count: `MATCH (n[:L])-[:R*min..max]->(m[:E]) RETURN count(DISTINCT m)`
    // with an anonymous, outgoing, single-type relationship and min-hops <= 1. The distinct reachable
    // end-node set is one O(V+E) frontier BFS over the resident adjacency — versus the host trail
    // enumeration, which is exponential (and hits the row budget at scale).
    if !context.capabilities.require_native_execution
        && context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && let Some(spec) = plan_is_reachable_endpoint_count(&plan)
    {
        return execute_reachable_endpoint_count(&spec, &plan, context, stream);
    }
    // Indexed point lookups cost less on the host (an equality-index hit in microseconds) than a
    // GPU command-buffer dispatch (~5-6ms fixed). Skip the resident path for them so they fall
    // through to host execution below. The conformance gate (`require_native_execution`) still
    // exercises the native path.
    let force_host_fast_read = !context.capabilities.require_native_execution
        && context
            .backend
            .is_some_and(|backend| backend.kind() != crate::execution::BackendKind::Cpu)
        && (plan_is_host_fast_read(&plan) || plan_is_host_indexed_seek_read(&plan));
    // Scalar node scans filter and project directly from the canonical graph, with an optional
    // early stop after enough rows reach a LIMIT.
    // Eligibility does not depend on LIMIT: an unlimited read must not pay resident compilation
    // and property preparation that the identical read with a nonbinding LIMIT avoids.
    // The conformance gate still exercises native execution.
    let force_host_direct_scan = context.backend.is_some()
        && !context.capabilities.require_native_execution
        && plan_direct_node_scan(&plan).is_some();
    // Production Metal nodes use the versioned measured crossover table. This is a pre-execution
    // choice against one pinned canonical generation, not a failure fallback: no work has started,
    // no graph is copied, and an unknown/unmeasured plan remains Metal-first.
    #[cfg(feature = "legacy-graph")]
    if !force_host_fast_read
        && !force_host_direct_scan
        && !force_host_adaptive
        && let Some(output) = execute_resident_plan(&plan, context, procedures, &mut stream)?
    {
        return Ok(output);
    }
    if !force_host_fast_read
        && !force_host_direct_scan
        && !force_host_adaptive
        && let Some(backend) = context.backend
        && backend.kind() != crate::execution::BackendKind::Cpu
    {
        if context.capabilities.require_native_execution && !plan_has_builtin_graph_procedure(&plan)
        {
            return Err(Error::new(
                ErrorCode::GpuAdmissionFailure,
                "active GPU execution class has no complete resident implementation for this query plan",
            ));
        }
        // Reaching here means a GPU backend is active and this plan has no resident implementation,
        // so it is evaluated on the host instead. On Apple unified memory the host IS the authority
        // and answers point/traversal reads in microseconds; many plan shapes (multi-clause writes
        // like the example-data seed, uncovered variable-length reads) are correctly and quickly run
        // here by design. This is therefore a native-*coverage* signal, not a runtime fault — and the
        // guardrail that actually enforces coverage is the conformance gate, which sets
        // `require_native_execution` and hard-errors above this point when a shape is uncovered. So at
        // production log levels this belongs at debug: emitting it at warn made every correct
        // host-executed query (the seed included) look like a malfunction. Raise the log level (or run
        // the conformance gate) to audit native coverage.
        tracing::debug!(
            backend = ?backend.kind(),
            read_only = plan.read_only,
            "query plan has no resident implementation; evaluated on the host (authority under unified memory)"
        );
    }
    // Writes whose graph access cannot stay resident are refused on a discrete GPU. Host-executing
    // such a plan there would build the canonical mutation batch from a different memory image
    // while the resident graph is the authority. Metal is different: its canonical transaction
    // graph is the same Apple unified-memory allocation addressed by the GPU, so an uncovered
    // mutation may safely use the host executor after resident compilation has declined it.
    //
    // Reads are not the same case and used to be refused alongside them. `ScanPattern` — every
    // variable-length pattern — has no host implementation admitted here, so any shape the
    // resident compilers did not cover failed outright instead of running. The resident
    // variable-path compiler is a chain of exact shape matchers grown from the pinned TCK corpus,
    // so "not covered" means "no scenario in that corpus needed it", not "cannot be answered":
    // `MATCH p=(a)-[:R*1..3]->(b) RETURN count(*)` is ordinary Cypher, is answered correctly by
    // the identical host path on a CPU node, and failed only because this node has a GPU. A
    // database that refuses a valid read because one execution strategy lacks a specialization is
    // not being strict, it is wrong. Reads now fall through to the same host execution a CPU node
    // performs, and the warn above records that native coverage was missing.
    //
    // The conformance gate is unaffected: it sets `require_native_execution`, which returns above
    // this point, so an uncovered scenario still fails there rather than passing on the host.
    #[cfg(feature = "legacy-graph")]
    if !plan.read_only
        && context
            .backend
            .is_some_and(|backend| backend.kind() != crate::execution::BackendKind::Cpu)
        && plan_requires_native_resident_execution(&plan)
        && !plan_supports_resident_mutation_execution(&plan)
        // Metal's resident image and the transaction graph share Apple unified memory. Falling
        // through here therefore executes against the same complete canonical generation; it is
        // not a host mirror, copy, or paged fallback. CUDA has discrete device authority and must
        // keep refusing an uncovered mutation plan.
        && !context
            .backend
            .is_some_and(|backend| backend.kind() == crate::execution::BackendKind::Metal)
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "active GPU execution class has no complete resident implementation for this query plan",
        ));
    }
    let mut runtime_replans = 0_u8;
    loop {
        let mut dependencies = TransactionDependencies::default();
        for dependency in &plan.dependencies {
            let version = context
                .predicate_versions
                .get(dependency)
                .copied()
                .unwrap_or(context.bookmark.index);
            dependencies.predicates.insert(dependency.clone(), version);
        }
        let mut state = ExecutionState {
            graph: transaction_graph_view(context)?,
            temporal: transaction_temporal_view(context)?,
            mutations: Vec::new(),
            temporal_mutations: Vec::new(),
            dependencies,
            next_node_id: context.next_node_id,
            next_edge_id: context.next_edge_id,
            revision: context.mutation_revision,
            created_at: resolved_created_at(context.resolved_time_nanos),
            read_layers: plan.read_layers,
            write_layer: plan.write_layer,
            stats: StatementStats::default(),
            final_columns: Vec::new(),
            scope_columns: BTreeSet::new(),
            administrative: None,
            vector_searches: Vec::new(),
            resident_backend: if force_host_adaptive {
                None
            } else {
                context
                    .backend
                    .filter(|backend| backend.kind() != crate::execution::BackendKind::Cpu)
                    .map(|backend| backend.pin_project(context.project_id))
                    .transpose()?
            },
            allow_context_backend: !force_host_adaptive,
            existential_subquery_depth: 0,
            existential_plans: std::collections::HashMap::new(),
            initial_scan_cap: plan_direct_node_scan(&plan)
                .map(|scan| scan.row_cap.unwrap_or(usize::MAX)),
        };
        let mut rows = vec![Row::new()];
        let mut feedback = None;
        let mut operator_index = 0_usize;
        let direct_filter = !context.capabilities.require_native_execution
            && plan_direct_node_scan(&plan).is_some_and(|scan| scan.filtered);
        while operator_index < plan.operators.len() {
            let operator = &plan.operators[operator_index];
            check_execution(context)?;
            let (next_rows, consumed) = if direct_filter && operator_index == 0 {
                (
                    direct_filtered_node_rows(&plan.operators, &mut state, context)?,
                    plan.operators.len(),
                )
            } else {
                apply_operator_sequence_step(
                    &plan.operators,
                    operator_index,
                    rows,
                    &mut state,
                    context,
                    procedures,
                )?
            };
            rows = next_rows;
            operator_index = operator_index.saturating_add(consumed);
            if runtime_replans == 0
                && plan.read_only
                && plan.unions.is_empty()
                && context.prior_graph_mutations.is_empty()
                && context.prior_temporal_mutations.is_empty()
                && state.mutations.is_empty()
                && state.temporal_mutations.is_empty()
                && let PhysicalOperator::CardinalityCheckpoint {
                    pattern_key,
                    estimated_rows,
                } = operator
                && super::optimizer::cardinality_misestimation(*estimated_rows, rows.len() as u64)
            {
                feedback = Some((*pattern_key, rows.len() as u64));
                break;
            }
            if rows.len() > context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "query row budget exceeded",
                ));
            }
        }
        if let Some((pattern_key, actual_rows)) = feedback {
            let collected;
            let statistics = if let Some(statistics) = context.optimizer_statistics {
                statistics
            } else {
                collected = StatisticsSnapshot::collect_project(
                    context.graph,
                    context.temporal,
                    context.scalar_indexes,
                );
                &collected
            };
            let runtime_feedback = BTreeMap::from([(pattern_key, actual_rows)]);
            let backend = if force_host_adaptive {
                crate::execution::BackendKind::Cpu
            } else {
                context
                    .backend
                    .map_or(crate::execution::BackendKind::Cpu, ExecutionBackend::kind)
            };
            let scratch_budget_bytes = if force_host_adaptive {
                usize::MAX
            } else {
                context
                    .backend
                    .map_or(usize::MAX, ExecutionBackend::available_query_scratch_bytes)
            };
            let (replanned, profile) = optimize(
                std::sync::Arc::unwrap_or_clone(plan),
                OptimizerInput {
                    statistics,
                    catalog: context.binding_catalog,
                    indexes: context.scalar_indexes,
                    parameters: &context.parameters,
                    backend,
                    scratch_budget_bytes,
                    max_result_rows: context.max_result_rows,
                    runtime_feedback: Some(&runtime_feedback),
                    allow_runtime_checkpoint: false,
                },
            );
            if backend != crate::execution::BackendKind::Cpu && !profile.scratch_feasible {
                return Err(Error::retryable(
                    ErrorCode::GpuAdmissionFailure,
                    "runtime cardinality requires more device scratch than is available",
                    Some(10),
                ));
            }
            plan = std::sync::Arc::new(replanned);
            runtime_replans = 1;
            continue;
        }
        let mut union_rows = rows;
        for (all, branch) in &plan.unions {
            check_execution(context)?;
            state.scope_columns.clear();
            let mut rows = vec![Row::new()];
            let mut operator_index = 0_usize;
            while operator_index < branch.len() {
                check_execution(context)?;
                let (next_rows, consumed) = apply_operator_sequence_step(
                    branch,
                    operator_index,
                    rows,
                    &mut state,
                    context,
                    procedures,
                )?;
                rows = next_rows;
                operator_index = operator_index.saturating_add(consumed);
            }
            union_rows.extend(rows);
            if !all {
                deduplicate_rows(&mut union_rows, &state.graph)?;
            }
        }
        let result = rows_to_result(
            &union_rows,
            &state.final_columns,
            &state.graph,
            context.bookmark,
            state.stats,
            context.max_batch_rows,
            stream,
        )?;
        return Ok(ExecutionOutput {
            result,
            graph_mutations: state.mutations,
            temporal_mutations: state.temporal_mutations,
            dependencies: state.dependencies,
            administrative: state.administrative,
            vector_searches: state.vector_searches,
            runtime_replans,
        });
    }
}

/// Version of the production CPU/Metal crossover table. The thresholds below come from the
/// 2026-08-25 Apple M5 Pro matrix in `performance-results/adaptive-routing/`.
/// Increment this when a fresh full matrix changes a threshold; keeping the policy explicit makes
/// a routing change reviewable and keeps query dispatch to one small in-process branch.
const ADAPTIVE_METAL_POLICY_VERSION: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdaptiveExecutor {
    Cpu,
    Metal,
}

fn adaptive_executor_for_graph_procedure(name: &str, nodes: usize) -> AdaptiveExecutor {
    debug_assert_eq!(ADAPTIVE_METAL_POLICY_VERSION, 8);
    let metal = match name {
        // Full production Cypher timings include filtered-adjacency setup, procedure-row
        // publication and downstream aggregation. Use the first measured winning size rather than
        // interpolating an unmeasured midpoint between matrix rows.
        "graph.degree" => nodes >= 10_000,
        "graph.trianglecount" => nodes >= 100_000,
        "graph.clusteringcoefficient" => (100_000..2_000_000).contains(&nodes),
        "graph.kcore" => nodes >= 100_000,
        // The in-place CPU delta path wins every current dense matrix size through 2M/8M and the
        // sparse 2.02M-node ICIJ graph. Preserve the final measured CPU winner above the endpoint.
        "graph.louvain" => false,
        // The remaining procedures are faster on CPU at the measured 2M-node / 8M-edge endpoint.
        // Above the measured range, preserve each procedure's last measured winner instead of
        // introducing an evidence-free backend discontinuity at 2,000,001 nodes. A larger
        // benchmark may revise this versioned policy when it establishes a real crossover.
        _ => false,
    };
    if metal {
        AdaptiveExecutor::Metal
    } else {
        AdaptiveExecutor::Cpu
    }
}

fn plan_has_builtin_graph_procedure(plan: &PhysicalPlan) -> bool {
    plan.operators.iter().any(|operator| {
        matches!(
            operator,
            PhysicalOperator::BuiltinProcedure(call)
                if call.name.len() == 2 && call.name[0].eq_ignore_ascii_case("graph")
        )
    })
}

#[cfg(test)]
mod adaptive_execution_policy_tests {
    use super::*;

    #[test]
    fn adaptive_execution_policy_keeps_only_measured_graph_procedure_wins_on_metal() {
        assert_eq!(ADAPTIVE_METAL_POLICY_VERSION, 8);
        for name in [
            "graph.bfs",
            "graph.dfs",
            "graph.shortestpath",
            "graph.dijkstra",
            "graph.wcc",
            "graph.scc",
            "graph.pagerank",
        ] {
            assert_eq!(
                adaptive_executor_for_graph_procedure(name, 2_000_000),
                AdaptiveExecutor::Cpu,
                "{name} must stay on its measured CPU winner"
            );
        }
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.degree", 100),
            AdaptiveExecutor::Cpu
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.degree", 10_000),
            AdaptiveExecutor::Metal
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.trianglecount", 10_000),
            AdaptiveExecutor::Cpu
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.trianglecount", 100_000),
            AdaptiveExecutor::Metal
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.trianglecount", 1_000_000),
            AdaptiveExecutor::Metal
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.trianglecount", 2_000_000),
            AdaptiveExecutor::Metal
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.trianglecount", usize::MAX),
            AdaptiveExecutor::Metal
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.clusteringcoefficient", 100_000),
            AdaptiveExecutor::Metal
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.clusteringcoefficient", 1_000_000),
            AdaptiveExecutor::Metal
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.clusteringcoefficient", usize::MAX),
            AdaptiveExecutor::Cpu
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.kcore", 10_000),
            AdaptiveExecutor::Cpu
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.kcore", 100_000),
            AdaptiveExecutor::Metal
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.kcore", usize::MAX),
            AdaptiveExecutor::Metal
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.louvain", 100_000),
            AdaptiveExecutor::Cpu
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.louvain", 1_000_000),
            AdaptiveExecutor::Cpu
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.louvain", 2_017_662),
            AdaptiveExecutor::Cpu,
            "ICIJ topology must use its measured CPU winner"
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.louvain", 2_000_000),
            AdaptiveExecutor::Cpu
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.louvain", 2_000_001),
            AdaptiveExecutor::Cpu
        );
        assert_eq!(
            adaptive_executor_for_graph_procedure("graph.bfs", usize::MAX),
            AdaptiveExecutor::Cpu
        );
    }
}

/// A read whose primary access is an indexed point lookup (`MATCH (n:L {indexed: value})` or a
/// stable-id lookup) that touches at most a handful of rows. On a GPU node these are dominated by
/// the fixed Metal command-buffer dispatch (~5-6ms) even though the actual work is O(1); the host
/// executor resolves the same lookup through the equality index in microseconds, reading the
/// resident graph directly (on Apple's unified memory that is the *same* physical memory the GPU
/// uses, so there is no copy). Routing these to the host beats the dispatch floor; large scans,
/// traversals, and aggregations stay on the GPU where its parallelism pays for the dispatch.
fn plan_is_host_fast_read(plan: &PhysicalPlan) -> bool {
    if !plan.read_only || plan.at_time.is_some() || !plan.unions.is_empty() {
        return false;
    }
    let mut point_scans = 0usize;
    for operator in &plan.operators {
        match operator {
            PhysicalOperator::CardinalityCheckpoint { .. }
            | PhysicalOperator::Filter(_)
            | PhysicalOperator::Project { .. }
            | PhysicalOperator::Limit(_) => {}
            PhysicalOperator::ScanPattern {
                access,
                pattern,
                optional,
                ..
            } => {
                // A bare indexed start node — no relationship expansion, which could fan out to an
                // unbounded working set that the GPU should handle.
                let point = !*optional
                    && pattern.steps.is_empty()
                    && pattern.variable.is_none()
                    && matches!(
                        access,
                        ScanAccessPath::EqualityIndex { .. } | ScanAccessPath::StableId { .. }
                    );
                if !point {
                    return false;
                }
                point_scans += 1;
            }
            _ => return false,
        }
    }
    point_scans == 1
}

/// A read that seeks a *selective* indexed/stable start node and then expands a bounded, fixed-length
/// relationship pattern. The host seeks the start through the equality index (microseconds) and walks
/// the CSR from those few nodes, versus a GPU command-buffer dispatch that scans every node of the
/// start label and expands the whole frontier (~tens of ms at 100k+). Variable-length patterns can
/// fan out an unbounded frontier and are left to the resident compiler. Gated on a small estimated
/// start-row count so a non-selective index (which would expand from many starts) still uses the GPU.
fn plan_is_host_indexed_seek_read(plan: &PhysicalPlan) -> bool {
    if !plan.read_only || plan.at_time.is_some() || !plan.unions.is_empty() {
        return false;
    }
    // Max estimated start rows that stay on the host. A selective key seek returns a handful of
    // starts; above this the GPU's parallel expand is the better tool.
    const MAX_SEED_ROWS: u64 = 1024;
    let mut seeds = 0usize;
    for operator in &plan.operators {
        match operator {
            PhysicalOperator::CardinalityCheckpoint { .. }
            | PhysicalOperator::Filter(_)
            | PhysicalOperator::Project { .. }
            | PhysicalOperator::Limit(_) => {}
            PhysicalOperator::ScanPattern {
                access,
                pattern,
                optional,
                ..
            } => {
                if *optional || pattern.variable.is_some() {
                    return false;
                }
                let selective = match access {
                    ScanAccessPath::EqualityIndex { estimated_rows, .. } => {
                        *estimated_rows <= MAX_SEED_ROWS
                    }
                    ScanAccessPath::StableId { .. } => true,
                    _ => return false,
                };
                if !selective {
                    return false;
                }
                // Fixed-length hops only — no variable-length / bounded-repetition expansion.
                if pattern.steps.iter().any(|step| {
                    step.relationship.variable_length
                        || step.relationship.min_hops.is_some()
                        || step.relationship.max_hops.is_some()
                }) {
                    return false;
                }
                seeds += 1;
            }
            _ => return false,
        }
    }
    seeds == 1
}

/// Keeps grouped counts and paginated integer sorting bounded by their output state.
fn parallel_integer_group_counts(
    context: &ExecutionContext<'_>,
    reader: Option<&crate::graph::NodePropertyReader<'_>>,
    labels: &[LabelId],
    layers: crate::graph::LayerMask,
) -> Result<Option<BTreeMap<Option<i64>, i64>>> {
    let slots = context.graph.node_slot_count();
    let permit = (slots >= 32768)
        .then(integer_scan_pool)
        .flatten()
        .and_then(IntegerScanPool::try_claim);
    let Some(permit) = permit else {
        return Ok(None);
    };
    let groups = papaya::HashMap::<Option<i64>, std::sync::atomic::AtomicI64>::new();
    let unique = std::sync::atomic::AtomicUsize::new(0);
    let tasks = permit
        .0
        .workers
        .current_num_threads()
        .saturating_mul(4)
        .min(slots / 4096);
    let width = slots.div_ceil(tasks);
    permit.0.workers.install(|| {
        (0..tasks)
            .into_par_iter()
            .with_max_len(1)
            .try_for_each(|task| {
                let groups = groups.pin();
                let capacity = context.max_batch_rows.clamp(1, 4096).next_power_of_two();
                let mut pending: Vec<Option<(&std::sync::atomic::AtomicI64, i64)>> =
                    vec![None; capacity];
                check_execution(context)?;
                for dense in task * width..((task + 1) * width).min(slots) {
                    if dense & 4095 == 0 {
                        check_execution(context)?;
                        if unique.load(AtomicOrdering::Relaxed) > context.max_result_rows {
                            return Err(Error::new(
                                ErrorCode::ResultBudgetExceeded,
                                "query row budget exceeded",
                            ));
                        }
                    }
                    let Some(node) = context.graph.node_dense(dense as u32) else {
                        continue;
                    };
                    if !layers.contains_layer(node.layer()) || !node.has_labels(labels) {
                        continue;
                    }
                    let value = reader.and_then(|reader| reader.get_integer(node));
                    let count = groups.get(&value).unwrap_or_else(|| {
                        groups.get_or_insert_with(value, || std::sync::atomic::AtomicI64::new(-1))
                    });
                    if count.load(AtomicOrdering::Relaxed) == -1
                        && count
                            .compare_exchange(
                                -1,
                                1,
                                AtomicOrdering::Relaxed,
                                AtomicOrdering::Relaxed,
                            )
                            .is_ok()
                    {
                        if unique.fetch_add(1, AtomicOrdering::Relaxed) >= context.max_result_rows {
                            return Err(Error::new(
                                ErrorCode::ResultBudgetExceeded,
                                "query row budget exceeded",
                            ));
                        }
                        continue;
                    }
                    // Only borrowed counter addresses and actual contributions enter this bounded batch.
                    let address = count as *const std::sync::atomic::AtomicI64 as usize;
                    let slot = &mut pending[((address >> 3) ^ (address >> 11)) & (capacity - 1)];
                    match slot {
                        Some((counter, amount)) if std::ptr::eq(*counter, count) => *amount += 1,
                        _ => {
                            if let Some((counter, amount)) = slot.take() {
                                counter.fetch_add(amount, AtomicOrdering::Relaxed);
                            }
                            *slot = Some((count, 1));
                        }
                    }
                }
                // Every canonical ordinal contributes once, bounding each total by u32::MAX.
                for (counter, amount) in pending.into_iter().flatten() {
                    counter.fetch_add(amount, AtomicOrdering::Relaxed);
                }
                Ok(())
            })
    })?;
    check_execution(context)?;
    Ok(Some(
        groups
            .pin()
            .iter()
            .map(|(key, count)| (*key, count.load(AtomicOrdering::Relaxed)))
            .collect(),
    ))
}

type IntegerTopRank = (bool, u64, std::cmp::Reverse<u32>);
type IntegerTopHeap =
    std::collections::BinaryHeap<std::cmp::Reverse<(IntegerTopRank, Option<i64>)>>;

#[inline]
fn integer_top_rank(value: Option<i64>, dense: u32, ascending: bool) -> IntegerTopRank {
    let ordered = u64::from_ne_bytes(value.unwrap_or_default().to_ne_bytes()) ^ (1_u64 << 63);
    (
        if ascending {
            value.is_some()
        } else {
            value.is_none()
        },
        if ascending { !ordered } else { ordered },
        std::cmp::Reverse(dense),
    )
}

#[inline]
fn retain_integer_top(heap: &mut IntegerTopHeap, cap: usize, item: (IntegerTopRank, Option<i64>)) {
    if heap.len() < cap {
        heap.push(std::cmp::Reverse(item));
    } else if heap.peek().is_some_and(|worst| item.0 > worst.0.0)
        && let Some(mut worst) = heap.peek_mut()
    {
        *worst = std::cmp::Reverse(item);
    }
}

fn parallel_integer_top(
    context: &ExecutionContext<'_>,
    reader: Option<&crate::graph::NodePropertyReader<'_>>,
    labels: &[LabelId],
    layers: crate::graph::LayerMask,
    ascending: bool,
    cap: usize,
) -> Result<Option<IntegerTopHeap>> {
    let slots = context.graph.node_slot_count();
    // At most 32 partial heaps of 1024 primitive candidates plus one output heap.
    let permit = (slots >= 32768 && (1..=1024).contains(&cap))
        .then(integer_scan_pool)
        .flatten()
        .and_then(IntegerScanPool::try_claim);
    let Some(permit) = permit else {
        return Ok(None);
    };
    #[cfg(test)]
    PARALLEL_TOP_REDUCTIONS.with(|count| count.set(count.get() + 1));
    let tasks = permit
        .0
        .workers
        .current_num_threads()
        .saturating_mul(4)
        .min(slots / 4096);
    let width = slots.div_ceil(tasks);
    let parts = permit.0.workers.install(|| {
        (0..tasks)
            .into_par_iter()
            .with_max_len(1)
            .map(|task| {
                check_execution(context)?;
                let mut heap = IntegerTopHeap::new();
                for dense in task * width..((task + 1) * width).min(slots) {
                    if dense & 4095 == 0 {
                        check_execution(context)?;
                    }
                    let Some(node) = context.graph.node_dense(dense as u32) else {
                        continue;
                    };
                    if !layers.contains_layer(node.layer()) {
                        continue;
                    }
                    let value = if let Some(reader) = reader {
                        let Some(value) = reader.get_integer_with_labels(node, labels) else {
                            continue;
                        };
                        value
                    } else {
                        if !node.has_labels(labels) {
                            continue;
                        }
                        None
                    };
                    retain_integer_top(
                        &mut heap,
                        cap,
                        (integer_top_rank(value, node.dense(), ascending), value),
                    );
                }
                Ok(heap)
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let mut heap = IntegerTopHeap::new();
    for part in parts {
        for std::cmp::Reverse(item) in part {
            retain_integer_top(&mut heap, cap, item);
        }
    }
    check_execution(context)?;
    Ok(Some(heap))
}

fn stream_bounded_integer_nodes(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<Option<ExecutionOutput>> {
    if plan.dependencies.is_empty()
        || !plan.read_only
        || plan.at_time.is_some()
        || !plan.unions.is_empty()
        || context.capabilities.require_native_execution
        || !context.prior_graph_mutations.is_empty()
        || !context.prior_temporal_mutations.is_empty()
        // These paths read the stored property column directly; a declared temporal property's
        // current value lives in the temporal store, which only the general path resolves.
        || plan_reads_declared_temporal_property(plan, context)
    {
        return Ok(None);
    }
    let Some(PhysicalOperator::ScanPattern {
        optional: false,
        pattern,
        ..
    }) = plan.operators.first()
    else {
        return Ok(None);
    };
    let Some(variable) = pattern.start.variable.as_deref() else {
        return Ok(None);
    };
    if !pattern.steps.is_empty()
        || pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.start.property_predicate_present
        || !pattern.start.properties.is_empty()
    {
        return Ok(None);
    }
    let Some(project_index) = plan.operators.iter().position(|operator| {
        matches!(
            operator,
            PhysicalOperator::Project {
                keep_scope: false,
                ..
            }
        )
    }) else {
        return Ok(None);
    };
    if !plan.operators[1..project_index]
        .iter()
        .all(|operator| matches!(operator, PhysicalOperator::CardinalityCheckpoint { .. }))
    {
        return Ok(None);
    }
    let PhysicalOperator::Project { projection, .. } = &plan.operators[project_index] else {
        return Ok(None);
    };
    if projection.distinct {
        return Ok(None);
    }
    let property_expression = |expression: &Expression| -> Option<Option<PropertyId>> {
        let Expression::Property(owner, name) = expression else {
            return None;
        };
        if !matches!(owner.as_ref(),Expression::Variable(name) if name==variable) {
            return None;
        }
        let property = context.graph.catalog().property(name);
        if property.is_some_and(|id| !context.graph.node_property_is_integer(id)) {
            return None;
        }
        Some(property)
    };
    let count_expression = |expression: &Expression| matches!(expression,Expression::Function{name,distinct:false,arguments} if name.len()==1 && name[0].eq_ignore_ascii_case("count") && arguments.len()==1 && (matches!(arguments[0],Expression::Star) || matches!(&arguments[0],Expression::Variable(name) if name==variable)));
    enum Mode {
        Groups { key_index: usize },
        Top { ascending: bool, cap: usize },
    }
    let (property, mode) = match projection.items.as_slice() {
        [left, right] if project_index + 1 == plan.operators.len() => {
            if let Some(property) = property_expression(&left.expression) {
                if !count_expression(&right.expression) {
                    return Ok(None);
                }
                (property, Mode::Groups { key_index: 0 })
            } else if let Some(property) = property_expression(&right.expression) {
                if !count_expression(&left.expression) {
                    return Ok(None);
                }
                (property, Mode::Groups { key_index: 1 })
            } else {
                return Ok(None);
            }
        }
        [item] => {
            let Some(property) = property_expression(&item.expression) else {
                return Ok(None);
            };
            let limit_value = |expression: &Expression| match expression {
                Expression::Literal(ScalarValue::Integer(value)) => usize::try_from(*value).ok(),
                Expression::Parameter(name) => match context.parameters.get(name) {
                    Some(ResultValue::Scalar(ScalarValue::Integer(value))) => {
                        usize::try_from(*value).ok()
                    }
                    _ => None,
                },
                _ => None,
            };
            let (items, limit) = match &plan.operators[project_index + 1..] {
                [
                    PhysicalOperator::Sort(items),
                    PhysicalOperator::Limit(limit),
                ] => {
                    let Some(limit) = limit_value(limit) else {
                        return Ok(None);
                    };
                    (items, limit)
                }
                [PhysicalOperator::TopK { items, limit }] => (items, *limit),
                [
                    PhysicalOperator::TopK { items, limit },
                    PhysicalOperator::Limit(final_limit),
                ] => {
                    let Some(final_limit) = limit_value(final_limit) else {
                        return Ok(None);
                    };
                    (items, (*limit).min(final_limit))
                }
                _ => return Ok(None),
            };
            let [sort] = items.as_slice() else {
                return Ok(None);
            };
            let output_name = item.column_name(0);
            if sort.expression != item.expression
                && !matches!(&sort.expression,Expression::Variable(name) if *name==output_name)
            {
                return Ok(None);
            }
            (
                property,
                Mode::Top {
                    ascending: sort.ascending,
                    cap: limit.min(context.max_result_rows.saturating_add(1)),
                },
            )
        }
        _ => return Ok(None),
    };
    let labels: Option<Vec<_>> = pattern
        .start
        .labels
        .iter()
        .map(|name| context.graph.catalog().label(name))
        .collect();
    let dependencies = plan_predicate_dependencies(plan, context);
    let property_reader = property.and_then(|id| context.graph.node_property_reader(id));
    let parallel_groups = if matches!(mode, Mode::Groups { .. }) {
        labels
            .as_deref()
            .map(|labels| {
                parallel_integer_group_counts(
                    context,
                    property_reader.as_ref(),
                    labels,
                    plan.read_layers,
                )
            })
            .transpose()?
            .flatten()
    } else {
        None
    };
    let parallel_top = if let Mode::Top { ascending, cap } = mode {
        labels
            .as_deref()
            .map(|labels| {
                parallel_integer_top(
                    context,
                    property_reader.as_ref(),
                    labels,
                    plan.read_layers,
                    ascending,
                    cap,
                )
            })
            .transpose()?
            .flatten()
    } else {
        None
    };
    let scanned_in_parallel = parallel_groups.is_some() || parallel_top.is_some();
    let mut heap = parallel_top.unwrap_or_default();
    let mut groups = parallel_groups.unwrap_or_default();
    if !scanned_in_parallel && let Some(labels) = labels {
        for (visited, node) in context
            .graph
            .scan_nodes(labels.first().copied(), plan.read_layers)
            .enumerate()
        {
            if visited & 4095 == 0 {
                check_execution(context)?;
            }
            if !plan.read_layers.contains_layer(node.layer()) {
                continue;
            }
            if matches!(mode, Mode::Top { cap: 0, .. }) {
                break;
            }
            // Bound scan predicates fence the complete population, including rows entering a
            // group later. Individual entity dependencies would add redundant population state.
            let value = if let Some(reader) = property_reader.as_ref() {
                let Some(value) = reader.get_integer_with_labels(node, &labels) else {
                    continue;
                };
                value
            } else {
                if !node.has_labels(&labels) {
                    continue;
                }
                None
            };
            match mode {
                Mode::Groups { .. } => {
                    if !groups.contains_key(&value) && groups.len() >= context.max_result_rows {
                        return Err(Error::new(
                            ErrorCode::ResultBudgetExceeded,
                            "query row budget exceeded",
                        ));
                    }
                    let count = groups.entry(value).or_default();
                    *count = count.checked_add(1).ok_or_else(|| {
                        Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow")
                    })?;
                }
                Mode::Top { ascending, cap } => {
                    // Bigger rank is better; NULL sorts last ascending and first descending.
                    retain_integer_top(
                        &mut heap,
                        cap,
                        (integer_top_rank(value, node.dense(), ascending), value),
                    );
                }
            }
        }
    }
    let columns = projection
        .items
        .iter()
        .enumerate()
        .map(|(index, item)| item.column_name(index))
        .collect::<Vec<_>>();
    if columns.iter().collect::<BTreeSet<_>>().len() != columns.len() {
        return Ok(None);
    }
    let mut rows = Vec::new();
    let integer = |value: Option<i64>| {
        BindingValue::Value(ResultValue::Scalar(
            value.map_or(ScalarValue::Null, ScalarValue::Integer),
        ))
    };
    match mode {
        Mode::Groups { key_index } => {
            for (value, count) in groups {
                let mut row = Row::new();
                row.insert(columns[key_index].clone(), integer(value));
                row.insert(columns[1 - key_index].clone(), integer(Some(count)));
                rows.push(row);
            }
        }
        Mode::Top { .. } => {
            let mut selected = heap
                .into_iter()
                .map(|std::cmp::Reverse(value)| value)
                .collect::<Vec<_>>();
            selected.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
            if selected.len() > context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "query row budget exceeded",
                ));
            }
            for (_, value) in selected {
                let mut row = Row::new();
                row.insert(columns[0].clone(), integer(value));
                rows.push(row);
            }
        }
    }
    let view = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &rows,
        &columns,
        &view,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    Ok(Some(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    }))
}

#[derive(Clone, Default)]
struct IntegerSumPrefix {
    total: i128,
    minimum: i128,
    maximum: i128,
}

impl IntegerSumPrefix {
    #[inline(always)]
    fn push(&mut self, value: i64, check_prefix: bool) -> Result<()> {
        // u32 canonical ordinal bounds keep the complete i64 sum within i128.
        self.total += i128::from(value);
        if value >= 0 {
            self.maximum = self.maximum.max(self.total);
        } else {
            self.minimum = self.minimum.min(self.total);
        }
        if check_prefix && (self.total < i128::from(i64::MIN) || self.total > i128::from(i64::MAX))
        {
            return Err(Error::new(
                ErrorCode::QueryType,
                "integer aggregate sum overflow",
            ));
        }
        Ok(())
    }

    fn merge(&mut self, other: &Self) -> Result<()> {
        let low = self.total + other.minimum;
        let high = self.total + other.maximum;
        if low < i128::from(i64::MIN) || high > i128::from(i64::MAX) {
            return Err(Error::new(
                ErrorCode::QueryType,
                "integer aggregate sum overflow",
            ));
        }
        self.minimum = self.minimum.min(low);
        self.maximum = self.maximum.max(high);
        self.total += other.total;
        Ok(())
    }
}

struct IntegerNodeScan<'a, 'g> {
    context: &'a ExecutionContext<'g>,
    labels: &'a [LabelId],
    readers: &'a [Option<crate::graph::NodePropertyReader<'g>>],
    filters: &'a [(Option<usize>, BinaryOperator, i64)],
    layers: crate::graph::LayerMask,
}

impl IntegerNodeScan<'_, '_> {
    fn visit(
        &self,
        range: std::ops::Range<usize>,
        mut reduce: impl FnMut(&[Option<i64>]) -> Result<()>,
    ) -> Result<()> {
        check_execution(self.context)?;
        let mut single_value = [None];
        let mut multiple_values = Vec::new();
        let values = if self.readers.len() == 1 {
            single_value.as_mut_slice()
        } else {
            multiple_values.resize(self.readers.len(), None);
            multiple_values.as_mut_slice()
        };
        for dense in range {
            if dense & 4095 == 0 {
                check_execution(self.context)?;
            }
            let Some(node) = self.context.graph.node_dense(dense as u32) else {
                continue;
            };
            if !self.layers.contains_layer(node.layer()) {
                continue;
            }
            // Only this row's distinct primitive values survive; all handles borrow canonical columns.
            if let [Some(reader)] = self.readers {
                let Some(value) = reader.get_integer_with_labels(node, self.labels) else {
                    continue;
                };
                values[0] = value;
            } else {
                if !node.has_labels(self.labels) {
                    continue;
                }
                for (slot, reader) in self.readers.iter().enumerate() {
                    values[slot] = reader.as_ref().and_then(|reader| reader.get_integer(node));
                }
            }
            if self.filters.iter().all(|(slot, operation, operand)| {
                let Some(value) = slot.and_then(|slot| values[slot]) else {
                    return false;
                };
                match operation {
                    BinaryOperator::Equal => value == *operand,
                    BinaryOperator::NotEqual => value != *operand,
                    BinaryOperator::Less => value < *operand,
                    BinaryOperator::LessOrEqual => value <= *operand,
                    BinaryOperator::Greater => value > *operand,
                    BinaryOperator::GreaterOrEqual => value >= *operand,
                    _ => false,
                }
            }) {
                reduce(values)?;
            }
        }
        Ok(())
    }
}

/// Reduces eligible integer columns directly from canonical cells. Only small aggregate state
/// and read dependencies survive the scan; no per-node binding rows or column image are built.
struct IntegerScanPool {
    workers: rayon::ThreadPool,
    busy: AtomicBool,
}
#[cfg(test)]
static INTEGER_SCAN_DIAGNOSTICS: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static CPU_POOL_TEST_CONTROL: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(test)]
static INTEGER_SCAN_CANCEL_AFTER_REDUCTION: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
thread_local! {
    static PARALLEL_TRIANGLE_REDUCTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PARALLEL_CLUSTERING_REDUCTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PARALLEL_TOP_REDUCTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
struct IntegerScanPermit<'a>(&'a IntegerScanPool);
impl Drop for IntegerScanPermit<'_> {
    fn drop(&mut self) {
        self.0.busy.store(false, AtomicOrdering::Release);
    }
}
impl IntegerScanPool {
    fn try_claim(&self) -> Option<IntegerScanPermit<'_>> {
        self.busy
            .compare_exchange(
                false,
                true,
                AtomicOrdering::Acquire,
                AtomicOrdering::Relaxed,
            )
            .ok()
            .map(|_| IntegerScanPermit(self))
    }
}
fn integer_scan_pool() -> Option<&'static IntegerScanPool> {
    static POOL: OnceLock<Option<IntegerScanPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("irongraph-scan-{index}"))
            .build()
            .ok()
            .map(|workers| IntegerScanPool {
                workers,
                busy: AtomicBool::new(false),
            })
    })
    .as_ref()
}

fn stream_integer_node_aggregates(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<Option<ExecutionOutput>> {
    if plan.dependencies.is_empty()
        || !plan.read_only
        || plan.at_time.is_some()
        || !plan.unions.is_empty()
        || context.capabilities.require_native_execution
        || !context.prior_graph_mutations.is_empty()
        || !context.prior_temporal_mutations.is_empty()
        // These paths read the stored property column directly; a declared temporal property's
        // current value lives in the temporal store, which only the general path resolves.
        || plan_reads_declared_temporal_property(plan, context)
    {
        return Ok(None);
    }
    let Some(PhysicalOperator::ScanPattern {
        optional: false,
        pattern,
        ..
    }) = plan.operators.first()
    else {
        return Ok(None);
    };
    let Some(variable) = pattern.start.variable.as_deref() else {
        return Ok(None);
    };
    if !pattern.steps.is_empty()
        || pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.start.property_predicate_present
        || !pattern.start.properties.is_empty()
    {
        return Ok(None);
    }
    let Some(PhysicalOperator::Project {
        keep_scope: false,
        projection,
    }) = plan.operators.last()
    else {
        return Ok(None);
    };
    if projection.distinct {
        return Ok(None);
    }
    let mut filters = Vec::new();
    fn filter(
        expression: &Expression,
        variable: &str,
        context: &ExecutionContext<'_>,
        output: &mut Vec<(Option<PropertyId>, BinaryOperator, i64)>,
    ) -> bool {
        let Expression::Binary {
            left,
            operation,
            right,
        } = expression
        else {
            return false;
        };
        if *operation == BinaryOperator::And {
            return filter(left, variable, context, output)
                && filter(right, variable, context, output);
        }
        if !matches!(
            operation,
            BinaryOperator::Equal
                | BinaryOperator::NotEqual
                | BinaryOperator::Less
                | BinaryOperator::LessOrEqual
                | BinaryOperator::Greater
                | BinaryOperator::GreaterOrEqual
        ) {
            return false;
        }
        let Expression::Property(owner, name) = left.as_ref() else {
            return false;
        };
        if !matches!(owner.as_ref(),Expression::Variable(name) if name==variable) {
            return false;
        }
        let value = match right.as_ref() {
            Expression::Literal(ScalarValue::Integer(value)) => Some(*value),
            Expression::Parameter(name) => match context.parameters.get(name) {
                Some(ResultValue::Scalar(ScalarValue::Integer(value))) => Some(*value),
                _ => None,
            },
            _ => None,
        };
        let Some(value) = value else {
            return false;
        };
        let property = context.graph.catalog().property(name);
        if property.is_some_and(|id| !context.graph.node_property_is_integer(id)) {
            return false;
        }
        output.push((property, *operation, value));
        true
    }
    for operator in &plan.operators[1..plan.operators.len() - 1] {
        match operator {
            PhysicalOperator::CardinalityCheckpoint { .. } => {}
            PhysicalOperator::Filter(expression)
                if filter(expression, variable, context, &mut filters) => {}
            _ => return Ok(None),
        }
    }
    #[derive(Clone)]
    enum Accumulator {
        Count(i64),
        CountDistinct(BTreeSet<i64>),
        Sum(IntegerSumPrefix),
        Average {
            count: i64,
            sum: f64,
            compensation: f64,
        },
        Minimum(Option<i64>),
        Maximum(Option<i64>),
    }
    #[derive(Clone)]
    struct Reduce {
        name: String,
        property: Option<PropertyId>,
        property_slot: Option<usize>,
        accumulator: Accumulator,
    }
    let mut reducers = Vec::new();
    let mut names = BTreeSet::new();
    for (index, item) in projection.items.iter().enumerate() {
        let Expression::Function {
            name,
            distinct,
            arguments,
        } = &item.expression
        else {
            return Ok(None);
        };
        if name.len() != 1 || arguments.len() != 1 {
            return Ok(None);
        }
        let function = name[0].to_ascii_lowercase();
        if !matches!(function.as_str(), "count" | "sum" | "avg" | "min" | "max") {
            return Ok(None);
        }
        if *distinct && function != "count" {
            return Ok(None);
        }
        let property = match &arguments[0] {
            Expression::Star if function == "count" => None,
            Expression::Variable(name) if function == "count" && name == variable => None,
            Expression::Property(owner, name) if matches!(owner.as_ref(),Expression::Variable(name) if name==variable) =>
            {
                let Some(id) = context.graph.catalog().property(name) else {
                    return Ok(None);
                };
                if !context.graph.node_property_is_integer(id) {
                    return Ok(None);
                }
                Some(id)
            }
            _ => return Ok(None),
        };
        if *distinct && property.is_none() {
            return Ok(None);
        }
        let name = item.column_name(index);
        if !names.insert(name.clone()) {
            return Ok(None);
        }
        reducers.push(Reduce {
            name,
            property,
            property_slot: None,
            accumulator: match function.as_str() {
                "count" if *distinct => Accumulator::CountDistinct(BTreeSet::new()),
                "sum" => Accumulator::Sum(IntegerSumPrefix::default()),
                "avg" => Accumulator::Average {
                    count: 0,
                    sum: 0.0,
                    compensation: 0.0,
                },
                "min" => Accumulator::Minimum(None),
                "max" => Accumulator::Maximum(None),
                _ => Accumulator::Count(0),
            },
        });
    }
    // Whole-population counts retain their existing constant-time path.
    if reducers.is_empty()
        || (filters.is_empty() && reducers.iter().all(|reduce| reduce.property.is_none()))
    {
        return Ok(None);
    }
    let labels: Option<Vec<_>> = pattern
        .start
        .labels
        .iter()
        .map(|name| context.graph.catalog().label(name))
        .collect();
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        dependencies.predicates.insert(
            dependency.clone(),
            context
                .predicate_versions
                .get(dependency)
                .copied()
                .unwrap_or(context.bookmark.index),
        );
    }
    let properties = filters
        .iter()
        .filter_map(|(id, _, _)| *id)
        .chain(reducers.iter().filter_map(|reduce| reduce.property))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let property_slots = properties
        .iter()
        .enumerate()
        .map(|(slot, id)| (*id, slot))
        .collect::<BTreeMap<_, _>>();
    let readers = properties
        .iter()
        .map(|id| context.graph.node_property_reader(*id))
        .collect::<Vec<_>>();
    let filters = filters
        .into_iter()
        .map(|(property, operation, operand)| {
            (
                property.and_then(|id| property_slots.get(&id).copied()),
                operation,
                operand,
            )
        })
        .collect::<Vec<_>>();
    for reduce in &mut reducers {
        reduce.property_slot = reduce
            .property
            .and_then(|id| property_slots.get(&id).copied());
    }
    let scan = |start: usize,
                end: usize,
                reducers: &mut [Reduce],
                check_sum_prefix: bool|
     -> Result<()> {
        check_execution(context)?;
        let Some(labels) = labels.as_ref() else {
            return Ok(());
        };
        let scan = IntegerNodeScan {
            context,
            labels,
            readers: &readers,
            filters: &filters,
            layers: plan.read_layers,
        };
        if let [reduce] = reducers {
            let slot = reduce.property_slot;
            match &mut reduce.accumulator {
                Accumulator::Sum(sum) => {
                    let mut local_sum = sum.clone();
                    scan.visit(start..end, |values| {
                        if let Some(value) = slot.map_or(Some(1), |slot| values[slot]) {
                            local_sum.push(value, check_sum_prefix)?;
                        }
                        Ok(())
                    })?;
                    *sum = local_sum;
                    return Ok(());
                }
                Accumulator::Average {
                    count,
                    sum,
                    compensation,
                } => {
                    let (mut local_count, mut local_sum, mut local_compensation) =
                        (*count, *sum, *compensation);
                    scan.visit(start..end, |values| {
                        if let Some(value) = slot.map_or(Some(1), |slot| values[slot]) {
                            local_count = local_count.checked_add(1).ok_or_else(|| {
                                Error::new(
                                    ErrorCode::ResultBudgetExceeded,
                                    "aggregate count overflow",
                                )
                            })?;
                            compensated_add(&mut local_sum, &mut local_compensation, value as f64);
                        }
                        Ok(())
                    })?;
                    (*count, *sum, *compensation) = (local_count, local_sum, local_compensation);
                    return Ok(());
                }
                _ => {}
            }
        }
        scan.visit(start..end, |property_values| {
            for reduce in reducers.iter_mut() {
                let value = match reduce.property_slot {
                    None => Some(1),
                    Some(slot) => property_values[slot],
                };
                let Some(value) = value else {
                    continue;
                };
                match &mut reduce.accumulator {
                    Accumulator::CountDistinct(values) => {
                        values.insert(value);
                    }
                    Accumulator::Count(count) => {
                        *count = count.checked_add(1).ok_or_else(|| {
                            Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow")
                        })?;
                    }
                    Accumulator::Sum(sum) => sum.push(value, check_sum_prefix)?,
                    Accumulator::Average {
                        count,
                        sum,
                        compensation,
                    } => {
                        *count = count.checked_add(1).ok_or_else(|| {
                            Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow")
                        })?;
                        compensated_add(sum, compensation, value as f64);
                    }
                    Accumulator::Minimum(minimum) => {
                        *minimum = Some(minimum.map_or(value, |old| old.min(value)))
                    }
                    Accumulator::Maximum(maximum) => {
                        *maximum = Some(maximum.map_or(value, |old| old.max(value)))
                    }
                }
            }
            Ok(())
        })
    };
    let slots = context.graph.node_slot_count();
    let parallel = slots >= 32768
        && reducers.iter().all(|reduce| {
            matches!(
                reduce.accumulator,
                Accumulator::Count(_)
                    | Accumulator::Minimum(_)
                    | Accumulator::Maximum(_)
                    | Accumulator::Average { .. }
                    | Accumulator::Sum(_)
            )
        });
    let permit = parallel
        .then(integer_scan_pool)
        .flatten()
        .and_then(IntegerScanPool::try_claim);
    if let Some(permit) = permit {
        let tasks = permit
            .0
            .workers
            .current_num_threads()
            .saturating_mul(8)
            .min(slots / 1024);
        let width = slots.div_ceil(tasks);
        #[cfg(test)]
        let dispatch_started = std::time::Instant::now();
        let partials: Vec<Vec<Reduce>> = permit.0.workers.install(|| {
            (0..tasks)
                .into_par_iter()
                .with_max_len(1)
                .map(|task| {
                    #[cfg(test)]
                    let task_started = std::time::Instant::now();
                    let mut partial = reducers.clone();
                    scan(task * width, ((task + 1) * width).min(slots), &mut partial, false)?;
                    #[cfg(test)]
                    if INTEGER_SCAN_DIAGNOSTICS.load(AtomicOrdering::Relaxed) {
                        let end = std::time::Instant::now();
                        eprintln!(
                            "SCAN_PARTITION task={task}/{tasks} start={} end={} worker={} dispatch_us={} duration_us={} completed_us={}",
                            task * width,
                            ((task + 1) * width).min(slots),
                            std::thread::current().name().unwrap_or("unnamed"),
                            task_started.duration_since(dispatch_started).as_micros(),
                            end.duration_since(task_started).as_micros(),
                            end.duration_since(dispatch_started).as_micros(),
                        );
                    }
                    Ok(partial)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        for partial in partials {
            for (reduce, partial) in reducers.iter_mut().zip(partial) {
                match (&mut reduce.accumulator, partial.accumulator) {
                    (Accumulator::Sum(sum), Accumulator::Sum(partial)) => sum.merge(&partial)?,
                    (
                        Accumulator::Average {
                            count,
                            sum,
                            compensation,
                        },
                        Accumulator::Average {
                            count: partial_count,
                            sum: partial_sum,
                            compensation: partial_compensation,
                        },
                    ) => {
                        *count = count.checked_add(partial_count).ok_or_else(|| {
                            Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow")
                        })?;
                        compensated_add(sum, compensation, partial_sum);
                        compensated_add(sum, compensation, partial_compensation);
                    }
                    (Accumulator::Count(count), Accumulator::Count(value)) => {
                        *count = count.checked_add(value).ok_or_else(|| {
                            Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow")
                        })?;
                    }
                    (Accumulator::Minimum(minimum), Accumulator::Minimum(Some(value))) => {
                        *minimum = Some(minimum.map_or(value, |old| old.min(value)));
                    }
                    (Accumulator::Maximum(maximum), Accumulator::Maximum(Some(value))) => {
                        *maximum = Some(maximum.map_or(value, |old| old.max(value)));
                    }
                    (Accumulator::Minimum(_), Accumulator::Minimum(None))
                    | (Accumulator::Maximum(_), Accumulator::Maximum(None)) => {}
                    _ => return Err(Error::internal("parallel integer reducer shape differs")),
                }
            }
        }
    } else {
        scan(0, slots, &mut reducers, true)?;
    }
    #[cfg(test)]
    if context.project_id.0 == uuid::Uuid::from_u128(u128::MAX)
        && INTEGER_SCAN_CANCEL_AFTER_REDUCTION.swap(false, AtomicOrdering::Relaxed)
    {
        context.cancellation.cancel();
    }
    check_execution(context)?;
    let mut row = Row::new();
    let mut columns = Vec::new();
    for reduce in reducers {
        let value = match reduce.accumulator {
            Accumulator::CountDistinct(values) => {
                ResultValue::Scalar(ScalarValue::Integer(i64::try_from(values.len()).map_err(
                    |_| Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow"),
                )?))
            }
            Accumulator::Count(count) => ResultValue::Scalar(ScalarValue::Integer(count)),
            Accumulator::Sum(sum) => {
                ResultValue::Scalar(ScalarValue::Integer(i64::try_from(sum.total).map_err(
                    |_| Error::new(ErrorCode::QueryType, "integer aggregate sum overflow"),
                )?))
            }
            Accumulator::Average {
                count,
                sum,
                compensation,
            } if count != 0 => number((sum + compensation) / count as f64),
            Accumulator::Minimum(value) | Accumulator::Maximum(value) => {
                ResultValue::Scalar(value.map_or(ScalarValue::Null, ScalarValue::Integer))
            }
            Accumulator::Average { .. } => ResultValue::Scalar(ScalarValue::Null),
        };
        columns.push(reduce.name.clone());
        row.insert(reduce.name, BindingValue::Value(value));
    }
    let view = GraphReadView::new(context.graph);
    let result = rows_to_result(
        std::slice::from_ref(&row),
        &columns,
        &view,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    Ok(Some(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    }))
}

/// Emits the same scalar-count schema and batch without a temporary binding row.
/// Predicate-population dependencies a plan reads, at the versions this execution observed.
/// Inside an explicit transaction these let commit detect a conflicting write to the same label
/// or relationship type, so every fast path that answers a plan must report them.
fn plan_predicate_dependencies(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
) -> TransactionDependencies {
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        dependencies.predicates.insert(
            dependency.clone(),
            context
                .predicate_versions
                .get(dependency)
                .copied()
                .unwrap_or(context.bookmark.index),
        );
    }
    dependencies
}

fn emit_scalar_count(
    count: u64,
    output_name: &str,
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
    stream: Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    let value = i64::try_from(count)
        .map_err(|_| Error::new(ErrorCode::ResultBudgetExceeded, "count exceeds INTEGER"))?;
    let schema = vec![(output_name.to_owned(), ColumnType::Integer)];
    let batch = ResultBatch {
        row_count: 1,
        columns: vec![ResultColumn {
            name: output_name.to_owned(),
            value_type: ColumnType::Integer,
            values: vec![ResultValue::Scalar(ScalarValue::Integer(value))],
        }],
    };
    let batches = if let Some(emit) = stream {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
        emit(ExecutionStreamItem::Batch(batch))?;
        Vec::new()
    } else {
        vec![batch]
    };
    let result = QueryResult {
        schema,
        batches,
        bookmark: context.bookmark,
        statistics: StatementStats::default(),
        truncated: false,
    };
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies: plan_predicate_dependencies(plan, context),
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

/// Recognizes `MATCH ()-[r]->() RETURN count(r)` / `count(*)`, optionally typed `[r:TYPE]`, with
/// anonymous unlabelled endpoints and a single **directed** fixed-length relationship step. Returns
/// `(optional relationship-type name, output column name)`. Direction matters: an undirected
/// `()-[r]-()` matches each relationship once per orientation, so it is deliberately rejected here —
/// only directed patterns count each edge exactly once, making the answer the O(1) live edge count.
fn plan_is_relationship_count(plan: &PhysicalPlan) -> Option<(Option<String>, String)> {
    if !plan.read_only || plan.at_time.is_some() || !plan.unions.is_empty() {
        return None;
    }
    let PhysicalOperator::ScanPattern {
        optional: false,
        pattern,
        ..
    } = plan.operators.first()?
    else {
        return None;
    };
    if pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.mode != PathMode::DifferentRelationships
    {
        return None;
    }
    // Both endpoints must be anonymous and unfiltered, or the count is not the whole edge population.
    let endpoints_plain = |node: &crate::cypher::ast::NodePattern| {
        node.labels.is_empty() && node.properties.is_empty() && !node.property_predicate_present
    };
    if !endpoints_plain(&pattern.start) {
        return None;
    }
    let [step] = pattern.steps.as_slice() else {
        return None;
    };
    if !endpoints_plain(&step.node) {
        return None;
    }
    // A self-relationship pattern `(n)-[r]->(n)` (same endpoint variable) constrains source == target,
    // so it counts only self-loops — not the whole edge population. Reject it. Distinct or anonymous
    // endpoints impose no such constraint and every edge is matched exactly once.
    if pattern.start.variable.is_some() && pattern.start.variable == step.node.variable {
        return None;
    }
    let relationship = &step.relationship;
    if relationship.variable_length
        || relationship.min_hops.is_some()
        || relationship.max_hops.is_some()
        || !relationship.properties.is_empty()
        || matches!(
            relationship.direction,
            crate::cypher::ast::Direction::Undirected
        )
    {
        return None;
    }
    // At most one relationship type; more than one would be a disjunction sum, not a single counter.
    let relationship_type = match relationship.types.as_slice() {
        [] => None,
        [single] => Some(single.clone()),
        _ => return None,
    };
    let relationship_variable = relationship.variable.as_deref();
    let mut cursor = 1_usize;
    if matches!(
        plan.operators.get(cursor),
        Some(PhysicalOperator::CardinalityCheckpoint { .. })
    ) {
        cursor += 1;
    }
    let Some(PhysicalOperator::Project {
        keep_scope: false,
        projection,
    }) = plan.operators.get(cursor)
    else {
        return None;
    };
    cursor += 1;
    if cursor != plan.operators.len() || projection.distinct {
        return None;
    }
    let [item] = projection.items.as_slice() else {
        return None;
    };
    let Expression::Function {
        name,
        distinct: false,
        arguments,
    } = &item.expression
    else {
        return None;
    };
    if !matches!(name.as_slice(), [only] if only.eq_ignore_ascii_case("count")) {
        return None;
    }
    match arguments.as_slice() {
        // `count(r)` — the relationship variable is bound on every matched row.
        [Expression::Variable(variable)]
            if relationship_variable.is_some_and(|name| name == variable) => {}
        // `count(*)` — one row per matched relationship.
        [Expression::Star] => {}
        _ => return None,
    }
    Some((relationship_type, item.column_name(0)))
}

/// Recognizes `MATCH (n[:Label]) RETURN count(DISTINCT n.<prop>)` — a single unfiltered node scan
/// projecting exactly one distinct-count over a property of the scanned node. Returns
/// `(optional label name, property name, output column name)`. Any filter, relationship step, extra
/// projection item, or `DISTINCT` on the projection itself declines.
fn plan_is_property_distinct_count(
    plan: &PhysicalPlan,
) -> Option<(Option<String>, String, String)> {
    if !plan.read_only || plan.at_time.is_some() || !plan.unions.is_empty() {
        return None;
    }
    let PhysicalOperator::ScanPattern {
        optional: false,
        pattern,
        access,
        ..
    } = plan.operators.first()?
    else {
        return None;
    };
    let outer = pattern.start.variable.as_ref()?;
    if pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.mode != PathMode::DifferentRelationships
        || pattern.start.property_predicate_present
        || !pattern.start.properties.is_empty()
        || !pattern.steps.is_empty()
    {
        return None;
    }
    let label = match access {
        ScanAccessPath::Label { label } => Some(label.clone()),
        ScanAccessPath::AllNodes => None,
        _ => return None,
    };
    match (&label, pattern.start.labels.as_slice()) {
        (Some(scanned), [declared]) if scanned == declared => {}
        (None, []) => {}
        _ => return None,
    }
    let mut cursor = 1_usize;
    if matches!(
        plan.operators.get(cursor),
        Some(PhysicalOperator::CardinalityCheckpoint { .. })
    ) {
        cursor += 1;
    }
    let Some(PhysicalOperator::Project {
        keep_scope: false,
        projection,
    }) = plan.operators.get(cursor)
    else {
        return None;
    };
    cursor += 1;
    if cursor != plan.operators.len() || projection.distinct {
        return None;
    }
    let [item] = projection.items.as_slice() else {
        return None;
    };
    let Expression::Function {
        name,
        distinct: true,
        arguments,
    } = &item.expression
    else {
        return None;
    };
    if !matches!(name.as_slice(), [only] if only.eq_ignore_ascii_case("count")) {
        return None;
    }
    // The single argument must be exactly `<outer>.<property>`.
    let [Expression::Property(source, property)] = arguments.as_slice() else {
        return None;
    };
    let Expression::Variable(variable) = source.as_ref() else {
        return None;
    };
    if variable != outer {
        return None;
    }
    Some((label, property.clone(), item.column_name(0)))
}

/// Shape of `MATCH (n[:L])-[:R*min..max]->(m[:E]) RETURN count(DISTINCT m)`: a single unfiltered
/// scan whose one step is an anonymous, outgoing, single-type (or untyped) variable-length
/// relationship with minimum hops <= 1, and whose sole projection is `count(DISTINCT <end>)`.
struct ReachableEndpointCount {
    start_label: Option<String>,
    endpoint_label: Option<String>,
    relationship_type: Option<String>,
    min_hops: u32,
    max_hops: Option<u32>,
    layers: crate::graph::LayerMask,
    output_name: String,
}

fn plan_is_reachable_endpoint_count(plan: &PhysicalPlan) -> Option<ReachableEndpointCount> {
    if !plan.read_only || plan.at_time.is_some() || !plan.unions.is_empty() {
        return None;
    }
    let PhysicalOperator::ScanPattern {
        optional: false,
        pattern,
        ..
    } = plan.operators.first()?
    else {
        return None;
    };
    if pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.mode != PathMode::DifferentRelationships
        || pattern.start.property_predicate_present
        || !pattern.start.properties.is_empty()
    {
        return None;
    }
    let start_label = match pattern.start.labels.as_slice() {
        [] => None,
        [label] => Some(label.clone()),
        _ => return None,
    };
    let [step] = pattern.steps.as_slice() else {
        return None;
    };
    if step.node.property_predicate_present || !step.node.properties.is_empty() {
        return None;
    }
    let endpoint_variable = step.node.variable.as_deref()?;
    // `(n)-[*]->(n)` asks for nodes that reach themselves. The multi-source reachability sweep
    // answers "reachable from any start", so a repeated start variable must take the general
    // matcher, which enforces that the endpoint is the same node as the start.
    if pattern.start.variable.as_deref() == Some(endpoint_variable) {
        return None;
    }
    let endpoint_label = match step.node.labels.as_slice() {
        [] => None,
        [label] => Some(label.clone()),
        _ => return None,
    };
    let relationship = &step.relationship;
    if !relationship.variable_length
        || relationship.variable.is_some()
        || !relationship.properties.is_empty()
        || !matches!(
            relationship.direction,
            crate::cypher::ast::Direction::Outgoing
        )
    {
        return None;
    }
    let relationship_type = match relationship.types.as_slice() {
        [] => None,
        [single] => Some(single.clone()),
        _ => return None,
    };
    // Shortest-path reachability is only equivalent to trail-existence when the minimum is <= 1.
    let min_hops = relationship.min_hops.unwrap_or(1);
    if min_hops > 1 {
        return None;
    }
    let mut cursor = 1_usize;
    if matches!(
        plan.operators.get(cursor),
        Some(PhysicalOperator::CardinalityCheckpoint { .. })
    ) {
        cursor += 1;
    }
    let Some(PhysicalOperator::Project {
        keep_scope: false,
        projection,
    }) = plan.operators.get(cursor)
    else {
        return None;
    };
    cursor += 1;
    if cursor != plan.operators.len() || projection.distinct {
        return None;
    }
    let [item] = projection.items.as_slice() else {
        return None;
    };
    let Expression::Function {
        name,
        distinct: true,
        arguments,
    } = &item.expression
    else {
        return None;
    };
    if !matches!(name.as_slice(), [only] if only.eq_ignore_ascii_case("count")) {
        return None;
    }
    if !matches!(arguments.as_slice(), [Expression::Variable(variable)] if variable == endpoint_variable)
    {
        return None;
    }
    Some(ReachableEndpointCount {
        start_label,
        endpoint_label,
        relationship_type,
        min_hops,
        max_hops: relationship.max_hops,
        layers: plan.read_layers,
        output_name: item.column_name(0),
    })
}

/// Answers `count(DISTINCT <end>)` for a variable-length reachability pattern with one global
/// multi-source frontier BFS over the resident adjacency: O(V+E), and correct for the seed-overlap
/// case (a node that is both a start and, via a cycle, a reachable endpoint is counted).
fn execute_reachable_endpoint_count(
    spec: &ReachableEndpointCount,
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
    stream: Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    let graph = context.graph;
    let view = GraphReadView::new(graph);
    let layers = spec.layers;
    // A named label or relationship type that does not exist matches nothing, so the count is zero.
    let relationship_type = match &spec.relationship_type {
        Some(name) => match view.relationship_type(name) {
            Some(id) => Some(id),
            None => {
                return emit_scalar_count(0, &spec.output_name, plan, context, stream);
            }
        },
        None => None,
    };
    let start_label = match &spec.start_label {
        Some(name) => Some(match view.label(name) {
            Some(id) => id,
            None => {
                return emit_scalar_count(0, &spec.output_name, plan, context, stream);
            }
        }),
        None => None,
    };
    let endpoint_label = match &spec.endpoint_label {
        Some(name) => Some(match view.label(name) {
            Some(id) => id,
            None => {
                return emit_scalar_count(0, &spec.output_name, plan, context, stream);
            }
        }),
        None => None,
    };

    let seeds: Vec<NodeId> = graph
        .scan_nodes(start_label, layers)
        .map(|node| node.id())
        .collect();

    // `visited` bounds expansion (each node expanded at most once → O(V+E)); `reachable` is the
    // answer (nodes reached at a hop in [min_hops, max_hops]). They are separate so a start reached
    // back at >= 1 hop is still counted.
    let mut visited: std::collections::HashSet<u64> =
        std::collections::HashSet::with_capacity(seeds.len());
    let mut reachable: std::collections::HashSet<u64> = std::collections::HashSet::new();
    if spec.min_hops == 0 {
        reachable.extend(seeds.iter().map(|seed| seed.0));
    }
    visited.extend(seeds.iter().map(|seed| seed.0));
    let mut frontier = seeds;
    let max_hops = spec.max_hops.map_or(u64::MAX, u64::from);
    let mut hop = 1_u64;
    while !frontier.is_empty() && hop <= max_hops {
        check_execution(context)?;
        let mut next = Vec::new();
        for node in &frontier {
            for (_edge, neighbor) in graph.expand_out(*node, relationship_type, layers)? {
                let id = neighbor.id().0;
                if hop >= u64::from(spec.min_hops) {
                    reachable.insert(id);
                }
                if visited.insert(id) {
                    next.push(neighbor.id());
                }
            }
        }
        frontier = next;
        hop += 1;
    }

    let count = match endpoint_label {
        Some(label) => reachable
            .iter()
            .filter(|id| {
                graph
                    .node(NodeId(**id))
                    .is_some_and(|node| node.labels().contains(&label))
            })
            .count(),
        None => reachable.len(),
    };
    emit_scalar_count(count as u64, &spec.output_name, plan, context, stream)
}

fn plan_is_label_count(plan: &PhysicalPlan) -> Option<(Option<String>, String)> {
    if !plan.read_only || plan.at_time.is_some() || !plan.unions.is_empty() {
        return None;
    }
    let PhysicalOperator::ScanPattern {
        optional: false,
        pattern,
        access,
        ..
    } = plan.operators.first()?
    else {
        return None;
    };
    let outer = pattern.start.variable.as_ref()?;
    if pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.mode != PathMode::DifferentRelationships
        || pattern.start.property_predicate_present
        || !pattern.start.properties.is_empty()
        || !pattern.steps.is_empty()
    {
        return None;
    }
    let label = match access {
        ScanAccessPath::Label { label } => Some(label.clone()),
        ScanAccessPath::AllNodes => None,
        _ => return None,
    };
    // The declared labels must agree with the access path: exactly the one scanned label, or none.
    match (&label, pattern.start.labels.as_slice()) {
        (Some(scanned), [declared]) if scanned == declared => {}
        (None, []) => {}
        _ => return None,
    }
    let mut cursor = 1_usize;
    if matches!(
        plan.operators.get(cursor),
        Some(PhysicalOperator::CardinalityCheckpoint { .. })
    ) {
        cursor += 1;
    }
    let Some(PhysicalOperator::Project {
        keep_scope: false,
        projection,
    }) = plan.operators.get(cursor)
    else {
        return None;
    };
    cursor += 1;
    if cursor != plan.operators.len() || projection.distinct {
        return None;
    }
    let [item] = projection.items.as_slice() else {
        return None;
    };
    // The single projected expression must be exactly `count(<outer>)` or `count(*)` (non-distinct).
    // For this single-scan, no-relationship-step shape the scanned node is bound on every matched
    // row, so `count(*)` equals `count(<outer>)` equals the matched-node cardinality.
    let Expression::Function {
        name,
        distinct: false,
        arguments,
    } = &item.expression
    else {
        return None;
    };
    if !matches!(name.as_slice(), [only] if only.eq_ignore_ascii_case("count")) {
        return None;
    }
    match arguments.as_slice() {
        [Expression::Variable(variable)] if variable == outer => {}
        [Expression::Star] => {}
        _ => return None,
    }
    Some((label, item.column_name(0)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirectNodeScan {
    /// No cap means consume every match; this does not introduce a logical LIMIT operator.
    row_cap: Option<usize>,
    /// Predicates require row-by-row execution so rejected rows cannot consume a pagination cap.
    filtered: bool,
}

/// Eligibility and optional stopping bound for a direct node scan. Unfiltered projections preserve
/// cardinality, so their scan may stop after `s + k` matches. Filtered plans apply their operators
/// row-by-row and count pagination at its actual position. Both paths may inspect unrelated node
/// slots while checking labels/layers, but need no resident property or adjacency preparation.
///
/// Scalar filters use the same direct access, applying pagination after predicate evaluation.
/// Relationship steps, correlated graph expressions, DISTINCT, aggregates, ordering, additional
/// scans and UNWIND keep their existing strategies. Non-literal row counts are admitted only after
/// `resolve_plan_row_counts` has validated and folded them.
fn plan_direct_node_scan(plan: &PhysicalPlan) -> Option<DirectNodeScan> {
    if !plan.read_only || plan.at_time.is_some() || !plan.unions.is_empty() {
        return None;
    }
    let PhysicalOperator::ScanPattern {
        optional: false,
        pattern,
        access,
        ..
    } = plan.operators.first()?
    else {
        return None;
    };
    if pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.mode != PathMode::DifferentRelationships
        || !pattern.steps.is_empty()
        || pattern
            .start
            .properties
            .iter()
            .any(|(_, expression)| needs_correlated_graph_evaluation(expression))
    {
        return None;
    }
    if !matches!(
        access,
        ScanAccessPath::Label { .. }
            | ScanAccessPath::AllNodes
            | ScanAccessPath::ResidentProperty { .. }
    ) {
        return None;
    }
    let mut skip = 0_usize;
    let mut limit: Option<usize> = None;
    let mut filtered =
        pattern.start.property_predicate_present || !pattern.start.properties.is_empty();
    for operator in plan.operators.iter().skip(1) {
        match operator {
            PhysicalOperator::CardinalityCheckpoint { .. } => {}
            PhysicalOperator::Filter(expression) => {
                if needs_correlated_graph_evaluation(expression) {
                    return None;
                }
                filtered = true;
            }
            PhysicalOperator::Project { projection, .. } => {
                if projection.distinct
                    || projection.items.iter().any(|item| {
                        super::expression::contains_aggregate(&item.expression)
                            || needs_correlated_graph_evaluation(&item.expression)
                    })
                {
                    return None;
                }
            }
            PhysicalOperator::Skip(Expression::Literal(ScalarValue::Integer(value)))
                if *value >= 0 =>
            {
                skip = skip.saturating_add(*value as usize);
            }
            PhysicalOperator::Limit(Expression::Literal(ScalarValue::Integer(value)))
                if *value >= 0 =>
            {
                let value = *value as usize;
                limit = Some(limit.map_or(value, |existing| existing.min(value)));
            }
            _ => return None,
        }
    }
    // `s + k` remains safe across multiple pagination stages, including LIMIT before SKIP.
    Some(DirectNodeScan {
        row_cap: if filtered {
            None
        } else {
            limit.map(|limit| skip.saturating_add(limit))
        },
        filtered,
    })
}

/// Executes the scalar scan/filter/project pipeline without collecting rejected candidates or
/// compiling resident property buffers. Each pagination operator owns its own counter: moving a
/// LIMIT across a filter, or capping raw candidates before WHERE, would change the answer.
fn direct_filtered_node_rows(
    operators: &[PhysicalOperator],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let Some(PhysicalOperator::ScanPattern {
        match_group,
        pattern,
        ..
    }) = operators.first()
    else {
        return Err(Error::internal("direct filtered read lost its node scan"));
    };
    let labels: Option<Vec<_>> = pattern
        .start
        .labels
        .iter()
        .map(|name| state.graph.label(name))
        .collect();
    extend_pattern_scope(&mut state.scope_columns, pattern);
    let input_scope = state.scope_columns.clone();
    // Resolve the final column names even if every candidate is rejected. Do not evaluate any
    // projected expression until a real row reaches that projection.
    for operator in operators.iter().skip(1) {
        if matches!(operator, PhysicalOperator::Project { .. }) {
            apply_operator(operator, Vec::new(), state, context, None)?;
        }
    }
    let final_columns = state.final_columns.clone();
    let final_scope = state.scope_columns.clone();
    let Some(labels) = labels else {
        return Ok(Vec::new());
    };
    let mut remaining = operators
        .iter()
        .map(|operator| match operator {
            PhysicalOperator::Skip(expression) | PhysicalOperator::Limit(expression) => {
                evaluate_non_negative_usize(expression, None, state, context)
            }
            _ => Ok(0),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut exhausted = operators.iter().enumerate().any(|(index, operator)| {
        matches!(operator, PhysicalOperator::Limit(_)) && remaining[index] == 0
    });
    let mut output = Vec::new();
    for slot in 0..state.graph.node_slot_count() {
        if exhausted {
            break;
        }
        check_execution(context)?;
        let dense = u32::try_from(slot).map_err(|_| Error::internal("node slot exceeds u32"))?;
        let Some(node) = state.graph.node_dense(dense) else {
            continue;
        };
        if !state.read_layers.contains_layer(node.layer())
            || !labels.iter().all(|label| node.labels().contains(label))
        {
            continue;
        }
        let id = node.id();
        let mut row = Row::new();
        row.enter_match_group(*match_group);
        if !pattern.start.properties.is_empty()
            && !node_matches(dense, &pattern.start, &row, state, context)?
        {
            continue;
        }
        let base_revision = if context.prior_graph_mutations.is_empty() {
            Some(node.revision())
        } else {
            context.graph.node(id).map(|base| base.revision())
        };
        if let Some(revision) = base_revision {
            state
                .dependencies
                .entities
                .insert(EntityDependency::Node(id), revision);
        }
        if let Some(variable) = &pattern.start.variable {
            row.insert(variable.clone(), BindingValue::Node(dense));
        }
        state.scope_columns.clone_from(&input_scope);
        let mut current = vec![row];
        for (index, operator) in operators.iter().enumerate().skip(1) {
            if current.is_empty() {
                break;
            }
            check_execution(context)?;
            match operator {
                PhysicalOperator::CardinalityCheckpoint { .. } => {}
                PhysicalOperator::Filter(expression) => {
                    if !matches!(
                        truth(&evaluate_state(expression, &current[0], state, context)?)?,
                        Truth::True
                    ) {
                        current.clear();
                    }
                }
                PhysicalOperator::Skip(_) => {
                    if remaining[index] != 0 {
                        remaining[index] -= 1;
                        current.clear();
                    }
                }
                PhysicalOperator::Limit(_) => {
                    remaining[index] -= 1;
                    exhausted |= remaining[index] == 0;
                }
                PhysicalOperator::Project { .. } => {
                    current = apply_operator(operator, current, state, context, None)?;
                }
                _ => {
                    return Err(Error::internal(
                        "non-scalar operator in direct filtered read",
                    ));
                }
            }
        }
        if !current.is_empty() {
            if output.len() >= context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "query row budget exceeded",
                ));
            }
            output.extend(current);
        }
    }
    state.final_columns = final_columns;
    state.scope_columns = final_scope;
    Ok(output)
}

#[cfg(test)]
mod direct_node_scan_tests {
    use super::*;

    fn scan(source: &str) -> Result<Option<DirectNodeScan>> {
        let graph = GraphStore::default();
        graph.catalog_mut().intern_label("Channel")?;
        let catalog = graph.catalog();
        let bound = super::super::bind(parse(source)?, catalog, BindCapabilities::default())?;
        let statistics = StatisticsSnapshot::collect(&graph);
        let (plan, _) = optimize(
            plan(bound)?,
            OptimizerInput {
                statistics: &statistics,
                catalog,
                indexes: None,
                parameters: &BTreeMap::new(),
                backend: crate::execution::BackendKind::Cpu,
                scratch_budget_bytes: usize::MAX,
                max_result_rows: 1024,
                runtime_feedback: None,
                allow_runtime_checkpoint: true,
            },
        );
        Ok(plan_direct_node_scan(&plan))
    }

    #[test]
    fn direct_node_scan_does_not_require_a_limit() -> Result<()> {
        for source in [
            "MATCH (c:Channel) RETURN c.name AS name",
            "MATCH (c) RETURN c.name AS name",
            "USE LAYER WORKSPACE MATCH (c:Channel) RETURN c.channel_id AS channel_id, c.external_id AS external_id, c.source_id AS source_id, c.name AS name, c.stream_id AS stream_id, c.extract_policy AS extract_policy, c.item_count AS item_count, c.last_at AS last_at, c.purpose AS purpose, c.kind AS kind",
            "MATCH (c:Channel) WITH c.name AS name RETURN name SKIP 2",
        ] {
            assert_eq!(
                scan(source)?,
                Some(DirectNodeScan {
                    row_cap: None,
                    filtered: false
                }),
                "{source}"
            );
            assert_eq!(
                scan(&format!("{source} LIMIT 9223372036854775807"))?,
                Some(DirectNodeScan {
                    row_cap: Some(i64::MAX as usize + usize::from(source.ends_with("SKIP 2")) * 2),
                    filtered: false,
                }),
                "{source}"
            );
        }
        for (source, cap) in [
            ("MATCH (c:Channel) RETURN c.name LIMIT 0", 0),
            ("MATCH (c:Channel) RETURN c.name SKIP 2 LIMIT 3", 5),
            (
                "MATCH (c:Channel) WITH c LIMIT 3 RETURN c.name SKIP 2 LIMIT 4",
                5,
            ),
        ] {
            assert_eq!(
                scan(source)?,
                Some(DirectNodeScan {
                    row_cap: Some(cap),
                    filtered: false
                })
            );
        }
        Ok(())
    }

    #[test]
    fn direct_node_scan_admits_scalar_filters_without_capping_raw_rows() -> Result<()> {
        for source in [
            "MATCH (c:Channel) WHERE c.name <> '' RETURN c.name",
            "MATCH (c:Channel) WHERE c.name = 'x' RETURN c.name LIMIT 2",
            "MATCH (c:Channel {name: 'x'}) RETURN c.name",
            "MATCH (c:Channel) WITH c.name AS name WHERE name IS NOT NULL RETURN name SKIP 1 LIMIT 3",
        ] {
            assert_eq!(
                scan(source)?,
                Some(DirectNodeScan {
                    row_cap: None,
                    filtered: true
                }),
                "{source}"
            );
        }
        Ok(())
    }

    #[test]
    fn direct_node_scan_keeps_non_streamable_shapes_on_existing_routes() -> Result<()> {
        for source in [
            "MATCH (c:Channel) WHERE (c)-[:LINK]->() RETURN c.name",
            "MATCH (c:Channel) RETURN DISTINCT c.name",
            "MATCH (c:Channel) RETURN count(c)",
            "MATCH (c:Channel) RETURN c.name ORDER BY c.name",
            "MATCH (c:Channel)-[:LINK]->(d) RETURN d",
            "MATCH (c:Channel), (d:Channel) RETURN c, d",
            "OPTIONAL MATCH (c:Channel) RETURN c.name",
            "MATCH (c:Channel) UNWIND [1, 2] AS x RETURN x",
            "MATCH (c:Channel) RETURN c.name AS name UNION ALL MATCH (d:Channel) RETURN d.name AS name",
            "MATCH (c:Channel) RETURN c.name LIMIT $limit",
        ] {
            assert_eq!(scan(source)?, None, "{source}");
        }
        Ok(())
    }
}

/// Emits fixed-hop entity and identity projections directly from canonical relationships. Only
/// one output batch is retained; unsupported expressions continue through the general executor.
/// Transaction execution has no stream and retains its dependency-recording general path.
fn stream_canonical_relationship_rows(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<Option<ExecutionOutput>> {
    if stream.is_none()
        || !plan.read_only
        || plan.at_time.is_some()
        || !plan.unions.is_empty()
        || context.capabilities.require_native_execution
        || context.backend.is_some()
        || !context.prior_graph_mutations.is_empty()
        || !context.prior_temporal_mutations.is_empty()
        || context
            .temporal
            .is_some_and(|temporal| !temporal.is_empty())
    {
        return Ok(None);
    }
    let operators = plan
        .operators
        .iter()
        .filter(|operator| {
            !matches!(
                operator,
                PhysicalOperator::CardinalityCheckpoint { .. } | PhysicalOperator::Finish
            )
        })
        .collect::<Vec<_>>();
    let (pattern, projection, limit) = match operators.as_slice() {
        [
            PhysicalOperator::ScanPattern {
                pattern,
                optional: false,
                ..
            },
            PhysicalOperator::Project {
                projection,
                keep_scope: false,
            },
        ] => (pattern, projection, usize::MAX),
        [
            PhysicalOperator::ScanPattern {
                pattern,
                optional: false,
                ..
            },
            PhysicalOperator::Project {
                projection,
                keep_scope: false,
            },
            PhysicalOperator::Limit(value),
        ] => {
            let value = match value {
                Expression::Literal(ScalarValue::Integer(value)) => Some(*value),
                Expression::Parameter(name) => match context.parameters.get(name) {
                    Some(ResultValue::Scalar(ScalarValue::Integer(value))) => Some(*value),
                    _ => None,
                },
                _ => None,
            };
            let Some(limit) = value.and_then(|value| usize::try_from(value).ok()) else {
                return Ok(None);
            };
            (pattern, projection, limit)
        }
        _ => return Ok(None),
    };
    let [step] = pattern.steps.as_slice() else {
        return Ok(None);
    };
    if pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || !pattern.start.properties.is_empty()
        || !step.node.properties.is_empty()
        || !step.relationship.properties.is_empty()
        || step.relationship.variable_length
        || step.relationship.min_hops.is_some()
        || step.relationship.max_hops.is_some()
        || projection.distinct
        || step.relationship.direction == Direction::Undirected
    {
        return Ok(None);
    }
    #[derive(Clone, Copy)]
    enum Owner {
        Start,
        Edge,
        End,
    }
    let owner = |name: &str| {
        if pattern.start.variable.as_deref() == Some(name) {
            Some(Owner::Start)
        } else if step.relationship.variable.as_deref() == Some(name) {
            Some(Owner::Edge)
        } else if step.node.variable.as_deref() == Some(name) {
            Some(Owner::End)
        } else {
            None
        }
    };
    let mut outputs = Vec::new();
    let mut schema = Vec::new();
    for (index, item) in projection.items.iter().enumerate() {
        let (selected, identity) = match &item.expression {
            Expression::Variable(name) => (owner(name), false),
            Expression::Function {
                name,
                arguments,
                distinct: false,
            } if matches!(name.as_slice(), [name] if name.eq_ignore_ascii_case("id")) => {
                let [Expression::Variable(variable)] = arguments.as_slice() else {
                    return Ok(None);
                };
                (owner(variable), true)
            }
            _ => return Ok(None),
        };
        let Some(selected) = selected else {
            return Ok(None);
        };
        let name = item.column_name(index);
        if schema.iter().any(|(existing, _)| existing == &name) {
            return Ok(None);
        }
        let kind = if identity {
            ColumnType::Integer
        } else if matches!(selected, Owner::Edge) {
            ColumnType::Relationship
        } else {
            ColumnType::Node
        };
        schema.push((name, kind));
        outputs.push((selected, identity));
    }
    if outputs.is_empty() {
        return Ok(None);
    }
    let start_labels = pattern
        .start
        .labels
        .iter()
        .map(|name| context.graph.catalog().label(name))
        .collect::<Option<Vec<_>>>();
    let end_labels = step
        .node
        .labels
        .iter()
        .map(|name| context.graph.catalog().label(name))
        .collect::<Option<Vec<_>>>();
    let types = step
        .relationship
        .types
        .iter()
        .filter_map(|name| context.graph.catalog().relationship_type(name))
        .collect::<Vec<_>>();
    let view = GraphReadView::new(context.graph);
    let Some(emit) = stream.as_deref_mut() else {
        return Ok(None);
    };
    emit(ExecutionStreamItem::Schema(schema.clone()))?;
    let batch_size = context.max_batch_rows.clamp(1, 4096);
    let new_columns = || {
        schema
            .iter()
            .map(|(name, kind)| ResultColumn {
                name: name.clone(),
                value_type: kind.clone(),
                values: Vec::with_capacity(batch_size),
            })
            .collect::<Vec<_>>()
    };
    let mut columns = new_columns();
    let mut batch_rows = 0;
    let mut total_rows = 0;
    if let (Some(start_labels), Some(end_labels)) = (start_labels, end_labels) {
        for edge in context.graph.edges() {
            if total_rows >= limit {
                break;
            }
            if total_rows & 255 == 0 {
                check_execution(context)?;
            }
            if !plan.read_layers.contains_layer(edge.layer())
                || (!step.relationship.types.is_empty()
                    && !types.contains(&edge.relationship_type()))
            {
                continue;
            }
            let (source, target) = if step.relationship.direction == Direction::Incoming {
                (edge.target(), edge.source())
            } else {
                (edge.source(), edge.target())
            };
            let (Some(start), Some(end)) = (context.graph.node(source), context.graph.node(target))
            else {
                continue;
            };
            if !plan.read_layers.contains_layer(start.layer())
                || !plan.read_layers.contains_layer(end.layer())
                || !start.has_labels(&start_labels)
                || !end.has_labels(&end_labels)
                || (pattern.start.variable.is_some()
                    && pattern.start.variable == step.node.variable
                    && source != target)
                || (pattern.mode == PathMode::Acyclic && source == target)
            {
                continue;
            }
            if total_rows >= context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "query row address space exhausted",
                ));
            }
            for (column, (owner, identity)) in columns.iter_mut().zip(&outputs) {
                let value = if *identity {
                    let id = match owner {
                        Owner::Start => source.0,
                        Owner::Edge => edge.id().0,
                        Owner::End => target.0,
                    };
                    ResultValue::Scalar(ScalarValue::Integer(i64::try_from(id).map_err(|_| {
                        Error::invalid_data("entity identity exceeds Cypher integer range")
                    })?))
                } else {
                    match owner {
                        Owner::Start => ResultValue::Node(materialize_node(&view, start.dense())?),
                        Owner::Edge => {
                            ResultValue::Relationship(materialize_edge(&view, edge.dense())?)
                        }
                        Owner::End => ResultValue::Node(materialize_node(&view, end.dense())?),
                    }
                };
                column.values.push(value);
            }
            total_rows += 1;
            batch_rows += 1;
            if batch_rows == batch_size {
                emit(ExecutionStreamItem::Batch(ResultBatch {
                    row_count: batch_rows,
                    columns: std::mem::replace(&mut columns, new_columns()),
                }))?;
                batch_rows = 0;
            }
        }
    }
    if batch_rows > 0 {
        emit(ExecutionStreamItem::Batch(ResultBatch {
            row_count: batch_rows,
            columns,
        }))?;
    }
    Ok(Some(ExecutionOutput {
        result: QueryResult {
            schema,
            batches: Vec::new(),
            bookmark: context.bookmark,
            statistics: StatementStats::default(),
            truncated: false,
        },
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies: TransactionDependencies::default(),
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    }))
}

/// True when the plan reads a property that is declared temporal.
///
/// A declared temporal property has two stored representations: the canonical column, which stops
/// being written once the declaration exists, and the sample series, which is what every write
/// after the declaration goes to. Only the second is the current value. The resident compilers
/// project the canonical column directly, so a plan that reads such a property natively answers
/// with a value frozen at its declaration while the same read on the host path answers from the
/// series — the same expression giving two answers depending on which access path the planner
/// chose. Declining here keeps that read on the one path that resolves it.
fn plan_reads_declared_temporal_property(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
) -> bool {
    let Some(temporal) = context.temporal else {
        return false;
    };
    if temporal.is_empty() {
        return false;
    }
    let declared = |name: &str| {
        context
            .binding_catalog
            .property(name)
            .is_some_and(|property| temporal.declares_property(property))
    };
    let reads = |expression: &Expression| reads_property_where(expression, &declared);
    plan.operators
        .iter()
        .chain(plan.unions.iter().flat_map(|(_, operators)| operators))
        .any(|operator| match operator {
            PhysicalOperator::Filter(expression)
            | PhysicalOperator::Unwind { expression, .. }
            | PhysicalOperator::Skip(expression)
            | PhysicalOperator::Limit(expression) => reads(expression),
            PhysicalOperator::Delete { expressions, .. } => expressions.iter().any(reads),
            PhysicalOperator::Project { projection, .. } => {
                projection.items.iter().any(|item| reads(&item.expression))
            }
            PhysicalOperator::Sort(items) | PhysicalOperator::TopK { items, .. } => {
                items.iter().any(|item| reads(&item.expression))
            }
            _ => false,
        })
}

#[cfg(all(test, feature = "legacy-graph"))]
mod unit_procedure_erasure_tests {
    use super::*;
    use crate::graph::LayerMask;

    fn call(name: &str) -> CallClause {
        CallClause {
            name: name.split('.').map(str::to_owned).collect(),
            argument_mode: CallArgumentMode::Explicit,
            arguments: Vec::new(),
            yield_mode: CallYieldMode::Omitted,
            yields: Vec::new(),
            standalone: false,
        }
    }

    fn plan(call: CallClause) -> PhysicalPlan {
        PhysicalPlan {
            project: None,
            read_layers: LayerMask::all(),
            write_layer: Layer::Observed,
            at_time: None,
            operators: vec![
                PhysicalOperator::Finish,
                PhysicalOperator::BuiltinProcedure(call),
            ],
            unions: Vec::new(),
            read_only: true,
            dependencies: Vec::new(),
        }
    }

    fn catalog(definition: ProcedureDefinition) -> Result<ProcedureCatalog> {
        let mut catalog = ProcedureCatalog::default();
        catalog.register(definition)?;
        Ok(catalog)
    }

    #[test]
    fn erases_only_the_validated_one_row_zero_column_relation() -> Result<()> {
        let procedures = catalog(ProcedureDefinition::new_with_row_count(
            "test.unit",
            Vec::new(),
            Vec::new(),
            1,
            Vec::new(),
        )?)?;
        let erased =
            erase_in_query_unit_procedure(&plan(call("test.unit")), &procedures, &BTreeMap::new())?
                .ok_or_else(|| Error::internal("validated unit relation was not erased"))?;
        assert_eq!(erased.operators.len(), 1);
        assert!(matches!(erased.operators[0], PhysicalOperator::Finish));
        assert!(erased.unions.is_empty());
        Ok(())
    }

    #[test]
    fn refuses_non_unit_cardinality_builtin_multiple_and_union_shapes() -> Result<()> {
        for row_count in [0, 2] {
            let procedures = catalog(ProcedureDefinition::new_with_row_count(
                "test.not_unit",
                Vec::new(),
                Vec::new(),
                row_count,
                Vec::new(),
            )?)?;
            assert!(
                erase_in_query_unit_procedure(
                    &plan(call("test.not_unit")),
                    &procedures,
                    &BTreeMap::new(),
                )?
                .is_none(),
                "zero-column cardinality {row_count} is not the unit relation"
            );
        }

        assert!(
            erase_in_query_unit_procedure(
                &plan(call("graph.trianglecount")),
                &ProcedureCatalog::default(),
                &BTreeMap::new(),
            )?
            .is_none(),
            "a built-in procedure is never an immutable execution-scoped unit table"
        );

        let procedures = catalog(ProcedureDefinition::new(
            "test.unit",
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )?)?;
        let mut multiple = plan(call("test.unit"));
        multiple
            .operators
            .push(PhysicalOperator::BuiltinProcedure(call("test.unit")));
        assert!(erase_in_query_unit_procedure(&multiple, &procedures, &BTreeMap::new())?.is_none());

        let mut union = plan(call("test.unit"));
        union.unions.push((false, vec![PhysicalOperator::Finish]));
        assert!(erase_in_query_unit_procedure(&union, &procedures, &BTreeMap::new())?.is_none());
        Ok(())
    }

    #[test]
    fn refuses_argument_yield_and_standalone_semantics_before_erasure() -> Result<()> {
        let procedures = catalog(ProcedureDefinition::new(
            "test.unit",
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )?)?;
        let mut shapes = Vec::new();

        let mut implicit = call("test.unit");
        implicit.argument_mode = CallArgumentMode::Implicit;
        shapes.push(implicit);

        let mut argument = call("test.unit");
        argument
            .arguments
            .push(Expression::Literal(ScalarValue::Integer(1)));
        shapes.push(argument);

        let mut yielded = call("test.unit");
        yielded.yield_mode = CallYieldMode::All;
        shapes.push(yielded);

        let mut standalone = call("test.unit");
        standalone.standalone = true;
        shapes.push(standalone);

        for shape in shapes {
            assert!(
                erase_in_query_unit_procedure(&plan(shape), &procedures, &BTreeMap::new(),)?
                    .is_none()
            );
        }
        Ok(())
    }
}

fn transaction_graph_view<'a>(context: &ExecutionContext<'a>) -> Result<GraphReadView<'a>> {
    let mut graph = GraphReadView::new(context.graph);
    for mutation in context.prior_graph_mutations {
        graph.apply(mutation)?;
    }
    Ok(graph)
}

fn transaction_temporal_view<'a>(context: &ExecutionContext<'a>) -> Result<TemporalReadView<'a>> {
    let mut temporal =
        TemporalReadView::new(context.temporal).with_retention_clock(context.resolved_time_nanos);
    for mutation in context.prior_temporal_mutations {
        temporal.append(
            mutation.entity_kind,
            mutation.target,
            mutation.sample.clone(),
            context.resolved_time_nanos,
        )?;
    }
    Ok(temporal)
}

struct ExecutionState<'a> {
    graph: GraphReadView<'a>,
    temporal: TemporalReadView<'a>,
    mutations: Vec<GraphMutation>,
    temporal_mutations: Vec<PreparedTemporalMutation>,
    dependencies: TransactionDependencies,
    next_node_id: u64,
    next_edge_id: u64,
    revision: u64,
    created_at: Option<ScalarValue>,
    read_layers: crate::graph::LayerMask,
    write_layer: Layer,
    stats: StatementStats,
    final_columns: Vec<String>,
    /// Logical visible bindings survive even when an operator produces no physical rows. This is
    /// the authoritative source for `RETURN *` schema expansion on an empty pipeline.
    scope_columns: BTreeSet<String>,
    administrative: Option<Statement>,
    vector_searches: Vec<VectorSearchTrace>,
    resident_backend: Option<Box<dyn ExecutionBackend>>,
    /// False only for a plan selected wholly for CPU by the measured adaptive policy. This keeps
    /// host operators from re-entering Metal through opportunistic sort/group helpers mid-plan.
    allow_context_backend: bool,
    existential_subquery_depth: usize,
    /// Plans of correlated `EXISTS` bodies already lowered in this execution, keyed by the
    /// subquery's address in the executing plan and its nesting depth. The plan is identical for
    /// every outer row, so it is lowered once instead of once per row.
    existential_plans: std::collections::HashMap<
        (usize, usize),
        std::sync::Arc<super::planner::ExistentialSubqueryPlan>,
    >,
    /// Selects the direct initial scan and its match cap. `Some(usize::MAX)` consumes all matches;
    /// `None` leaves scan selection to the other execution strategies. Consumed only
    /// by the host unindexed scan in `start_candidates`; such plans have exactly one scan.
    initial_scan_cap: Option<usize>,
}

/// Executes one physical operator boundary. An adjacent OPTIONAL MATCH and WHERE must remain one
/// correlated unit: WHERE participates in deciding whether the optional pattern matched. Applying
/// it later as an ordinary filter would discard the null-extended input row.
fn apply_operator_sequence_step(
    operators: &[PhysicalOperator],
    operator_index: usize,
    rows: Vec<Row>,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    procedures: Option<&ProcedureCatalog>,
) -> Result<(Vec<Row>, usize)> {
    let Some(operator) = operators.get(operator_index) else {
        return Ok((rows, 0));
    };
    if let Some(output) =
        canonical_trail_count::reduce(&operators[operator_index..], &rows, state, context)?
    {
        return Ok(output);
    }
    if let [
        PhysicalOperator::BuiltinProcedure(call),
        PhysicalOperator::Project {
            keep_scope: false,
            projection,
        },
    ] = &operators[operator_index..]
        && projection_is_only_count_star(projection)
        && !context.capabilities.require_native_execution
        && state.resident_backend.is_none()
        && context.backend.is_none()
        && state.mutations.is_empty()
        && state.temporal_mutations.is_empty()
        && context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && matches!(
            validate_call(call, procedures, Some(&context.parameters))?,
            ResolvedProcedure::Builtin(_)
        )
    {
        return Ok((
            builtin_graph_procedure_count(rows, call, projection, state, context)?,
            2,
        ));
    }
    if let PhysicalOperator::ScanPattern {
        match_group,
        optional: false,
        pattern,
        access,
    } = operator
    {
        let predicates = operators[operator_index + 1..]
            .iter()
            .take_while(|operator| {
                matches!(
                    operator,
                    PhysicalOperator::Filter(_) | PhysicalOperator::CardinalityCheckpoint { .. }
                )
            })
            .filter_map(|operator| match operator {
                PhysicalOperator::Filter(expression)
                    if safe_start_equality(
                        expression,
                        pattern.start.variable.as_deref(),
                        context,
                    ) =>
                {
                    Some(expression)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        if !predicates.is_empty()
            && !pattern.steps.is_empty()
            && pattern.selector == PathSelector::All
        {
            let mut rows = rows;
            for row in &mut rows {
                row.enter_match_group(*match_group);
            }
            let output = match_pattern_seed_filtered(
                rows,
                pattern,
                access,
                false,
                true,
                &predicates,
                state,
                context,
            )?;
            extend_pattern_scope(&mut state.scope_columns, pattern);
            return Ok((output, 1));
        }
        if predicates.is_empty()
            && deepening_eligible(pattern, state, context)
            && let Some(demand) = downstream_unwind_row_demand(
                operators,
                operator_index,
                rows.first(),
                state,
                context,
            )?
        {
            // Only the first `demand` rows survive the LIMIT downstream, so variable-length
            // enumeration stops as soon as it has produced them.
            let mut rows = rows;
            for row in &mut rows {
                row.enter_match_group(*match_group);
            }
            let output = match_pattern_deepening(rows, pattern, access, demand, state, context)?;
            extend_pattern_scope(&mut state.scope_columns, pattern);
            return Ok((output, 1));
        }
    }
    if let PhysicalOperator::ScanPattern {
        match_group,
        optional: true,
        ..
    } = operator
    {
        let mut cursor = operator_index;
        let mut patterns = Vec::new();
        while let Some(PhysicalOperator::ScanPattern {
            match_group: candidate_group,
            optional: true,
            pattern,
            access,
        }) = operators.get(cursor)
        {
            if candidate_group != match_group {
                break;
            }
            patterns.push((pattern, access));
            cursor = cursor.saturating_add(1);
        }
        let predicates = operators[cursor..]
            .iter()
            .take_while(|operator| matches!(operator, PhysicalOperator::Filter(_)))
            .filter_map(|operator| match operator {
                PhysicalOperator::Filter(expression) => Some(expression),
                _ => None,
            })
            .collect::<Vec<_>>();
        let consumed = patterns.len().saturating_add(predicates.len());
        let mut rows = rows;
        for row in &mut rows {
            row.enter_match_group(*match_group);
        }
        let rows = optional_match_where(rows, &patterns, &predicates, state, context)?;
        for (pattern, _) in patterns {
            extend_pattern_scope(&mut state.scope_columns, pattern);
        }
        return Ok((rows, consumed));
    }
    if let PhysicalOperator::Unwind {
        expression,
        variable,
    } = operator
    {
        let demand =
            downstream_unwind_row_demand(operators, operator_index, rows.first(), state, context)?;
        if let Expression::Parameter(name) = expression
            && let Some(ResultValue::List(values)) = context.parameters.get(name)
        {
            // Only fuse node lookup stages; writes, filters, projections, ordering and aggregation
            // remain barriers. Endpoint reads all finish before any following mutation runs.
            let suffix = &operators[operator_index + 1..];
            let lookup_count = suffix
                .iter()
                .take_while(|operator| {
                    matches!(operator,
                        PhysicalOperator::ScanPattern { optional: false, pattern, .. }
                            if pattern.steps.is_empty() && pattern.selector == PathSelector::All
                                && (pattern.start.properties.len() != 1
                                    || pattern_has_online_scalar_index(&pattern.start, state, context))
                                && pattern.start.properties.iter().all(|(_, expression)| match expression {
                                    Expression::Literal(_) | Expression::Parameter(_) | Expression::Variable(_) => true,
                                    Expression::Property(source, _) => matches!(source.as_ref(), Expression::Variable(_) | Expression::Parameter(_)),
                                    _ => false,
                                })
                    )
                })
                .count();
            state.scope_columns.insert(variable.clone());
            let mut output = Vec::new();
            let mut expanded = 0usize;
            for row in rows {
                for value in values {
                    if demand.is_some_and(|limit| expanded >= limit) {
                        break;
                    }
                    check_execution(context)?;
                    if expanded >= context.max_result_rows {
                        return Err(Error::new(
                            ErrorCode::ResultBudgetExceeded,
                            "query row budget exceeded",
                        ));
                    }
                    expanded += 1;
                    let mut next = row.clone();
                    next.insert(
                        variable.clone(),
                        checked_result_binding(value.clone(), context)?,
                    );
                    if lookup_count == 0 {
                        output.push(next);
                        continue;
                    }
                    let mut selected = vec![next];
                    for lookup in &suffix[..lookup_count] {
                        selected = apply_operator(lookup, selected, state, context, procedures)?;
                    }
                    output.extend(selected);
                }
            }
            for lookup in &suffix[..lookup_count] {
                if let PhysicalOperator::ScanPattern { pattern, .. } = lookup {
                    extend_pattern_scope(&mut state.scope_columns, pattern);
                }
            }
            return Ok((output, 1 + lookup_count));
        }
        // `WITH collect(x) AS xs UNWIND xs AS x` would otherwise copy the whole list into every
        // output row. When nothing after this UNWIND reads the source list, drop it first.
        let drop_source = match expression {
            Expression::Variable(source)
                if source != variable
                    && !crate::optimizer::variable_read_after(
                        &operators[operator_index + 1..],
                        source,
                    ) =>
            {
                Some(source.as_str())
            }
            _ => None,
        };
        let rows = unwind_rows(
            rows,
            expression,
            variable,
            demand,
            drop_source,
            state,
            context,
        )?;
        state.scope_columns.insert(variable.clone());
        return Ok((rows, 1));
    }
    apply_operator(operator, rows, state, context, procedures).map(|rows| (rows, 1))
}

/// Finds a downstream LIMIT which can safely bound UNWIND demand. A non-aggregating,
/// non-DISTINCT projection preserves one input row as one output row, so a pull-based LIMIT would
/// never request more than this many UNWIND rows. Filters, sorts, writes, aggregation, DISTINCT,
/// SKIP, and graph operators stop the pushdown because they may change cardinality or observable
/// work.
fn downstream_unwind_row_demand(
    operators: &[PhysicalOperator],
    operator_index: usize,
    first_row: Option<&Row>,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Option<usize>> {
    let mut cursor = operator_index.saturating_add(1);
    loop {
        match operators.get(cursor) {
            Some(PhysicalOperator::CardinalityCheckpoint { .. }) => {
                cursor = cursor.saturating_add(1);
            }
            Some(PhysicalOperator::Project { projection, .. })
                if !projection.distinct
                    && projection
                        .items
                        .iter()
                        .all(|item| !is_aggregate(&item.expression)) =>
            {
                cursor = cursor.saturating_add(1);
            }
            Some(PhysicalOperator::Limit(expression)) => {
                return evaluate_non_negative_usize(expression, first_row, state, context)
                    .map(Some);
            }
            _ => return Ok(None),
        }
    }
}

fn unwind_rows(
    rows: Vec<Row>,
    expression: &Expression,
    variable: &str,
    demand: Option<usize>,
    drop_source: Option<&str>,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let mut output = Vec::new();
    for (index, mut row) in rows.into_iter().enumerate() {
        if demand.is_some_and(|demand| output.len() >= demand) {
            break;
        }
        if index & 4095 == 0 {
            check_execution(context)?;
        }
        let remaining_demand = demand.map(|demand| demand.saturating_sub(output.len()));
        let remaining_budget = context.max_result_rows.saturating_sub(output.len());
        let values = unwind_expression_values(
            expression,
            &row,
            remaining_demand,
            remaining_budget,
            state,
            context,
        )?;
        if let Some(source) = drop_source {
            row.remove(source);
        }
        let last = values.len().saturating_sub(1);
        let mut row = Some(row);
        for (value_index, value) in values.into_iter().enumerate() {
            if value_index & 4095 == 0 {
                check_execution(context)?;
            }
            if demand.is_some_and(|demand| output.len() >= demand) {
                break;
            }
            if output.len() >= context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "query row budget exceeded",
                ));
            }
            // The final element takes the input row itself; earlier ones copy it.
            let mut next = if value_index == last {
                row.take()
            } else {
                row.clone()
            }
            .ok_or_else(|| Error::internal("unwind source row was already consumed"))?;
            next.insert(variable.to_owned(), value);
            output.push(next);
        }
    }
    Ok(output)
}

fn unwind_expression_values(
    expression: &Expression,
    row: &Row,
    demand: Option<usize>,
    maximum_rows: usize,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<BindingValue>> {
    if let Expression::Function {
        name, arguments, ..
    } = expression
        && name.len() == 1
        && name[0].eq_ignore_ascii_case("range")
    {
        let values = arguments
            .iter()
            .map(|argument| evaluate_state(argument, row, state, context))
            .collect::<Result<Vec<_>>>()?;
        let ResultValue::List(values) =
            cypher_range_with_demand(&values, maximum_rows, demand, context)?
        else {
            return Err(Error::internal("range did not produce a list"));
        };
        return values
            .into_iter()
            .map(|value| checked_result_binding(value, context))
            .collect();
    }

    let value = evaluate_binding_state(expression, row, state, context)?;
    match value {
        BindingValue::List(values) => match demand {
            Some(demand) => Ok(values.into_iter().take(demand).collect()),
            None => Ok(values.into_inner()),
        },
        BindingValue::Value(ResultValue::List(values)) => values
            .into_iter()
            .take(demand.unwrap_or(usize::MAX))
            .map(|value| checked_result_binding(value, context))
            .collect(),
        value if binding_is_null(&value) => Ok(Vec::new()),
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "UNWIND expression must be a list",
        )),
    }
}

fn apply_operator(
    operator: &PhysicalOperator,
    rows: Vec<Row>,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    procedures: Option<&ProcedureCatalog>,
) -> Result<Vec<Row>> {
    match operator {
        PhysicalOperator::ScanPattern {
            match_group,
            optional,
            pattern,
            access,
        } => {
            let mut rows = rows;
            for row in &mut rows {
                row.enter_match_group(*match_group);
            }
            let output = match_pattern(rows, pattern, access, *optional, true, state, context)?;
            extend_pattern_scope(&mut state.scope_columns, pattern);
            Ok(output)
        }
        PhysicalOperator::CardinalityCheckpoint { .. } => Ok(rows),
        PhysicalOperator::CyclicMultiwayJoin {
            match_group,
            patterns,
        } => {
            let mut rows = rows;
            for row in &mut rows {
                row.enter_match_group(*match_group);
            }
            let output = cyclic_multiway_join(rows, patterns, state, context)?;
            for (pattern, _) in patterns {
                extend_pattern_scope(&mut state.scope_columns, pattern);
            }
            Ok(output)
        }
        PhysicalOperator::Filter(expression) => filter_rows(rows, expression, state, context),
        PhysicalOperator::Unwind {
            expression,
            variable,
        } => {
            let output = unwind_rows(rows, expression, variable, None, None, state, context)?;
            state.scope_columns.insert(variable.clone());
            Ok(output)
        }
        PhysicalOperator::CreatePattern(pattern) => {
            let output = create_pattern(rows, pattern, state, context)?;
            extend_pattern_scope(&mut state.scope_columns, pattern);
            Ok(output)
        }
        PhysicalOperator::MergePattern {
            pattern,
            on_create,
            on_match,
        } => {
            let mut output = Vec::new();
            for row in rows {
                let pattern = evaluate_merge_pattern_properties(pattern, &row, state, context)?;
                let matched = match_pattern(
                    vec![row.clone()],
                    &pattern,
                    &super::ScanAccessPath::Unspecified,
                    false,
                    false,
                    state,
                    context,
                )?;
                if matched.is_empty() {
                    let created = create_pattern(vec![row], &pattern, state, context)?;
                    output.extend(set_items(created, on_create, state, context)?);
                } else {
                    output.extend(set_items(matched, on_match, state, context)?);
                }
            }
            extend_pattern_scope(&mut state.scope_columns, pattern);
            Ok(output)
        }
        PhysicalOperator::Set(items) => set_items(rows, items, state, context),
        PhysicalOperator::Remove(items) => remove_items(rows, items, state, context),
        PhysicalOperator::Delete {
            detach,
            expressions,
        } => delete_items(rows, expressions, *detach, state, context),
        PhysicalOperator::Project {
            keep_scope,
            projection,
        } => {
            let input_scope = state.scope_columns.clone();
            let (projected, columns) =
                project_rows(rows, projection, &input_scope, state, context, *keep_scope)?;
            if !keep_scope {
                state.scope_columns = columns.iter().cloned().collect();
                state.final_columns = columns;
            } else {
                state.scope_columns.extend(columns);
            }
            Ok(projected)
        }
        PhysicalOperator::Sort(items) => sort_rows(rows, items, state, context),
        PhysicalOperator::TopK { items, limit } => top_k_rows(rows, items, *limit, state, context),
        PhysicalOperator::Skip(expression) => {
            let count = evaluate_non_negative_usize(expression, rows.first(), state, context)?;
            Ok(rows.into_iter().skip(count).collect())
        }
        PhysicalOperator::Limit(expression) => {
            let count = evaluate_non_negative_usize(expression, rows.first(), state, context)?;
            Ok(rows.into_iter().take(count).collect())
        }
        PhysicalOperator::TemporalHistory(history) => {
            let output = temporal_history(rows, history, state, context)?;
            state.scope_columns.insert(history.variable.clone());
            Ok(output)
        }
        PhysicalOperator::TemporalWindow(window) => {
            let output = temporal_window(rows, window, state, context)?;
            state.scope_columns.insert(window.variable.clone());
            Ok(output)
        }
        PhysicalOperator::TemporalHistoryWindow { history, window } => {
            let output = temporal_history_window(rows, history, window, state, context)?;
            state.scope_columns.insert(history.variable.clone());
            state.scope_columns.insert(window.variable.clone());
            Ok(output)
        }
        PhysicalOperator::VectorSearch { search, access } => {
            let output = vector_search(rows, search, *access, state, context)?;
            state.scope_columns.insert(search.variable.clone());
            state.scope_columns.insert(search.score_variable.clone());
            if let Some(evidence) = &search.evidence_variable {
                state.scope_columns.insert(evidence.clone());
            }
            Ok(output)
        }
        PhysicalOperator::BuiltinProcedure(call) => {
            let output = call_procedure(rows, call, state, context, procedures)?;
            state
                .scope_columns
                .extend(state.final_columns.iter().cloned());
            Ok(output)
        }
        PhysicalOperator::Finish => {
            state.final_columns.clear();
            state.scope_columns.clear();
            Ok(Vec::new())
        }
        PhysicalOperator::OptionalPredicateBoundary => Ok(rows),
        PhysicalOperator::Administrative(statement) => {
            state.administrative = Some(statement.clone());
            Ok(rows)
        }
    }
}

fn filter_rows(
    rows: Vec<Row>,
    expression: &Expression,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    if let Some(filtered) = device_filter_rows(&rows, expression, state, context)? {
        return Ok(filtered);
    }
    let has_correlated_graph_expression = needs_correlated_graph_evaluation(expression);
    let mut output = Vec::new();
    for (index, row) in rows.into_iter().enumerate() {
        if index & 4095 == 0 {
            check_execution(context)?;
        }
        let value = if has_correlated_graph_expression {
            let binding = evaluate_correlated_binding_state(expression, &row, state, context)?;
            binding_to_result(&binding, &state.graph)?
        } else {
            evaluate_state(expression, &row, state, context)?
        };
        match truth(&value)? {
            Truth::True => output.push(row),
            Truth::False | Truth::Unknown => {}
        }
    }
    Ok(output)
}

/// Pattern predicates are legal only inside a filtering expression. Detect them once per
/// operator so ordinary scalar filters do not pay for cloning and rewriting their expression for
/// every input row.
fn contains_pattern_predicate(expression: &Expression) -> bool {
    if expression.pattern_predicate_pattern().is_some() {
        return true;
    }
    match expression {
        Expression::Property(source, _) => contains_pattern_predicate(source),
        Expression::List(values) | Expression::Function { arguments: values, .. } => {
            values.iter().any(contains_pattern_predicate)
        }
        Expression::Map(values) => values
            .iter()
            .any(|(_, value)| contains_pattern_predicate(value)),
        Expression::MapProjection { source, items } => {
            contains_pattern_predicate(source)
                || items.iter().any(|item| {
                    matches!(item, MapProjectionItem::Entry(_, value) if contains_pattern_predicate(value))
                })
        }
        Expression::Case {
            operand,
            alternatives,
            default,
        } => {
            operand
                .as_deref()
                .is_some_and(contains_pattern_predicate)
                || alternatives.iter().any(|alternative| {
                    contains_pattern_predicate(&alternative.when)
                        || contains_pattern_predicate(&alternative.then)
                })
                || default
                    .as_deref()
                    .is_some_and(contains_pattern_predicate)
        }
        Expression::ListComprehension {
            list,
            predicate,
            projection,
            ..
        } => {
            contains_pattern_predicate(list)
                || predicate
                    .as_deref()
                    .is_some_and(contains_pattern_predicate)
                || projection
                    .as_deref()
                    .is_some_and(contains_pattern_predicate)
        }
        Expression::Reduce {
            initial,
            list,
            expression,
            ..
        } => {
            contains_pattern_predicate(initial)
                || contains_pattern_predicate(list)
                || contains_pattern_predicate(expression)
        }
        Expression::ListPredicate {
            list, predicate, ..
        } => contains_pattern_predicate(list) || contains_pattern_predicate(predicate),
        Expression::Unary { operand, .. } => contains_pattern_predicate(operand),
        Expression::Binary { left, right, .. } => {
            contains_pattern_predicate(left) || contains_pattern_predicate(right)
        }
        Expression::IsNull { expression, .. } => contains_pattern_predicate(expression),
        Expression::Index { expression, index } => {
            contains_pattern_predicate(expression) || contains_pattern_predicate(index)
        }
        Expression::Slice {
            expression,
            start,
            end,
        } => {
            contains_pattern_predicate(expression)
                || start
                    .as_deref()
                    .is_some_and(contains_pattern_predicate)
                || end.as_deref().is_some_and(contains_pattern_predicate)
        }
        Expression::Literal(_)
        | Expression::Parameter(_)
        | Expression::Variable(_)
        | Expression::ExistentialSubquery(_)
        | Expression::Star => false,
    }
}

fn contains_existential_subquery(expression: &Expression) -> bool {
    expression_tree_contains(expression, &|candidate| {
        candidate.existential_subquery_parts().is_some()
    })
}

fn expression_tree_contains(
    expression: &Expression,
    predicate: &impl Fn(&Expression) -> bool,
) -> bool {
    if predicate(expression) {
        return true;
    }
    let recurse = |child: &Expression| expression_tree_contains(child, predicate);
    match expression {
        Expression::Property(source, _)
        | Expression::Unary {
            operand: source, ..
        } => recurse(source),
        Expression::List(values)
        | Expression::Function {
            arguments: values, ..
        } => values.iter().any(recurse),
        Expression::Map(values) => values.iter().any(|(_, value)| recurse(value)),
        Expression::MapProjection { source, items } => {
            recurse(source)
                || items.iter().any(
                    |item| matches!(item, MapProjectionItem::Entry(_, value) if recurse(value)),
                )
        }
        Expression::Case {
            operand,
            alternatives,
            default,
        } => {
            operand.as_deref().is_some_and(&recurse)
                || alternatives
                    .iter()
                    .any(|alternative| recurse(&alternative.when) || recurse(&alternative.then))
                || default.as_deref().is_some_and(recurse)
        }
        Expression::ListComprehension {
            list,
            predicate: local_predicate,
            projection,
            ..
        } => {
            recurse(list)
                || local_predicate.as_deref().is_some_and(&recurse)
                || projection.as_deref().is_some_and(recurse)
        }
        Expression::Reduce {
            initial,
            list,
            expression,
            ..
        } => recurse(initial) || recurse(list) || recurse(expression),
        Expression::ListPredicate {
            list, predicate, ..
        }
        | Expression::Binary {
            left: list,
            right: predicate,
            ..
        }
        | Expression::Index {
            expression: list,
            index: predicate,
        } => recurse(list) || recurse(predicate),
        Expression::IsNull { expression, .. } => recurse(expression),
        Expression::Slice {
            expression,
            start,
            end,
        } => {
            recurse(expression)
                || start.as_deref().is_some_and(&recurse)
                || end.as_deref().is_some_and(recurse)
        }
        Expression::Literal(_)
        | Expression::Parameter(_)
        | Expression::Variable(_)
        | Expression::ExistentialSubquery(_)
        | Expression::Star => false,
    }
}

fn contains_pattern_comprehension(expression: &Expression) -> bool {
    if expression.pattern_comprehension_parts().is_some() {
        return true;
    }
    match expression {
        Expression::Property(source, _) => contains_pattern_comprehension(source),
        Expression::List(values) | Expression::Function { arguments: values, .. } => {
            values.iter().any(contains_pattern_comprehension)
        }
        Expression::Map(values) => values
            .iter()
            .any(|(_, value)| contains_pattern_comprehension(value)),
        Expression::MapProjection { source, items } => {
            contains_pattern_comprehension(source)
                || items.iter().any(|item| {
                    matches!(item, MapProjectionItem::Entry(_, value) if contains_pattern_comprehension(value))
                })
        }
        Expression::Case {
            operand,
            alternatives,
            default,
        } => {
            operand
                .as_deref()
                .is_some_and(contains_pattern_comprehension)
                || alternatives.iter().any(|alternative| {
                    contains_pattern_comprehension(&alternative.when)
                        || contains_pattern_comprehension(&alternative.then)
                })
                || default
                    .as_deref()
                    .is_some_and(contains_pattern_comprehension)
        }
        Expression::ListComprehension {
            list,
            predicate,
            projection,
            ..
        } => {
            contains_pattern_comprehension(list)
                || predicate
                    .as_deref()
                    .is_some_and(contains_pattern_comprehension)
                || projection
                    .as_deref()
                    .is_some_and(contains_pattern_comprehension)
        }
        Expression::Reduce {
            initial,
            list,
            expression,
            ..
        } => {
            contains_pattern_comprehension(initial)
                || contains_pattern_comprehension(list)
                || contains_pattern_comprehension(expression)
        }
        Expression::ListPredicate {
            list, predicate, ..
        } => {
            contains_pattern_comprehension(list) || contains_pattern_comprehension(predicate)
        }
        Expression::Unary { operand, .. } => contains_pattern_comprehension(operand),
        Expression::Binary { left, right, .. } => {
            contains_pattern_comprehension(left) || contains_pattern_comprehension(right)
        }
        Expression::IsNull { expression, .. } => contains_pattern_comprehension(expression),
        Expression::Index { expression, index } => {
            contains_pattern_comprehension(expression) || contains_pattern_comprehension(index)
        }
        Expression::Slice {
            expression,
            start,
            end,
        } => {
            contains_pattern_comprehension(expression)
                || start
                    .as_deref()
                    .is_some_and(contains_pattern_comprehension)
                || end
                    .as_deref()
                    .is_some_and(contains_pattern_comprehension)
        }
        Expression::Literal(_)
        | Expression::Parameter(_)
        | Expression::Variable(_)
        | Expression::ExistentialSubquery(_)
        | Expression::Star => false,
    }
}

fn needs_correlated_graph_evaluation(expression: &Expression) -> bool {
    contains_pattern_comprehension(expression)
        || contains_pattern_predicate(expression)
        || contains_existential_subquery(expression)
}

/// Evaluates graph-bearing expressions without teaching the ordinary scalar evaluator about graph
/// traversal. Pattern comprehensions use the canonical matcher and are then composed with the
/// existing scalar/list evaluator through statement-owned bindings. Lexical constructs are handled
/// here so their iteration variables exist before a nested graph expression is evaluated.
fn evaluate_correlated_binding_state(
    expression: &Expression,
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    if let Some(subquery) = expression.existential_subquery_parts() {
        return evaluate_existential_subquery(row, subquery, state, context);
    }
    if let Some((pattern, predicate, projection)) = expression.pattern_comprehension_parts() {
        return evaluate_pattern_comprehension(
            row, &pattern, predicate, projection, state, context,
        );
    }
    if !needs_correlated_graph_evaluation(expression) {
        return evaluate_binding_state(expression, row, state, context);
    }
    if !contains_pattern_comprehension(expression) && !contains_existential_subquery(expression) {
        if contains_pattern_predicate(expression) {
            let resolved = resolve_pattern_predicates(expression, row, state, context)?;
            return evaluate_binding_state(&resolved, row, state, context);
        }
    }
    match expression {
        Expression::Case {
            operand,
            alternatives,
            default,
        } => evaluate_correlated_case(
            operand.as_deref(),
            alternatives,
            default.as_deref(),
            row,
            state,
            context,
        ),
        Expression::ListComprehension {
            variable,
            list,
            predicate,
            projection,
        } => evaluate_correlated_list_comprehension(
            variable,
            list,
            predicate.as_deref(),
            projection.as_deref(),
            row,
            state,
            context,
        ),
        Expression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => evaluate_correlated_reduce(
            accumulator,
            initial,
            variable,
            list,
            expression,
            row,
            state,
            context,
        ),
        Expression::ListPredicate {
            kind,
            variable,
            list,
            predicate,
        } => evaluate_correlated_list_predicate(
            *kind, variable, list, predicate, row, state, context,
        ),
        _ => {
            let mut bindings = row.clone();
            let mut next_binding = 0_usize;
            let materialized = materialize_correlated_children(
                expression,
                row,
                &mut bindings,
                &mut next_binding,
                state,
                context,
            )?;
            evaluate_binding_state(&materialized, &bindings, state, context)
        }
    }
}

fn materialize_correlated_child(
    expression: &Expression,
    row: &Row,
    bindings: &mut Row,
    next_binding: &mut usize,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Expression> {
    if !needs_correlated_graph_evaluation(expression) {
        return Ok(expression.clone());
    }
    let value = evaluate_correlated_binding_state(expression, row, state, context)?;
    let variable = format!("\0pattern_expression_{}", *next_binding);
    *next_binding = next_binding.saturating_add(1);
    bindings.insert(variable.clone(), value);
    Ok(Expression::Variable(variable))
}

fn materialize_correlated_children(
    expression: &Expression,
    row: &Row,
    bindings: &mut Row,
    next_binding: &mut usize,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Expression> {
    let mut child = |expression: &Expression| {
        materialize_correlated_child(expression, row, bindings, next_binding, state, context)
    };
    Ok(match expression {
        Expression::Literal(_)
        | Expression::Parameter(_)
        | Expression::Variable(_)
        | Expression::Star => expression.clone(),
        Expression::ExistentialSubquery(_) => child(expression)?,
        Expression::Property(source, property) => {
            Expression::Property(Box::new(child(source)?), property.clone())
        }
        Expression::List(values) => {
            Expression::List(values.iter().map(&mut child).collect::<Result<_>>()?)
        }
        Expression::Map(values) => Expression::Map(
            values
                .iter()
                .map(|(name, value)| Ok((name.clone(), child(value)?)))
                .collect::<Result<_>>()?,
        ),
        Expression::MapProjection { source, items } => Expression::MapProjection {
            source: Box::new(child(source)?),
            items: items
                .iter()
                .map(|item| {
                    Ok(match item {
                        MapProjectionItem::Entry(name, value) => {
                            MapProjectionItem::Entry(name.clone(), child(value)?)
                        }
                        _ => item.clone(),
                    })
                })
                .collect::<Result<_>>()?,
        },
        Expression::Function {
            name,
            distinct,
            arguments,
        } => Expression::Function {
            name: name.clone(),
            distinct: *distinct,
            arguments: arguments.iter().map(&mut child).collect::<Result<_>>()?,
        },
        Expression::Unary { operation, operand } => Expression::Unary {
            operation: *operation,
            operand: Box::new(child(operand)?),
        },
        Expression::Binary {
            left,
            operation,
            right,
        } => Expression::Binary {
            left: Box::new(child(left)?),
            operation: *operation,
            right: Box::new(child(right)?),
        },
        Expression::IsNull {
            expression,
            negated,
        } => Expression::IsNull {
            expression: Box::new(child(expression)?),
            negated: *negated,
        },
        Expression::Index { expression, index } => Expression::Index {
            expression: Box::new(child(expression)?),
            index: Box::new(child(index)?),
        },
        Expression::Slice {
            expression,
            start,
            end,
        } => Expression::Slice {
            expression: Box::new(child(expression)?),
            start: start
                .as_deref()
                .map(|start| child(start).map(Box::new))
                .transpose()?,
            end: end
                .as_deref()
                .map(|end| child(end).map(Box::new))
                .transpose()?,
        },
        Expression::Case { .. }
        | Expression::ListComprehension { .. }
        | Expression::Reduce { .. }
        | Expression::ListPredicate { .. } => {
            return Err(Error::internal(
                "lexical correlated expression bypassed its stateful evaluator",
            ));
        }
    })
}

fn evaluate_correlated_case(
    operand: Option<&Expression>,
    alternatives: &[CaseAlternative],
    default: Option<&Expression>,
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    let operand = operand
        .map(|operand| {
            evaluate_correlated_binding_state(operand, row, state, context)
                .and_then(|value| binding_to_result(&value, &state.graph))
        })
        .transpose()?;
    for alternative in alternatives {
        let when = evaluate_correlated_binding_state(&alternative.when, row, state, context)?;
        let when = binding_to_result(&when, &state.graph)?;
        let selected = match &operand {
            Some(operand) => equal(operand, &when)? == Truth::True,
            None => truth(&when)? == Truth::True,
        };
        if selected {
            return evaluate_correlated_binding_state(&alternative.then, row, state, context);
        }
    }
    default.map_or(Ok(BindingValue::Null), |default| {
        evaluate_correlated_binding_state(default, row, state, context)
    })
}

fn evaluate_correlated_list_comprehension(
    variable: &str,
    list: &Expression,
    predicate: Option<&Expression>,
    projection: Option<&Expression>,
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    let list = evaluate_correlated_binding_state(list, row, state, context)?;
    let values = match normalize_untrusted_container(list) {
        BindingValue::List(values) => values,
        value if binding_is_null(&value) => return Ok(BindingValue::Null),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "list comprehension input must be a list",
            ));
        }
    };
    let mut output = Vec::with_capacity(values.len());
    for value in values {
        check_execution(context)?;
        let mut nested = row.clone();
        nested.insert(variable.to_owned(), value.clone());
        if let Some(predicate) = predicate {
            let predicate = evaluate_correlated_binding_state(predicate, &nested, state, context)?;
            if truth(&binding_to_result(&predicate, &state.graph)?)? != Truth::True {
                continue;
            }
        }
        output.push(match projection {
            Some(projection) => {
                evaluate_correlated_binding_state(projection, &nested, state, context)?
            }
            None => value,
        });
    }
    Ok(BindingValue::List(output.into()))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_correlated_reduce(
    accumulator: &str,
    initial: &Expression,
    variable: &str,
    list: &Expression,
    expression: &Expression,
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    let mut result = evaluate_correlated_binding_state(initial, row, state, context)?;
    let list = evaluate_correlated_binding_state(list, row, state, context)?;
    let values = match normalize_untrusted_container(list) {
        BindingValue::List(values) => values,
        value if binding_is_null(&value) => return Ok(BindingValue::Null),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "reduce input must be a list",
            ));
        }
    };
    for value in values {
        check_execution(context)?;
        let mut nested = row.clone();
        nested.insert(accumulator.to_owned(), result);
        nested.insert(variable.to_owned(), value);
        result = evaluate_correlated_binding_state(expression, &nested, state, context)?;
    }
    Ok(result)
}

fn evaluate_correlated_list_predicate(
    kind: ListPredicateKind,
    variable: &str,
    list: &Expression,
    predicate: &Expression,
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    let list = evaluate_correlated_binding_state(list, row, state, context)?;
    let values = match normalize_untrusted_container(list) {
        BindingValue::List(values) => values,
        value if binding_is_null(&value) => return Ok(BindingValue::Null),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "list predicate input must be a list",
            ));
        }
    };
    let mut true_count = 0_usize;
    let mut false_count = 0_usize;
    let mut unknown_count = 0_usize;
    for value in values {
        check_execution(context)?;
        let mut nested = row.clone();
        nested.insert(variable.to_owned(), value);
        let value = evaluate_correlated_binding_state(predicate, &nested, state, context)?;
        match truth(&binding_to_result(&value, &state.graph)?)? {
            Truth::True => true_count = true_count.saturating_add(1),
            Truth::False => false_count = false_count.saturating_add(1),
            Truth::Unknown => unknown_count = unknown_count.saturating_add(1),
        }
        match kind {
            ListPredicateKind::All if false_count > 0 => {
                return Ok(untrusted_result_binding(boolean(false)));
            }
            ListPredicateKind::Any if true_count > 0 => {
                return Ok(untrusted_result_binding(boolean(true)));
            }
            ListPredicateKind::None if true_count > 0 => {
                return Ok(untrusted_result_binding(boolean(false)));
            }
            ListPredicateKind::Single if true_count > 1 => {
                return Ok(untrusted_result_binding(boolean(false)));
            }
            _ => {}
        }
    }
    let result = match kind {
        ListPredicateKind::All => {
            if unknown_count > 0 {
                Truth::Unknown
            } else {
                Truth::True
            }
        }
        ListPredicateKind::Any => {
            if unknown_count > 0 {
                Truth::Unknown
            } else {
                Truth::False
            }
        }
        ListPredicateKind::None => {
            if unknown_count > 0 {
                Truth::Unknown
            } else {
                Truth::True
            }
        }
        ListPredicateKind::Single => match (true_count, unknown_count) {
            (1, 0) => Truth::True,
            (0 | 1, 1..) => Truth::Unknown,
            _ => Truth::False,
        },
    };
    Ok(untrusted_result_binding(result.into_value()))
}

fn evaluate_existential_subquery(
    row: &Row,
    subquery: &ExistentialSubquery,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || {
        evaluate_existential_subquery_inner(row, subquery, state, context)
    })
}

fn evaluate_existential_subquery_inner(
    row: &Row,
    subquery: &ExistentialSubquery,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    if context
        .backend
        .is_some_and(|backend| backend.kind() != crate::execution::BackendKind::Cpu)
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "existential subquery has no native GPU implementation",
        ));
    }
    check_execution(context)?;
    let prior_depth = state.existential_subquery_depth;
    state.existential_subquery_depth = prior_depth.saturating_add(1);
    let saved_columns = std::mem::take(&mut state.final_columns);
    let saved_scope = state.scope_columns.clone();
    let result = (|| {
        let key = (
            std::ptr::from_ref(subquery) as usize,
            state.existential_subquery_depth,
        );
        let planned = match state.existential_plans.get(&key) {
            Some(planned) => std::sync::Arc::clone(planned),
            None => {
                let planned = std::sync::Arc::new(plan_existential_subquery(
                    subquery,
                    state.existential_subquery_depth,
                )?);
                state
                    .existential_plans
                    .insert(key, std::sync::Arc::clone(&planned));
                planned
            }
        };
        state.scope_columns = saved_scope.clone();
        let mut rows =
            execute_existential_operator_branch(&planned.operators, row.clone(), state, context)?;
        for (all, branch) in &planned.unions {
            state.scope_columns = saved_scope.clone();
            let branch_rows =
                execute_existential_operator_branch(branch, row.clone(), state, context)?;
            rows.extend(branch_rows);
            if !all {
                deduplicate_rows(&mut rows, &state.graph)?;
            }
        }
        Ok(BindingValue::Value(ResultValue::Scalar(
            ScalarValue::Boolean(!rows.is_empty()),
        )))
    })();
    state.final_columns = saved_columns;
    state.scope_columns = saved_scope;
    state.existential_subquery_depth = prior_depth;
    result
}

fn execute_existential_operator_branch(
    operators: &[PhysicalOperator],
    mut correlated_row: Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    // A subquery owns its own MATCH clauses. Its first group may reuse compact group ID zero, so
    // never inherit the outer clause's relationship trail merely because the numeric IDs match.
    correlated_row.reset_match_group();
    let mut rows = vec![correlated_row];
    let mut operator_index = 0_usize;
    while operator_index < operators.len() {
        check_execution(context)?;
        let (next_rows, consumed) =
            apply_operator_sequence_step(operators, operator_index, rows, state, context, None)?;
        rows = next_rows;
        operator_index = operator_index.saturating_add(consumed);
        if consumed == 0 {
            return Err(Error::internal(
                "existential-subquery operator execution made no progress",
            ));
        }
        if rows.len() > context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "existential subquery row budget exceeded",
            ));
        }
    }
    check_execution(context)?;
    Ok(rows)
}

fn evaluate_pattern_comprehension(
    row: &Row,
    pattern: &Pattern,
    predicate: Option<&Expression>,
    projection: &Expression,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    if context
        .backend
        .is_some_and(|backend| backend.kind() != crate::execution::BackendKind::Cpu)
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pattern comprehension has no native GPU implementation",
        ));
    }
    let matches = match_pattern(
        vec![row.clone()],
        pattern,
        &super::ScanAccessPath::Unspecified,
        false,
        false,
        state,
        context,
    )?;
    let mut output = Vec::with_capacity(matches.len());
    for matched in matches {
        check_execution(context)?;
        if let Some(predicate) = predicate {
            let value = evaluate_correlated_binding_state(predicate, &matched, state, context)?;
            if truth(&binding_to_result(&value, &state.graph)?)? != Truth::True {
                continue;
            }
        }
        output.push(evaluate_correlated_binding_state(
            projection, &matched, state, context,
        )?);
    }
    Ok(BindingValue::List(output.into()))
}

/// Resolve every existential pattern leaf to a Boolean for one outer row, then hand the rebuilt
/// expression to the ordinary scalar evaluator. This preserves all existing three-valued Boolean,
/// CASE, list-predicate, and function behavior without treating the graph pattern as a scalar
/// function or leaking any bindings introduced while looking for a witness.
fn resolve_pattern_predicates(
    expression: &Expression,
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Expression> {
    if let Some(pattern) = expression.pattern_predicate_pattern() {
        return Ok(Expression::Literal(ScalarValue::Boolean(
            pattern_predicate_exists(row, &pattern, state, context)?,
        )));
    }
    let resolve = |expression: &Expression, state: &mut ExecutionState<'_>| {
        resolve_pattern_predicates(expression, row, state, context)
    };
    Ok(match expression {
        Expression::Literal(value) => Expression::Literal(value.clone()),
        Expression::Parameter(name) => Expression::Parameter(name.clone()),
        Expression::Variable(name) => Expression::Variable(name.clone()),
        Expression::Property(source, property) => {
            Expression::Property(Box::new(resolve(source, state)?), property.clone())
        }
        Expression::List(values) => Expression::List(
            values
                .iter()
                .map(|value| resolve(value, state))
                .collect::<Result<_>>()?,
        ),
        Expression::Map(values) => Expression::Map(
            values
                .iter()
                .map(|(name, value)| Ok((name.clone(), resolve(value, state)?)))
                .collect::<Result<_>>()?,
        ),
        Expression::MapProjection { source, items } => Expression::MapProjection {
            source: Box::new(resolve(source, state)?),
            items: items
                .iter()
                .map(|item| {
                    Ok(match item {
                        MapProjectionItem::AllProperties => MapProjectionItem::AllProperties,
                        MapProjectionItem::Property(name) => {
                            MapProjectionItem::Property(name.clone())
                        }
                        MapProjectionItem::Variable(name) => {
                            MapProjectionItem::Variable(name.clone())
                        }
                        MapProjectionItem::Entry(name, value) => {
                            MapProjectionItem::Entry(name.clone(), resolve(value, state)?)
                        }
                    })
                })
                .collect::<Result<_>>()?,
        },
        Expression::Case {
            operand,
            alternatives,
            default,
        } => Expression::Case {
            operand: operand
                .as_deref()
                .map(|operand| resolve(operand, state).map(Box::new))
                .transpose()?,
            alternatives: alternatives
                .iter()
                .map(|alternative| {
                    Ok(CaseAlternative {
                        when: resolve(&alternative.when, state)?,
                        then: resolve(&alternative.then, state)?,
                    })
                })
                .collect::<Result<_>>()?,
            default: default
                .as_deref()
                .map(|default| resolve(default, state).map(Box::new))
                .transpose()?,
        },
        Expression::ListComprehension {
            variable,
            list,
            predicate,
            projection,
        } => Expression::ListComprehension {
            variable: variable.clone(),
            list: Box::new(resolve(list, state)?),
            predicate: predicate
                .as_deref()
                .map(|predicate| resolve(predicate, state).map(Box::new))
                .transpose()?,
            projection: projection
                .as_deref()
                .map(|projection| resolve(projection, state).map(Box::new))
                .transpose()?,
        },
        Expression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => Expression::Reduce {
            accumulator: accumulator.clone(),
            initial: Box::new(resolve(initial, state)?),
            variable: variable.clone(),
            list: Box::new(resolve(list, state)?),
            expression: Box::new(resolve(expression, state)?),
        },
        Expression::ListPredicate {
            kind,
            variable,
            list,
            predicate,
        } => Expression::ListPredicate {
            kind: *kind,
            variable: variable.clone(),
            list: Box::new(resolve(list, state)?),
            predicate: Box::new(resolve(predicate, state)?),
        },
        Expression::Function {
            name,
            distinct,
            arguments,
        } => Expression::Function {
            name: name.clone(),
            distinct: *distinct,
            arguments: arguments
                .iter()
                .map(|argument| resolve(argument, state))
                .collect::<Result<_>>()?,
        },
        Expression::Unary { operation, operand } => Expression::Unary {
            operation: *operation,
            operand: Box::new(resolve(operand, state)?),
        },
        Expression::Binary {
            left,
            operation,
            right,
        } => Expression::Binary {
            left: Box::new(resolve(left, state)?),
            operation: *operation,
            right: Box::new(resolve(right, state)?),
        },
        Expression::IsNull {
            expression,
            negated,
        } => Expression::IsNull {
            expression: Box::new(resolve(expression, state)?),
            negated: *negated,
        },
        Expression::Index { expression, index } => Expression::Index {
            expression: Box::new(resolve(expression, state)?),
            index: Box::new(resolve(index, state)?),
        },
        Expression::Slice {
            expression,
            start,
            end,
        } => Expression::Slice {
            expression: Box::new(resolve(expression, state)?),
            start: start
                .as_deref()
                .map(|start| resolve(start, state).map(Box::new))
                .transpose()?,
            end: end
                .as_deref()
                .map(|end| resolve(end, state).map(Box::new))
                .transpose()?,
        },
        Expression::ExistentialSubquery(_) => expression.clone(),
        Expression::Star => Expression::Star,
    })
}

fn optional_match_where(
    input: Vec<Row>,
    patterns: &[(&Pattern, &super::ScanAccessPath)],
    predicates: &[&Expression],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let mut output = Vec::new();
    for input_row in input {
        check_execution(context)?;
        let mut matches = vec![input_row.clone()];
        for (pattern, access) in patterns {
            matches = match_pattern(matches, pattern, access, false, true, state, context)?;
            if matches.is_empty() {
                break;
            }
        }
        for predicate in predicates {
            if matches.is_empty() {
                break;
            }
            matches = filter_rows(matches, predicate, state, context)?;
        }
        if matches.is_empty() {
            let mut preserved = input_row;
            for (pattern, _) in patterns {
                bind_pattern_nulls(pattern, &mut preserved);
            }
            output.push(preserved);
        } else {
            output.extend(matches);
        }
    }
    Ok(output)
}

/// Executes a common pushed-down integer predicate against the resident property column. The
/// fallback remains authoritative for expressions, bindings, and property types that cannot be
/// represented by the exact device comparison contract.
fn device_filter_rows(
    rows: &[Row],
    expression: &Expression,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Option<Vec<Row>>> {
    let Some(backend) = current_backend(state, context) else {
        return Ok(None);
    };
    let Expression::Binary {
        left,
        operation,
        right,
    } = expression
    else {
        return Ok(None);
    };
    let direct = property_operand(left, right, *operation, context);
    let reverse = property_operand(right, left, reverse_comparison(*operation), context);
    let Some((variable, property_name, comparison, operand)) = direct.or(reverse) else {
        return Ok(None);
    };
    let Some(property) = state.graph.property(property_name) else {
        return Ok(None);
    };
    if !context.graph.node_property_is_integer(property) {
        return Ok(None);
    }
    if rows.iter().any(|row| {
        !matches!(
            row.get(variable),
            Some(BindingValue::Node(_) | BindingValue::Null) | None
        )
    }) {
        return Ok(None);
    }
    check_execution(context)?;
    let selected = backend
        .filter_node_i64(
            context.project_id,
            property,
            comparison,
            operand,
            &context.cancellation,
        )?
        .into_iter()
        .collect::<BTreeSet<_>>();
    let output = rows
        .iter()
        .filter(|row| {
            matches!(row.get(variable), Some(BindingValue::Node(dense)) if selected.contains(dense))
        })
        .cloned()
        .collect();
    Ok(Some(output))
}

fn property_operand<'a>(
    property: &'a Expression,
    operand: &Expression,
    operation: BinaryOperator,
    context: &ExecutionContext<'_>,
) -> Option<(&'a str, &'a str, CompareOp, i64)> {
    let Expression::Property(source, property_name) = property else {
        return None;
    };
    let Expression::Variable(variable) = source.as_ref() else {
        return None;
    };
    let operand = match operand {
        Expression::Literal(ScalarValue::Integer(value)) => *value,
        Expression::Parameter(name) => match context.parameters.get(name) {
            Some(ResultValue::Scalar(ScalarValue::Integer(value))) => *value,
            _ => return None,
        },
        _ => return None,
    };
    let comparison = match operation {
        BinaryOperator::Equal => CompareOp::Eq,
        BinaryOperator::NotEqual => CompareOp::NotEq,
        BinaryOperator::Less => CompareOp::Less,
        BinaryOperator::LessOrEqual => CompareOp::LessOrEqual,
        BinaryOperator::Greater => CompareOp::Greater,
        BinaryOperator::GreaterOrEqual => CompareOp::GreaterOrEqual,
        _ => return None,
    };
    Some((variable, property_name, comparison, operand))
}

const fn reverse_comparison(operation: BinaryOperator) -> BinaryOperator {
    match operation {
        BinaryOperator::Less => BinaryOperator::Greater,
        BinaryOperator::LessOrEqual => BinaryOperator::GreaterOrEqual,
        BinaryOperator::Greater => BinaryOperator::Less,
        BinaryOperator::GreaterOrEqual => BinaryOperator::LessOrEqual,
        operation => operation,
    }
}

fn match_pattern(
    input: Vec<Row>,
    pattern: &Pattern,
    access: &super::ScanAccessPath,
    optional: bool,
    share_match_relationships: bool,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    match_pattern_seed_filtered(
        input,
        pattern,
        access,
        optional,
        share_match_relationships,
        &[],
        state,
        context,
    )
}

/// Only total scalar equality is pushed before expansion. The original post-match filter remains.
/// Optional matches and expressions that could raise errors or depend on later bindings stay local.
fn safe_start_equality(
    expression: &Expression,
    start: Option<&str>,
    context: &ExecutionContext<'_>,
) -> bool {
    let Some(start) = start else { return false };
    let Expression::Binary {
        left,
        operation: BinaryOperator::Equal,
        right,
    } = expression
    else {
        return false;
    };
    let property = |expression: &Expression| matches!(expression,Expression::Property(source,_) if matches!(source.as_ref(),Expression::Variable(variable) if variable==start));
    let scalar = |expression: &Expression| match expression {
        Expression::Literal(_) => true,
        Expression::Parameter(name) => {
            matches!(context.parameters.get(name), Some(ResultValue::Scalar(_)))
        }
        _ => false,
    };
    (property(left) && scalar(right)) || (property(right) && scalar(left))
}

#[path = "shortest_paths.rs"]
mod shortest_paths;

thread_local! {
    /// Longest relationship count any trail of the current variable-length walk reached. Lets
    /// iterative deepening stop as soon as a level has no trail at all.
    static DEEPEST_TRAIL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether a scan can be answered by iterative deepening under a row demand: one
/// variable-length step whose every trail is kept (`ALL`), on the host path.
fn deepening_eligible(
    pattern: &Pattern,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> bool {
    matches!(pattern.steps.as_slice(), [step] if step.relationship.variable_length)
        && pattern.selector == PathSelector::All
        && current_backend(state, context).is_none()
}

/// Matches a single variable-length step when only the first `demand` rows are needed.
///
/// For one input row, enumeration sorts every matched trail by `path_order`, which orders by
/// length first. Enumerating trails one length at a time, sorting each level the same way, and
/// stopping once `demand` rows exist therefore yields exactly the first rows full enumeration
/// would, without walking the far larger set of longer trails. A level that no trail reached
/// ends the search.
fn match_pattern_deepening(
    input: Vec<Row>,
    pattern: &Pattern,
    access: &super::ScanAccessPath,
    demand: usize,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let [step] = pattern.steps.as_slice() else {
        return Err(Error::internal("iterative deepening needs one step"));
    };
    let minimum = step.relationship.min_hops.unwrap_or(1) as usize;
    let maximum = match step.relationship.max_hops {
        Some(maximum) => maximum as usize,
        None => match pattern.mode {
            PathMode::DifferentRelationships => state.graph.edge_count(),
            PathMode::Acyclic => state.graph.node_count().saturating_sub(1),
            PathMode::RepeatableElements => {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "unbounded paths require a non-repeatable match mode",
                ));
            }
        },
    };
    let mut output = Vec::new();
    if maximum < minimum {
        return Ok(output);
    }
    for row in input {
        if output.len() >= demand {
            break;
        }
        check_execution(context)?;
        let inherited_relationships = row.match_relationships.clone();
        let starts =
            start_candidates_filtered(&row, &pattern.start, access, true, &[], state, context)?;
        if starts.is_empty() {
            continue;
        }
        for length in minimum..=maximum {
            let mut level_pattern = pattern.clone();
            if let Some(level_step) = level_pattern.steps.first_mut() {
                let hops = u32::try_from(length).unwrap_or(u32::MAX);
                level_step.relationship.min_hops = Some(hops);
                level_step.relationship.max_hops = Some(hops);
            }
            DEEPEST_TRAIL.with(|deepest| deepest.set(0));
            let mut matches = Vec::new();
            for (start, candidate) in &starts {
                check_execution(context)?;
                let mut candidate = candidate.clone();
                let mut path_nodes = vec![*start];
                let mut path_relationships = Vec::new();
                let mut used_nodes = BTreeSet::from([*start]);
                let mut used_relationships = inherited_relationships.clone();
                match_steps(
                    *start,
                    0,
                    &level_pattern.steps,
                    &mut candidate,
                    &mut matches,
                    &mut path_nodes,
                    &mut path_relationships,
                    &mut used_nodes,
                    &mut used_relationships,
                    pattern.mode,
                    false,
                    state,
                    context,
                )?;
            }
            let reached = DEEPEST_TRAIL.with(std::cell::Cell::get);
            select_paths(&mut matches, PathSelector::All, &state.graph)?;
            for matched in matches {
                if output.len() >= demand {
                    break;
                }
                output.push(matched_row(matched, pattern, true));
            }
            if output.len() >= demand || reached < length {
                break;
            }
        }
    }
    Ok(output)
}

/// The output row for one matched path, as every pattern matcher produces it.
fn matched_row(matched: MatchedPath, pattern: &Pattern, share_match_relationships: bool) -> Row {
    let MatchedPath {
        mut row,
        nodes,
        relationships,
    } = matched;
    if share_match_relationships {
        row.match_relationships
            .extend(relationships.iter().copied());
    }
    if let Some(variable) = &pattern.variable {
        row.insert(
            variable.clone(),
            BindingValue::Path {
                nodes,
                relationships,
            },
        );
    }
    row
}

fn match_pattern_seed_filtered(
    input: Vec<Row>,
    pattern: &Pattern,
    access: &super::ScanAccessPath,
    optional: bool,
    share_match_relationships: bool,
    predicates: &[&Expression],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    if pattern.steps.is_empty() && pattern.selector == PathSelector::All && predicates.is_empty() {
        return match_node_rows(input, pattern, access, optional, state, context);
    }
    let mut output = Vec::new();
    for row in input {
        check_execution(context)?;
        let inherited_relationships = if share_match_relationships {
            row.match_relationships.clone()
        } else {
            BTreeSet::new()
        };
        let starts = start_candidates_filtered(
            &row,
            &pattern.start,
            access,
            true,
            predicates,
            state,
            context,
        )?;
        let mut matches = Vec::new();
        let breadth_first = shortest_paths::eligible(pattern, state, context);
        for (start, mut candidate) in starts {
            check_execution(context)?;
            let mut selected = true;
            for predicate in predicates {
                if !matches!(
                    truth(&evaluate_state(predicate, &candidate, state, context)?)?,
                    Truth::True
                ) {
                    selected = false;
                    break;
                }
            }
            if !selected {
                continue;
            }
            if breadth_first && shortest_paths::relationship_unbound(pattern, &candidate) {
                // Shortest-path selectors over one variable-length step: breadth-first search
                // yields exactly the paths `select_paths` keeps, without enumerating every trail.
                shortest_paths::match_start(
                    start,
                    pattern,
                    &candidate,
                    &inherited_relationships,
                    &mut matches,
                    state,
                    context,
                )?;
                continue;
            }
            let mut path_nodes = vec![start];
            let mut path_relationships = Vec::new();
            let mut used_nodes = BTreeSet::from([start]);
            let mut used_relationships = inherited_relationships.clone();
            match_steps(
                start,
                0,
                &pattern.steps,
                &mut candidate,
                &mut matches,
                &mut path_nodes,
                &mut path_relationships,
                &mut used_nodes,
                &mut used_relationships,
                pattern.mode,
                false,
                state,
                context,
            )?;
        }
        select_paths(&mut matches, pattern.selector, &state.graph)?;
        if matches.is_empty() && optional {
            let mut preserved = row;
            bind_pattern_nulls(pattern, &mut preserved);
            output.push(preserved);
        } else {
            for matched in matches {
                output.push(matched_row(matched, pattern, share_match_relationships));
            }
        }
    }
    Ok(output)
}

/// Keep indexed lookups fused; leave unindexed single-property lookups together for batch seeding.
fn pattern_has_online_scalar_index(
    pattern: &NodePattern,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> bool {
    context.scalar_indexes.is_some_and(|indexes| {
        indexes.definitions().any(|definition| {
            matches!(
                definition.kind,
                crate::graph::GraphIndexKind::Equality | crate::graph::GraphIndexKind::Range
            ) && pattern
                .labels
                .iter()
                .any(|label| state.graph.label(label) == Some(definition.label))
                && definition.properties.iter().all(|property| {
                    pattern
                        .properties
                        .iter()
                        .any(|(name, _)| state.graph.property(name) == Some(*property))
                })
                && indexes.statuses().any(|status| {
                    status.name == definition.name
                        && status.state == crate::graph::DerivedIndexState::Online
                })
        })
    })
}

/// A correlated string equality without an index scans once for the requested keys, rather than
/// rescanning every unrelated node for each input row. Only requested keys and matching ordinals
/// are scratch; source text and graph records stay canonical. The ordinary matcher rechecks rows.
fn batch_string_node_seeds(
    input: &[Row],
    pattern: &NodePattern,
    access: &super::ScanAccessPath,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Option<Vec<Vec<u32>>>> {
    if input.len() < 2
        || pattern.properties.len() != 1
        || state.initial_scan_cap.is_some()
        || current_backend(state, context).is_some()
        || pattern
            .variable
            .as_ref()
            .is_some_and(|name| input.iter().any(|row| row.contains_key(name)))
    {
        return Ok(None);
    }
    let (name, expression) = &pattern.properties[0];
    let total = match expression {
        Expression::Literal(ScalarValue::String(_)) | Expression::Parameter(_) => true,
        Expression::Property(owner, _) => match owner.as_ref() {
            Expression::Variable(name) => input
                .iter()
                .all(|row| matches!(row.get(name), Some(BindingValue::Map(_)))),
            _ => false,
        },
        _ => false,
    };
    if !total {
        return Ok(None);
    }
    let Some(labels) = pattern
        .labels
        .iter()
        .map(|name| state.graph.label(name))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let Some(property) = state.graph.property(name) else {
        return Ok(None);
    };
    if host_index_candidates(&input[0], pattern, &labels, access, state, context)?.is_some() {
        return Ok(None);
    }
    let mut keys = Vec::with_capacity(input.len());
    let mut wanted = BTreeMap::<Arc<str>, Vec<u32>>::new();
    for row in input {
        check_execution(context)?;
        let Ok(ResultValue::Scalar(ScalarValue::String(value))) =
            evaluate_state(expression, row, state, context)
        else {
            return Ok(None);
        };
        wanted.entry(Arc::clone(&value)).or_default();
        keys.push(value);
    }
    for dense in state
        .graph
        .scan_node_denses(labels.first().copied(), state.read_layers)
    {
        check_execution(context)?;
        let Some(node) = state.graph.node_dense(dense) else {
            continue;
        };
        if !labels.iter().all(|label| node.labels().contains(label)) {
            continue;
        }
        if let Some(ScalarValue::String(value)) = node.property(property)
            && let Some(rows) = wanted.get_mut(&value)
        {
            rows.push(dense);
        }
    }
    Ok(Some(
        keys.into_iter()
            .map(|key| wanted.get(&key).cloned().unwrap_or_default())
            .collect(),
    ))
}

/// A node-only MATCH adds an ordinal to the existing row. Clone only when the match actually
/// fans out; a single indexed endpoint must not recursively copy an UNWIND payload or build paths.
fn match_node_rows(
    input: Vec<Row>,
    pattern: &Pattern,
    access: &super::ScanAccessPath,
    optional: bool,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let mut seeds = batch_string_node_seeds(&input, &pattern.start, access, state, context)?
        .map(Vec::into_iter);
    let mut output = Vec::new();
    for mut row in input {
        check_execution(context)?;
        let mut selected = Vec::new();
        let candidates = if let Some(seeds) = &mut seeds {
            seeds
                .next()
                .ok_or_else(|| Error::internal("correlated scan omitted an input row"))?
        } else {
            node_start_denses(&row, &pattern.start, access, &[], state, context)?
        };
        for dense in candidates {
            check_execution(context)?;
            if !node_matches(dense, &pattern.start, &row, state, context)? {
                continue;
            }
            if selected.len() >= context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "path match exceeded the result row budget",
                ));
            }
            if let Some(node) = state.graph.node_dense(dense)
                && let Some(base) = context.graph.node(node.id())
            {
                state
                    .dependencies
                    .entities
                    .insert(EntityDependency::Node(node.id()), base.revision());
            }
            selected.push(dense);
        }
        if selected.is_empty() {
            if optional {
                bind_pattern_nulls(pattern, &mut row);
                output.push(row);
            }
            continue;
        }
        let last = selected
            .pop()
            .ok_or_else(|| Error::internal("selected endpoint disappeared"))?;
        for dense in selected.into_iter().chain(std::iter::once(last)) {
            let mut next = if dense == last {
                std::mem::take(&mut row)
            } else {
                row.clone()
            };
            if let Some(variable) = &pattern.start.variable {
                next.insert(variable.clone(), BindingValue::Node(dense));
            }
            if let Some(variable) = &pattern.variable {
                next.insert(
                    variable.clone(),
                    BindingValue::Path {
                        nodes: vec![dense],
                        relationships: Vec::new(),
                    },
                );
            }
            output.push(next);
        }
    }
    Ok(output)
}

/// Evaluates one existential graph pattern against an already-bound outer row. Matching stops at
/// the first witness: an existential predicate never multiplies its input row and must not consume
/// the ordinary result-row budget merely because many paths prove the same Boolean value.
fn pattern_predicate_exists(
    row: &Row,
    pattern: &Pattern,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<bool> {
    let starts = start_candidates(
        row,
        &pattern.start,
        &super::ScanAccessPath::Unspecified,
        true,
        state,
        context,
    )?;
    for (start, mut candidate) in starts {
        check_execution(context)?;
        let mut matches = Vec::with_capacity(1);
        let mut path_nodes = vec![start];
        let mut path_relationships = Vec::new();
        let mut used_nodes = BTreeSet::from([start]);
        let mut used_relationships = BTreeSet::new();
        match_steps(
            start,
            0,
            &pattern.steps,
            &mut candidate,
            &mut matches,
            &mut path_nodes,
            &mut path_relationships,
            &mut used_nodes,
            &mut used_relationships,
            pattern.mode,
            true,
            state,
            context,
        )?;
        if !matches.is_empty() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn cyclic_multiway_join(
    input: Vec<Row>,
    patterns: &[(Pattern, super::ScanAccessPath)],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let mut output = Vec::new();
    for row in input {
        bind_multiway_nodes(patterns, row, state, context, &mut output)?;
        if output.len() > context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "cyclic multiway join exceeded the result row budget",
            ));
        }
    }
    Ok(output)
}

fn bind_multiway_nodes(
    patterns: &[(Pattern, super::ScanAccessPath)],
    row: Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    output: &mut Vec<Row>,
) -> Result<()> {
    check_execution(context)?;
    let mut unbound = BTreeSet::new();
    for (pattern, _) in patterns {
        for variable in pattern
            .start
            .variable
            .iter()
            .chain(pattern.steps[0].node.variable.iter())
        {
            if row.get(variable).is_none() {
                unbound.insert(variable.clone());
            }
        }
    }
    if unbound.is_empty() {
        let mut rows = vec![row];
        for (pattern, access) in patterns {
            rows = match_pattern(rows, pattern, access, false, true, state, context)?;
            if rows.is_empty() {
                break;
            }
        }
        output.extend(rows);
        return Ok(());
    }

    let mut best = None::<(usize, String, Vec<u32>)>;
    for variable in unbound {
        let candidates = multiway_node_candidates(&variable, patterns, &row, state, context)?;
        let candidate = (candidates.len(), variable, candidates);
        if best
            .as_ref()
            .is_none_or(|current| (&candidate.0, &candidate.1) < (&current.0, &current.1))
        {
            best = Some(candidate);
        }
    }
    let Some((_, variable, candidates)) = best else {
        return Ok(());
    };
    for dense in candidates {
        check_execution(context)?;
        let mut next = row.clone();
        next.insert(variable.clone(), BindingValue::Node(dense));
        bind_multiway_nodes(patterns, next, state, context, output)?;
        if output.len() > context.max_result_rows {
            break;
        }
    }
    Ok(())
}

fn multiway_node_candidates(
    variable: &str,
    patterns: &[(Pattern, super::ScanAccessPath)],
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<u32>> {
    let mut sets = Vec::new();
    for (pattern, access) in patterns {
        let step = &pattern.steps[0];
        if pattern.start.variable.as_deref() == Some(variable) {
            sets.push(
                start_candidates(row, &pattern.start, access, false, state, context)?
                    .into_iter()
                    .map(|(dense, _)| dense)
                    .collect(),
            );
            if let Some(neighbor) = bound_node(row, step.node.variable.as_deref())? {
                sets.push(adjacency_candidates(
                    neighbor, step, true, row, state, context,
                )?);
            }
        }
        if step.node.variable.as_deref() == Some(variable) {
            sets.push(
                start_candidates(
                    row,
                    &step.node,
                    &super::ScanAccessPath::Unspecified,
                    false,
                    state,
                    context,
                )?
                .into_iter()
                .map(|(dense, _)| dense)
                .collect(),
            );
            if let Some(neighbor) = bound_node(row, pattern.start.variable.as_deref())? {
                sets.push(adjacency_candidates(
                    neighbor, step, false, row, state, context,
                )?);
            }
        }
    }
    if sets.is_empty() {
        return Ok(Vec::new());
    }
    for set in &mut sets {
        set.sort_unstable();
        set.dedup();
    }
    if sets.len() == 1 {
        return Ok(sets.pop().unwrap_or_default());
    }
    if let Some(backend) = current_backend(state, context) {
        return backend.intersect_sorted_node_sets(
            &ResidentMultiwayIntersectionRequest {
                project: context.project_id,
                sorted_sets: sets,
                max_output_rows: context.max_result_rows,
            },
            &context.cancellation,
        );
    }
    Ok(intersect_sorted_node_sets(sets))
}

fn bound_node(row: &Row, variable: Option<&str>) -> Result<Option<u32>> {
    let Some(variable) = variable else {
        return Ok(None);
    };
    match row.get(variable) {
        Some(BindingValue::Node(dense)) => Ok(Some(*dense)),
        Some(binding) if binding_is_null(binding) => Ok(None),
        None => Ok(None),
        Some(_) => Err(Error::new(
            ErrorCode::QueryType,
            "cyclic join node variable has a non-node value",
        )),
    }
}

fn adjacency_candidates(
    bound: u32,
    step: &PatternStep,
    reverse: bool,
    row: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<u32>> {
    let mut step = step.clone();
    if reverse {
        step.relationship.direction = match step.relationship.direction {
            Direction::Outgoing => Direction::Incoming,
            Direction::Incoming => Direction::Outgoing,
            Direction::Undirected => Direction::Undirected,
        };
    }
    let types = step
        .relationship
        .types
        .iter()
        .filter_map(|name| state.graph.relationship_type(name))
        .collect::<Vec<_>>();
    if !step.relationship.types.is_empty() && types.is_empty() {
        return Ok(Vec::new());
    }
    let mut candidates = Vec::new();
    for (edge, node) in expand_relationship(bound, &step, state, context)? {
        let Some(edge_view) = state.graph.edge_dense(edge) else {
            continue;
        };
        if (!types.is_empty() && !types.contains(&edge_view.relationship_type()))
            || !relationship_properties_match(edge, &step, row, state, context)?
        {
            continue;
        }
        candidates.push(node);
    }
    Ok(candidates)
}

fn intersect_sorted_node_sets(mut sets: Vec<Vec<u32>>) -> Vec<u32> {
    sets.sort_by_key(Vec::len);
    let mut sets = sets.into_iter();
    let mut intersection = sets.next().unwrap_or_default();
    for candidate in sets {
        let mut next = Vec::with_capacity(intersection.len().min(candidate.len()));
        let (mut left, mut right) = (0, 0);
        while left < intersection.len() && right < candidate.len() {
            match intersection[left].cmp(&candidate[right]) {
                Ordering::Less => left += 1,
                Ordering::Greater => right += 1,
                Ordering::Equal => {
                    next.push(intersection[left]);
                    left += 1;
                    right += 1;
                }
            }
        }
        intersection = next;
        if intersection.is_empty() {
            break;
        }
    }
    intersection
}

#[derive(Clone)]
struct MatchedPath {
    row: Row,
    nodes: Vec<u32>,
    relationships: Vec<u32>,
}

fn start_candidates(
    row: &Row,
    pattern: &NodePattern,
    access: &super::ScanAccessPath,
    record_dependencies: bool,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<(u32, Row)>> {
    start_candidates_filtered(
        row,
        pattern,
        access,
        record_dependencies,
        &[],
        state,
        context,
    )
}

/// A typed absence cannot rule out a value promoted after integer-only eligibility was captured.
fn canonical_seed_integer_may_match(value: Option<i64>, operand: i64) -> bool {
    value.is_none_or(|value| value == operand)
}

/// Filters total integer start predicates before generic row binding and dependency recording.
/// Existing columns remain canonical; selected ordinals are only query-local candidate scratch.
/// The original predicate and all pattern/trail guards still execute after this selection.
fn canonical_integer_seed_readers<'g>(
    pattern: &NodePattern,
    predicates: &[&Expression],
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'g>,
) -> Option<Vec<(crate::graph::NodePropertyReader<'g>, i64)>> {
    if predicates.is_empty()
        || !pattern.properties.is_empty()
        || pattern.property_predicate_present
        || context.resolved_query_at_time_nanos.is_some()
        || context
            .temporal
            .is_some_and(|temporal| !temporal.is_empty())
        || context.capabilities.require_native_execution
        || current_backend(state, context).is_some()
        || state.graph.has_overlay_node_modifications()
        || !state.mutations.is_empty()
        || !state.temporal_mutations.is_empty()
        || !context.prior_graph_mutations.is_empty()
        || !context.prior_temporal_mutations.is_empty()
        || state.initial_scan_cap.is_some()
    {
        return None;
    }
    let variable = pattern.variable.as_deref()?;
    let property_name = |expression: &Expression| match expression {
        Expression::Property(owner, property) if matches!(owner.as_ref(), Expression::Variable(name) if name == variable) => {
            Some(property.clone())
        }
        _ => None,
    };
    let integer = |expression: &Expression| match expression {
        Expression::Literal(ScalarValue::Integer(value)) => Some(*value),
        Expression::Parameter(name) => match context.parameters.get(name) {
            Some(ResultValue::Scalar(ScalarValue::Integer(value))) => Some(*value),
            _ => None,
        },
        _ => None,
    };
    let mut filters = Vec::with_capacity(predicates.len());
    for predicate in predicates {
        let Expression::Binary {
            left,
            operation: BinaryOperator::Equal,
            right,
        } = predicate
        else {
            return None;
        };
        let selected = property_name(left)
            .zip(integer(right))
            .or_else(|| property_name(right).zip(integer(left)));
        let (name, operand) = selected?;
        let property = context.graph.catalog().property(&name)?;
        if !context.graph.node_property_is_integer(property) {
            return None;
        }
        let reader = context.graph.node_property_reader(property)?;
        filters.push((reader, operand));
    }
    Some(filters)
}

fn canonical_integer_seed_candidates(
    pattern: &NodePattern,
    predicates: &[&Expression],
    labels: &[LabelId],
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Option<Vec<u32>>> {
    let Some(filters) = canonical_integer_seed_readers(pattern, predicates, state, context) else {
        return Ok(None);
    };
    let (first_reader, first_operand) = &filters[0];
    let scan = |start, end| {
        let mut selected = Vec::new();
        first_reader.visit_integer_candidates_range(
            start,
            end,
            *first_operand,
            || check_execution(context),
            |dense| {
                let Some(node) = context.graph.node_dense(dense) else {
                    return Ok(());
                };
                if state.read_layers.contains_layer(node.layer())
                    && node.has_labels(labels)
                    && filters.iter().all(|(reader, operand)| {
                        // A type may change after capture. Missing typed values still reach
                        // the original predicate, which can accept an equal FLOAT.
                        canonical_seed_integer_may_match(reader.get_integer(node), *operand)
                    })
                {
                    selected.push(dense);
                }
                Ok(())
            },
        )?;
        Ok::<_, Error>(selected)
    };
    let slots = context.graph.node_slot_count();
    let permit = (slots >= 32768)
        .then(integer_scan_pool)
        .flatten()
        .and_then(IntegerScanPool::try_claim);
    let selected = if let Some(permit) = permit {
        let tasks = permit
            .0
            .workers
            .current_num_threads()
            .min(slots.div_ceil(4096));
        let width = slots.div_ceil(tasks).div_ceil(256) * 256;
        let parts = permit.0.workers.install(|| {
            (0..tasks)
                .into_par_iter()
                .with_max_len(1)
                .map(|task| scan(task * width, ((task + 1) * width).min(slots)))
                .collect::<Result<Vec<_>>>()
        })?;
        parts.into_iter().flatten().collect()
    } else {
        scan(0, slots)?
    };
    check_execution(context)?;
    Ok(Some(selected))
}

fn node_start_denses(
    row: &Row,
    pattern: &NodePattern,
    access: &super::ScanAccessPath,
    predicates: &[&Expression],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<u32>> {
    if let Some(variable) = &pattern.variable {
        if let Some(value) = row.get(variable) {
            return match value {
                BindingValue::Node(dense) => Ok(vec![*dense]),
                binding if binding_is_null(binding) => Ok(Vec::new()),
                _ => Err(Error::new(
                    ErrorCode::QueryType,
                    "node pattern variable has a non-node value",
                )),
            };
        }
    }
    let labels: Option<Vec<LabelId>> = pattern
        .labels
        .iter()
        .map(|name| state.graph.label(name))
        .collect();
    let Some(labels) = labels else {
        return Ok(Vec::new());
    };
    let first_label = match access {
        super::ScanAccessPath::Label { label } => state.graph.label(label),
        _ => labels.first().copied(),
    };
    let backend = current_backend(state, context);
    let stable_id = match access {
        super::ScanAccessPath::StableId { value, .. } => {
            match evaluate_state(value, row, state, context) {
                Ok(ResultValue::Scalar(ScalarValue::Integer(value))) => Some(
                    u64::try_from(value)
                        .ok()
                        .and_then(|value| state.graph.node(NodeId(value)))
                        .map(|node| vec![node.dense()])
                        .unwrap_or_default(),
                ),
                Ok(ResultValue::Scalar(ScalarValue::Null)) => Some(Vec::new()),
                // Preserve error timing: an empty later match never evaluates its WHERE.
                // Unsupported values and expression errors continue through the original filter.
                _ => None,
            }
        }
        _ => None,
    };
    let indexed = if stable_id.is_some() {
        stable_id
    } else {
        host_index_candidates(row, pattern, &labels, access, state, context)?
    };
    let used_scalar_index = indexed.is_some();
    let mut candidates: Vec<_> = match indexed {
        Some(candidates) => candidates,
        None => {
            if let Some(selected) =
                canonical_integer_seed_candidates(pattern, predicates, &labels, state, context)?
            {
                selected
            } else if let Some(cap) = state.initial_scan_cap {
                // Bare direct scan: consume every match or stop at the proven pagination bound,
                // even when a resident backend is present. Both forms avoid resident preparation.
                state
                    .graph
                    .scan_node_denses_bounded(&labels, state.read_layers, cap)
            } else if let Some(backend) = backend {
                backend.scan_nodes(
                    context.project_id,
                    first_label,
                    state.read_layers,
                    &context.cancellation,
                )?
            } else {
                state.graph.scan_node_denses(first_label, state.read_layers)
            }
        }
    };
    if !used_scalar_index && let Some(backend) = backend {
        let resident_predicate = match access {
            super::ScanAccessPath::ResidentProperty {
                property,
                operation,
                value,
                ..
            } => state.graph.property(property).and_then(|property| {
                let ResultValue::Scalar(ScalarValue::Integer(operand)) =
                    evaluate_state(value, row, state, context).ok()?
                else {
                    return None;
                };
                Some((property, binary_compare_op(*operation)?, operand))
            }),
            _ => None,
        };
        let property_predicate = resident_predicate.or_else(|| {
            pattern.properties.iter().find_map(|(name, expression)| {
                let property = state.graph.property(name)?;
                let ResultValue::Scalar(ScalarValue::Integer(operand)) =
                    evaluate_state(expression, row, state, context).ok()?
                else {
                    return None;
                };
                Some((property, CompareOp::Eq, operand))
            })
        });
        if let Some((property, operation, operand)) = property_predicate {
            let selected = backend.filter_node_i64(
                context.project_id,
                property,
                operation,
                operand,
                &context.cancellation,
            )?;
            let selected = selected.into_iter().collect::<BTreeSet<_>>();
            candidates.retain(|row| selected.contains(row));
        }
    }
    Ok(candidates)
}

fn start_candidates_filtered(
    row: &Row,
    pattern: &NodePattern,
    access: &super::ScanAccessPath,
    record_dependencies: bool,
    predicates: &[&Expression],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<(u32, Row)>> {
    let candidates = node_start_denses(row, pattern, access, predicates, state, context)?;
    let mut result = Vec::new();
    for dense in candidates {
        check_execution(context)?;
        if node_matches(dense, pattern, row, state, context)? {
            let node = state
                .graph
                .node_dense(dense)
                .ok_or_else(|| Error::internal("scan returned deleted node"))?;
            if record_dependencies && let Some(base) = context.graph.node(node.id()) {
                state
                    .dependencies
                    .entities
                    .insert(EntityDependency::Node(node.id()), base.revision());
            }
            let mut next = row.clone();
            if let Some(variable) = &pattern.variable {
                next.insert(variable.clone(), BindingValue::Node(dense));
            }
            let mut selected = true;
            for predicate in predicates {
                if !matches!(
                    truth(&evaluate_state(predicate, &next, state, context)?)?,
                    Truth::True
                ) {
                    selected = false;
                    break;
                }
            }
            if selected {
                result.push((dense, next));
            }
        }
    }
    Ok(result)
}

fn host_index_candidates(
    row: &Row,
    pattern: &NodePattern,
    labels: &[LabelId],
    access: &super::ScanAccessPath,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Option<Vec<u32>>> {
    // transaction_graph_view applies prior-statement mutations before execution. Its modified-node
    // ordinals are unioned below along with same-statement changes, and node_matches rechecks every
    // candidate. Earlier edge or temporal writes therefore do not invalidate scalar node indexes.
    let Some(indexes) = context.scalar_indexes else {
        return Ok(None);
    };
    let mut values = BTreeMap::new();
    for (name, expression) in &pattern.properties {
        let Some(property) = state.graph.property(name) else {
            return Ok(Some(Vec::new()));
        };
        let ResultValue::Scalar(value) = evaluate_state(expression, row, state, context)? else {
            return Ok(None);
        };
        values.insert(property, value);
    }
    if let super::ScanAccessPath::EqualityIndex {
        values: indexed_values,
        ..
    } = access
    {
        for (name, expression) in indexed_values {
            let Some(property) = state.graph.property(name) else {
                return Ok(Some(Vec::new()));
            };
            let ResultValue::Scalar(value) = evaluate_state(expression, row, state, context)?
            else {
                return Ok(None);
            };
            values.insert(property, value);
        }
    }
    if values.is_empty() {
        return Ok(None);
    }
    let base_candidates = if let super::ScanAccessPath::EqualityIndex { name, label, .. } = access
        && let Some(label) = state.graph.label(label)
        && let Some(candidate) = indexes.equality_candidates_named(name, label, &values)?
    {
        Some(candidate)
    } else {
        let mut best = None::<Vec<u32>>;
        for label in labels {
            if let Some(candidate) = indexes.equality_candidates(*label, &values)?
                && best
                    .as_ref()
                    .is_none_or(|current| candidate.len() < current.len())
            {
                best = Some(candidate);
            }
        }
        best
    };
    let Some(mut candidates) = base_candidates else {
        return Ok(None);
    };
    // Committed indexes omit statement-local changes. Select matching touched IDs through a
    // lazily maintained equality posting rather than rescan every earlier MERGE row. The caller
    // still checks every label/property/layer and filters deleted or stale committed candidates.
    if state.graph.has_overlay_node_modifications() {
        let existing: BTreeSet<u32> = candidates.iter().copied().collect();
        let (property, value) = values
            .first_key_value()
            .ok_or_else(|| Error::internal("indexed lookup has no equality values"))?;
        let changed = state
            .graph
            .overlay_equality_candidates(*property, value)?
            .unwrap_or_else(|| state.graph.overlay_modified_node_denses().collect());
        for dense in changed {
            if !existing.contains(&dense) {
                candidates.push(dense);
            }
        }
    }
    Ok(Some(candidates))
}

const fn binary_compare_op(operation: BinaryOperator) -> Option<CompareOp> {
    match operation {
        BinaryOperator::Equal => Some(CompareOp::Eq),
        BinaryOperator::NotEqual => Some(CompareOp::NotEq),
        BinaryOperator::Less => Some(CompareOp::Less),
        BinaryOperator::LessOrEqual => Some(CompareOp::LessOrEqual),
        BinaryOperator::Greater => Some(CompareOp::Greater),
        BinaryOperator::GreaterOrEqual => Some(CompareOp::GreaterOrEqual),
        _ => None,
    }
}

fn node_matches(
    dense: u32,
    pattern: &NodePattern,
    row: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<bool> {
    let Some(node) = state.graph.node_dense(dense) else {
        return Ok(false);
    };
    if !state.read_layers.contains_layer(node.layer()) {
        return Ok(false);
    }
    for label in &pattern.labels {
        let Some(label) = state.graph.label(label) else {
            return Ok(false);
        };
        if !node.labels().contains(&label) {
            return Ok(false);
        }
    }
    for (name, expression) in &pattern.properties {
        let Some(property) = state.graph.property(name) else {
            return Ok(false);
        };
        let expected = evaluate_state(expression, row, state, context)?;
        let actual =
            ResultValue::from_property(node.property(property).unwrap_or(ScalarValue::Null))?;
        if equal(&actual, &expected)? != Truth::True {
            return Ok(false);
        }
    }
    Ok(true)
}

fn match_steps(
    current: u32,
    index: usize,
    steps: &[PatternStep],
    row: &mut Row,
    output: &mut Vec<MatchedPath>,
    path_nodes: &mut Vec<u32>,
    path_relationships: &mut Vec<u32>,
    used_nodes: &mut BTreeSet<u32>,
    used_relationships: &mut BTreeSet<u32>,
    mode: PathMode,
    stop_after_first: bool,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    check_execution(context)?;
    if stop_after_first && !output.is_empty() {
        return Ok(());
    }
    let Some(step) = steps.get(index) else {
        if output.len() >= context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "path match exceeded the result row budget",
            ));
        }
        output.push(MatchedPath {
            row: row.clone(),
            nodes: path_nodes.clone(),
            relationships: path_relationships.clone(),
        });
        return Ok(());
    };
    let (minimum, maximum) = if step.relationship.variable_length {
        let minimum = step.relationship.min_hops.unwrap_or(1) as usize;
        let maximum = match step.relationship.max_hops {
            Some(maximum) => maximum as usize,
            None => match mode {
                PathMode::DifferentRelationships => state.graph.edge_count(),
                PathMode::Acyclic => state.graph.node_count().saturating_sub(1),
                PathMode::RepeatableElements => {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "unbounded paths require a non-repeatable match mode",
                    ));
                }
            },
        };
        (minimum, maximum)
    } else {
        (1, 1)
    };
    if maximum < minimum {
        // openCypher defines a reversed hop interval as an empty expansion, not an invalid query.
        return Ok(());
    }
    let types = step
        .relationship
        .types
        .iter()
        .filter_map(|name| state.graph.relationship_type(name))
        .collect::<Vec<_>>();
    if !step.relationship.types.is_empty() && types.is_empty() {
        return Ok(());
    }
    let mut step_relationships = Vec::with_capacity(maximum.min(64));
    walk_relationship(
        current,
        0,
        minimum,
        maximum,
        index,
        step,
        &types,
        steps,
        row,
        output,
        path_nodes,
        path_relationships,
        &mut step_relationships,
        used_nodes,
        used_relationships,
        mode,
        stop_after_first,
        state,
        context,
    )
}

#[allow(clippy::too_many_arguments)]
fn walk_relationship(
    current: u32,
    hops: usize,
    minimum: usize,
    maximum: usize,
    step_index: usize,
    step: &PatternStep,
    types: &[RelationshipTypeId],
    steps: &[PatternStep],
    row: &Row,
    output: &mut Vec<MatchedPath>,
    path_nodes: &mut Vec<u32>,
    path_relationships: &mut Vec<u32>,
    step_relationships: &mut Vec<u32>,
    used_nodes: &mut BTreeSet<u32>,
    used_relationships: &mut BTreeSet<u32>,
    mode: PathMode,
    stop_after_first: bool,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    check_execution(context)?;
    DEEPEST_TRAIL.with(|deepest| deepest.set(deepest.get().max(hops)));
    if stop_after_first && !output.is_empty() {
        return Ok(());
    }
    if hops >= minimum {
        let mut candidate = row.clone();
        let mut candidate_compatible = true;
        if let Some(variable) = &step.relationship.variable {
            let binding = if step.relationship.variable_length {
                BindingValue::List(
                    step_relationships
                        .iter()
                        .copied()
                        .map(BindingValue::Relationship)
                        .collect(),
                )
            } else {
                let Some(dense) = step_relationships.first().copied() else {
                    return Err(Error::internal("fixed relationship path has no edge"));
                };
                BindingValue::Relationship(dense)
            };
            if !binding_compatible(candidate.get(variable), binding.clone()) {
                candidate_compatible = false;
            } else {
                candidate.insert(variable.clone(), binding);
            }
        }
        if let Some(variable) = &step.node.variable {
            let binding = BindingValue::Node(current);
            if !binding_compatible(candidate.get(variable), binding.clone()) {
                candidate_compatible = false;
            } else {
                candidate.insert(variable.clone(), binding);
            }
        }
        if candidate_compatible && node_matches(current, &step.node, &candidate, state, context)? {
            if let Some(node) = state.graph.node_dense(current)
                && let Some(base) = context.graph.node(node.id())
            {
                state
                    .dependencies
                    .entities
                    .insert(EntityDependency::Node(node.id()), base.revision());
            }
            match_steps(
                current,
                step_index.saturating_add(1),
                steps,
                &mut candidate,
                output,
                path_nodes,
                path_relationships,
                used_nodes,
                used_relationships,
                mode,
                stop_after_first,
                state,
                context,
            )?;
            if stop_after_first && !output.is_empty() {
                return Ok(());
            }
        }
    }
    if hops == maximum {
        return Ok(());
    }
    let expanded = expand_relationship(current, step, state, context)?;
    for (edge_dense, node_dense) in expanded {
        check_execution(context)?;
        let (edge_type, edge_id, node_id) = {
            let (Some(edge), Some(node)) = (
                state.graph.edge_dense(edge_dense),
                state.graph.node_dense(node_dense),
            ) else {
                continue;
            };
            (edge.relationship_type(), edge.id(), node.id())
        };
        if !types.is_empty() && !types.contains(&edge_type) {
            continue;
        }
        if mode == PathMode::DifferentRelationships && used_relationships.contains(&edge_dense) {
            continue;
        }
        if mode == PathMode::Acyclic && used_nodes.contains(&node_dense) {
            continue;
        }
        if !relationship_properties_match(edge_dense, step, row, state, context)? {
            continue;
        }
        let inserted_edge = used_relationships.insert(edge_dense);
        let inserted_node = used_nodes.insert(node_dense);
        path_relationships.push(edge_dense);
        path_nodes.push(node_dense);
        step_relationships.push(edge_dense);
        if let Some(base) = context.graph.node(node_id) {
            state
                .dependencies
                .entities
                .insert(EntityDependency::Node(node_id), base.revision());
        }
        if let Some(base) = context.graph.edge(edge_id) {
            state
                .dependencies
                .entities
                .insert(EntityDependency::Relationship(edge_id), base.revision());
        }
        // One frame per hop: an unbounded pattern over a long chain recurses as deep as the
        // graph. Growing the stack on the heap keeps the visit order (and so the results) while
        // a deep traversal can no longer overflow the thread stack and abort the process.
        stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || {
            walk_relationship(
                node_dense,
                hops.saturating_add(1),
                minimum,
                maximum,
                step_index,
                step,
                types,
                steps,
                row,
                output,
                path_nodes,
                path_relationships,
                step_relationships,
                used_nodes,
                used_relationships,
                mode,
                stop_after_first,
                state,
                context,
            )
        })?;
        step_relationships.pop();
        path_nodes.pop();
        path_relationships.pop();
        if inserted_node {
            used_nodes.remove(&node_dense);
        }
        if inserted_edge {
            used_relationships.remove(&edge_dense);
        }
        if stop_after_first && !output.is_empty() {
            return Ok(());
        }
    }
    Ok(())
}

fn expand_relationship(
    current: u32,
    step: &PatternStep,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<(u32, u32)>> {
    let current_node = state
        .graph
        .node_dense(current)
        .ok_or_else(|| Error::internal("pattern node disappeared"))?;
    let mut expanded: Vec<(u32, u32)> = Vec::new();
    if matches!(
        step.relationship.direction,
        Direction::Outgoing | Direction::Undirected
    ) {
        if let Some(backend) = current_backend(state, context) {
            expanded.extend(
                backend
                    .expand_project_out(context.project_id, &[current], &context.cancellation)?
                    .into_iter()
                    .filter_map(|(_, target, edge)| {
                        let edge_view = state.graph.edge_dense(edge)?;
                        let node_view = state.graph.node_dense(target)?;
                        (state.read_layers.contains_layer(edge_view.layer())
                            && state.read_layers.contains_layer(node_view.layer()))
                        .then_some((edge, target))
                    }),
            );
        } else {
            expanded.extend(state.graph.expand_denses(
                current_node.dense(),
                true,
                state.read_layers,
            )?);
        }
    }
    if matches!(
        step.relationship.direction,
        Direction::Incoming | Direction::Undirected
    ) {
        if let Some(backend) = current_backend(state, context) {
            expanded.extend(
                backend
                    .expand_project_in(context.project_id, &[current], &context.cancellation)?
                    .into_iter()
                    .filter_map(|(source, _, edge)| {
                        let edge_view = state.graph.edge_dense(edge)?;
                        let node_view = state.graph.node_dense(source)?;
                        (state.read_layers.contains_layer(edge_view.layer())
                            && state.read_layers.contains_layer(node_view.layer()))
                        .then_some((edge, source))
                    }),
            );
        } else {
            expanded.extend(state.graph.expand_denses(
                current_node.dense(),
                false,
                state.read_layers,
            )?);
        }
    }
    expanded.sort_unstable();
    expanded.dedup();
    Ok(expanded)
}

fn relationship_properties_match(
    edge_dense: u32,
    step: &PatternStep,
    row: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<bool> {
    for (name, expression) in &step.relationship.properties {
        let Some(property) = state.graph.property(name) else {
            return Ok(false);
        };
        let expected = evaluate_state(expression, row, state, context)?;
        let actual = ResultValue::from_property(
            state
                .graph
                .edge_dense(edge_dense)
                .and_then(|edge| edge.property(property))
                .unwrap_or(ScalarValue::Null),
        )?;
        if equal(&actual, &expected)? != Truth::True {
            return Ok(false);
        }
    }
    Ok(true)
}

fn select_paths(
    paths: &mut Vec<MatchedPath>,
    selector: PathSelector,
    graph: &GraphReadView<'_>,
) -> Result<()> {
    paths.sort_by(|left, right| path_order(left, right, graph));
    if selector == PathSelector::All {
        return Ok(());
    }
    let mut by_endpoints: BTreeMap<(u64, u64), Vec<MatchedPath>> = BTreeMap::new();
    for path in paths.drain(..) {
        let start = path
            .nodes
            .first()
            .and_then(|dense| graph.node_dense(*dense))
            .ok_or_else(|| Error::internal("matched path start disappeared"))?
            .id()
            .0;
        let end = path
            .nodes
            .last()
            .and_then(|dense| graph.node_dense(*dense))
            .ok_or_else(|| Error::internal("matched path end disappeared"))?
            .id()
            .0;
        by_endpoints.entry((start, end)).or_default().push(path);
    }
    let mut selected = Vec::new();
    for mut group in by_endpoints.into_values() {
        group.sort_by(|left, right| path_order(left, right, graph));
        match selector {
            PathSelector::All => selected.extend(group),
            PathSelector::Any | PathSelector::AnyShortest => {
                if let Some(path) = group.into_iter().next() {
                    selected.push(path);
                }
            }
            PathSelector::AllShortest => {
                let minimum = group
                    .first()
                    .map(|path| path.relationships.len())
                    .unwrap_or(0);
                selected.extend(
                    group
                        .into_iter()
                        .take_while(|path| path.relationships.len() == minimum),
                );
            }
            PathSelector::Shortest { count, groups } => {
                let count = usize::try_from(count).unwrap_or(usize::MAX);
                if groups {
                    let mut lengths = BTreeSet::new();
                    for path in group {
                        let length = path.relationships.len();
                        if !lengths.contains(&length) && lengths.len() == count {
                            break;
                        }
                        lengths.insert(length);
                        selected.push(path);
                    }
                } else {
                    selected.extend(group.into_iter().take(count));
                }
            }
        }
    }
    selected.sort_by(|left, right| path_order(left, right, graph));
    *paths = selected;
    Ok(())
}

fn path_order(left: &MatchedPath, right: &MatchedPath, graph: &GraphReadView<'_>) -> Ordering {
    let node_id = |dense: &u32| {
        graph
            .node_dense(*dense)
            .map(|node| node.id().0)
            .unwrap_or(u64::MAX)
    };
    let edge_id = |dense: &u32| {
        graph
            .edge_dense(*dense)
            .map(|edge| edge.id().0)
            .unwrap_or(u64::MAX)
    };
    left.relationships
        .len()
        .cmp(&right.relationships.len())
        .then_with(|| {
            left.nodes
                .iter()
                .map(node_id)
                .cmp(right.nodes.iter().map(node_id))
        })
        .then_with(|| {
            left.relationships
                .iter()
                .map(edge_id)
                .cmp(right.relationships.iter().map(edge_id))
        })
}

fn binding_compatible(existing: Option<&BindingValue>, candidate: BindingValue) -> bool {
    existing.is_none_or(|existing| existing == &candidate)
}

fn bind_pattern_nulls(pattern: &Pattern, row: &mut Row) {
    if let Some(variable) = &pattern.variable {
        row.insert_if_absent(variable.clone(), BindingValue::Null);
    }
    if let Some(variable) = &pattern.start.variable {
        row.insert_if_absent(variable.clone(), BindingValue::Null);
    }
    for step in &pattern.steps {
        if let Some(variable) = &step.relationship.variable {
            row.insert_if_absent(variable.clone(), BindingValue::Null);
        }
        if let Some(variable) = &step.node.variable {
            row.insert_if_absent(variable.clone(), BindingValue::Null);
        }
    }
}

fn extend_pattern_scope(scope: &mut BTreeSet<String>, pattern: &Pattern) {
    scope.extend(pattern.variable.iter().cloned());
    scope.extend(pattern.start.variable.iter().cloned());
    for step in &pattern.steps {
        scope.extend(step.relationship.variable.iter().cloned());
        scope.extend(step.node.variable.iter().cloned());
    }
}

fn create_pattern(
    rows: Vec<Row>,
    pattern: &Pattern,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let mut output = Vec::new();
    for mut row in rows {
        let mut current = create_or_reuse_node(&pattern.start, &mut row, state, context)?;
        let mut path_nodes = vec![current];
        let mut path_relationships = Vec::with_capacity(pattern.steps.len());
        for step in &pattern.steps {
            let target = create_or_reuse_node(&step.node, &mut row, state, context)?;
            if step.relationship.variable_length {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "CREATE relationship length must be one",
                ));
            }
            let relationship_name = step.relationship.types.first().ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "CREATE relationship requires exactly one type",
                )
            })?;
            if step.relationship.types.len() != 1 {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "CREATE relationship requires exactly one type",
                ));
            }
            let relationship_type = intern_relationship_type(relationship_name, state)?;
            let properties =
                evaluate_properties(&step.relationship.properties, &row, state, context)?;
            validate_edge_properties(context.graph, &properties)?;
            let (source, destination) = if step.relationship.direction == Direction::Incoming {
                (target, current)
            } else {
                (current, target)
            };
            let id = allocate_edge_id(state)?;
            apply_mutation(
                state,
                GraphMutation::InsertEdge(EdgeInput {
                    id,
                    source: state
                        .graph
                        .node_dense(source)
                        .ok_or_else(|| Error::internal("created source missing"))?
                        .id(),
                    target: state
                        .graph
                        .node_dense(destination)
                        .ok_or_else(|| Error::internal("created target missing"))?
                        .id(),
                    relationship_type,
                    layer: state.write_layer,
                    revision: state.revision,
                    properties,
                }),
            )?;
            let dense = state
                .graph
                .edge(id)
                .ok_or_else(|| Error::internal("created relationship missing"))?
                .dense();
            if let Some(variable) = &step.relationship.variable {
                row.insert(variable.clone(), BindingValue::Relationship(dense));
            }
            path_relationships.push(dense);
            path_nodes.push(target);
            state.stats.relationships_created = state.stats.relationships_created.saturating_add(1);
            current = target;
        }
        if let Some(variable) = &pattern.variable {
            row.insert(
                variable.clone(),
                BindingValue::Path {
                    nodes: path_nodes,
                    relationships: path_relationships,
                },
            );
        }
        output.push(row);
    }
    Ok(output)
}

/// Evaluates one MERGE row's pattern properties exactly once before either the match or create
/// branch can run. Cypher does not permit a null property value in a MERGE pattern: treating it as
/// a failed match would incorrectly create an entity with the property silently removed. Literal
/// replacement also prevents volatile expressions from producing one value while matching and a
/// different value while creating.
fn evaluate_merge_pattern_properties(
    pattern: &Pattern,
    row: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Pattern> {
    let mut evaluated = pattern.clone();
    evaluate_merge_property_entries(&mut evaluated.start.properties, row, state, context)?;
    for step in &mut evaluated.steps {
        evaluate_merge_property_entries(&mut step.relationship.properties, row, state, context)?;
        evaluate_merge_property_entries(&mut step.node.properties, row, state, context)?;
    }
    Ok(evaluated)
}

fn evaluate_merge_property_entries(
    entries: &mut [(String, Expression)],
    row: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    for (name, expression) in entries {
        let value = scalar(evaluate_state(expression, row, state, context)?)?;
        if matches!(value, ScalarValue::Null) {
            return Err(merge_null_property_error(name));
        }
        *expression = Expression::Literal(value);
    }
    Ok(())
}

fn merge_null_property_error(name: &str) -> Error {
    Error::new(
        ErrorCode::QueryType,
        format!("MergeReadOwnWrites: MERGE property `{name}` evaluated to null"),
    )
}

fn create_or_reuse_node(
    pattern: &NodePattern,
    row: &mut Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<u32> {
    if let Some(variable) = &pattern.variable {
        if let Some(binding) = row.get(variable) {
            return match binding {
                BindingValue::Node(dense) => Ok(*dense),
                _ => Err(Error::new(
                    ErrorCode::QueryType,
                    "CREATE variable is already bound to a non-node",
                )),
            };
        }
    }
    let labels = pattern
        .labels
        .iter()
        .map(|name| intern_label(name, state))
        .collect::<Result<Vec<_>>>()?;
    let properties = evaluate_properties(&pattern.properties, row, state, context)?;
    validate_node_properties(context.graph, &properties)?;
    let id = allocate_node_id(state)?;
    apply_mutation(
        state,
        GraphMutation::InsertNode(NodeInput {
            id,
            layer: state.write_layer,
            revision: state.revision,
            labels,
            properties,
        }),
    )?;
    let dense = state
        .graph
        .node(id)
        .ok_or_else(|| Error::internal("created node missing"))?
        .dense();
    if let Some(variable) = &pattern.variable {
        row.insert(variable.clone(), BindingValue::Node(dense));
    }
    state.stats.nodes_created = state.stats.nodes_created.saturating_add(1);
    state.stats.labels_added = state
        .stats
        .labels_added
        .saturating_add(pattern.labels.len() as u64);
    Ok(dense)
}

fn set_items(
    rows: Vec<Row>,
    items: &[SetItem],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    for row in &rows {
        for item in items {
            match item {
                SetItem::Property {
                    target,
                    value,
                    event_time,
                } => {
                    let binding = row
                        .get(&target.variable)
                        .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET target is missing"))?;
                    if binding_is_null(binding) {
                        continue;
                    }
                    let value = scalar(evaluate_state(value, row, state, context)?)?;
                    // `SET entity.property = null` cannot create a property. Do not even declare
                    // a globally unknown token for this target-local no-op.
                    if event_time.is_none()
                        && matches!(&value, ScalarValue::Null)
                        && state.graph.property(&target.property).is_none()
                    {
                        continue;
                    }
                    let property = intern_property(&target.property, state)?;
                    validate_property_for_binding(context.graph, binding, property, &value)?;
                    let (entity_kind, entity_id, temporal_target) =
                        temporal_target_for_binding(binding, property, state)?;
                    if event_time.is_some() || temporal_target.is_some() {
                        let temporal_target = temporal_target.ok_or_else(|| {
                            Error::new(
                                ErrorCode::QueryType,
                                "AT TIME is legal only for a declared temporal property",
                            )
                        })?;
                        let uses_commit_time = event_time.is_none();
                        let event_time = match event_time {
                            Some(event_time) => {
                                timestamp_nanos(&evaluate_state(event_time, row, state, context)?)?
                            }
                            None => context.resolved_time_nanos,
                        };
                        let prepared = PreparedTemporalMutation {
                            entity_kind,
                            target: temporal_target,
                            sample: TemporalSample {
                                entity_id,
                                property,
                                event_time_nanos: event_time,
                                sequence_index: state.revision,
                                value,
                            },
                            uses_commit_time,
                        };
                        state.temporal.append(
                            prepared.entity_kind,
                            prepared.target,
                            prepared.sample.clone(),
                            context.resolved_time_nanos,
                        )?;
                        state.temporal_mutations.push(prepared);
                    } else {
                        let target = PropertyMutationTarget::from_binding(binding, state, "SET")?
                            .ok_or_else(|| {
                            Error::internal("non-null SET target disappeared")
                        })?;
                        let current = target.property(state, property)?;
                        if current.as_ref() == Some(&value)
                            || (matches!(&value, ScalarValue::Null) && current.is_none())
                        {
                            continue;
                        }
                        apply_mutation(state, target.mutation(property, value, state.revision))?;
                    }
                    state.stats.properties_set = state.stats.properties_set.saturating_add(1);
                }
                SetItem::MergeMap { variable, value } => {
                    set_map_item(variable, value, false, row, state, context)?;
                }
                SetItem::ReplaceMap { variable, value } => {
                    set_map_item(variable, value, true, row, state, context)?;
                }
                SetItem::Labels { variable, labels } => {
                    let binding = row.get(variable).ok_or_else(|| {
                        Error::new(ErrorCode::QueryType, "SET label target is missing")
                    })?;
                    if binding_is_null(binding) {
                        continue;
                    }
                    let BindingValue::Node(dense) = binding else {
                        return Err(Error::new(
                            ErrorCode::QueryType,
                            "SET labels target must be a node",
                        ));
                    };
                    let node = state
                        .graph
                        .node_dense(*dense)
                        .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET node is deleted"))?;
                    let node_id = node.id();
                    let existing = node.labels().iter().copied().collect::<BTreeSet<_>>();
                    let names = evaluate_label_names(labels, row, state, context)?;
                    let mut resolved = Vec::with_capacity(names.len());
                    for name in names {
                        if let Some(label) = state.graph.label(&name) {
                            if !existing.contains(&label) {
                                resolved.push(label);
                            }
                        } else {
                            resolved.push(intern_label(&name, state)?);
                        }
                    }
                    resolved.sort_unstable();
                    resolved.dedup();
                    if resolved.is_empty() {
                        continue;
                    }
                    let added = resolved.len();
                    apply_mutation(
                        state,
                        GraphMutation::AddNodeLabels {
                            node: node_id,
                            labels: resolved,
                            revision: state.revision,
                        },
                    )?;
                    state.stats.labels_added = state
                        .stats
                        .labels_added
                        .saturating_add(u64::try_from(added).unwrap_or(u64::MAX));
                }
            }
        }
    }
    Ok(rows)
}

#[derive(Clone, Copy)]
enum PropertyMutationTarget {
    Node(NodeId),
    Relationship(EdgeId),
}

impl PropertyMutationTarget {
    fn from_binding(
        binding: &BindingValue,
        state: &ExecutionState<'_>,
        operation: &'static str,
    ) -> Result<Option<Self>> {
        match binding {
            binding if binding_is_null(binding) => Ok(None),
            BindingValue::Node(dense) => state
                .graph
                .node_dense(*dense)
                .map(|node| Some(Self::Node(node.id())))
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET node is deleted")),
            BindingValue::Relationship(dense) => state
                .graph
                .edge_dense(*dense)
                .map(|edge| Some(Self::Relationship(edge.id())))
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET relationship is deleted")),
            _ => Err(Error::new(
                ErrorCode::QueryType,
                format!("{operation} target must be a node or relationship"),
            )),
        }
    }

    fn properties(self, state: &ExecutionState<'_>) -> Result<Vec<(PropertyId, ScalarValue)>> {
        match self {
            Self::Node(id) => state
                .graph
                .node(id)
                .map(|node| node.properties())
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET node is deleted")),
            Self::Relationship(id) => state
                .graph
                .edge(id)
                .map(|edge| edge.properties())
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET relationship is deleted")),
        }
    }

    fn property(
        self,
        state: &ExecutionState<'_>,
        property: PropertyId,
    ) -> Result<Option<ScalarValue>> {
        match self {
            Self::Node(id) => state
                .graph
                .node(id)
                .map(|node| node.property(property))
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET node is deleted")),
            Self::Relationship(id) => state
                .graph
                .edge(id)
                .map(|edge| edge.property(property))
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET relationship is deleted")),
        }
    }

    fn validate(
        self,
        _graph: &GraphStore,
        _property: PropertyId,
        value: &ScalarValue,
    ) -> Result<()> {
        match self {
            Self::Node(_) => crate::graph::validate_property_value_shape(value),
            Self::Relationship(_) => crate::graph::validate_property_value_shape(value),
        }
    }

    fn mutation(self, property: PropertyId, value: ScalarValue, revision: u64) -> GraphMutation {
        match self {
            Self::Node(node) => GraphMutation::SetNodeProperty {
                node,
                property,
                value,
                revision,
            },
            Self::Relationship(edge) => GraphMutation::SetEdgeProperty {
                edge,
                property,
                value,
                revision,
            },
        }
    }
}

fn binding_is_null(binding: &BindingValue) -> bool {
    matches!(
        binding,
        BindingValue::Null | BindingValue::Value(ResultValue::Scalar(ScalarValue::Null))
    )
}

fn validate_property_for_binding(
    _graph: &GraphStore,
    binding: &BindingValue,
    _property: PropertyId,
    value: &ScalarValue,
) -> Result<()> {
    match binding {
        BindingValue::Node(_) => crate::graph::validate_property_value_shape(value),
        BindingValue::Relationship(_) => crate::graph::validate_property_value_shape(value),
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "SET target must be a node or relationship",
        )),
    }
}

fn set_map_item(
    variable: &str,
    value: &Expression,
    replace: bool,
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    let binding = row
        .get(variable)
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET map target is missing"))?;
    let Some(target) = PropertyMutationTarget::from_binding(binding, state, "SET map")? else {
        return Ok(());
    };

    let values = evaluate_set_map_properties(value, row, state, context)?;
    let mut supplied = BTreeSet::new();
    let mut updates = Vec::with_capacity(values.len());
    for (property, value) in values {
        target.validate(context.graph, property, &value)?;
        supplied.insert(property);
        updates.push((property, value));
    }
    if replace {
        for (property, _) in target.properties(state)? {
            if !supplied.contains(&property) {
                updates.push((property, ScalarValue::Null));
            }
        }
    }
    for (property, value) in updates {
        let current = target.property(state, property)?;
        if current.as_ref() == Some(&value)
            || (matches!(&value, ScalarValue::Null) && current.is_none())
        {
            continue;
        }
        apply_mutation(state, target.mutation(property, value, state.revision))?;
        state.stats.properties_set = state.stats.properties_set.saturating_add(1);
    }
    Ok(())
}

fn evaluate_set_map_properties(
    expression: &Expression,
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<(PropertyId, ScalarValue)>> {
    match normalize_untrusted_container(evaluate_binding_state(expression, row, state, context)?) {
        BindingValue::Node(dense) => state
            .graph
            .node_dense(dense)
            .map(|node| node.properties())
            .ok_or_else(|| Error::new(ErrorCode::QueryType, "SET map source node is deleted")),
        BindingValue::Relationship(dense) => state
            .graph
            .edge_dense(dense)
            .map(|edge| edge.properties())
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "SET map source relationship is deleted",
                )
            }),
        BindingValue::Map(values) => {
            let mut properties = Vec::with_capacity(values.len());
            for (name, value) in values {
                let value = scalar(binding_to_result(&value, &state.graph)?)?;
                let property = intern_property(&name, state)?;
                properties.push((property, value));
            }
            Ok(properties)
        }
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "SET map value must be a map, node, or relationship",
        )),
    }
}

fn temporal_target_for_binding(
    binding: &BindingValue,
    property: PropertyId,
    state: &ExecutionState<'_>,
) -> Result<(EntityKind, u64, Option<u64>)> {
    match binding {
        BindingValue::Node(dense) => {
            let node = state
                .graph
                .node_dense(*dense)
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "temporal node is deleted"))?;
            let targets = node
                .labels()
                .iter()
                .map(|label| label.0)
                .collect::<Vec<_>>();
            let target = state
                .temporal
                .resolve_target(EntityKind::Node, &targets, property)?;
            Ok((EntityKind::Node, node.id().0, target))
        }
        BindingValue::Relationship(dense) => {
            let edge = state.graph.edge_dense(*dense).ok_or_else(|| {
                Error::new(ErrorCode::QueryType, "temporal relationship is deleted")
            })?;
            let targets = [edge.relationship_type().0];
            let target =
                state
                    .temporal
                    .resolve_target(EntityKind::Relationship, &targets, property)?;
            Ok((EntityKind::Relationship, edge.id().0, target))
        }
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "temporal target must be a node or relationship",
        )),
    }
}

fn remove_items(
    rows: Vec<Row>,
    items: &[RemoveItem],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    for row in &rows {
        for item in items {
            match item {
                RemoveItem::Property(item) => {
                    let Some(property) = state.graph.property(&item.property) else {
                        continue;
                    };
                    let binding = row.get(&item.variable).ok_or_else(|| {
                        Error::new(ErrorCode::QueryType, "REMOVE target is missing")
                    })?;
                    if binding_is_null(binding) {
                        continue;
                    }
                    let target = PropertyMutationTarget::from_binding(binding, state, "REMOVE")?
                        .ok_or_else(|| Error::internal("non-null REMOVE target disappeared"))?;
                    if target.property(state, property)?.is_none() {
                        continue;
                    }
                    apply_mutation(
                        state,
                        target.mutation(property, ScalarValue::Null, state.revision),
                    )?;
                    state.stats.properties_set = state.stats.properties_set.saturating_add(1);
                }
                RemoveItem::Labels { variable, labels } => {
                    let binding = row.get(variable).ok_or_else(|| {
                        Error::new(ErrorCode::QueryType, "REMOVE labels target is missing")
                    })?;
                    if binding_is_null(binding) {
                        continue;
                    }
                    let BindingValue::Node(dense) = binding else {
                        return Err(Error::new(
                            ErrorCode::QueryType,
                            "REMOVE labels target must be a node",
                        ));
                    };
                    let node = state.graph.node_dense(*dense).ok_or_else(|| {
                        Error::new(ErrorCode::QueryType, "REMOVE node is deleted")
                    })?;
                    let node_id = node.id();
                    let existing = node.labels().iter().copied().collect::<BTreeSet<_>>();
                    let names = evaluate_label_names(labels, row, state, context)?;
                    let mut resolved = names
                        .iter()
                        .filter_map(|name| state.graph.label(name))
                        .filter(|label| existing.contains(label))
                        .collect::<Vec<_>>();
                    resolved.sort_unstable();
                    resolved.dedup();
                    if resolved.is_empty() {
                        continue;
                    }
                    let removed = resolved.len();
                    apply_mutation(
                        state,
                        GraphMutation::RemoveNodeLabels {
                            node: node_id,
                            labels: resolved,
                            revision: state.revision,
                        },
                    )?;
                    state.stats.labels_removed = state
                        .stats
                        .labels_removed
                        .saturating_add(u64::try_from(removed).unwrap_or(u64::MAX));
                }
            }
        }
    }
    Ok(rows)
}

fn evaluate_label_names(
    labels: &[LabelName],
    row: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for label in labels {
        match label {
            LabelName::Static(name) => names.push(name.clone()),
            LabelName::Dynamic(expression) => {
                let value = evaluate_state(expression, row, state, context)?;
                let ResultValue::Scalar(ScalarValue::String(name)) = value else {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "dynamic label expression must produce a string",
                    ));
                };
                names.push(name.to_string());
            }
            LabelName::DynamicAll(expression) => {
                let value = evaluate_state(expression, row, state, context)?;
                let ResultValue::List(values) = value else {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "dynamic $all label expression must produce a list",
                    ));
                };
                for value in values {
                    let ResultValue::Scalar(ScalarValue::String(name)) = value else {
                        return Err(Error::new(
                            ErrorCode::QueryType,
                            "dynamic $all labels must all be strings",
                        ));
                    };
                    names.push(name.to_string());
                }
            }
        }
    }
    if names.iter().any(String::is_empty) {
        return Err(Error::new(
            ErrorCode::QueryType,
            "label names cannot be empty",
        ));
    }
    names.sort();
    names.dedup();
    Ok(names)
}

fn delete_items(
    rows: Vec<Row>,
    expressions: &[Expression],
    detach: bool,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let mut nodes = BTreeSet::new();
    let mut relationships = BTreeSet::new();
    for row in &rows {
        for expression in expressions {
            let binding = match expression {
                Expression::Variable(variable) => row.get(variable).cloned(),
                _ => Some(evaluate_binding_state(expression, row, state, context)?),
            };
            collect_delete_targets(binding.as_ref(), state, &mut nodes, &mut relationships)?;
        }
    }

    // Resolve every row binding before mutating the statement overlay, then apply each stable
    // entity ID once. Undirected and variable-length matches legitimately produce duplicate rows,
    // while a path requires its relationships to disappear before ordinary node deletion can be
    // validated.
    for edge in relationships {
        apply_mutation(
            state,
            GraphMutation::DeleteEdge {
                edge,
                revision: state.revision,
            },
        )?;
        state.stats.relationships_deleted = state.stats.relationships_deleted.saturating_add(1);
    }
    for node in nodes {
        let result = apply_mutation(
            state,
            GraphMutation::DeleteNode {
                node,
                detach,
                revision: state.revision,
            },
        );
        match result {
            Ok(()) => {
                state.stats.nodes_deleted = state.stats.nodes_deleted.saturating_add(1);
            }
            Err(error)
                if !detach
                    && error.code == ErrorCode::QueryType
                    && error.message == "node still has relationships" =>
            {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "DeleteConnectedNode: node still has relationships",
                ));
            }
            Err(error) => return Err(error),
        }
    }
    Ok(rows)
}

fn collect_delete_targets(
    binding: Option<&BindingValue>,
    state: &ExecutionState<'_>,
    nodes: &mut BTreeSet<NodeId>,
    relationships: &mut BTreeSet<EdgeId>,
) -> Result<()> {
    match binding {
        Some(BindingValue::Node(dense)) => {
            let node = state
                .graph
                .node_dense(*dense)
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "DELETE node is missing"))?
                .id();
            nodes.insert(node);
        }
        Some(BindingValue::Relationship(dense)) => {
            let edge = state
                .graph
                .edge_dense(*dense)
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "DELETE relationship is missing"))?
                .id();
            relationships.insert(edge);
        }
        Some(BindingValue::Path {
            nodes: path_nodes,
            relationships: path_relationships,
        }) => {
            for dense in path_nodes {
                let node = state
                    .graph
                    .node_dense(*dense)
                    .ok_or_else(|| Error::new(ErrorCode::QueryType, "DELETE node is missing"))?
                    .id();
                nodes.insert(node);
            }
            for dense in path_relationships {
                let edge = state
                    .graph
                    .edge_dense(*dense)
                    .ok_or_else(|| {
                        Error::new(ErrorCode::QueryType, "DELETE relationship is missing")
                    })?
                    .id();
                relationships.insert(edge);
            }
        }
        Some(binding) if binding_is_null(binding) => {}
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "DELETE expression must resolve to a node, relationship, or path",
            ));
        }
    }
    Ok(())
}

fn project_rows(
    rows: Vec<Row>,
    projection: &Projection,
    input_scope: &BTreeSet<String>,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    keep_scope: bool,
) -> Result<(Vec<Row>, Vec<String>)> {
    let star_columns: Vec<_> = if projection
        .items
        .iter()
        .any(|item| matches!(item.expression, Expression::Star))
    {
        input_scope
            .iter()
            .filter(|name| !name.starts_with('\0'))
            .cloned()
            .chain(
                rows.iter()
                    .flat_map(|row| row.keys().filter(|name| !name.starts_with('\0')).cloned()),
            )
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        Vec::new()
    };
    let mut columns = Vec::new();
    for (index, item) in projection.items.iter().enumerate() {
        if matches!(item.expression, Expression::Star) {
            for name in &star_columns {
                if !columns.contains(name) {
                    columns.push(name.clone());
                }
            }
        } else {
            let name = item.column_name(index);
            if !columns.contains(&name) {
                columns.push(name);
            }
        }
    }
    let aggregate = projection
        .items
        .iter()
        .any(|item| is_aggregate(&item.expression));
    #[cfg(test)]
    let streaming_allowed = !FORCE_COLLECTED_AGGREGATION.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let streaming_allowed = true;
    if aggregate
        && streaming_allowed
        && let Some(aggregates) = streaming_aggregates(projection)
    {
        let mut output =
            project_streamed_groups(rows, projection, &aggregates, keep_scope, state, context)?;
        if projection.distinct {
            deduplicate_rows(&mut output, &state.graph)?;
        }
        return Ok((output, columns));
    }
    let groups = if aggregate {
        group_rows(rows, projection, state, context)?
    } else {
        vec![rows]
    };
    let mut output = Vec::new();
    for group in groups {
        if aggregate {
            let representative = group.first().cloned().unwrap_or_default();
            let mut projected = if keep_scope {
                representative.clone()
            } else {
                Row::new()
            };
            for (index, item) in projection.items.iter().enumerate() {
                if matches!(item.expression, Expression::Star) {
                    for name in &star_columns {
                        if let Some(value) = representative.get(name) {
                            projected.insert(name.clone(), value.clone());
                        }
                    }
                    continue;
                }
                let column = item.column_name(index);
                let value = if !is_aggregate(&item.expression) {
                    projection_binding(&item.expression, &representative, state, context)?
                } else {
                    evaluate_group(&item.expression, &group, state, context)?
                };
                projected.insert(column, value);
            }
            output.push(projected);
        } else {
            let movable = movable_projection_items(projection, keep_scope);
            for mut row in group {
                let mut projected = if keep_scope { row.clone() } else { Row::new() };
                for (index, item) in projection.items.iter().enumerate() {
                    if movable[index] {
                        continue;
                    }
                    if matches!(item.expression, Expression::Star) {
                        for (name, value) in &row {
                            projected.insert(name.clone(), value.clone());
                        }
                    } else {
                        let column = item.column_name(index);
                        projected.insert(
                            column,
                            projection_binding(&item.expression, &row, state, context)?,
                        );
                    }
                }
                // The input row ends here, so a variable no other item reads moves into the
                // output instead of being deep-copied.
                for (index, item) in projection.items.iter().enumerate() {
                    if movable[index]
                        && let Expression::Variable(variable) = &item.expression
                    {
                        let value = row.remove(variable).unwrap_or(BindingValue::Null);
                        projected.insert(item.column_name(index), value);
                    }
                }
                output.push(projected);
            }
        }
    }
    if projection.distinct {
        deduplicate_rows(&mut output, &state.graph)?;
    }
    Ok((output, columns))
}

#[cfg(test)]
thread_local! {
    /// Differential tests run the collected path to compare it with streaming.
    pub(crate) static FORCE_COLLECTED_AGGREGATION: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Projections answered by the streaming path, observed by tests.
    pub(crate) static STREAMED_PROJECTIONS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// A top-level `count`, `sum`, `avg`, `min`, or `max` item that folds one row at a time.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamedFunction {
    CountStar,
    Count,
    Sum,
    Average,
    Min,
    Max,
}

struct StreamedAggregate<'a> {
    function: StreamedFunction,
    argument: Option<&'a Expression>,
    distinct: bool,
}

/// The streamable aggregates of a projection, or `None` when any aggregate item needs its whole
/// group (collect, percentiles, dispersion, an aggregate inside a larger expression, `*`, or a
/// distinct entity count).
fn streaming_aggregates(projection: &Projection) -> Option<Vec<Option<StreamedAggregate<'_>>>> {
    projection
        .items
        .iter()
        .map(|item| {
            if matches!(item.expression, Expression::Star) {
                return None;
            }
            if !is_aggregate(&item.expression) {
                return Some(None);
            }
            let Expression::Function {
                name,
                arguments,
                distinct,
                ..
            } = &item.expression
            else {
                return None;
            };
            let [argument] = arguments.as_slice() else {
                return None;
            };
            if contains_aggregate(argument) {
                return None;
            }
            let star = matches!(argument, Expression::Star);
            let function = match (name.join(".").to_ascii_lowercase().as_str(), star) {
                ("count", true) if !*distinct => StreamedFunction::CountStar,
                ("count", false) if !(*distinct && matches!(argument, Expression::Variable(_))) => {
                    StreamedFunction::Count
                }
                ("sum", false) => StreamedFunction::Sum,
                ("avg", false) => StreamedFunction::Average,
                ("min", false) => StreamedFunction::Min,
                ("max", false) => StreamedFunction::Max,
                _ => return None,
            };
            Some(Some(StreamedAggregate {
                function,
                argument: (!star).then_some(argument),
                distinct: *distinct,
            }))
        })
        .collect()
}

/// Running state of one streamed aggregate in one group. Value errors (a non-numeric sum input,
/// say) are held until the group finishes, so an evaluation error in a later row still wins, as
/// it does when the whole group is collected first.
#[derive(Default)]
struct StreamedAccumulator {
    count: u64,
    integer_sum: i64,
    all_integer: bool,
    sum: f64,
    compensation: f64,
    extreme: Option<ResultValue>,
    seen: Option<BTreeSet<Vec<u8>>>,
    error: Option<Error>,
}

impl StreamedAccumulator {
    fn new(aggregate: &StreamedAggregate<'_>) -> Self {
        Self {
            all_integer: true,
            seen: aggregate.distinct.then(BTreeSet::new),
            ..Self::default()
        }
    }

    fn add(&mut self, function: StreamedFunction, value: ResultValue) {
        if self.error.is_some() {
            return;
        }
        if let Some(seen) = &mut self.seen
            && !seen.insert(value_key(&value))
        {
            return;
        }
        self.count = self.count.saturating_add(1);
        match function {
            StreamedFunction::CountStar | StreamedFunction::Count => {}
            StreamedFunction::Sum => match value {
                ResultValue::Scalar(ScalarValue::Integer(value)) if self.all_integer => {
                    match self.integer_sum.checked_add(value) {
                        Some(sum) => self.integer_sum = sum,
                        None => {
                            self.error = Some(Error::new(
                                ErrorCode::QueryType,
                                "integer aggregate sum overflow",
                            ));
                        }
                    }
                }
                ResultValue::Scalar(ScalarValue::Integer(value)) => {
                    compensated_add(&mut self.sum, &mut self.compensation, value as f64);
                }
                ResultValue::Scalar(ScalarValue::Float(value)) => {
                    if self.all_integer {
                        self.sum = self.integer_sum as f64;
                        self.all_integer = false;
                    }
                    compensated_add(&mut self.sum, &mut self.compensation, value.into_inner());
                }
                _ => {
                    self.error = Some(Error::new(
                        ErrorCode::QueryType,
                        "numeric aggregate received a non-numeric value",
                    ));
                }
            },
            StreamedFunction::Average => match numeric(&value) {
                Ok(value) => compensated_add(&mut self.sum, &mut self.compensation, value),
                Err(error) => self.error = Some(error),
            },
            StreamedFunction::Min | StreamedFunction::Max => {
                self.extreme = Some(match self.extreme.take() {
                    None => value,
                    Some(left) => {
                        let order = total_compare(&left, &value);
                        if (function == StreamedFunction::Min && order != Ordering::Greater)
                            || (function == StreamedFunction::Max && order != Ordering::Less)
                        {
                            left
                        } else {
                            value
                        }
                    }
                });
            }
        }
    }

    fn finish(self, function: StreamedFunction) -> Result<ResultValue> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let count = || {
            i64::try_from(self.count).map_err(|_| {
                Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow")
            })
        };
        Ok(match function {
            StreamedFunction::CountStar | StreamedFunction::Count => {
                ResultValue::Scalar(ScalarValue::Integer(count()?))
            }
            StreamedFunction::Sum if self.all_integer => {
                ResultValue::Scalar(ScalarValue::Integer(self.integer_sum))
            }
            StreamedFunction::Sum => number(self.sum + self.compensation),
            StreamedFunction::Average if self.count == 0 => ResultValue::Scalar(ScalarValue::Null),
            StreamedFunction::Average => number((self.sum + self.compensation) / self.count as f64),
            StreamedFunction::Min | StreamedFunction::Max => self
                .extreme
                .unwrap_or(ResultValue::Scalar(ScalarValue::Null)),
        })
    }
}

/// The identity check entity counting applies: a deleted or missing entity is an error.
fn validate_counted_entity(binding: &BindingValue, graph: &GraphReadView<'_>) -> Result<()> {
    match binding {
        BindingValue::Node(dense) if graph.node_dense(*dense).is_none() => {
            Err(if graph.node_dense_was_deleted(*dense) {
                deleted_entity_access("node")
            } else {
                Error::new(ErrorCode::QueryType, "node binding does not exist")
            })
        }
        BindingValue::Relationship(dense) if graph.edge_dense(*dense).is_none() => {
            Err(if graph.deleted_edge_relationship_type(*dense).is_some() {
                deleted_entity_access("relationship")
            } else {
                Error::new(ErrorCode::QueryType, "relationship binding does not exist")
            })
        }
        _ => Ok(()),
    }
}

/// Groups rows and folds each streamable aggregate as rows arrive. A group retains one
/// representative row and one small accumulator per aggregate, never its input rows.
fn project_streamed_groups(
    rows: Vec<Row>,
    projection: &Projection,
    aggregates: &[Option<StreamedAggregate<'_>>],
    keep_scope: bool,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    struct Group {
        representative: Row,
        accumulators: Vec<StreamedAccumulator>,
    }
    let new_group = |representative: Row| Group {
        representative,
        accumulators: aggregates
            .iter()
            .flatten()
            .map(StreamedAccumulator::new)
            .collect(),
    };
    #[cfg(test)]
    STREAMED_PROJECTIONS.with(|count| count.set(count.get() + 1));
    let keyed = aggregates.iter().any(Option::is_none);
    let mut groups: BTreeMap<Vec<u8>, Group> = BTreeMap::new();
    for (position, row) in rows.into_iter().enumerate() {
        if position & 4095 == 0 {
            check_execution(context)?;
        }
        let mut key = Vec::new();
        if keyed {
            for (item, aggregate) in projection.items.iter().zip(aggregates) {
                if aggregate.is_none() {
                    let value =
                        evaluate_correlated_binding_state(&item.expression, &row, state, context)?;
                    append_binding_equality(&mut key, &value, &state.graph)?;
                }
            }
        }
        let mut values = Vec::with_capacity(aggregates.len());
        for aggregate in aggregates.iter().flatten() {
            let value = match (aggregate.function, aggregate.argument) {
                (StreamedFunction::CountStar, _) => (!row.contains_key(INTERNAL_WINDOW_EMPTY))
                    .then_some(ResultValue::Scalar(ScalarValue::Integer(1))),
                (_, Some(argument)) => {
                    let binding =
                        evaluate_correlated_binding_state(argument, &row, state, context)?;
                    if binding_is_null(&binding) {
                        None
                    } else if aggregate.function == StreamedFunction::Count
                        && matches!(
                            binding,
                            BindingValue::Node(_) | BindingValue::Relationship(_)
                        )
                    {
                        // Counting an entity needs its validated identity, not its payload.
                        validate_counted_entity(&binding, &state.graph)?;
                        Some(ResultValue::Scalar(ScalarValue::Integer(1)))
                    } else {
                        Some(binding_to_result(&binding, &state.graph)?)
                    }
                    .filter(|value| !matches!(value, ResultValue::Scalar(ScalarValue::Null)))
                }
                (_, None) => None,
            };
            values.push(value);
        }
        let group = match groups.entry(key) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => entry.insert(new_group(row)),
        };
        for ((aggregate, accumulator), value) in aggregates
            .iter()
            .flatten()
            .zip(&mut group.accumulators)
            .zip(values)
        {
            if let Some(value) = value {
                accumulator.add(aggregate.function, value);
            }
        }
    }
    if groups.is_empty() && !keyed {
        groups.insert(Vec::new(), new_group(Row::new()));
    }
    let mut output = Vec::with_capacity(groups.len());
    for group in groups.into_values() {
        let mut finished = group
            .accumulators
            .into_iter()
            .zip(aggregates.iter().flatten())
            .map(|(accumulator, aggregate)| accumulator.finish(aggregate.function));
        let mut projected = if keep_scope {
            group.representative.clone()
        } else {
            Row::new()
        };
        for ((index, item), aggregate) in projection.items.iter().enumerate().zip(aggregates) {
            let value = if aggregate.is_some() {
                let result = finished
                    .next()
                    .ok_or_else(|| Error::internal("streamed aggregate is missing"))??;
                untrusted_result_binding(result)
            } else {
                projection_binding(&item.expression, &group.representative, state, context)?
            };
            projected.insert(item.column_name(index), value);
        }
        output.push(projected);
    }
    Ok(output)
}

/// Items that are a bare variable no other item of the projection can read, so the value may
/// be moved out of the discarded input row. Fail-closed: a kept scope, `*`, or any opaque item
/// (a subquery or internal function) moves nothing.
fn movable_projection_items(projection: &Projection, keep_scope: bool) -> Vec<bool> {
    let mut movable = vec![false; projection.items.len()];
    if keep_scope
        || projection
            .items
            .iter()
            .any(|item| super::optimizer::expression_has_opaque_scope_reference(&item.expression))
    {
        return movable;
    }
    let reads = projection
        .items
        .iter()
        .map(|item| super::optimizer::expression_variables(&item.expression))
        .collect::<Vec<_>>();
    for (index, item) in projection.items.iter().enumerate() {
        if let Expression::Variable(variable) = &item.expression
            && !variable.starts_with('\0')
        {
            movable[index] = reads
                .iter()
                .enumerate()
                .all(|(other, read)| other == index || !read.contains(variable));
        }
    }
    movable
}

fn projection_binding(
    expression: &Expression,
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    if let Expression::Variable(variable) = expression {
        return Ok(row.get(variable).cloned().unwrap_or(BindingValue::Null));
    }
    evaluate_correlated_binding_state(expression, row, state, context)
}

fn group_rows(
    rows: Vec<Row>,
    projection: &Projection,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Vec<Row>>> {
    if projection
        .items
        .iter()
        .all(|item| is_aggregate(&item.expression))
    {
        check_execution(context)?;
        return Ok(vec![rows]);
    }
    let mut groups: BTreeMap<Vec<u8>, Vec<Row>> = BTreeMap::new();
    for row in rows {
        let mut key = Vec::new();
        for item in projection
            .items
            .iter()
            .filter(|item| !is_aggregate(&item.expression))
        {
            if matches!(item.expression, Expression::Star) {
                append_list_header(&mut key, row.values().count());
                for value in row.values() {
                    append_binding_equality(&mut key, value, &state.graph)?;
                }
            } else {
                let value =
                    evaluate_correlated_binding_state(&item.expression, &row, state, context)?;
                append_binding_equality(&mut key, &value, &state.graph)?;
            }
        }
        groups.entry(key).or_default().push(row);
    }
    if groups.is_empty()
        && projection
            .items
            .iter()
            .all(|item| is_aggregate(&item.expression))
    {
        groups.insert(Vec::new(), Vec::new());
    }
    Ok(groups.into_values().collect())
}

fn evaluate_group(
    expression: &Expression,
    rows: &[Row],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    let mut bindings = rows.first().cloned().unwrap_or_default();
    let mut aggregate_index = 0_usize;
    let materialized = materialize_group_aggregates(
        expression,
        rows,
        state,
        context,
        &mut bindings,
        &mut aggregate_index,
    )?;
    evaluate_correlated_binding_state(&materialized, &bindings, state, context)
}

/// Entity COUNT needs validated kind and identity, not result labels or property payloads.
/// Decline before validating anything when a mixed binding requires the original value semantics.
fn count_entity_bindings(
    rows: &[Row],
    variable: &str,
    distinct: bool,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Option<i64>> {
    for (index, row) in rows.iter().enumerate() {
        if index % 4096 == 0 {
            check_execution(context)?;
        }
        if let Some(binding) = row.get(variable)
            && !binding_is_null(binding)
            && !matches!(
                binding,
                BindingValue::Node(_) | BindingValue::Relationship(_)
            )
        {
            return Ok(None);
        }
    }
    let mut unique = BTreeSet::new();
    let mut count = 0_i64;
    for (index, row) in rows.iter().enumerate() {
        if index % 4096 == 0 {
            check_execution(context)?;
        }
        let identity = match row.get(variable) {
            Some(BindingValue::Node(dense)) => {
                let node = graph.node_dense(*dense).ok_or_else(|| {
                    if graph.node_dense_was_deleted(*dense) {
                        deleted_entity_access("node")
                    } else {
                        Error::new(ErrorCode::QueryType, "node binding does not exist")
                    }
                })?;
                (0_u8, node.id().0)
            }
            Some(BindingValue::Relationship(dense)) => {
                let edge = graph.edge_dense(*dense).ok_or_else(|| {
                    if graph.deleted_edge_relationship_type(*dense).is_some() {
                        deleted_entity_access("relationship")
                    } else {
                        Error::new(ErrorCode::QueryType, "relationship binding does not exist")
                    }
                })?;
                (1_u8, edge.id().0)
            }
            _ => continue,
        };
        if !distinct || unique.insert(identity) {
            count = count.checked_add(1).ok_or_else(|| {
                Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow")
            })?;
        }
    }
    check_execution(context)?;
    Ok(Some(count))
}

fn evaluate_aggregate_root(
    expression: &Expression,
    rows: &[Row],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<ResultValue> {
    let Expression::Function {
        name,
        arguments,
        distinct,
        ..
    } = expression
    else {
        return rows.first().map_or_else(
            || Ok(ResultValue::Scalar(ScalarValue::Null)),
            |row| {
                evaluate_correlated_binding_state(expression, row, state, context)
                    .and_then(|value| binding_to_result(&value, &state.graph))
            },
        );
    };
    let function = name.join(".").to_ascii_lowercase();
    if !matches!(
        function.as_str(),
        "count"
            | "sum"
            | "avg"
            | "min"
            | "max"
            | "collect"
            | "variance"
            | "variancep"
            | "stdev"
            | "stdevp"
            | "percentilecont"
            | "percentiledisc"
    ) {
        return rows.first().map_or_else(
            || Ok(ResultValue::Scalar(ScalarValue::Null)),
            |row| {
                evaluate_correlated_binding_state(expression, row, state, context)
                    .and_then(|value| binding_to_result(&value, &state.graph))
            },
        );
    }
    let argument = arguments.first();
    if function == "count" && !*distinct && matches!(argument, Some(Expression::Star)) {
        return count_star_rows(rows, context)
            .map(|count| ResultValue::Scalar(ScalarValue::Integer(count)));
    }
    if function == "count"
        && let Some(Expression::Variable(variable)) = argument
        && let Some(count) =
            count_entity_bindings(rows, variable, *distinct, &state.graph, context)?
    {
        #[cfg(test)]
        entity_count_tests::observe_payload_owners();
        return Ok(ResultValue::Scalar(ScalarValue::Integer(count)));
    }
    let mut values = Vec::new();
    for row in rows {
        let value = if matches!(argument, Some(Expression::Star)) {
            if row.contains_key(INTERNAL_WINDOW_EMPTY) {
                ResultValue::Scalar(ScalarValue::Null)
            } else {
                ResultValue::Scalar(ScalarValue::Integer(1))
            }
        } else if let Some(argument) = argument {
            let value = evaluate_correlated_binding_state(argument, row, state, context)?;
            binding_to_result(&value, &state.graph)?
        } else {
            ResultValue::Scalar(ScalarValue::Null)
        };
        if !matches!(value, ResultValue::Scalar(ScalarValue::Null)) {
            values.push(value);
        }
    }
    if *distinct {
        let mut encoded = BTreeSet::new();
        let mut unique = Vec::with_capacity(values.len());
        for value in values {
            let bytes = value_key(&value);
            if encoded.insert(bytes) {
                unique.push(value);
            }
        }
        values = unique;
    }
    match function.as_str() {
        "count" => {
            #[cfg(test)]
            entity_count_tests::observe_payload_owners();
            Ok(ResultValue::Scalar(ScalarValue::Integer(
                i64::try_from(values.len()).map_err(|_| {
                    Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow")
                })?,
            )))
        }
        "collect" => Ok(ResultValue::List(values)),
        "sum" => aggregate_sum(&values),
        "avg" => aggregate_average(&values),
        "variance" | "variancep" | "stdev" | "stdevp" => {
            aggregate_dispersion(&values, function.as_str())
        }
        "percentilecont" | "percentiledisc" => {
            let percentile_expression = arguments.get(1).ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "percentile aggregate requires value and percentile arguments",
                )
            })?;
            let empty = Row::new();
            let percentile = evaluate_correlated_binding_state(
                percentile_expression,
                rows.first().unwrap_or(&empty),
                state,
                context,
            )?;
            let percentile = numeric(&binding_to_result(&percentile, &state.graph)?)?;
            validate_percentile_argument(percentile)?;
            for row in rows.iter().skip(1) {
                let candidate =
                    evaluate_correlated_binding_state(percentile_expression, row, state, context)?;
                let candidate = numeric(&binding_to_result(&candidate, &state.graph)?)?;
                validate_percentile_argument(candidate)?;
                if candidate != percentile {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "percentile argument must be constant within each group",
                    ));
                }
            }
            aggregate_percentile(&values, percentile, function == "percentilecont")
        }
        "min" | "max" => {
            let value = values.into_iter().reduce(|left, right| {
                let order = total_compare(&left, &right);
                if (function == "min" && order != Ordering::Greater)
                    || (function == "max" && order != Ordering::Less)
                {
                    left
                } else {
                    right
                }
            });
            Ok(value.unwrap_or(ResultValue::Scalar(ScalarValue::Null)))
        }
        _ => Err(Error::internal("aggregate dispatch is inconsistent")),
    }
}

fn count_star_rows(rows: &[Row], context: &ExecutionContext<'_>) -> Result<i64> {
    let mut count = 0_usize;
    for (position, row) in rows.iter().enumerate() {
        if position & 4095 == 0 {
            check_execution(context)?;
        }
        count += usize::from(!row.contains_key(INTERNAL_WINDOW_EMPTY));
    }
    check_execution(context)?;
    i64::try_from(count)
        .map_err(|_| Error::new(ErrorCode::ResultBudgetExceeded, "aggregate count overflow"))
}

fn evaluate_aggregate_binding_root(
    expression: &Expression,
    rows: &[Row],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    let Expression::Function {
        name,
        arguments,
        distinct,
        ..
    } = expression
    else {
        return evaluate_aggregate_root(expression, rows, state, context)
            .map(untrusted_result_binding);
    };
    if name.join(".").to_ascii_lowercase() != "collect" {
        return evaluate_aggregate_root(expression, rows, state, context)
            .map(untrusted_result_binding);
    }

    let argument = arguments.first();
    let mut values = Vec::new();
    for row in rows {
        let value = if matches!(argument, Some(Expression::Star)) {
            if row.contains_key(INTERNAL_WINDOW_EMPTY) {
                BindingValue::Null
            } else {
                BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(1)))
            }
        } else if let Some(argument) = argument {
            evaluate_correlated_binding_state(argument, row, state, context)?
        } else {
            BindingValue::Null
        };
        if !binding_is_null(&value) {
            values.push(value);
        }
    }
    if *distinct {
        let mut encoded = BTreeSet::new();
        let mut unique = Vec::with_capacity(values.len());
        for value in values {
            let bytes = value_key(&binding_to_result(&value, &state.graph)?);
            if encoded.insert(bytes) {
                unique.push(value);
            }
        }
        values = unique;
    }
    Ok(BindingValue::List(values.into()))
}

fn materialize_group_aggregates(
    expression: &Expression,
    rows: &[Row],
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    bindings: &mut Row,
    aggregate_index: &mut usize,
) -> Result<Expression> {
    if let Expression::Function { name, .. } = expression
        && is_aggregate_function(name)
    {
        let value = evaluate_aggregate_binding_root(expression, rows, state, context)?;
        let variable = format!("\0aggregate_{}", *aggregate_index);
        *aggregate_index = aggregate_index.saturating_add(1);
        bindings.insert(variable.clone(), value);
        return Ok(Expression::Variable(variable));
    }
    let mut recurse = |value: &Expression,
                       bindings: &mut Row,
                       aggregate_index: &mut usize|
     -> Result<Expression> {
        materialize_group_aggregates(value, rows, state, context, bindings, aggregate_index)
    };
    match expression {
        Expression::Literal(_)
        | Expression::Parameter(_)
        | Expression::Variable(_)
        | Expression::ExistentialSubquery(_)
        | Expression::Star => Ok(expression.clone()),
        Expression::Property(value, property) => Ok(Expression::Property(
            Box::new(recurse(value, bindings, aggregate_index)?),
            property.clone(),
        )),
        Expression::List(values) => Ok(Expression::List(
            values
                .iter()
                .map(|value| recurse(value, bindings, aggregate_index))
                .collect::<Result<_>>()?,
        )),
        Expression::Map(values) => Ok(Expression::Map(
            values
                .iter()
                .map(|(name, value)| Ok((name.clone(), recurse(value, bindings, aggregate_index)?)))
                .collect::<Result<_>>()?,
        )),
        Expression::MapProjection { source, items } => Ok(Expression::MapProjection {
            source: Box::new(recurse(source, bindings, aggregate_index)?),
            items: items
                .iter()
                .map(|item| match item {
                    MapProjectionItem::Entry(name, value) => Ok(MapProjectionItem::Entry(
                        name.clone(),
                        recurse(value, bindings, aggregate_index)?,
                    )),
                    _ => Ok(item.clone()),
                })
                .collect::<Result<_>>()?,
        }),
        Expression::Case {
            operand,
            alternatives,
            default,
        } => Ok(Expression::Case {
            operand: operand
                .as_deref()
                .map(|value| recurse(value, bindings, aggregate_index).map(Box::new))
                .transpose()?,
            alternatives: alternatives
                .iter()
                .map(|alternative| {
                    Ok(CaseAlternative {
                        when: recurse(&alternative.when, bindings, aggregate_index)?,
                        then: recurse(&alternative.then, bindings, aggregate_index)?,
                    })
                })
                .collect::<Result<_>>()?,
            default: default
                .as_deref()
                .map(|value| recurse(value, bindings, aggregate_index).map(Box::new))
                .transpose()?,
        }),
        Expression::ListComprehension {
            variable,
            list,
            predicate,
            projection,
        } => Ok(Expression::ListComprehension {
            variable: variable.clone(),
            list: Box::new(recurse(list, bindings, aggregate_index)?),
            predicate: predicate
                .as_deref()
                .map(|value| recurse(value, bindings, aggregate_index).map(Box::new))
                .transpose()?,
            projection: projection
                .as_deref()
                .map(|value| recurse(value, bindings, aggregate_index).map(Box::new))
                .transpose()?,
        }),
        Expression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => Ok(Expression::Reduce {
            accumulator: accumulator.clone(),
            initial: Box::new(recurse(initial, bindings, aggregate_index)?),
            variable: variable.clone(),
            list: Box::new(recurse(list, bindings, aggregate_index)?),
            expression: Box::new(recurse(expression, bindings, aggregate_index)?),
        }),
        Expression::ListPredicate {
            kind,
            variable,
            list,
            predicate,
        } => Ok(Expression::ListPredicate {
            kind: *kind,
            variable: variable.clone(),
            list: Box::new(recurse(list, bindings, aggregate_index)?),
            predicate: Box::new(recurse(predicate, bindings, aggregate_index)?),
        }),
        Expression::Function {
            name,
            distinct,
            arguments,
        } => Ok(Expression::Function {
            name: name.clone(),
            distinct: *distinct,
            arguments: arguments
                .iter()
                .map(|value| recurse(value, bindings, aggregate_index))
                .collect::<Result<_>>()?,
        }),
        Expression::Unary { operation, operand } => Ok(Expression::Unary {
            operation: *operation,
            operand: Box::new(recurse(operand, bindings, aggregate_index)?),
        }),
        Expression::Binary {
            left,
            operation,
            right,
        } => Ok(Expression::Binary {
            left: Box::new(recurse(left, bindings, aggregate_index)?),
            operation: *operation,
            right: Box::new(recurse(right, bindings, aggregate_index)?),
        }),
        Expression::IsNull {
            expression,
            negated,
        } => Ok(Expression::IsNull {
            expression: Box::new(recurse(expression, bindings, aggregate_index)?),
            negated: *negated,
        }),
        Expression::Index { expression, index } => Ok(Expression::Index {
            expression: Box::new(recurse(expression, bindings, aggregate_index)?),
            index: Box::new(recurse(index, bindings, aggregate_index)?),
        }),
        Expression::Slice {
            expression,
            start,
            end,
        } => Ok(Expression::Slice {
            expression: Box::new(recurse(expression, bindings, aggregate_index)?),
            start: start
                .as_deref()
                .map(|value| recurse(value, bindings, aggregate_index).map(Box::new))
                .transpose()?,
            end: end
                .as_deref()
                .map(|value| recurse(value, bindings, aggregate_index).map(Box::new))
                .transpose()?,
        }),
    }
}

fn aggregate_sum(values: &[ResultValue]) -> Result<ResultValue> {
    let mut integer_sum = 0_i64;
    let mut all_integer = true;
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    for value in values {
        match value {
            ResultValue::Scalar(ScalarValue::Integer(value)) if all_integer => {
                integer_sum = integer_sum.checked_add(*value).ok_or_else(|| {
                    Error::new(ErrorCode::QueryType, "integer aggregate sum overflow")
                })?;
            }
            ResultValue::Scalar(ScalarValue::Integer(value)) => {
                compensated_add(&mut sum, &mut compensation, *value as f64);
            }
            ResultValue::Scalar(ScalarValue::Float(value)) => {
                if all_integer {
                    sum = integer_sum as f64;
                    all_integer = false;
                }
                compensated_add(&mut sum, &mut compensation, value.into_inner());
            }
            _ => {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "numeric aggregate received a non-numeric value",
                ));
            }
        }
    }
    if all_integer {
        Ok(ResultValue::Scalar(ScalarValue::Integer(integer_sum)))
    } else {
        Ok(number(sum + compensation))
    }
}

fn aggregate_average(values: &[ResultValue]) -> Result<ResultValue> {
    if values.is_empty() {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    for value in values {
        compensated_add(&mut sum, &mut compensation, numeric(value)?);
    }
    Ok(number(
        (sum + compensation)
            / u64::try_from(values.len())
                .map_err(|_| Error::new(ErrorCode::ResultBudgetExceeded, "row count overflow"))?
                as f64,
    ))
}

fn aggregate_dispersion(values: &[ResultValue], function: &str) -> Result<ResultValue> {
    let sample = matches!(function, "variance" | "stdev");
    if values.is_empty() || (sample && values.len() < 2) {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    let mut count = 0_u64;
    let mut mean = 0.0_f64;
    let mut squared_deviation = 0.0_f64;
    for value in values {
        count = count.checked_add(1).ok_or_else(|| {
            Error::new(
                ErrorCode::ResultBudgetExceeded,
                "aggregate row count overflow",
            )
        })?;
        let value = numeric(value)?;
        let delta = value - mean;
        mean += delta / count as f64;
        squared_deviation += delta * (value - mean);
    }
    let denominator = if sample { count - 1 } else { count };
    let variance = (squared_deviation / denominator as f64).max(0.0);
    Ok(number(if matches!(function, "stdev" | "stdevp") {
        variance.sqrt()
    } else {
        variance
    }))
}

fn aggregate_percentile(
    values: &[ResultValue],
    percentile: f64,
    continuous: bool,
) -> Result<ResultValue> {
    validate_percentile_argument(percentile)?;
    if values.is_empty() {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    let mut numbers = values
        .iter()
        .enumerate()
        .map(|(index, value)| Ok((numeric(value)?, index)))
        .collect::<Result<Vec<_>>>()?;
    numbers.sort_by(|left, right| {
        left.0
            .total_cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
    });
    if continuous {
        let position = percentile * (numbers.len().saturating_sub(1) as f64);
        let lower = position.floor() as usize;
        let upper = position.ceil() as usize;
        let fraction = position - lower as f64;
        Ok(number(
            numbers[lower].0 + (numbers[upper].0 - numbers[lower].0) * fraction,
        ))
    } else {
        let position = if percentile == 0.0 {
            0
        } else {
            (percentile * numbers.len() as f64).ceil() as usize - 1
        };
        Ok(values[numbers[position.min(numbers.len() - 1)].1].clone())
    }
}

fn validate_percentile_argument(percentile: f64) -> Result<()> {
    if !percentile.is_finite() || !(0.0..=1.0).contains(&percentile) {
        return Err(Error::new(
            ErrorCode::QueryType,
            "NumberOutOfRange: percentile must be finite and in 0..=1",
        ));
    }
    Ok(())
}

#[inline(always)]
fn compensated_add(sum: &mut f64, compensation: &mut f64, value: f64) {
    let next = *sum + value;
    *compensation += if sum.abs() >= value.abs() {
        (*sum - next) + value
    } else {
        (value - next) + *sum
    };
    *sum = next;
}

fn sort_rows(
    mut rows: Vec<Row>,
    items: &[SortItem],
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    check_execution(context)?;
    if materialized_value_rows_are_ordered(&rows, items, context)? {
        return Ok(rows);
    }
    #[cfg(feature = "legacy-graph")]
    if let Some(positions) = resident_sort_positions(&rows, items, None, state, context)? {
        return reorder_rows(rows, &positions);
    }
    let mut keyed = Vec::with_capacity(rows.len());
    for (index, row) in rows.drain(..).enumerate() {
        if index & 4095 == 0 {
            check_execution(context)?;
        }
        let keys = items
            .iter()
            .map(|item| evaluate_state(&item.expression, &row, state, context))
            .collect::<Result<Vec<_>>>()?;
        keyed.push((keys, row));
    }
    keyed.sort_by(|(left, _), (right, _)| compare_sort_keys(left, right, items));
    check_execution(context)?;
    Ok(keyed.into_iter().map(|(_, row)| row).collect())
}

/// Proves the common projected-alias case is already in the requested order without cloning,
/// encoding, sorting, or rebuilding rows. A false result is only a fast-path miss: every shape
/// not proven here continues through the ordinary resident or CPU sort below.
fn materialized_value_rows_are_ordered(
    rows: &[Row],
    items: &[SortItem],
    context: &ExecutionContext<'_>,
) -> Result<bool> {
    let [item] = items else {
        return Ok(false);
    };
    let Expression::Variable(variable) = &item.expression else {
        return Ok(false);
    };
    let mut previous = None;
    for (position, row) in rows.iter().enumerate() {
        if position.is_multiple_of(4096) {
            check_execution(context)?;
        }
        let Some(BindingValue::Value(value)) = row.get(variable) else {
            return Ok(false);
        };
        if let Some(prior) = previous
            && compare_sort_keys(
                std::slice::from_ref(prior),
                std::slice::from_ref(value),
                items,
            ) == Ordering::Greater
        {
            return Ok(false);
        }
        previous = Some(value);
    }
    Ok(true)
}

#[cfg(test)]
#[path = "procedure_streaming_tests.rs"]
mod procedure_streaming_tests;

#[cfg(test)]
#[path = "retrieval_tests.rs"]
mod retrieval_tests;

#[cfg(test)]
#[path = "range_scheduling_tests.rs"]
mod range_scheduling_tests;

#[cfg(test)]
#[path = "shortest_path_tests.rs"]
mod shortest_path_tests;
#[cfg(test)]
#[path = "traversal_seed_tests.rs"]
mod traversal_seed_tests;

#[cfg(test)]
#[path = "unwind_write_tests.rs"]
mod unwind_write_tests;

#[path = "canonical_trail_count.rs"]
mod canonical_trail_count;

#[cfg(test)]
#[path = "entity_count_tests.rs"]
mod entity_count_tests;

#[cfg(test)]
mod materialized_value_order_tests {
    use super::*;

    fn context(graph: &GraphStore) -> ExecutionContext<'_> {
        ExecutionContext {
            project_id: ProjectId(uuid::Uuid::nil()),
            graph,
            binding_catalog: graph.catalog(),
            prior_graph_mutations: &[],
            temporal: None,
            prior_temporal_mutations: &[],
            vector_indexes: BTreeMap::new(),
            scalar_indexes: None,
            text_embedding: None,
            parameters: BTreeMap::new(),
            bookmark: Bookmark { term: 0, index: 0 },
            mutation_revision: 1,
            resolved_time_nanos: 0,
            transaction_time_nanos: None,
            next_node_id: 1,
            next_edge_id: 1,
            predicate_versions: BTreeMap::new(),
            capabilities: BindCapabilities::default(),
            max_result_rows: 1_024,
            max_batch_rows: 1_024,
            optimizer_statistics: None,
            backend: None,
            cancellation: CancellationToken::new(),
            deadline: None,
            resolved_query_at_time_nanos: None,
        }
    }

    fn value_row(key: i64, payload: i64) -> Row {
        Row::from([
            (
                "key".to_owned(),
                BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(key))),
            ),
            (
                "payload".to_owned(),
                BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(payload))),
            ),
        ])
    }

    fn correlated_string_fixture() -> Result<GraphStore> {
        let graph = GraphStore::default();
        let code = graph.catalog().intern_label("Code")?;
        let file = graph.catalog().intern_label("File")?;
        let sid = graph.catalog().intern_property("sid")?;
        let body = graph.catalog().intern_property("body")?;
        let dirty: Arc<str> = "unrelated complete source text ".repeat(4096).into();
        for id in 1..=10_000 {
            graph.insert_node(NodeInput {
                id: NodeId(id),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![code],
                properties: vec![(body, ScalarValue::String(Arc::clone(&dirty)))],
            })?;
        }
        for (id, labels, layer, value) in [
            (10_001, vec![code, file], Layer::Observed, "dup"),
            (10_002, vec![code, file], Layer::Observed, "dup"),
            (10_003, vec![code, file], Layer::Observed, "one"),
            (10_004, vec![file], Layer::Observed, "dup"),
            (10_005, vec![code, file], Layer::Workspace, "dup"),
        ] {
            graph.insert_node(NodeInput {
                id: NodeId(id),
                layer,
                revision: 1,
                labels,
                properties: vec![(sid, ScalarValue::String(value.into()))],
            })?;
        }
        Ok(graph)
    }

    #[test]
    fn batched_unindexed_string_match_preserves_duplicates_labels_and_optional_rows() -> Result<()>
    {
        let graph = correlated_string_fixture()?;
        let before = graph.resident_bytes();
        for (matching, expected) in [
            ("MATCH (n:Code:File {sid:r.sid})", 5),
            ("OPTIONAL MATCH (n:Code:File {sid:r.sid})", 6),
            ("MATCH (n:File {sid:r.sid})", 7),
        ] {
            let mut ctx = context(&graph);
            ctx.next_node_id = 20_000;
            ctx.max_result_rows = usize::MAX;
            ctx.parameters.insert(
                "rows".into(),
                ResultValue::List(
                    ["dup", "missing", "dup", "one"]
                        .into_iter()
                        .map(|value| {
                            ResultValue::Map(BTreeMap::from([(
                                "sid".into(),
                                ResultValue::Scalar(ScalarValue::String(value.into())),
                            )]))
                        })
                        .collect(),
                ),
            );
            let output = QueryEngine.execute(
                &format!("UNWIND $rows AS r {matching} RETURN n.sid"),
                &mut ctx,
            )?;
            let rows = output
                .result
                .batches
                .iter()
                .map(|batch| batch.columns[0].values.len())
                .sum::<usize>();
            assert_eq!(rows, expected, "{matching}");
            assert!(output.graph_mutations.is_empty());
        }
        assert_eq!(graph.resident_bytes(), before);
        Ok(())
    }

    #[test]
    fn batched_unindexed_string_match_observes_prior_writes_and_cancellation() -> Result<()> {
        let graph = correlated_string_fixture()?;
        let sid = graph
            .catalog()
            .property("sid")
            .ok_or_else(|| Error::internal("missing test sid"))?;
        let mutations = [GraphMutation::SetNodeProperty {
            node: NodeId(10_003),
            property: sid,
            value: ScalarValue::String("dup".into()),
            revision: 2,
        }];
        let mut ctx = context(&graph);
        ctx.next_node_id = 20_000;
        ctx.prior_graph_mutations = &mutations;
        ctx.parameters.insert(
            "rows".into(),
            ResultValue::List(
                ["dup", "one", "dup"]
                    .into_iter()
                    .map(|value| {
                        ResultValue::Map(BTreeMap::from([(
                            "sid".into(),
                            ResultValue::Scalar(ScalarValue::String(value.into())),
                        )]))
                    })
                    .collect(),
            ),
        );
        let output = QueryEngine.execute(
            "UNWIND $rows AS r MATCH (n:Code:File {sid:r.sid}) RETURN n.sid",
            &mut ctx,
        )?;
        assert_eq!(output.result.batches[0].columns[0].values.len(), 6);
        ctx.cancellation.cancel();
        assert_eq!(
            QueryEngine
                .execute(
                    "UNWIND $rows AS r MATCH (n:Code:File {sid:r.sid}) RETURN n.sid",
                    &mut ctx
                )
                .err()
                .map(|error| error.code),
            Some(ErrorCode::Cancelled)
        );
        Ok(())
    }

    #[test]
    fn count_star_fold_preserves_null_empty_and_window_rows() -> Result<()> {
        let graph = GraphStore::default();
        let scan_context = context(&graph);
        let empty_window = Row::from([(INTERNAL_WINDOW_EMPTY.to_owned(), BindingValue::Null)]);
        let null_row = Row::from([("value".to_owned(), BindingValue::Null)]);
        assert_eq!(count_star_rows(&[], &scan_context)?, 0);
        assert_eq!(count_star_rows(&[empty_window.clone()], &scan_context)?, 0);
        assert_eq!(
            count_star_rows(&[empty_window, null_row, value_row(1, 1)], &scan_context)?,
            2
        );
        for (source, expected) in [
            ("UNWIND [] AS value RETURN count(*) AS count", vec![0]),
            (
                "UNWIND [null, 1, 1, 2] AS value \
                 RETURN count(*) AS all, count(value) AS present, count(DISTINCT value) AS unique",
                vec![4, 3, 2],
            ),
        ] {
            let mut query_context = context(&graph);
            let output = QueryEngine.execute(source, &mut query_context)?;
            let actual = output.result.batches[0]
                .columns
                .iter()
                .map(|column| column.values[0].clone())
                .collect::<Vec<_>>();
            assert_eq!(
                actual,
                expected
                    .into_iter()
                    .map(|value| ResultValue::Scalar(ScalarValue::Integer(value)))
                    .collect::<Vec<_>>()
            );
        }
        scan_context.cancellation.cancel();
        let error = count_star_rows(&[Row::new()], &scan_context)
            .expect_err("count star ignored caller cancellation");
        assert_eq!(error.code, ErrorCode::Cancelled);
        Ok(())
    }

    #[test]
    fn subsequent_statement_reads_journal_schema_without_publishing_it() -> Result<()> {
        let graph = GraphStore::default();
        let mut first = context(&graph);
        first.capabilities.write = true;
        first.capabilities.schema = true;
        let created = QueryEngine.execute(
            "CREATE (:JournalOnly {value: 7}) RETURN 1 AS created",
            &mut first,
        )?;
        assert!(graph.catalog().label("JournalOnly").is_none());
        assert!(graph.catalog().property("value").is_none());
        assert_eq!(graph.node_count(), 0);
        let mut second = context(&graph);
        second.prior_graph_mutations = &created.graph_mutations;
        let read =
            QueryEngine.execute("MATCH (n:JournalOnly) RETURN n.value AS value", &mut second)?;
        assert_eq!(read.result.batches.len(), 1);
        assert_eq!(
            read.result.batches[0].columns[0].values,
            vec![ResultValue::Scalar(ScalarValue::Integer(7))]
        );
        assert!(graph.catalog().label("JournalOnly").is_none());
        assert_eq!(graph.node_count(), 0);
        Ok(())
    }

    #[test]
    fn variable_path_start_equality_filters_before_expansion() -> Result<()> {
        let graph = GraphStore::default();
        let label = graph.catalog().intern_label("Seed")?;
        let property = graph.catalog().intern_property("value")?;
        let kind = graph.catalog().intern_relationship_type("NEXT")?;
        for id in 1..=48 {
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(id),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![label],
                properties: vec![(property, ScalarValue::Integer(id as i64 - 1))],
            })?;
        }
        let mut edge_id = 1;
        for source in 1..=48 {
            for step in [1, 2] {
                graph.insert_edge(crate::graph::EdgeInput {
                    id: EdgeId(edge_id),
                    source: NodeId(source),
                    target: NodeId((source - 1 + step) % 48 + 1),
                    relationship_type: kind,
                    layer: Layer::Observed,
                    revision: 1,
                    properties: Vec::new(),
                })?;
                edge_id += 1;
            }
        }
        let mut context = context(&graph);
        let output = QueryEngine.execute(
            "MATCH (n:Seed)-[:NEXT*1..3]->(m) WHERE n.value = 42 RETURN count(DISTINCT m)",
            &mut context,
        )?;
        assert_eq!(
            output.result.batches[0].columns[0].values,
            vec![ResultValue::Scalar(ScalarValue::Integer(6))]
        );
        let expression = Expression::Binary {
            left: Box::new(Expression::Property(
                Box::new(Expression::Variable("n".into())),
                "value".into(),
            )),
            operation: BinaryOperator::Equal,
            right: Box::new(Expression::Literal(ScalarValue::Integer(42))),
        };
        assert!(safe_start_equality(&expression, Some("n"), &context));
        assert!(!safe_start_equality(&expression, Some("m"), &context));
        Ok(())
    }

    #[test]
    fn parallel_integer_sum_preserves_ordered_prefix_overflow() -> Result<()> {
        let _control = CPU_POOL_TEST_CONTROL
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        const NODES: usize = 32769;
        let graph = GraphStore::default();
        let label = graph.catalog().intern_label("PrefixSum")?;
        let property = graph.catalog().intern_property("value")?;
        for row in 0..NODES {
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(row as u64 + 1),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![label],
                properties: vec![(property, ScalarValue::Integer(0))],
            })?;
        }
        let pool = integer_scan_pool().ok_or_else(|| Error::internal("scan pool absent"))?;
        let tasks = pool
            .workers
            .current_num_threads()
            .saturating_mul(8)
            .min(NODES / 1024);
        let boundary = NODES.div_ceil(tasks) as u64 + 1;
        let touched = [1, 2, 3, boundary, boundary + 1];
        for (changes, expected) in [
            (vec![(1, i64::MAX), (2, 1), (3, i64::MIN)], None),
            (vec![(1, i64::MIN), (2, -1), (3, i64::MAX)], None),
            (
                vec![(1, -100), (boundary, i64::MAX), (boundary + 1, 1)],
                Some(i64::MAX - 99),
            ),
            (
                vec![(1, 100), (boundary, i64::MIN), (boundary + 1, -1)],
                Some(i64::MIN + 99),
            ),
            (vec![(1, i64::MAX), (boundary, 1), (boundary + 1, -1)], None),
            (vec![(1, i64::MIN), (boundary, -1), (boundary + 1, 1)], None),
        ] {
            for id in touched {
                graph.set_node_property(NodeId(id), property, ScalarValue::Integer(0), 2)?;
            }
            for (id, value) in changes {
                graph.set_node_property(NodeId(id), property, ScalarValue::Integer(value), 2)?;
            }
            let mut context = context(&graph);
            context.max_result_rows = NODES;
            let check = |output: Result<ExecutionOutput>| -> Result<()> {
                if let Some(value) = expected {
                    assert_eq!(
                        output?.result.batches[0].columns[0].values,
                        vec![ResultValue::Scalar(ScalarValue::Integer(value))]
                    );
                } else {
                    assert!(matches!(output, Err(error) if error.code == ErrorCode::QueryType));
                }
                Ok(())
            };
            let deadline = Instant::now() + std::time::Duration::from_secs(10);
            let permit = loop {
                if let Some(permit) = pool.try_claim() {
                    break permit;
                }
                if Instant::now() >= deadline {
                    return Err(Error::internal("scan pool stayed busy"));
                }
                std::thread::yield_now();
            };
            check(QueryEngine.execute("MATCH (n:PrefixSum) RETURN sum(n.value)", &mut context))?;
            drop(permit);
            check(QueryEngine.execute("MATCH (n:PrefixSum) RETURN sum(n.value)", &mut context))?;
            check(
                QueryEngine.execute("MATCH (n:PrefixSum) RETURN sum(n.value) + 0", &mut context),
            )?;
        }
        println!("CANONICAL_PARALLEL_SUM_PREFIX_PASS");
        Ok(())
    }

    #[test]
    fn parallel_integer_average_matches_generic_wide_values_and_nulls() -> Result<()> {
        let graph = GraphStore::default();
        let label = graph.catalog().intern_label("WideAverage")?;
        let property = graph.catalog().intern_property("value")?;
        let values = [i64::MIN, i64::MAX, 1];
        for row in 0..32769_usize {
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(row as u64 + 1),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![label],
                properties: if row % 11 == 0 {
                    Vec::new()
                } else {
                    vec![(property, ScalarValue::Integer(values[row % values.len()]))]
                },
            })?;
        }
        let mut context = context(&graph);
        context.max_result_rows = 32769;
        let reduced = QueryEngine.execute(
            "MATCH (n:WideAverage) RETURN avg(n.value) AS average",
            &mut context,
        )?;
        let generic = QueryEngine.execute(
            "MATCH (n:WideAverage) RETURN avg(n.value) + 0 AS average",
            &mut context,
        )?;
        assert_eq!(reduced.result.batches, generic.result.batches);
        assert!(reduced.dependencies.entities.is_empty());
        println!("CANONICAL_PARALLEL_AVERAGE_PASS");
        Ok(())
    }

    #[test]
    fn bounded_parallel_integer_scans_match_busy_serial_and_recycled_rows() -> Result<()> {
        let _control = CPU_POOL_TEST_CONTROL
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let graph = GraphStore::default();
        let label = graph.catalog().intern_label("Parallel")?;
        let property = graph.catalog().intern_property("value")?;
        let body = graph.catalog().intern_property("body")?;
        let payload: Arc<str> = "complete owning node source text ".repeat(32768).into();
        for id in 1..=65539 {
            let mut properties = if id % 5 == 0 {
                Vec::new()
            } else {
                vec![(property, ScalarValue::Integer(id as i64 % 100))]
            };
            if id % 4096 == 0 {
                properties.push((body, ScalarValue::String(Arc::clone(&payload))));
            }
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(id),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![label],
                properties,
            })?;
        }
        for id in (1000..=65000).step_by(1000) {
            graph.delete_node(NodeId(id), true, 2)?;
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(id + 100000),
                layer: Layer::Observed,
                revision: 2,
                labels: vec![label],
                properties: vec![(property, ScalarValue::Integer(7))],
            })?;
        }
        let pool = integer_scan_pool().ok_or_else(|| Error::internal("scan pool absent"))?;
        // Other parallel tests may legitimately own this process-wide pool. Only this
        // fixture waits for its controlled admission check; production readers never retry.
        let acquisition_started = std::time::Instant::now();
        let permit = loop {
            if let Some(permit) = pool.try_claim() {
                break permit;
            }
            if acquisition_started.elapsed() > std::time::Duration::from_secs(5) {
                return Err(Error::internal(
                    "test scan pool remained busy for five seconds",
                ));
            }
            std::thread::yield_now();
        };
        assert!(pool.try_claim().is_none());
        let mut scan_context = context(&graph);
        let source = "MATCH (n:Parallel) WHERE n.value >= 30 AND n.value <= 70 RETURN count(n), count(n.value), min(n.value), max(n.value), avg(n.value), sum(n.value)";
        let bytes = graph.resident_bytes();
        let owners = Arc::strong_count(&payload);
        let serial = QueryEngine.execute(source, &mut scan_context)?;
        let grouping = "MATCH (n:Parallel) RETURN n.value AS value, count(*) AS counted";
        let serial_groups = QueryEngine.execute(grouping, &mut scan_context)?;
        drop(permit);
        let parallel = QueryEngine.execute(source, &mut scan_context)?;
        let parallel_groups = QueryEngine.execute(grouping, &mut scan_context)?;
        assert_eq!(serial_groups.result.batches, parallel_groups.result.batches);
        let group_rows = |output: &ExecutionOutput| {
            output
                .result
                .batches
                .iter()
                .flat_map(|batch| {
                    (0..batch.row_count).map(|row| {
                        batch
                            .columns
                            .iter()
                            .map(|column| column.values[row].clone())
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>()
        };
        for batch_size in [1, 7, 257, 8192] {
            scan_context.max_batch_rows = batch_size;
            let batched = QueryEngine.execute(grouping, &mut scan_context)?;
            assert_eq!(group_rows(&batched), group_rows(&serial_groups));
        }
        scan_context.max_batch_rows = 3;
        assert_eq!(
            serial_groups.dependencies.predicates,
            parallel_groups.dependencies.predicates
        );
        assert!(parallel_groups.dependencies.entities.is_empty());
        scan_context.max_result_rows = 1;
        let over_budget = QueryEngine.execute(grouping, &mut scan_context);
        assert!(matches!(over_budget, Err(error) if error.code == ErrorCode::ResultBudgetExceeded));
        scan_context.max_result_rows = 1000;
        assert_eq!(serial.result.batches, parallel.result.batches);
        assert!(parallel.dependencies.entities.is_empty());
        assert_eq!(
            serial.dependencies.predicates,
            parallel.dependencies.predicates
        );
        let reader = graph
            .node_property_reader(property)
            .ok_or_else(|| Error::internal("top ordering column missing"))?;
        let mut expected = graph
            .nodes()
            .map(|node| reader.get_integer(node))
            .collect::<Vec<_>>();
        expected.sort_by(|left, right| match (left, right) {
            (None, None) => std::cmp::Ordering::Equal,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (Some(_), None) => std::cmp::Ordering::Less,
            (Some(left), Some(right)) => left.cmp(right),
        });
        for direction in ["ASC", "DESC"] {
            if direction == "DESC" {
                expected.reverse();
            }
            for (skip, limit) in [(0, 0), (0, 17), (13, 87)] {
                let pagination = if skip == 0 {
                    String::new()
                } else {
                    format!(" SKIP {skip}")
                };
                scan_context.max_result_rows = if skip == 0 { 1000 } else { graph.node_count() };
                let source = format!(
                    "MATCH (n:Parallel) RETURN n.value AS value ORDER BY value {direction}{pagination} LIMIT {limit}"
                );
                let output = QueryEngine.execute(&source, &mut scan_context)?;
                let actual = output
                    .result
                    .batches
                    .iter()
                    .flat_map(|batch| batch.columns[0].values.iter().cloned())
                    .collect::<Vec<_>>();
                let expected = expected
                    .iter()
                    .skip(skip)
                    .take(limit)
                    .map(|value| {
                        ResultValue::Scalar(value.map_or(ScalarValue::Null, ScalarValue::Integer))
                    })
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected);
                if skip == 0 {
                    assert!(output.dependencies.entities.is_empty());
                }
            }
        }
        scan_context.max_result_rows = 1000;
        let top_source = "MATCH (n:Parallel) RETURN n.value AS value ORDER BY value ASC LIMIT 17";
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        let permit = loop {
            if let Some(permit) = pool.try_claim() {
                break permit;
            }
            if Instant::now() >= deadline {
                return Err(Error::internal("CPU pool stayed busy before Top-K"));
            }
            std::thread::yield_now();
        };
        let before = PARALLEL_TOP_REDUCTIONS.with(std::cell::Cell::get);
        let serial_top = QueryEngine.execute(top_source, &mut scan_context)?;
        assert_eq!(PARALLEL_TOP_REDUCTIONS.with(std::cell::Cell::get), before);
        drop(permit);
        loop {
            let parallel_top = QueryEngine.execute(top_source, &mut scan_context)?;
            assert_eq!(parallel_top.result.batches, serial_top.result.batches);
            assert_eq!(
                parallel_top.dependencies.predicates,
                serial_top.dependencies.predicates
            );
            assert!(parallel_top.dependencies.entities.is_empty());
            if PARALLEL_TOP_REDUCTIONS.with(std::cell::Cell::get) > before {
                break;
            }
            if Instant::now() >= deadline {
                return Err(Error::internal("parallel Top-K unavailable"));
            }
            std::thread::yield_now();
        }
        scan_context.max_result_rows = 1;
        let over_budget = QueryEngine.execute(
            "MATCH (n:Parallel) RETURN n.value AS value ORDER BY value ASC LIMIT 2",
            &mut scan_context,
        );
        assert!(matches!(over_budget, Err(error) if error.code == ErrorCode::ResultBudgetExceeded));
        scan_context.max_result_rows = 1000;
        let missing = QueryEngine.execute(
            "MATCH (n:Parallel) WHERE n.value > 1000 RETURN count(n), min(n.value), max(n.value)",
            &mut scan_context,
        )?;
        assert_eq!(
            missing.result.batches[0].columns[0].values,
            vec![ResultValue::Scalar(ScalarValue::Integer(0))]
        );
        assert_eq!(
            missing.result.batches[0].columns[1].values,
            vec![ResultValue::Scalar(ScalarValue::Null)]
        );
        let (plan, _) = prepared_plan(source, &scan_context, None)?;
        scan_context.cancellation.cancel();
        let result = stream_integer_node_aggregates(&plan, &scan_context, &mut None);
        assert!(matches!(result, Err(error) if error.code == ErrorCode::Cancelled));
        assert_eq!(graph.resident_bytes(), bytes);
        assert_eq!(Arc::strong_count(&payload), owners);
        Ok(())
    }

    #[test]
    #[ignore = "release-only million-node partition timing; acceptance gate runs explicitly"]
    fn canonical_range_partition_diagnostics() -> Result<()> {
        let graph = GraphStore::default();
        let label = graph.catalog().intern_label("Node")?;
        let value = graph.catalog().intern_property("value")?;
        let bucket = graph.catalog().intern_property("bucket")?;
        let body = graph.catalog().intern_property("body")?;
        let relationship = graph.catalog().intern_relationship_type("R")?;
        const NODES: u64 = 1_000_000;
        for row in 0..NODES {
            let mut properties = vec![
                (
                    value,
                    ScalarValue::Integer(
                        i64::try_from(row % 1000)
                            .map_err(|error| Error::internal(error.to_string()))?,
                    ),
                ),
                (
                    bucket,
                    ScalarValue::Integer(
                        i64::try_from(row % 64)
                            .map_err(|error| Error::internal(error.to_string()))?,
                    ),
                ),
            ];
            if row % 10_000 == 0 {
                properties.push((body, ScalarValue::String("x".repeat(2048).into())));
            }
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(row + 1),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![label],
                properties,
            })?;
        }
        for row in 0..NODES {
            for step in 1..=4 {
                graph.insert_edge(crate::graph::EdgeInput {
                    id: EdgeId(row * 4 + step),
                    source: NodeId(row + 1),
                    target: NodeId((row + step * 7919) % NODES + 1),
                    relationship_type: relationship,
                    layer: Layer::Observed,
                    revision: 1,
                    properties: Vec::new(),
                })?;
            }
        }
        let mut scan_context = context(&graph);
        let source = "MATCH (n:Node) WHERE n.value >= 400 AND n.value < 600 RETURN count(n)";
        for _ in 0..2 {
            QueryEngine.execute(source, &mut scan_context)?;
        }
        INTEGER_SCAN_DIAGNOSTICS.store(true, AtomicOrdering::Relaxed);
        let result = (|| -> Result<()> {
            for query in 0..3 {
                let started = std::time::Instant::now();
                let output = QueryEngine.execute(source, &mut scan_context)?;
                assert_eq!(
                    output.result.batches[0].columns[0].values,
                    vec![ResultValue::Scalar(ScalarValue::Integer(200_000))]
                );
                eprintln!(
                    "SCAN_QUERY query={query} elapsed_us={} count=200000",
                    started.elapsed().as_micros()
                );
            }
            Ok(())
        })();
        INTEGER_SCAN_DIAGNOSTICS.store(false, AtomicOrdering::Relaxed);
        result?;
        eprintln!("CANONICAL_RANGE_PARTITION_DIAGNOSTICS_PASS");
        Ok(())
    }

    #[test]
    fn temporal_qualified_clocks_execute_every_family_and_preserve_null() -> Result<()> {
        let graph = GraphStore::default();
        let mut context = context(&graph);
        context.resolved_time_nanos = 86_400_000_000_000;
        context.transaction_time_nanos = Some(0);
        for family in ["date", "localtime", "time", "localdatetime", "datetime"] {
            for clock in ["transaction", "statement", "realtime"] {
                let query = format!(
                    "RETURN {family}.{clock}('UTC') AS current, {family}.{clock}(null) AS absent"
                );
                let output = QueryEngine.execute(&query, &mut context)?;
                let columns = &output.result.batches[0].columns;
                assert_eq!(columns[0].values.len(), 1, "{query}");
                assert!(
                    !matches!(columns[0].values[0], ResultValue::Scalar(ScalarValue::Null)),
                    "{query}"
                );
                assert_eq!(
                    columns[1].values,
                    vec![ResultValue::Scalar(ScalarValue::Null)],
                    "{query}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn temporal_qualified_clock_timezones_and_clock_boundaries_are_distinct() -> Result<()> {
        let graph = GraphStore::default();
        let mut context = context(&graph);
        context.resolved_time_nanos = 86_400_000_000_000;
        context.transaction_time_nanos = Some(0);
        let before = chrono::Utc::now().timestamp();
        let output = QueryEngine.execute("RETURN datetime.transaction('UTC'), datetime.statement('UTC'), date.statement('-01:00'), localdatetime.transaction('+01:00'), time.statement('America/Los_Angeles'), datetime.realtime()", &mut context)?;
        let after = chrono::Utc::now().timestamp();
        let columns = &output.result.batches[0].columns;
        assert_eq!(
            columns[0].values,
            vec![ResultValue::Scalar(ScalarValue::ZonedDateTime {
                seconds: 0,
                nanos: 0,
                timezone: Arc::from("UTC")
            })]
        );
        assert_eq!(
            columns[1].values,
            vec![ResultValue::Scalar(ScalarValue::ZonedDateTime {
                seconds: 86_400,
                nanos: 0,
                timezone: Arc::from("UTC")
            })]
        );
        assert_eq!(
            columns[2].values,
            vec![ResultValue::Scalar(ScalarValue::Date(0))]
        );
        assert_eq!(
            columns[3].values,
            vec![ResultValue::Scalar(ScalarValue::LocalDateTime {
                seconds: 3_600,
                nanos: 0
            })]
        );
        assert_eq!(
            columns[4].values,
            vec![ResultValue::Scalar(ScalarValue::ZonedTime {
                nanos: 57_600_000_000_000,
                offset_seconds: -28_800
            })]
        );
        assert!(
            matches!(&columns[5].values[0], ResultValue::Scalar(ScalarValue::ZonedDateTime { seconds, .. }) if *seconds >= before && *seconds <= after)
        );
        context.resolved_time_nanos += 86_400_000_000_000;
        let changed = QueryEngine.execute(
            "RETURN datetime.transaction().epochSeconds, datetime.statement().epochSeconds",
            &mut context,
        )?;
        assert_eq!(
            changed.result.batches[0].columns[0].values,
            vec![ResultValue::Scalar(ScalarValue::Integer(0))]
        );
        assert_eq!(
            changed.result.batches[0].columns[1].values,
            vec![ResultValue::Scalar(ScalarValue::Integer(172_800))]
        );
        for query in [
            "RETURN datetime.statement('invalid/timezone')",
            "RETURN time.realtime('+27:00')",
        ] {
            assert!(QueryEngine.execute(query, &mut context).is_err(), "{query}");
        }
        Ok(())
    }

    #[test]
    fn canonical_cpu_automatic_semantic_search_dispatches_eligible_ann() -> Result<()> {
        let graph = GraphStore::default();
        let vectors = VectorIndex::new(2, crate::graph::Similarity::Cosine)?;
        for id in 1..=80 {
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(id),
                layer: Layer::Observed,
                revision: 1,
                labels: Vec::new(),
                properties: Vec::new(),
            })?;
            vectors.upsert(id, &[1.0, id as f32 / 80.0], 1)?;
        }
        let ann = IvfPqIndex::build(
            &vectors,
            crate::graph::IvfPqConfig {
                coarse_centroids: 4,
                subquantizers: 1,
                bits_per_code: 2,
                probes: 4,
                candidate_budget: 16,
                iterations: 2,
                ..crate::graph::IvfPqConfig::default()
            },
        )?;
        let mut scan_context = context(&graph);
        scan_context.vector_indexes.insert(
            crate::graph::SEMANTIC_NODE_INDEX.into(),
            VectorSearchSource {
                property: crate::graph::SEMANTIC_NODE_PROPERTY,
                exact: &vectors,
                approximate: Some(&ann),
                profile_hash: [0; 32],
            },
        );
        scan_context
            .parameters
            .insert("query".into(), ResultValue::Vector(vec![1.0, 0.0]));
        let output = QueryEngine.execute("SEARCH entity IN (EMBEDDING INDEX semantic_nodes FOR VECTOR $query LIMIT 2) SCORE AS score RETURN entity, score", &mut scan_context)?;
        assert_eq!(
            output
                .result
                .batches
                .iter()
                .map(|batch| batch.row_count)
                .sum::<usize>(),
            2
        );
        assert_eq!(output.vector_searches.len(), 1);
        assert_eq!(
            output.vector_searches[0].access,
            ResidentVectorAccess::IvfPq
        );
        assert_eq!(output.vector_searches[0].candidate_budget, 16);
        assert_eq!(
            output.vector_searches[0].build_generation,
            ann.build_generation()
        );
        assert!(scan_context.backend.is_none());
        Ok(())
    }

    #[test]
    fn streaming_integer_aggregates_preserve_null_empty_filter_and_dependencies() -> Result<()> {
        let graph = GraphStore::default();
        let label = graph.catalog().intern_label("Streamed")?;
        let property = graph.catalog().intern_property("value")?;
        for (id, value) in [
            (1, ScalarValue::Integer(1)),
            (2, ScalarValue::Null),
            (3, ScalarValue::Integer(3)),
        ] {
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(id),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![label],
                properties: vec![(property, value)],
            })?;
        }
        let mut context = context(&graph);
        let output=QueryEngine.execute("MATCH (n:Streamed) WHERE n.value >= 2 RETURN count(n), sum(n.value), avg(n.value), min(n.value), max(n.value)",&mut context)?;
        let actual = output.result.batches[0]
            .columns
            .iter()
            .map(|column| column.values[0].clone())
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            vec![
                ResultValue::Scalar(ScalarValue::Integer(1)),
                ResultValue::Scalar(ScalarValue::Integer(3)),
                number(3.0),
                ResultValue::Scalar(ScalarValue::Integer(3)),
                ResultValue::Scalar(ScalarValue::Integer(3))
            ]
        );
        assert!(output.dependencies.entities.is_empty());
        assert!(!output.dependencies.predicates.is_empty());
        assert!(
            output
                .dependencies
                .predicates
                .values()
                .all(|version| *version == context.bookmark.index)
        );
        let filtered = QueryEngine.execute(
            "MATCH (n:Streamed) WHERE n.value >= 1 AND n.value < 3 RETURN count(n.value), count(n), sum(n.value)",
            &mut context,
        )?;
        assert!(filtered.dependencies.entities.is_empty());
        assert_eq!(
            filtered.result.batches[0]
                .columns
                .iter()
                .map(|column| column.values[0].clone())
                .collect::<Vec<_>>(),
            vec![ResultValue::Scalar(ScalarValue::Integer(1)); 3]
        );
        let source = "MATCH (n:Streamed) WHERE n.value >= 1 RETURN sum(n.value)";
        let (mut plan, _) = prepared_plan(source, &context, None)?;
        for dependency in &plan.dependencies {
            context.predicate_versions.insert(dependency.clone(), 17);
        }
        let fenced = stream_integer_node_aggregates(&plan, &context, &mut None)?
            .ok_or_else(|| Error::internal("integer scan did not use fence"))?;
        assert!(
            fenced
                .dependencies
                .predicates
                .values()
                .all(|version| *version == 17)
        );
        std::sync::Arc::make_mut(&mut plan).dependencies.clear();
        assert!(stream_integer_node_aggregates(&plan, &context, &mut None)?.is_none());
        let output=QueryEngine.execute("MATCH (n:Streamed) WHERE n.value > 100 RETURN count(n), sum(n.value), avg(n.value), min(n.value), max(n.value)",&mut context)?;
        let actual = output.result.batches[0]
            .columns
            .iter()
            .map(|column| column.values[0].clone())
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            vec![
                ResultValue::Scalar(ScalarValue::Integer(0)),
                ResultValue::Scalar(ScalarValue::Integer(0)),
                ResultValue::Scalar(ScalarValue::Null),
                ResultValue::Scalar(ScalarValue::Null),
                ResultValue::Scalar(ScalarValue::Null)
            ]
        );
        graph.set_node_property(NodeId(1), property, ScalarValue::Integer(i64::MAX), 2)?;
        let error = QueryEngine
            .execute("MATCH (n:Streamed) RETURN sum(n.value)", &mut context)
            .err()
            .ok_or_else(|| Error::internal("integer overflow accepted"))?;
        assert_eq!(error.code, ErrorCode::QueryType);
        assert!(error.message.contains("overflow"));
        Ok(())
    }

    #[test]
    fn streaming_distinct_integer_count_ignores_nulls_and_keeps_filter_fences() -> Result<()> {
        let graph = GraphStore::default();
        let label = graph.catalog().intern_label("DistinctInteger")?;
        let property = graph.catalog().intern_property("value")?;
        for (index, value) in [
            ScalarValue::Integer(1),
            ScalarValue::Integer(1),
            ScalarValue::Null,
            ScalarValue::Integer(3),
        ]
        .into_iter()
        .enumerate()
        {
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(index as u64 + 1),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![label],
                properties: vec![(property, value)],
            })?;
        }
        let context = context(&graph);
        for (filter, expected) in [
            ("", 2),
            (" WHERE n.value >= 2 AND n.value < 4", 1),
            (" WHERE n.value > 9", 0),
        ] {
            let source = format!(
                "MATCH (n:DistinctInteger){filter} RETURN count(DISTINCT n.value) AS count"
            );
            let (plan, _) = prepared_plan(&source, &context, None)?;
            let output = stream_integer_node_aggregates(&plan, &context, &mut None)?
                .ok_or_else(|| Error::internal("distinct scalar did not stream"))?;
            assert_eq!(
                output.result.batches[0].columns[0].values,
                vec![ResultValue::Scalar(ScalarValue::Integer(expected))]
            );
            assert!(output.dependencies.entities.is_empty());
            assert!(!output.dependencies.predicates.is_empty());
        }
        graph.set_node_property(NodeId(1), property, ScalarValue::String("mixed".into()), 2)?;
        let source = "MATCH (n:DistinctInteger) RETURN count(DISTINCT n.value) AS count";
        let (plan, _) = prepared_plan(source, &context, None)?;
        assert!(stream_integer_node_aggregates(&plan, &context, &mut None)?.is_none());
        Ok(())
    }

    #[test]
    fn bounded_integer_groups_and_top_results_use_current_cells() -> Result<()> {
        let graph = GraphStore::default();
        let label = graph.catalog().intern_label("Bounded")?;
        let property = graph.catalog().intern_property("value")?;
        for (id, value) in [
            (1, ScalarValue::Integer(3)),
            (2, ScalarValue::Integer(1)),
            (3, ScalarValue::Null),
            (4, ScalarValue::Integer(3)),
            (5, ScalarValue::Integer(i64::MIN)),
            (6, ScalarValue::Integer(i64::MAX)),
        ] {
            graph.insert_node(crate::graph::NodeInput {
                id: NodeId(id),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![label],
                properties: vec![(property, value)],
            })?;
        }
        let context = context(&graph);
        let source = "MATCH (n:Bounded) RETURN n.value AS bucket, count(*) AS count";
        let (plan, _) = prepared_plan(source, &context, None)?;
        let output = stream_bounded_integer_nodes(&plan, &context, &mut None)?
            .ok_or_else(|| Error::internal(format!("group shape missed: {plan:?}")))?;
        assert!(output.dependencies.entities.is_empty());
        assert!(!output.dependencies.predicates.is_empty());
        let batch = &output.result.batches[0];
        let actual = (0..batch.row_count)
            .map(|row| {
                let key = match &batch.columns[0].values[row] {
                    ResultValue::Scalar(ScalarValue::Integer(value)) => Some(*value),
                    _ => None,
                };
                let count = match &batch.columns[1].values[row] {
                    ResultValue::Scalar(ScalarValue::Integer(value)) => *value,
                    _ => 0,
                };
                (key, count)
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            actual,
            BTreeMap::from([
                (None, 1),
                (Some(i64::MIN), 1),
                (Some(1), 1),
                (Some(3), 2),
                (Some(i64::MAX), 1)
            ])
        );
        for (direction, expected) in [
            (
                "ASC",
                vec![ScalarValue::Integer(i64::MIN), ScalarValue::Integer(1)],
            ),
            (
                "DESC",
                vec![ScalarValue::Null, ScalarValue::Integer(i64::MAX)],
            ),
        ] {
            let source = format!(
                "MATCH (n:Bounded) RETURN n.value AS value ORDER BY value {direction} LIMIT 2"
            );
            let (plan, _) = prepared_plan(&source, &context, None)?;
            let output = stream_bounded_integer_nodes(&plan, &context, &mut None)?
                .ok_or_else(|| Error::internal(format!("top shape missed: {plan:?}")))?;
            assert_eq!(
                output.result.batches[0].columns[0].values,
                expected
                    .into_iter()
                    .map(ResultValue::Scalar)
                    .collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    fn key_order(ascending: bool) -> SortItem {
        SortItem {
            expression: Expression::Variable("key".to_owned()),
            ascending,
        }
    }

    #[test]
    fn recognizes_ascending_and_descending_materialized_alias_order() -> Result<()> {
        let graph = GraphStore::default();
        let context = context(&graph);
        let ascending = [value_row(1, 10), value_row(2, 20), value_row(3, 30)];
        assert!(materialized_value_rows_are_ordered(
            &ascending,
            &[key_order(true)],
            &context,
        )?);

        let descending = [value_row(3, 30), value_row(2, 20), value_row(1, 10)];
        assert!(materialized_value_rows_are_ordered(
            &descending,
            &[key_order(false)],
            &context,
        )?);
        Ok(())
    }

    #[test]
    fn rejects_an_inversion_without_reordering_rows() -> Result<()> {
        let graph = GraphStore::default();
        let context = context(&graph);
        let rows = [value_row(1, 10), value_row(3, 30), value_row(2, 20)];
        assert!(!materialized_value_rows_are_ordered(
            &rows,
            &[key_order(true)],
            &context,
        )?);
        Ok(())
    }

    #[test]
    fn equal_keys_preserve_input_stability() -> Result<()> {
        let graph = GraphStore::default();
        let context = context(&graph);
        let rows = [value_row(7, 10), value_row(7, 20), value_row(7, 30)];
        let before = rows.clone();
        assert!(materialized_value_rows_are_ordered(
            &rows,
            &[key_order(true)],
            &context,
        )?);
        assert_eq!(rows, before);
        Ok(())
    }

    #[test]
    fn declines_multi_key_complex_expression_and_non_value_bindings() -> Result<()> {
        let graph = GraphStore::default();
        let context = context(&graph);
        let rows = [value_row(1, 10), value_row(2, 20)];
        assert!(!materialized_value_rows_are_ordered(
            &rows,
            &[key_order(true), key_order(true)],
            &context,
        )?);
        assert!(!materialized_value_rows_are_ordered(
            &rows,
            &[SortItem {
                expression: Expression::Literal(ScalarValue::Integer(1)),
                ascending: true,
            }],
            &context,
        )?);

        let non_value = [Row::from([("key".to_owned(), BindingValue::Node(0))])];
        assert!(!materialized_value_rows_are_ordered(
            &non_value,
            &[key_order(true)],
            &context,
        )?);
        Ok(())
    }

    #[test]
    fn propagates_cancellation_and_deadline() {
        let graph = GraphStore::default();
        let rows = [value_row(1, 10)];

        let cancelled = context(&graph);
        cancelled.cancellation.cancel();
        let error = materialized_value_rows_are_ordered(&rows, &[key_order(true)], &cancelled)
            .expect_err("cancelled orderedness proof must stop");
        assert_eq!(error.code, ErrorCode::Cancelled);

        let mut expired = context(&graph);
        expired.deadline = Some(Instant::now());
        let error = materialized_value_rows_are_ordered(&rows, &[key_order(true)], &expired)
            .expect_err("expired orderedness proof must stop");
        assert_eq!(error.code, ErrorCode::DeadlineExceeded);
    }
}

fn top_k_rows(
    rows: Vec<Row>,
    items: &[SortItem],
    limit: usize,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    check_execution(context)?;
    if limit == 0 || rows.is_empty() {
        return Ok(Vec::new());
    }
    #[cfg(feature = "legacy-graph")]
    if let Some(positions) = resident_sort_positions(&rows, items, Some(limit), state, context)? {
        return reorder_rows(rows, &positions);
    }
    let mut keyed = Vec::with_capacity(rows.len());
    for (position, row) in rows.into_iter().enumerate() {
        if position & 4095 == 0 {
            check_execution(context)?;
        }
        let keys = items
            .iter()
            .map(|item| evaluate_state(&item.expression, &row, state, context))
            .collect::<Result<Vec<_>>>()?;
        keyed.push((keys, position, row));
    }
    let compare = |left: &(Vec<ResultValue>, usize, Row),
                   right: &(Vec<ResultValue>, usize, Row)| {
        compare_sort_keys(&left.0, &right.0, items).then_with(|| left.1.cmp(&right.1))
    };
    if limit < keyed.len() {
        keyed.select_nth_unstable_by(limit, compare);
        keyed.truncate(limit);
    }
    keyed.sort_unstable_by(compare);
    check_execution(context)?;
    Ok(keyed.into_iter().map(|(_, _, row)| row).collect())
}

fn compare_sort_keys(left: &[ResultValue], right: &[ResultValue], items: &[SortItem]) -> Ordering {
    for ((left, right), item) in left.iter().zip(right).zip(items) {
        let order = total_compare(left, right);
        if order != Ordering::Equal {
            return if item.ascending {
                order
            } else {
                order.reverse()
            };
        }
    }
    Ordering::Equal
}

fn temporal_history(
    rows: Vec<Row>,
    history: &HistoryClause,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let temporal = &state.temporal;
    let property = state
        .graph
        .property(&history.target.property)
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "temporal property is unknown"))?;
    let mut output = Vec::new();
    for row in rows {
        let from = timestamp_nanos(&evaluate_state(&history.from, &row, state, context)?)?;
        let to = timestamp_nanos(&evaluate_state(&history.to, &row, state, context)?)?;
        let binding = row
            .get(&history.target.variable)
            .ok_or_else(|| Error::new(ErrorCode::QueryType, "HISTORY target is missing"))?;
        let (kind, id, target) = temporal_target_for_binding(binding, property, state)?;
        let target = target.ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "HISTORY property is not declared temporal for the entity target",
            )
        })?;
        for sample in temporal.history(kind, target, id, property, from, to, state.revision)? {
            let mut next = row.clone();
            next.insert(
                history.variable.clone(),
                BindingValue::Value(sample_result(&sample)),
            );
            output.push(next);
        }
    }
    Ok(output)
}

fn temporal_window(
    rows: Vec<Row>,
    window: &WindowClause,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let reference = rows.first().cloned().unwrap_or_default();
    let spec = resolved_window_spec(window, &reference, state, context)?;
    let timed_rows = rows
        .into_iter()
        .map(|row| {
            let time = timestamp_nanos(&evaluate_state(
                &window.event_expression,
                &row,
                state,
                context,
            )?)?;
            Ok((time, row))
        })
        .collect::<Result<Vec<_>>>()?;
    let Some(minimum) = timed_rows.iter().map(|(time, _)| *time).min() else {
        return Ok(Vec::new());
    };
    let maximum = timed_rows
        .iter()
        .map(|(time, _)| *time)
        .max()
        .unwrap_or(minimum)
        .checked_add(1)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "WINDOW time range overflow"))?;
    let boundaries = TemporalStore::window_boundaries(minimum, maximum, &spec)?;
    let mut output = Vec::new();
    for (start, end) in boundaries {
        let before = output.len();
        for (time, row) in &timed_rows {
            if *time >= start && *time < end {
                let mut row = row.clone();
                bind_bucket(&mut row, &window.variable, start, end);
                output.push(row);
            }
        }
        if spec.emit_empty && output.len() == before {
            let mut row = Row::new();
            bind_bucket(&mut row, &window.variable, start, end);
            row.insert(INTERNAL_WINDOW_EMPTY.to_owned(), BindingValue::Null);
            output.push(row);
        }
    }
    Ok(output)
}

fn temporal_history_window(
    rows: Vec<Row>,
    history: &HistoryClause,
    window: &WindowClause,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let property = state
        .graph
        .property(&history.target.property)
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "temporal property is unknown"))?;
    let mut output = Vec::new();
    for row in rows {
        let from = timestamp_nanos(&evaluate_state(&history.from, &row, state, context)?)?;
        let to = timestamp_nanos(&evaluate_state(&history.to, &row, state, context)?)?;
        let binding = row
            .get(&history.target.variable)
            .ok_or_else(|| Error::new(ErrorCode::QueryType, "HISTORY target is missing"))?;
        let (kind, id, target) = temporal_target_for_binding(binding, property, state)?;
        let target = target.ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "HISTORY property is not declared temporal for the entity target",
            )
        })?;
        let samples =
            state
                .temporal
                .history(kind, target, id, property, from, to, state.revision)?;
        let spec = resolved_window_spec(window, &row, state, context)?;
        for (start, end) in TemporalStore::window_boundaries(from, to, &spec)? {
            let before = output.len();
            for sample in &samples {
                if sample.event_time_nanos >= start && sample.event_time_nanos < end {
                    let mut next = row.clone();
                    next.insert(
                        history.variable.clone(),
                        BindingValue::Value(sample_result(sample)),
                    );
                    bind_bucket(&mut next, &window.variable, start, end);
                    output.push(next);
                }
            }
            if spec.emit_empty && output.len() == before {
                let mut next = row.clone();
                next.insert(history.variable.clone(), BindingValue::Null);
                bind_bucket(&mut next, &window.variable, start, end);
                next.insert(INTERNAL_WINDOW_EMPTY.to_owned(), BindingValue::Null);
                output.push(next);
            }
        }
    }
    Ok(output)
}

fn resolved_window_spec(
    window: &WindowClause,
    row: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<crate::graph::WindowSpec> {
    let width = duration_nanos(&evaluate_state(&window.width, row, state, context)?)?;
    let every = match &window.every {
        Some(value) => duration_nanos(&evaluate_state(value, row, state, context)?)?,
        None => width,
    };
    let mut spec = if window.kind == WindowSyntax::Tumbling {
        crate::graph::WindowSpec::tumbling(width)
    } else {
        crate::graph::WindowSpec::hopping(width, every)
    };
    spec.emit_empty = window.emit_empty;
    spec.timezone.clone_from(&window.timezone);
    if let Some(align) = &window.align {
        spec.align_nanos = timestamp_nanos(&evaluate_state(align, row, state, context)?)?;
    }
    Ok(spec)
}

fn sample_result(sample: &TemporalSample) -> ResultValue {
    ResultValue::Map(BTreeMap::from([
        (
            "time".to_owned(),
            ResultValue::Scalar(ScalarValue::Integer(sample.event_time_nanos)),
        ),
        (
            "value".to_owned(),
            ResultValue::Scalar(sample.value.clone()),
        ),
    ]))
}

fn bind_bucket(row: &mut Row, variable: &str, start: i64, end: i64) {
    row.insert(
        variable.to_owned(),
        BindingValue::Value(ResultValue::Map(BTreeMap::from([
            (
                "start".to_owned(),
                ResultValue::Scalar(ScalarValue::Integer(start)),
            ),
            (
                "end".to_owned(),
                ResultValue::Scalar(ScalarValue::Integer(end)),
            ),
        ]))),
    );
}

fn vector_search(
    rows: Vec<Row>,
    search: &SearchClause,
    access: VectorAccessPath,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let input = match &search.input {
        SearchInput::Text(value) | SearchInput::HybridText(value) | SearchInput::Vector(value) => {
            value
        }
    };
    if rows.iter().all(|row| {
        matches!(
            row.get(&search.variable),
            Some(BindingValue::Node(_) | BindingValue::Relationship(_))
        )
    }) && super::optimizer::expression_variables(input).is_empty()
        && super::optimizer::expression_variables(&search.limit).is_empty()
    {
        let names = if search.index == crate::graph::SEMANTIC_INDEX {
            vec![
                crate::graph::SEMANTIC_NODE_INDEX,
                crate::graph::SEMANTIC_RELATIONSHIP_INDEX,
            ]
        } else {
            vec![search.index.as_str()]
        };
        let mut hits = Vec::new();
        for name in names {
            let relationship = context.vector_indexes.get(name).is_some_and(|source| {
                source.property == crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY
            });
            let mut allowed = rows
                .iter()
                .filter_map(|row| match row.get(&search.variable) {
                    Some(BindingValue::Node(dense)) if !relationship => {
                        state.graph.node_dense(*dense).map(|node| node.id().0)
                    }
                    Some(BindingValue::Relationship(dense)) if relationship => {
                        state.graph.edge_dense(*dense).map(|edge| edge.id().0)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            if allowed.is_empty() {
                continue;
            }
            allowed.sort_unstable();
            allowed.dedup();
            let mut selected = search.clone();
            selected.index = name.to_owned();
            hits.extend(vector_search_with_selection(
                vec![Row::new()],
                &selected,
                access,
                None,
                Some(&allowed),
                state,
                context,
            )?);
        }
        if search.index == crate::graph::SEMANTIC_INDEX {
            sort_semantic_rows(&mut hits, search, context);
            hits.truncate(evaluate_non_negative_usize(
                &search.limit,
                rows.first(),
                state,
                context,
            )?);
        }
        let mut output = Vec::new();
        for hit in hits {
            for row in &rows {
                if row.get(&search.variable) == hit.get(&search.variable) {
                    let mut next = row.clone();
                    if let Some(score) = hit.get(&search.score_variable) {
                        next.insert(search.score_variable.clone(), score.clone());
                    }
                    if let Some(evidence) = &search.evidence_variable
                        && let Some(path) = hit.get(evidence)
                    {
                        next.insert(evidence.clone(), path.clone());
                    }
                    output.push(next);
                }
            }
        }
        return Ok(output);
    }
    vector_search_with_selection(rows, search, access, None, None, state, context)
}

fn vector_search_with_selection(
    rows: Vec<Row>,
    search: &SearchClause,
    access: VectorAccessPath,
    selection: Option<&crate::execution::ResidentNodePipelineRequest>,
    allowed_entities: Option<&[u64]>,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    if search.index == crate::graph::SEMANTIC_INDEX {
        let mut output = Vec::new();
        for row in rows {
            let limit = evaluate_non_negative_usize(&search.limit, Some(&row), state, context)?;
            let mut merged = Vec::new();
            for name in [
                crate::graph::SEMANTIC_NODE_INDEX,
                crate::graph::SEMANTIC_RELATIONSHIP_INDEX,
            ] {
                let mut selected = search.clone();
                selected.index = name.to_owned();
                merged.extend(vector_search_with_selection(
                    vec![row.clone()],
                    &selected,
                    VectorAccessPath::Unspecified,
                    None,
                    allowed_entities,
                    state,
                    context,
                )?);
            }
            sort_semantic_rows(&mut merged, search, context);
            merged.truncate(limit);
            output.extend(merged);
        }
        return Ok(output);
    }
    let source = context
        .vector_indexes
        .get(&search.index)
        .ok_or_else(|| Error::new(ErrorCode::IndexUnavailable, "vector index is unavailable"))?;
    let limit = evaluate_non_negative_usize(&search.limit, rows.first(), state, context)?;
    let automatic = matches!(
        source.property,
        crate::graph::SEMANTIC_NODE_PROPERTY | crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY
    );
    // Restricted relationship scope must participate in candidate selection, rather than
    // remove already-ranked hits and leave LIMIT underfilled. The backend's unfiltered ANN
    // interface cannot express a relationship-type predicate, so use canonical retrieval.
    let scoped_relationships = source.property == crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY
        && context.scalar_indexes.is_some_and(|indexes| {
            indexes.relationship_semantic_scope() != crate::graph::RelationshipSemanticScope::All
        });
    let access = if automatic {
        let ann = source.approximate.filter(|ann| {
            !source.exact.has_multi_span_owners()
                && source.exact.row_count() > ann.config().candidate_budget.saturating_mul(4)
                && limit <= ann.config().candidate_budget
                && allowed_entities.is_none()
        });
        if let Some(ann) = ann {
            VectorAccessPath::IvfPq {
                filtered_rows: source.exact.row_count() as u64,
                query_batch: 1,
                candidate_budget: ann.config().candidate_budget as u32,
                scratch_bytes: 0,
            }
        } else {
            VectorAccessPath::Unspecified
        }
    } else {
        access
    };
    let requested_access = match access {
        _ if scoped_relationships
            || search.method != super::SearchMethod::Default
            || matches!(search.input, SearchInput::HybridText(_))
            || source.exact.has_multi_span_owners() =>
        {
            ResidentVectorAccess::Exact
        }
        VectorAccessPath::IvfPq { .. } => ResidentVectorAccess::IvfPq,
        VectorAccessPath::Exact { .. } => ResidentVectorAccess::Exact,
        // The unoptimized/reference plan is always exact. IVF-PQ is legal only after the
        // optimizer records an explicit physical decision.
        VectorAccessPath::Unspecified => ResidentVectorAccess::Exact,
    };
    let mut output = Vec::new();
    for row in rows {
        check_execution(context)?;
        let limit = evaluate_non_negative_usize(&search.limit, Some(&row), state, context)?;
        let bound_owner = match row.get(&search.variable) {
            Some(BindingValue::Node(dense))
                if source.property != crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY =>
            {
                state.graph.node_dense(*dense).map(|node| node.id().0)
            }
            Some(BindingValue::Relationship(dense))
                if source.property == crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY =>
            {
                state.graph.edge_dense(*dense).map(|edge| edge.id().0)
            }
            Some(_) => continue,
            None => None,
        };
        let bound_ids = bound_owner.map(|id| [id]);
        let allowed_entities = bound_ids
            .as_ref()
            .map(|ids| ids.as_slice())
            .or(allowed_entities);
        let hybrid = matches!(&search.input, SearchInput::HybridText(_));
        let mut lexical_query = None;
        let input = match &search.input {
            SearchInput::Vector(value) => evaluate_state(value, &row, state, context)?,
            SearchInput::Text(value) | SearchInput::HybridText(value) => {
                let value = evaluate_state(value, &row, state, context)?;
                let ResultValue::Scalar(ScalarValue::String(text)) = value else {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "SEARCH FOR TEXT requires a string",
                    ));
                };
                let embedding = context.text_embedding.ok_or_else(|| {
                    Error::new(
                        ErrorCode::EmbeddingUnavailable,
                        "local embedding artifact is not active",
                    )
                })?;
                if hybrid {
                    lexical_query = Some(text.to_string());
                }
                ResultValue::Vector(embedding.embed_query(&text)?)
            }
        };
        let ResultValue::Vector(vector) = input else {
            return Err(Error::new(
                ErrorCode::QueryType,
                "SEARCH FOR VECTOR requires a vector",
            ));
        };
        let candidates = if hybrid {
            limit.saturating_mul(8)
        } else {
            limit
        };
        let explicit = search.method != super::SearchMethod::Default;
        let (mut hits, candidate_budget, build_generation, evidence_bookmark) = if explicit
            || hybrid
            || source.exact.has_multi_span_owners()
            || scoped_relationships
        {
            // A very narrow beam magnifies codec/navigation error as the corpus grows.
            // This is minimum internal candidate work, never a result or ingestion quota.
            // VectorIndex clamps scratch allocation to the live owner count.
            let retrieval_candidates = candidates.saturating_mul(8).max(512);
            let strategy = match search.method {
                super::SearchMethod::Default | super::SearchMethod::Exact => {
                    crate::graph::RetrievalStrategy::Exact
                }
                super::SearchMethod::Prefix => {
                    let generated = automatic
                        || context.scalar_indexes.is_some_and(|indexes| {
                            indexes
                                .embedding_definitions()
                                .any(|definition| definition.target_property == source.property)
                        });
                    if !generated
                        || !matches!(
                            search.input,
                            SearchInput::Text(_) | SearchInput::HybridText(_)
                        )
                        || !context.text_embedding.is_some_and(|encoder| {
                            encoder.supports_prefix_dimensions(128)
                                && encoder.profile().profile_hash == source.profile_hash
                        })
                    {
                        return Err(Error::new(
                            ErrorCode::EmbeddingProfileMismatch,
                            "PREFIX requires text search with a compatible trained embedding profile",
                        ));
                    }
                    crate::graph::RetrievalStrategy::Prefix {
                        dimensions: 128,
                        candidates: retrieval_candidates,
                    }
                }
                super::SearchMethod::Adaptive => crate::graph::RetrievalStrategy::Adaptive {
                    candidates: retrieval_candidates,
                },
                super::SearchMethod::Quantized => crate::graph::RetrievalStrategy::Quantized {
                    candidates: retrieval_candidates,
                },
            };
            let hits = source.exact.search_retrieval_cancellable(
                &vector,
                candidates,
                strategy,
                |id| {
                    allowed_entities.is_none_or(|allowed| allowed.binary_search(&id).is_ok())
                        && semantic_owner_visible(state, context, source.property, id)
                },
                &context.cancellation,
            )?;
            let candidate_budget = match search.method {
                super::SearchMethod::Default | super::SearchMethod::Exact => 0,
                _ => u32::try_from(retrieval_candidates).unwrap_or(u32::MAX),
            };
            (hits, candidate_budget, [0_u8; 32], context.bookmark)
        } else if let Some(backend) = current_backend(state, context) {
            let result = backend.search_vectors(
                &ResidentVectorQuery {
                    project: context.project_id,
                    property: source.property,
                    layers: state.read_layers,
                    selection: selection.cloned(),
                    allowed_entities: allowed_entities.map(<[u64]>::to_vec),
                    queries: vector,
                    query_count: 1,
                    limit,
                    access: requested_access,
                },
                &context.cancellation,
            )?;
            let expected_project = context.project_id;
            if result.project != expected_project
                || result.bookmark != context.bookmark
                || result.profile.profile_hash != source.profile_hash
                || result.access != requested_access
                || result.hits.len() != 1
            {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident vector evidence differs from its physical query contract",
                ));
            }
            (
                result.hits.into_iter().next().unwrap_or_default(),
                result.candidate_budget,
                result.build_generation,
                result.bookmark,
            )
        } else if requested_access == ResidentVectorAccess::IvfPq {
            let approximate = source.approximate.ok_or_else(|| {
                Error::new(
                    ErrorCode::IndexUnavailable,
                    "physical IVF-PQ access path is unavailable",
                )
            })?;
            (
                approximate.search(source.exact, &vector, limit)?,
                u32::try_from(approximate.config().candidate_budget).unwrap_or(u32::MAX),
                approximate.build_generation(),
                context.bookmark,
            )
        } else {
            (
                source.exact.exact_search_where(&vector, limit, |id| {
                    allowed_entities.is_none_or(|allowed| allowed.binary_search(&id).is_ok())
                        && semantic_owner_visible(state, context, source.property, id)
                })?,
                0,
                [0_u8; 32],
                context.bookmark,
            )
        };
        if let Some(query) = lexical_query {
            hits = hybrid_retrieval_hits(
                hits,
                &query,
                source,
                allowed_entities,
                limit,
                state,
                context,
            )?;
        }
        if hits.iter().any(|hit| !hit.score.is_finite()) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "vector search returned a non-finite exact score",
            ));
        }
        let mut visible_hits = Vec::with_capacity(hits.len());
        for hit in hits {
            check_execution(context)?;
            if !semantic_owner_visible(state, context, source.property, hit.entity_id) {
                continue;
            }
            let binding = if source.property == crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY {
                let Some(edge) = state.graph.edge(crate::EdgeId(hit.entity_id)) else {
                    continue;
                };
                state
                    .dependencies
                    .entities
                    .insert(EntityDependency::Relationship(edge.id()), edge.revision());
                BindingValue::Relationship(edge.dense())
            } else {
                let Some(node) = state.graph.node(NodeId(hit.entity_id)) else {
                    continue;
                };
                state
                    .dependencies
                    .entities
                    .insert(EntityDependency::Node(node.id()), node.revision());
                BindingValue::Node(node.dense())
            };
            if row
                .get(&search.variable)
                .is_some_and(|bound| *bound != binding)
            {
                continue;
            }
            visible_hits.push(hit);
            let mut next = row.clone();
            next.insert(search.variable.clone(), binding);
            if let Some(evidence) = &search.evidence_variable {
                let path = if source.property == crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY {
                    let Some(edge) = state.graph.edge(crate::EdgeId(hit.entity_id)) else {
                        continue;
                    };
                    let Some(start) = state.graph.node(edge.source()) else {
                        continue;
                    };
                    let Some(end) = state.graph.node(edge.target()) else {
                        continue;
                    };
                    state
                        .dependencies
                        .entities
                        .insert(EntityDependency::Node(start.id()), start.revision());
                    state
                        .dependencies
                        .entities
                        .insert(EntityDependency::Node(end.id()), end.revision());
                    BindingValue::Path {
                        nodes: vec![start.dense(), end.dense()],
                        relationships: vec![edge.dense()],
                    }
                } else {
                    let Some(node) = state.graph.node(NodeId(hit.entity_id)) else {
                        continue;
                    };
                    BindingValue::Path {
                        nodes: vec![node.dense()],
                        relationships: Vec::new(),
                    }
                };
                next.insert(evidence.clone(), path);
            }
            next.insert(
                search.score_variable.clone(),
                BindingValue::Value(ResultValue::Scalar(ScalarValue::Float(OrderedFloat(
                    f64::from(hit.score),
                )))),
            );
            output.push(next);
        }
        // Diagnostics are bounded independently of query semantics: large LIMITs and correlated
        // searches must not fail because their diagnostic trace is larger than this sample.
        if state.vector_searches.len() < 128 {
            visible_hits.truncate(4_096);
            state.vector_searches.push(VectorSearchTrace {
                index_name: search.index.clone(),
                profile_hash: source.profile_hash,
                access: requested_access,
                candidate_budget,
                build_generation,
                bookmark: evidence_bookmark,
                hits: visible_hits,
                retrieval_method: search.method,
                hybrid,
            });
        }
    }
    Ok(output)
}

/// Lexical BM25 over meaningful canonical owner text, fused with semantic ranks. Only counts,
/// lengths and IDs survive each owner visit: source text is never retained as a second corpus.
fn hybrid_retrieval_hits(
    semantic: Vec<crate::graph::VectorHit>,
    query: &str,
    source: &VectorSearchSource<'_>,
    allowed_entities: Option<&[u64]>,
    limit: usize,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<crate::graph::VectorHit>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let terms = query
        .split(|character: char| !character.is_alphanumeric())
        .filter(|term| !term.is_empty())
        .map(str::to_lowercase)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let kind = if source.property == crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY {
        crate::types::EntityKind::Relationship
    } else {
        crate::types::EntityKind::Node
    };
    let automatic = matches!(
        source.property,
        crate::graph::SEMANTIC_NODE_PROPERTY | crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY
    );
    let declared = if automatic {
        None
    } else {
        Some(context.scalar_indexes.and_then(|indexes| {
            indexes.embedding_definitions()
                .find(|definition| definition.target_property == source.property)
        }).ok_or_else(|| Error::new(
            ErrorCode::QueryType,
            "HYBRID TEXT requires an automatic semantic index or a declared text embedding index",
        ))?)
    };
    let mut document_frequency = vec![0_usize; terms.len()];
    let mut matched = Vec::<(u64, usize, Vec<usize>)>::new();
    let mut total_length = 0_usize;
    let mut documents = 0_usize;
    let mut visit = |id: u64| -> Result<()> {
        check_execution(context)?;
        if !allowed_entities.is_none_or(|allowed| allowed.binary_search(&id).is_ok())
            || !semantic_owner_visible(state, context, source.property, id)
        {
            return Ok(());
        }
        // A declared field index must not gain lexical matches from unrelated properties.
        // The borrowed statement view includes prior and current uncommitted changes.
        let load_text = || {
            if let Some(definition) = &declared {
                Ok(state
                    .graph
                    .node(NodeId(id))
                    .filter(|node| node.labels().contains(&definition.label))
                    .and_then(|node| node.property(definition.source_property))
                    .and_then(|value| match value {
                        ScalarValue::String(text) => Some(text.to_string()),
                        _ => None,
                    }))
            } else {
                crate::graph::semantic_owner_text_with_mutations(
                    context.graph,
                    context.prior_graph_mutations,
                    &state.mutations,
                    kind,
                    id,
                )
            }
        };
        let reuse = context.prior_graph_mutations.is_empty() && state.mutations.is_empty();
        #[cfg(test)]
        let reuse = reuse && retrieval_tests::LEXICAL_REUSE_ENABLED.get();
        let statistics = if reuse {
            let (revision, source_revision, target_revision) = match kind {
                crate::types::EntityKind::Node => (
                    context
                        .graph
                        .node(NodeId(id))
                        .map_or(0, |node| node.revision()),
                    0,
                    0,
                ),
                crate::types::EntityKind::Relationship => context
                    .graph
                    .edge(crate::EdgeId(id))
                    .map_or((0, 0, 0), |edge| {
                        (
                            edge.revision(),
                            context
                                .graph
                                .node(edge.source())
                                .map_or(0, |node| node.revision()),
                            context
                                .graph
                                .node(edge.target())
                                .map_or(0, |node| node.revision()),
                        )
                    }),
            };
            source.exact.lexical_document(
                id,
                [
                    source.property.0,
                    revision,
                    source_revision,
                    target_revision,
                    declared.as_ref().map_or(0, |definition| definition.label.0),
                ],
                &terms,
                load_text,
                &context.cancellation,
            )?
        } else {
            // Overlay counts are statement-local, never installed on canonical allocations.
            load_text()?
                .map(|text| {
                    crate::graph::LexicalDocument::for_query(&text, &terms, &context.cancellation)
                })
                .transpose()?
                .map(std::sync::Arc::new)
        };
        let Some(statistics) = statistics else {
            return Ok(());
        };
        let length = statistics.length();
        let frequencies: Vec<_> = terms
            .iter()
            .map(|term| statistics.frequency(term))
            .collect();
        total_length = total_length.saturating_add(length);
        documents = documents.saturating_add(1);
        if frequencies.iter().any(|frequency| *frequency > 0) {
            for (at, frequency) in frequencies.iter().enumerate() {
                if *frequency > 0 {
                    document_frequency[at] = document_frequency[at].saturating_add(1);
                }
            }
            matched.push((id, length, frequencies));
        }
        Ok(())
    };
    if !terms.is_empty() {
        match kind {
            crate::types::EntityKind::Node => {
                for owner in context.graph.nodes() {
                    visit(owner.id().0)?;
                }
            }
            crate::types::EntityKind::Relationship => {
                for owner in context.graph.edges() {
                    visit(owner.id().0)?;
                }
            }
        }
        // The canonical iterator does not contain transaction-local insertions. Visit only
        // those extra identities, retaining no graph/text copy and avoiding duplicate scoring.
        let inserted = context
            .prior_graph_mutations
            .iter()
            .chain(&state.mutations)
            .filter_map(|mutation| match (kind, mutation) {
                (crate::types::EntityKind::Node, GraphMutation::InsertNode(node))
                    if context.graph.node(node.id).is_none() =>
                {
                    Some(node.id.0)
                }
                (crate::types::EntityKind::Relationship, GraphMutation::InsertEdge(edge))
                    if context.graph.edge(edge.id).is_none() =>
                {
                    Some(edge.id.0)
                }
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        for id in inserted {
            visit(id)?;
        }
    }
    let average_length = (total_length as f64 / documents.max(1) as f64).max(1.0);
    let mut lexical = matched
        .into_iter()
        .map(|(id, length, frequencies)| {
            let score = frequencies
                .iter()
                .enumerate()
                .map(|(at, frequency)| {
                    let tf = *frequency as f64;
                    let df = document_frequency[at] as f64;
                    let idf = (1.0 + (documents as f64 - df + 0.5) / (df + 0.5)).ln();
                    idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length as f64 / average_length))
                })
                .sum::<f64>();
            (id, score)
        })
        .collect::<Vec<_>>();
    lexical.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    lexical.truncate(limit.saturating_mul(8));
    let mut fused = BTreeMap::<u64, f64>::new();
    for (rank, hit) in semantic.iter().enumerate() {
        *fused.entry(hit.entity_id).or_default() += 1.0 / (61.0 + rank as f64);
    }
    for (rank, (id, _)) in lexical.iter().enumerate() {
        *fused.entry(*id).or_default() += 1.0 / (61.0 + rank as f64);
    }
    let mut hits = fused
        .into_iter()
        .map(|(entity_id, score)| crate::graph::VectorHit {
            entity_id,
            score: score as f32,
        })
        .collect::<Vec<_>>();
    hits.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.entity_id.cmp(&right.entity_id))
    });
    hits.truncate(limit);
    Ok(hits)
}

fn sort_semantic_rows(rows: &mut [Row], search: &SearchClause, context: &ExecutionContext<'_>) {
    let ascending = !matches!(search.input, SearchInput::HybridText(_))
        && context
            .vector_indexes
            .get(crate::graph::SEMANTIC_NODE_INDEX)
            .is_some_and(|source| source.exact.similarity() == crate::graph::Similarity::Euclidean);
    rows.sort_by(|left, right| {
        let score = |row: &Row| match row.get(&search.score_variable) {
            Some(BindingValue::Value(ResultValue::Scalar(ScalarValue::Float(score)))) => score.0,
            _ => f64::NEG_INFINITY,
        };
        let order = if ascending {
            score(left).total_cmp(&score(right))
        } else {
            score(right).total_cmp(&score(left))
        };
        let owner = |row: &Row| match row.get(&search.variable) {
            Some(BindingValue::Node(dense)) => (
                0_u8,
                context
                    .graph
                    .node_dense(*dense)
                    .map_or(u64::MAX, |node| node.id().0),
            ),
            Some(BindingValue::Relationship(dense)) => (
                1_u8,
                context
                    .graph
                    .edge_dense(*dense)
                    .map_or(u64::MAX, |edge| edge.id().0),
            ),
            _ => (2_u8, u64::MAX),
        };
        order.then_with(|| owner(left).cmp(&owner(right)))
    });
}

fn semantic_owner_visible(
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    property: PropertyId,
    entity: u64,
) -> bool {
    if property == crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY {
        state.graph.edge(crate::EdgeId(entity)).is_some_and(|edge| {
            state.read_layers.contains_layer(edge.layer())
                && context.scalar_indexes.is_none_or(|indexes| {
                    state
                        .graph
                        .relationship_type_name(edge.relationship_type())
                        .is_some_and(|name| indexes.relationship_semantic_included(&name))
                })
                && [edge.source(), edge.target()].iter().all(|id| {
                    state
                        .graph
                        .node(*id)
                        .is_some_and(|node| state.read_layers.contains_layer(node.layer()))
                })
        })
    } else {
        state
            .graph
            .node(NodeId(entity))
            .is_some_and(|node| state.read_layers.contains_layer(node.layer()))
    }
}

fn call_procedure(
    rows: Vec<Row>,
    call: &CallClause,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    procedures: Option<&ProcedureCatalog>,
) -> Result<Vec<Row>> {
    check_execution(context)?;
    match validate_call(call, procedures, Some(&context.parameters))? {
        ResolvedProcedure::Builtin(signature) => {
            builtin_graph_procedure(rows, call, signature, state, context)
        }
        ResolvedProcedure::ExecutionScoped(procedure) => {
            execution_scoped_procedure(rows, call, procedure, state, context)
        }
    }
}

fn execution_scoped_procedure(
    rows: Vec<Row>,
    call: &CallClause,
    procedure: &ProcedureDefinition,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    if current_backend(state, context)
        .is_some_and(|backend| backend.kind() != crate::execution::BackendKind::Cpu)
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            format!(
                "procedure {} has no native constant-relation implementation in the active GPU execution class",
                procedure.name()
            ),
        ));
    }

    let selected_columns = selected_execution_procedure_columns(call, procedure);
    state.final_columns = selected_columns
        .iter()
        .map(|(_, alias)| alias.clone())
        .collect();
    if rows.is_empty() {
        return Ok(Vec::new());
    }

    let mut result = Vec::new();
    for (input_index, input) in rows.into_iter().enumerate() {
        if input_index & 255 == 0 {
            check_execution(context)?;
        }
        let arguments = match call.argument_mode {
            CallArgumentMode::Explicit => call
                .arguments
                .iter()
                .map(|argument| evaluate_state(argument, &input, state, context))
                .collect::<Result<Vec<_>>>()?,
            CallArgumentMode::Implicit => procedure
                .inputs()
                .iter()
                .map(|field| {
                    context.parameters.get(&field.name).cloned().ok_or_else(|| {
                        Error::new(
                            ErrorCode::QueryType,
                            format!(
                                "MissingParameter: implicit procedure argument `${}` is missing",
                                field.name
                            ),
                        )
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        };
        for output_values in procedure.execute(arguments)? {
            if result.len() >= context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "procedure result exceeds the query row budget",
                ));
            }
            let mut output = input.clone();
            for (output_index, alias) in &selected_columns {
                let value = output_values.get(*output_index).cloned().ok_or_else(|| {
                    Error::internal("typed procedure result omitted a declared output")
                })?;
                output.insert(alias.clone(), BindingValue::Value(value));
            }
            result.push(output);
        }
    }
    check_execution(context)?;
    Ok(result)
}

fn selected_execution_procedure_columns(
    call: &CallClause,
    procedure: &ProcedureDefinition,
) -> Vec<(usize, String)> {
    if call.yield_mode == CallYieldMode::Explicit {
        return call
            .yields
            .iter()
            .filter_map(|item| {
                let Expression::Variable(name) = &item.expression else {
                    return None;
                };
                procedure
                    .outputs()
                    .iter()
                    .position(|field| field.name == *name)
                    .map(|index| (index, item.alias.clone().unwrap_or_else(|| name.clone())))
            })
            .collect();
    }
    if call.yield_mode == CallYieldMode::All || call.standalone {
        return procedure
            .outputs()
            .iter()
            .enumerate()
            .map(|(index, field)| (index, field.name.clone()))
            .collect();
    }
    Vec::new()
}

fn projection_is_only_count_star(projection: &Projection) -> bool {
    !projection.distinct
        && !projection.items.is_empty()
        && projection.items.iter().all(|item| {
            matches!(&item.expression,
                Expression::Function { name, arguments, distinct: false, .. }
                if name.len() == 1 && name[0].eq_ignore_ascii_case("count")
                    && matches!(arguments.as_slice(), [Expression::Star])
            )
        })
}

/// Runs the same kernels and field conversions as a projected CALL, counting actual emitted
/// records without allocating unused intermediate binding rows. Invalid arguments, cancellation
/// and the intermediate row budget remain observable even though the terminal result has one row.
fn builtin_graph_procedure_count(
    rows: Vec<Row>,
    call: &CallClause,
    projection: &Projection,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let name = call.name.join(".").to_ascii_lowercase();
    let mut count = 0_usize;
    let mut emitted = 0_usize;
    let yields_empty_marker = call.yield_mode == CallYieldMode::Explicit
        && call
            .yields
            .iter()
            .any(|item| item.alias.as_deref() == Some(INTERNAL_WINDOW_EMPTY));
    if !rows.is_empty() {
        let (outgoing, incoming, algorithm_nodes, ordinal_by_dense) =
            state.graph.algorithm_adjacency(state.read_layers)?;
        for input in rows {
            check_execution(context)?;
            let contributes = !yields_empty_marker && !input.contains_key(INTERNAL_WINDOW_EMPTY);
            execute_graph_procedure(
                name.as_str(),
                call,
                &input,
                state,
                context,
                &outgoing,
                &incoming,
                &algorithm_nodes,
                &ordinal_by_dense,
                |_| {
                    if emitted >= context.max_result_rows {
                        return Err(Error::new(
                            ErrorCode::ResultBudgetExceeded,
                            "graph procedure result exceeds the query row budget",
                        ));
                    }
                    emitted += 1;
                    if contributes {
                        count += 1;
                    }
                    Ok(())
                },
            )?;
        }
    }
    check_execution(context)?;
    let value = integer_binding(count)?;
    let mut output = Row::new();
    let mut columns = Vec::new();
    for (index, item) in projection.items.iter().enumerate() {
        let column = item.column_name(index);
        output.insert(column.clone(), value.clone());
        if !columns.contains(&column) {
            columns.push(column);
        }
    }
    state.scope_columns = columns.iter().cloned().collect();
    state.final_columns = columns;
    Ok(vec![output])
}

#[allow(clippy::too_many_lines)]
fn builtin_graph_procedure(
    rows: Vec<Row>,
    call: &CallClause,
    signature: &ProcedureSignature,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<Row>> {
    let name = call.name.join(".").to_ascii_lowercase();
    let selected_columns = selected_procedure_columns(call, signature);
    state.final_columns = selected_columns
        .iter()
        .map(|(_, alias)| alias.clone())
        .collect();
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let active_backend = state.resident_backend.as_deref().or(context.backend);
    let adaptive_cpu = !context.capabilities.require_native_execution
        && active_backend
            .is_some_and(|backend| backend.kind() == crate::execution::BackendKind::Metal)
        && adaptive_executor_for_graph_procedure(name.as_str(), state.graph.node_count())
            == AdaptiveExecutor::Cpu;
    // Accelerated graph procedures exist only in the inactive resident stack.
    #[cfg(feature = "legacy-graph")]
    if !adaptive_cpu
        && active_backend
            .is_some_and(|backend| backend.kind() != crate::execution::BackendKind::Cpu)
    {
        let backend = current_backend(state, context).ok_or_else(|| {
            Error::new(
                ErrorCode::GpuAdmissionFailure,
                "active accelerator has no current resident graph for this graph procedure",
            )
        })?;
        if backend.kind() == crate::execution::BackendKind::Cpu {
            return Err(Error::new(
                ErrorCode::GpuAdmissionFailure,
                "active accelerator pinned a CPU resident graph for this graph procedure",
            ));
        }
        return builtin_resident_graph_procedure(
            rows,
            call,
            signature,
            name.as_str(),
            state,
            context,
            backend,
        );
    }
    let (outgoing, incoming, algorithm_nodes, ordinal_by_dense) =
        state.graph.algorithm_adjacency(state.read_layers)?;
    let selected_columns = selected_procedure_columns(call, signature);
    state.final_columns = selected_columns
        .iter()
        .map(|(_, alias)| alias.clone())
        .collect();
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    if !adaptive_cpu && let Some(backend) = current_backend(state, context) {
        let estimated_scratch = algorithm_scratch_bytes(
            algorithm_nodes.len(),
            crate::graph::AdjacencyRead::edge_count(&outgoing),
            name.as_str(),
        );
        if estimated_scratch > backend.available_query_scratch_bytes() {
            return Err(Error::retryable(
                ErrorCode::GpuAdmissionFailure,
                "graph procedure scratch exceeds available execution memory",
                Some(10),
            ));
        }
    }

    let mut result = Vec::new();
    for (input_index, input) in rows.into_iter().enumerate() {
        if input_index & 255 == 0 {
            check_execution(context)?;
        }
        execute_graph_procedure(
            name.as_str(),
            call,
            &input,
            state,
            context,
            &outgoing,
            &incoming,
            &algorithm_nodes,
            &ordinal_by_dense,
            |fields| {
                if result.len() >= context.max_result_rows {
                    return Err(Error::new(
                        ErrorCode::ResultBudgetExceeded,
                        "graph procedure result exceeds the query row budget",
                    ));
                }
                let mut output = input.clone();
                for (source, alias) in &selected_columns {
                    let value = fields
                        .iter()
                        .find_map(|(name, value)| (*name == source.as_str()).then(|| value.clone()))
                        .ok_or_else(|| Error::internal("procedure output column is absent"))?;
                    output.insert(alias.clone(), value);
                }
                result.push(output);
                Ok(())
            },
        )?;
    }
    check_execution(context)?;
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn execute_graph_procedure(
    name: &str,
    call: &CallClause,
    input: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    outgoing: &super::view::AlgorithmAdjacency<'_, '_>,
    incoming: &super::view::AlgorithmAdjacency<'_, '_>,
    algorithm_nodes: &[u32],
    ordinal_by_dense: &[u32],
    mut emit: impl FnMut(&[(&'static str, BindingValue)]) -> Result<()>,
) -> Result<()> {
    let mut emit = |fields: &[(&'static str, BindingValue)]| {
        check_execution(context)?;
        emit(fields)
    };
    match name {
        "graph.degree" => {
            for (ordinal, dense) in algorithm_nodes.iter().enumerate() {
                let ordinal = u32::try_from(ordinal).map_err(|_| {
                    Error::new(
                        ErrorCode::ResultBudgetExceeded,
                        "algorithm node ordinal space exhausted",
                    )
                })?;
                let out_degree = adjacency_degree(outgoing, ordinal)?;
                let in_degree = adjacency_degree(incoming, ordinal)?;
                emit(&[
                    ("node", BindingValue::Node(*dense)),
                    ("outDegree", integer_binding(out_degree)?),
                    ("inDegree", integer_binding(in_degree)?),
                    (
                        "degree",
                        integer_binding(out_degree.saturating_add(in_degree))?,
                    ),
                ])?;
            }
            Ok(())
        }
        "graph.bfs" => {
            let source = procedure_node_argument(
                &call.arguments[0],
                input,
                state,
                context,
                ordinal_by_dense,
            )?;
            let distances = bfs_cancellable(outgoing, source, || check_execution(context))?;
            for (ordinal, distance) in distances.into_iter().enumerate() {
                let Some(distance) = distance else { continue };
                let dense = *algorithm_nodes
                    .get(ordinal)
                    .ok_or_else(|| Error::internal("BFS returned an invalid node ordinal"))?;
                emit(&[
                    ("node", BindingValue::Node(dense)),
                    ("distance", integer_binding(distance as usize)?),
                ])?;
            }
            Ok(())
        }
        "graph.dfs" => {
            let source = procedure_node_argument(
                &call.arguments[0],
                input,
                state,
                context,
                ordinal_by_dense,
            )?;
            let order = dfs_cancellable(outgoing, source, || check_execution(context))?;
            for (position, ordinal) in order.into_iter().enumerate() {
                let dense = *algorithm_nodes
                    .get(ordinal as usize)
                    .ok_or_else(|| Error::internal("DFS returned an invalid node ordinal"))?;
                emit(&[
                    ("node", BindingValue::Node(dense)),
                    ("order", integer_binding(position)?),
                ])?;
            }
            Ok(())
        }
        "graph.shortestpath" => {
            let source = procedure_node_argument(
                &call.arguments[0],
                input,
                state,
                context,
                ordinal_by_dense,
            )?;
            let target = procedure_node_argument(
                &call.arguments[1],
                input,
                state,
                context,
                ordinal_by_dense,
            )?;
            let Some(path) =
                shortest_path_cancellable(outgoing, source, target, || check_execution(context))?
            else {
                return Ok(());
            };
            let mut neighbors = Vec::new();
            let relationships = path
                .windows(2)
                .enumerate()
                .map(|(index, pair)| {
                    if index & 1023 == 0 {
                        check_execution(context)?;
                    }
                    neighbors.clear();
                    outgoing.append_row(pair[0], &mut neighbors);
                    neighbors
                        .iter()
                        .filter_map(|&(target, edge)| (target == pair[1]).then_some(edge))
                        .min()
                        .ok_or_else(|| Error::internal("shortest path edge is absent"))
                })
                .collect::<Result<Vec<_>>>()?;
            let nodes = path
                .iter()
                .map(|ordinal| {
                    algorithm_nodes
                        .get(*ordinal as usize)
                        .copied()
                        .ok_or_else(|| Error::internal("shortest path node is absent"))
                })
                .collect::<Result<Vec<_>>>()?;
            emit(&[
                (
                    "path",
                    BindingValue::Path {
                        nodes,
                        relationships,
                    },
                ),
                ("cost", integer_binding(path.len().saturating_sub(1))?),
            ])
        }
        "graph.dijkstra" => {
            let source = procedure_node_argument(
                &call.arguments[0],
                input,
                state,
                context,
                ordinal_by_dense,
            )?;
            let weight_property = dijkstra_weight_property(call, input, state, context)?;
            let result = dijkstra_cancellable(
                outgoing,
                source,
                |edge| edge_weight(state, edge, weight_property),
                || check_execution(context),
            )?;
            for (ordinal, (cost, predecessor)) in result
                .distance
                .into_iter()
                .zip(result.predecessor)
                .enumerate()
            {
                let Some(cost) = cost else { continue };
                let dense = *algorithm_nodes
                    .get(ordinal)
                    .ok_or_else(|| Error::internal("Dijkstra returned an invalid node ordinal"))?;
                let predecessor = predecessor
                    .and_then(|ordinal| algorithm_nodes.get(ordinal as usize).copied())
                    .map_or(BindingValue::Null, BindingValue::Node);
                emit(&[
                    ("node", BindingValue::Node(dense)),
                    ("cost", float_binding(cost)),
                    ("predecessor", predecessor),
                ])?;
            }
            Ok(())
        }
        "graph.wcc" | "graph.scc" | "graph.louvain" => {
            let components = match name {
                "graph.wcc" => weakly_connected_components_cancellable(outgoing, incoming, || {
                    check_execution(context)
                })?,
                "graph.scc" => {
                    strongly_connected_components_cancellable(outgoing, incoming, || {
                        check_execution(context)
                    })?
                }
                _ => louvain_communities_cancellable(outgoing, incoming, || {
                    check_execution(context)
                })?,
            };
            let output_name = if name == "graph.louvain" {
                "community"
            } else {
                "component"
            };
            for (ordinal, component) in components.component.into_iter().enumerate() {
                let dense = *algorithm_nodes.get(ordinal).ok_or_else(|| {
                    Error::internal("component algorithm returned an invalid node ordinal")
                })?;
                emit(&[
                    ("node", BindingValue::Node(dense)),
                    (output_name, integer_binding(component as usize)?),
                ])?;
            }
            Ok(())
        }
        "graph.pagerank" => {
            let config = page_rank_config(call, input, state, context)?;
            let ranks = page_rank_cancellable(outgoing, config, || check_execution(context))?;
            for (ordinal, rank) in ranks.into_iter().enumerate() {
                let dense = *algorithm_nodes
                    .get(ordinal)
                    .ok_or_else(|| Error::internal("PageRank returned an invalid node ordinal"))?;
                emit(&[
                    ("node", BindingValue::Node(dense)),
                    ("score", float_binding(rank)),
                ])?;
            }
            Ok(())
        }
        "graph.trianglecount" => {
            let count = outgoing.node_count();
            let permit = (count >= 32768)
                .then(integer_scan_pool)
                .flatten()
                .and_then(IntegerScanPool::try_claim);
            let triangles = if let Some(permit) = permit {
                #[cfg(test)]
                PARALLEL_TRIANGLE_REDUCTIONS.with(|count| count.set(count.get() + 1));
                let tasks = permit
                    .0
                    .workers
                    .current_num_threads()
                    .saturating_mul(4)
                    .min(count.div_ceil(4096));
                let width = count.div_ceil(tasks);
                let parts = permit.0.workers.install(|| {
                    (0..tasks)
                        .into_par_iter()
                        .with_max_len(1)
                        .map(|task| {
                            triangle_count_range_cancellable(
                                outgoing,
                                incoming,
                                task * width..((task + 1) * width).min(count),
                                || check_execution(context),
                            )
                        })
                        .collect::<Result<Vec<_>>>()
                })?;
                parts.into_iter().try_fold(0_u64, |total, part| {
                    total.checked_add(part).ok_or_else(|| {
                        Error::new(ErrorCode::ResultBudgetExceeded, "triangle count overflow")
                    })
                })?
            } else {
                triangle_count_cancellable(outgoing, incoming, || check_execution(context))?
            };
            emit(&[("triangleCount", integer_binding_u64(triangles)?)])
        }
        "graph.clusteringcoefficient" => {
            let count = outgoing.node_count();
            let permit = (count >= 32768)
                .then(integer_scan_pool)
                .flatten()
                .and_then(IntegerScanPool::try_claim);
            let coefficients = if let Some(permit) = permit {
                #[cfg(test)]
                PARALLEL_CLUSTERING_REDUCTIONS.with(|count| count.set(count.get() + 1));
                let tasks = permit
                    .0
                    .workers
                    .current_num_threads()
                    .saturating_mul(4)
                    .min(count.div_ceil(4096));
                let width = count.div_ceil(tasks);
                let mut coefficients = vec![0.0; count];
                permit.0.workers.install(|| {
                    coefficients
                        .par_chunks_mut(width)
                        .enumerate()
                        .try_for_each(|(task, output)| {
                            clustering_coefficients_into_cancellable(
                                outgoing,
                                incoming,
                                task * width,
                                output,
                                || check_execution(context),
                            )
                        })
                })?;
                coefficients
            } else {
                clustering_coefficients_cancellable(outgoing, incoming, || {
                    check_execution(context)
                })?
            };
            for (ordinal, coefficient) in coefficients.into_iter().enumerate() {
                let dense = *algorithm_nodes.get(ordinal).ok_or_else(|| {
                    Error::internal("clustering coefficient returned an invalid node ordinal")
                })?;
                emit(&[
                    ("node", BindingValue::Node(dense)),
                    ("coefficient", float_binding(coefficient)),
                ])?;
            }
            Ok(())
        }
        "graph.kcore" => {
            for (ordinal, core) in
                k_core_cancellable(outgoing, incoming, || check_execution(context))?
                    .into_iter()
                    .enumerate()
            {
                let dense = *algorithm_nodes
                    .get(ordinal)
                    .ok_or_else(|| Error::internal("k-core returned an invalid node ordinal"))?;
                emit(&[
                    ("node", BindingValue::Node(dense)),
                    ("core", integer_binding(core as usize)?),
                ])?;
            }
            Ok(())
        }
        _ => Err(Error::internal(
            "validated graph procedure is not executable",
        )),
    }
}

fn selected_procedure_columns(
    call: &CallClause,
    signature: &ProcedureSignature,
) -> Vec<(String, String)> {
    if call.yield_mode == CallYieldMode::All
        || (call.standalone && call.yield_mode == CallYieldMode::Omitted)
    {
        return signature
            .outputs
            .iter()
            .map(|name| ((*name).to_owned(), (*name).to_owned()))
            .collect();
    }
    if call.yield_mode == CallYieldMode::Omitted {
        return Vec::new();
    }
    call.yields
        .iter()
        .filter_map(|item| {
            let Expression::Variable(name) = &item.expression else {
                return None;
            };
            Some((
                name.clone(),
                item.alias.clone().unwrap_or_else(|| name.clone()),
            ))
        })
        .collect()
}

fn procedure_node_argument(
    expression: &Expression,
    input: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    ordinal_by_dense: &[u32],
) -> Result<u32> {
    let value = evaluate_state(expression, input, state, context)?;
    let id = match value {
        ResultValue::Node(node) => node.id,
        ResultValue::Scalar(ScalarValue::Integer(value)) if value >= 0 => NodeId(value as u64),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "graph procedure node argument must be a node or non-negative stable node ID",
            ));
        }
    };
    let dense = state
        .graph
        .node(id)
        .filter(|node| state.read_layers.contains_layer(node.layer()))
        .map(|node| node.dense())
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "graph procedure node is not visible"))?;
    ordinal_by_dense
        .get(dense as usize)
        .copied()
        .filter(|ordinal| *ordinal != u32::MAX)
        .ok_or_else(|| Error::internal("visible graph procedure node has no algorithm ordinal"))
}

fn page_rank_config(
    call: &CallClause,
    input: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<PageRankConfig> {
    if call.arguments.is_empty() {
        return Ok(PageRankConfig::default());
    }
    let damping = numeric(&evaluate_state(&call.arguments[0], input, state, context)?)?;
    let tolerance = numeric(&evaluate_state(&call.arguments[1], input, state, context)?)?;
    let maximum = evaluate_state(&call.arguments[2], input, state, context)?;
    let ResultValue::Scalar(ScalarValue::Integer(maximum)) = maximum else {
        return Err(Error::new(
            ErrorCode::QueryType,
            "graph.pagerank maximum iterations must be an integer",
        ));
    };
    let max_iterations = usize::try_from(maximum).map_err(|_| {
        Error::new(
            ErrorCode::QueryType,
            "graph.pagerank maximum iterations must be positive",
        )
    })?;
    Ok(PageRankConfig {
        damping,
        tolerance,
        max_iterations,
    })
}

fn dijkstra_weight_property(
    call: &CallClause,
    input: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Option<PropertyId>> {
    let Some(expression) = call.arguments.get(1) else {
        return Ok(None);
    };
    let value = evaluate_state(expression, input, state, context)?;
    let ResultValue::Scalar(ScalarValue::String(name)) = value else {
        return Err(Error::new(
            ErrorCode::QueryType,
            "graph.dijkstra weight property must be a string",
        ));
    };
    state.graph.property(&name).map(Some).ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "graph.dijkstra weight property is unknown",
        )
    })
}

fn edge_weight(state: &ExecutionState<'_>, edge: u32, property: Option<PropertyId>) -> Result<f64> {
    let Some(property) = property else {
        return Ok(1.0);
    };
    let edge = state
        .graph
        .edge_dense(edge)
        .ok_or_else(|| Error::internal("Dijkstra edge is not visible"))?;
    match edge.property(property) {
        Some(ScalarValue::Integer(value)) => Ok(value as f64),
        Some(ScalarValue::Float(value)) => Ok(value.into_inner()),
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "graph.dijkstra weight must be a present numeric relationship property",
        )),
    }
}

fn adjacency_degree(
    adjacency: &super::view::AlgorithmAdjacency<'_, '_>,
    node: u32,
) -> Result<usize> {
    adjacency
        .checked_degree(node)
        .ok_or_else(|| Error::internal("algorithm adjacency row is absent"))
}

fn algorithm_scratch_bytes(nodes: usize, edges: usize, name: &str) -> usize {
    let per_node = match name {
        "graph.louvain" => 96,
        "graph.scc" | "graph.wcc" | "graph.kcore" => 24,
        "graph.pagerank" | "graph.dijkstra" => 32,
        _ => 16,
    };
    nodes
        .saturating_mul(per_node)
        .saturating_add(edges.saturating_mul(16))
}

fn integer_binding(value: usize) -> Result<BindingValue> {
    let value = i64::try_from(value)
        .map_err(|_| Error::new(ErrorCode::ResultBudgetExceeded, "integer result overflow"))?;
    Ok(BindingValue::Value(ResultValue::Scalar(
        ScalarValue::Integer(value),
    )))
}

fn integer_binding_u64(value: u64) -> Result<BindingValue> {
    let value = i64::try_from(value)
        .map_err(|_| Error::new(ErrorCode::ResultBudgetExceeded, "integer result overflow"))?;
    Ok(BindingValue::Value(ResultValue::Scalar(
        ScalarValue::Integer(value),
    )))
}

fn float_binding(value: f64) -> BindingValue {
    BindingValue::Value(ResultValue::Scalar(ScalarValue::Float(OrderedFloat(value))))
}

fn evaluate_state(
    expression: &Expression,
    row: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<ResultValue> {
    evaluate_with_temporal(
        expression,
        row,
        &state.graph,
        context,
        Some(&state.temporal),
        state.revision,
    )
}

fn evaluate_binding_state(
    expression: &Expression,
    row: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    evaluate_binding_with_temporal(
        expression,
        row,
        &state.graph,
        context,
        Some(&state.temporal),
        state.revision,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_binding_with_temporal(
    expression: &Expression,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<BindingValue> {
    match expression {
        Expression::Literal(value) => Ok(BindingValue::Value(ResultValue::Scalar(value.clone()))),
        Expression::Parameter(name) => context
            .parameters
            .get(name)
            .cloned()
            .map(untrusted_result_binding)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    format!("parameter `${name}` is missing"),
                )
            }),
        Expression::Variable(name) => Ok(row
            .get(name)
            .cloned()
            .map(normalize_untrusted_container)
            .unwrap_or(BindingValue::Null)),
        Expression::Property(source, property) => {
            let source = evaluate_binding_with_temporal(
                source,
                row,
                graph,
                context,
                temporal,
                visible_index,
            )?;
            match source {
                BindingValue::Map(values) => {
                    Ok(values.get(property).cloned().unwrap_or(BindingValue::Null))
                }
                source if binding_is_null(&source) => Ok(BindingValue::Null),
                _ => {
                    evaluate_with_temporal(expression, row, graph, context, temporal, visible_index)
                        .map(untrusted_result_binding)
                }
            }
        }
        Expression::List(values) => Ok(BindingValue::List(
            values
                .iter()
                .map(|value| {
                    evaluate_binding_with_temporal(
                        value,
                        row,
                        graph,
                        context,
                        temporal,
                        visible_index,
                    )
                })
                .collect::<Result<_>>()?,
        )),
        Expression::Map(values) => Ok(BindingValue::Map(
            values
                .iter()
                .map(|(name, value)| {
                    Ok((
                        name.clone(),
                        evaluate_binding_with_temporal(
                            value,
                            row,
                            graph,
                            context,
                            temporal,
                            visible_index,
                        )?,
                    ))
                })
                .collect::<Result<_>>()?,
        )),
        Expression::MapProjection { source, items } => evaluate_binding_map_projection(
            source,
            items,
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        Expression::Case {
            operand,
            alternatives,
            default,
        } => evaluate_binding_case(
            operand.as_deref(),
            alternatives,
            default.as_deref(),
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        Expression::ListComprehension {
            variable,
            list,
            predicate,
            projection,
        } => evaluate_binding_list_comprehension(
            variable,
            list,
            predicate.as_deref(),
            projection.as_deref(),
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        Expression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => evaluate_binding_reduce(
            accumulator,
            initial,
            variable,
            list,
            expression,
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        Expression::Function {
            name, arguments, ..
        } if matches!(
            name.join(".").to_ascii_lowercase().as_str(),
            "coalesce"
                | "head"
                | "last"
                | "tail"
                | "reverse"
                | "tolist"
                | "nodes"
                | "relationships"
                | "startnode"
                | "endnode"
                | "labels"
                | "type"
        ) =>
        {
            evaluate_binding_function(
                &name.join(".").to_ascii_lowercase(),
                arguments,
                row,
                graph,
                context,
                temporal,
                visible_index,
            )
        }
        Expression::Unary { operation, operand } => {
            let operand = evaluate_binding_with_temporal(
                operand,
                row,
                graph,
                context,
                temporal,
                visible_index,
            )?;
            evaluate_unary(*operation, binding_to_result(&operand, graph)?)
                .map(untrusted_result_binding)
        }
        Expression::Binary {
            left,
            operation,
            right,
        } => {
            let left =
                evaluate_binding_with_temporal(left, row, graph, context, temporal, visible_index)?;
            if matches!(operation, BinaryOperator::And | BinaryOperator::Or)
                && let Some(decided) =
                    logical_short_circuit(*operation, &binding_to_result(&left, graph)?)?
            {
                return Ok(untrusted_result_binding(decided));
            }
            let right = evaluate_binding_with_temporal(
                right,
                row,
                graph,
                context,
                temporal,
                visible_index,
            )?;
            evaluate_binding_binary(left, *operation, right, graph)
        }
        Expression::IsNull {
            expression,
            negated,
        } => {
            let null = binding_is_null(&evaluate_binding_with_temporal(
                expression,
                row,
                graph,
                context,
                temporal,
                visible_index,
            )?);
            Ok(BindingValue::Value(ResultValue::Scalar(
                ScalarValue::Boolean(if *negated { !null } else { null }),
            )))
        }
        Expression::Index { expression, index } => {
            let value = evaluate_binding_with_temporal(
                expression,
                row,
                graph,
                context,
                temporal,
                visible_index,
            )?;
            let index =
                evaluate_with_temporal(index, row, graph, context, temporal, visible_index)?;
            evaluate_binding_index(value, index, graph)
        }
        Expression::Slice {
            expression,
            start,
            end,
        } => evaluate_binding_slice(
            expression,
            start.as_deref(),
            end.as_deref(),
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        _ => evaluate_with_temporal(expression, row, graph, context, temporal, visible_index)
            .and_then(|value| checked_result_binding(value, context)),
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_binding_map_projection(
    source: &Expression,
    items: &[MapProjectionItem],
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<BindingValue> {
    let source =
        evaluate_binding_with_temporal(source, row, graph, context, temporal, visible_index)?;
    if binding_is_null(&source) {
        return Ok(BindingValue::Null);
    }
    let source_properties = match source {
        BindingValue::Map(values) => values.into_inner(),
        source @ (BindingValue::Node(_)
        | BindingValue::Relationship(_)
        | BindingValue::Value(ResultValue::Node(_))
        | BindingValue::Value(ResultValue::Relationship(_))) => {
            let properties = match binding_to_result(&source, graph)? {
                ResultValue::Node(node) => node.properties,
                ResultValue::Relationship(edge) => edge.properties,
                _ => {
                    return Err(Error::internal(
                        "map projection entity binding materialized as the wrong value type",
                    ));
                }
            };
            properties
                .into_iter()
                .map(|(name, value)| {
                    ResultValue::from_property(value)
                        .map(untrusted_result_binding)
                        .map(|value| (name, value))
                })
                .collect::<Result<BTreeMap<_, _>>>()?
        }
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "map projection source must be a map, node, or relationship",
            ));
        }
    };
    let mut projected = BTreeMap::new();
    for item in items {
        match item {
            MapProjectionItem::AllProperties => projected.extend(source_properties.clone()),
            MapProjectionItem::Property(name) => {
                projected.insert(
                    name.clone(),
                    source_properties
                        .get(name)
                        .cloned()
                        .unwrap_or(BindingValue::Null),
                );
            }
            MapProjectionItem::Variable(name) => {
                projected.insert(
                    name.clone(),
                    row.get(name)
                        .cloned()
                        .map(normalize_untrusted_container)
                        .unwrap_or(BindingValue::Null),
                );
            }
            MapProjectionItem::Entry(name, expression) => {
                projected.insert(
                    name.clone(),
                    evaluate_binding_with_temporal(
                        expression,
                        row,
                        graph,
                        context,
                        temporal,
                        visible_index,
                    )?,
                );
            }
        }
    }
    Ok(BindingValue::Map(projected.into()))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_binding_case(
    operand: Option<&Expression>,
    alternatives: &[CaseAlternative],
    default: Option<&Expression>,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<BindingValue> {
    let operand = operand
        .map(|operand| {
            evaluate_binding_with_temporal(operand, row, graph, context, temporal, visible_index)
                .and_then(|value| binding_to_result(&value, graph))
        })
        .transpose()?;
    for alternative in alternatives {
        let when = evaluate_with_temporal(
            &alternative.when,
            row,
            graph,
            context,
            temporal,
            visible_index,
        )?;
        let selected = match &operand {
            Some(operand) => equal(operand, &when)? == Truth::True,
            None => truth(&when)? == Truth::True,
        };
        if selected {
            return evaluate_binding_with_temporal(
                &alternative.then,
                row,
                graph,
                context,
                temporal,
                visible_index,
            );
        }
    }
    default.map_or(Ok(BindingValue::Null), |default| {
        evaluate_binding_with_temporal(default, row, graph, context, temporal, visible_index)
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_binding_list_comprehension(
    variable: &str,
    list: &Expression,
    predicate: Option<&Expression>,
    projection: Option<&Expression>,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<BindingValue> {
    let list = evaluate_binding_with_temporal(list, row, graph, context, temporal, visible_index)?;
    let values = match normalize_untrusted_container(list) {
        BindingValue::List(values) => values,
        value if binding_is_null(&value) => return Ok(BindingValue::Null),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "list comprehension input must be a list",
            ));
        }
    };
    let mut output = Vec::with_capacity(values.len());
    for value in values {
        let mut nested = row.clone();
        nested.insert(variable.to_owned(), value.clone());
        if let Some(predicate) = predicate {
            let predicate = evaluate_with_temporal(
                predicate,
                &nested,
                graph,
                context,
                temporal,
                visible_index,
            )?;
            if truth(&predicate)? != Truth::True {
                continue;
            }
        }
        output.push(match projection {
            Some(projection) => evaluate_binding_with_temporal(
                projection,
                &nested,
                graph,
                context,
                temporal,
                visible_index,
            )?,
            None => value,
        });
    }
    Ok(BindingValue::List(output.into()))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_binding_reduce(
    accumulator: &str,
    initial: &Expression,
    variable: &str,
    list: &Expression,
    expression: &Expression,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<BindingValue> {
    let mut result =
        evaluate_binding_with_temporal(initial, row, graph, context, temporal, visible_index)?;
    let list = evaluate_binding_with_temporal(list, row, graph, context, temporal, visible_index)?;
    let values = match normalize_untrusted_container(list) {
        BindingValue::List(values) => values,
        value if binding_is_null(&value) => return Ok(BindingValue::Null),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "reduce input must be a list",
            ));
        }
    };
    for value in values {
        let mut nested = row.clone();
        nested.insert(accumulator.to_owned(), result);
        nested.insert(variable.to_owned(), value);
        result = evaluate_binding_with_temporal(
            expression,
            &nested,
            graph,
            context,
            temporal,
            visible_index,
        )?;
    }
    Ok(result)
}

fn evaluate_binding_binary(
    left: BindingValue,
    operation: BinaryOperator,
    right: BindingValue,
    graph: &GraphReadView<'_>,
) -> Result<BindingValue> {
    match (operation, left, right) {
        (
            BinaryOperator::Add | BinaryOperator::Concat,
            BindingValue::List(mut left),
            BindingValue::List(right),
        ) => {
            left.extend(right);
            Ok(BindingValue::List(left))
        }
        (BinaryOperator::Add, BindingValue::List(mut left), right) => {
            left.push(right);
            Ok(BindingValue::List(left))
        }
        (BinaryOperator::Add, left, BindingValue::List(mut right)) => {
            right.insert(0, left);
            Ok(BindingValue::List(right))
        }
        (operation, left, right) => evaluate_binary(
            binding_to_result(&left, graph)?,
            operation,
            binding_to_result(&right, graph)?,
        )
        .map(untrusted_result_binding),
    }
}

fn evaluate_binding_index(
    value: BindingValue,
    index: ResultValue,
    graph: &GraphReadView<'_>,
) -> Result<BindingValue> {
    if binding_is_null(&value) || is_null_value(&index) {
        return Ok(BindingValue::Null);
    }
    match normalize_untrusted_container(value) {
        BindingValue::List(values) => {
            let ResultValue::Scalar(ScalarValue::Integer(index)) = index else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentType: list index requires an INTEGER",
                ));
            };
            Ok(list_position(index, values.len())
                .and_then(|position| values.get(position).cloned())
                .unwrap_or(BindingValue::Null))
        }
        BindingValue::Map(values) => {
            let ResultValue::Scalar(ScalarValue::String(index)) = index else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "MapElementAccessByNonString: map index requires a STRING",
                ));
            };
            Ok(values
                .get(index.as_ref())
                .cloned()
                .unwrap_or(BindingValue::Null))
        }
        value => evaluate_dynamic_index(binding_to_result(&value, graph)?, index)
            .map(untrusted_result_binding),
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_binding_slice(
    expression: &Expression,
    start: Option<&Expression>,
    end: Option<&Expression>,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<BindingValue> {
    let list =
        evaluate_binding_with_temporal(expression, row, graph, context, temporal, visible_index)?;
    let BindingValue::List(values) = normalize_untrusted_container(list) else {
        return Err(Error::new(ErrorCode::QueryType, "slicing requires a list"));
    };
    let start = match start {
        None => 0,
        Some(expression) => {
            let value =
                evaluate_with_temporal(expression, row, graph, context, temporal, visible_index)?;
            if is_null_value(&value) {
                return Ok(BindingValue::Null);
            }
            normalize_list_slice_bound(integer(&value)?, values.len())
        }
    };
    let end = match end {
        None => values.len(),
        Some(expression) => {
            let value =
                evaluate_with_temporal(expression, row, graph, context, temporal, visible_index)?;
            if is_null_value(&value) {
                return Ok(BindingValue::Null);
            }
            normalize_list_slice_bound(integer(&value)?, values.len())
        }
    };
    if start >= end {
        return Ok(BindingValue::List(SharedList::default()));
    }
    Ok(BindingValue::List(
        values.get(start..end).unwrap_or_default().to_vec().into(),
    ))
}

fn deleted_entity_access(entity: &str) -> Error {
    Error::new(
        ErrorCode::QueryType,
        format!("DeletedEntityAccess: {entity} was deleted in this query"),
    )
}

#[allow(clippy::too_many_arguments)]
/// `id`, `revision`, and the length of a path variable, read straight from the row binding.
///
/// The general path first turns every argument into a complete result value, copying all
/// labels and properties of an entity only to read its identity. This answers only when every
/// bound entity is live, which is exactly when that general path succeeds with the same value;
/// anything else (null, deleted entities, other expressions) falls through to it unchanged.
fn evaluate_identity_function(
    name: &str,
    arguments: &[Expression],
    row: &Row,
    graph: &GraphReadView<'_>,
) -> Result<Option<ResultValue>> {
    let [Expression::Variable(variable)] = arguments else {
        return Ok(None);
    };
    let integer = |value: u64, what: &str| {
        i64::try_from(value)
            .map(|value| Some(ResultValue::Scalar(ScalarValue::Integer(value))))
            .map_err(|_| {
                Error::new(
                    ErrorCode::QueryType,
                    format!("{what} exceeds Cypher INTEGER"),
                )
            })
    };
    match (name, row.get(variable)) {
        ("id", Some(BindingValue::Node(dense))) if graph.node_dense(*dense).is_some() => Ok(Some(
            ResultValue::Scalar(ScalarValue::Integer(state_id_node(graph, *dense)?)),
        )),
        ("id", Some(BindingValue::Relationship(dense))) if graph.edge_dense(*dense).is_some() => {
            Ok(Some(ResultValue::Scalar(ScalarValue::Integer(
                state_id_edge(graph, *dense)?,
            ))))
        }
        ("revision", Some(BindingValue::Node(dense))) => match graph.node_dense(*dense) {
            Some(node) => integer(node.revision(), "revision"),
            None => Ok(None),
        },
        ("revision", Some(BindingValue::Relationship(dense))) => match graph.edge_dense(*dense) {
            Some(edge) => integer(edge.revision(), "revision"),
            None => Ok(None),
        },
        (
            "length",
            Some(BindingValue::Path {
                nodes,
                relationships,
            }),
        ) if nodes.iter().all(|node| graph.node_dense(*node).is_some())
            && relationships
                .iter()
                .all(|edge| graph.edge_dense(*edge).is_some()) =>
        {
            integer(relationships.len() as u64, "path length")
        }
        _ => Ok(None),
    }
}

fn evaluate_entity_metadata_function(
    name: &str,
    arguments: &[Expression],
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<Option<ResultValue>> {
    if !matches!(name, "labels" | "type") {
        return Ok(None);
    }
    if arguments.len() != 1 {
        return Err(function_arity(name, "1", arguments.len()));
    }
    let value = evaluate_binding_with_temporal(
        &arguments[0],
        row,
        graph,
        context,
        temporal,
        visible_index,
    )?;
    if binding_is_null(&value) {
        return Ok(Some(ResultValue::Scalar(ScalarValue::Null)));
    }
    let value = match (name, value) {
        ("labels", BindingValue::Node(dense)) => {
            let node = graph.node_dense(dense).ok_or_else(|| {
                if graph.node_dense_was_deleted(dense) {
                    deleted_entity_access("node")
                } else {
                    Error::new(ErrorCode::QueryType, "node binding does not exist")
                }
            })?;
            ResultValue::List(
                node.labels()
                    .iter()
                    .filter_map(|label| graph.label_name(*label).map(|name| name.to_string()))
                    .map(string_value)
                    .collect(),
            )
        }
        ("labels", BindingValue::Value(ResultValue::Node(node))) => {
            ResultValue::List(node.labels.into_iter().map(string_value).collect())
        }
        ("labels", _) => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: labels requires a node",
            ));
        }
        ("type", BindingValue::Relationship(dense)) => {
            let relationship_type = graph
                .edge_dense(dense)
                .map(|edge| edge.relationship_type())
                .or_else(|| graph.deleted_edge_relationship_type(dense))
                .ok_or_else(|| {
                    Error::new(ErrorCode::QueryType, "relationship binding does not exist")
                })?;
            string_value(
                graph
                    .relationship_type_name(relationship_type)
                    .map_or_else(String::new, |name| name.to_string()),
            )
        }
        ("type", BindingValue::Value(ResultValue::Relationship(relationship))) => {
            string_value(relationship.relationship_type)
        }
        ("type", _) => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: type requires a relationship",
            ));
        }
        _ => return Err(Error::internal("entity metadata dispatch is inconsistent")),
    };
    Ok(Some(value))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_binding_function(
    name: &str,
    arguments: &[Expression],
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<BindingValue> {
    if let Some(value) = evaluate_entity_metadata_function(
        name,
        arguments,
        row,
        graph,
        context,
        temporal,
        visible_index,
    )? {
        return Ok(untrusted_result_binding(value));
    }
    let values = arguments
        .iter()
        .map(|argument| {
            evaluate_binding_with_temporal(argument, row, graph, context, temporal, visible_index)
        })
        .collect::<Result<Vec<_>>>()?;
    if name == "coalesce" {
        return Ok(values
            .into_iter()
            .find(|value| !binding_is_null(value))
            .unwrap_or(BindingValue::Null));
    }
    if values.iter().any(binding_is_null) {
        return Ok(BindingValue::Null);
    }
    if values.len() != 1 {
        return Err(function_arity(name, "1", values.len()));
    }
    let value = values
        .into_iter()
        .next()
        .ok_or_else(|| function_arity(name, "1", 0))?;
    let value = normalize_untrusted_container(value);
    match name {
        "head" | "last" => {
            let BindingValue::List(values) = value else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "head/last requires a LIST",
                ));
            };
            Ok(if name == "head" {
                values.first().cloned()
            } else {
                values.last().cloned()
            }
            .unwrap_or(BindingValue::Null))
        }
        "tail" => {
            let BindingValue::List(values) = value else {
                return Err(Error::new(ErrorCode::QueryType, "tail requires a LIST"));
            };
            Ok(BindingValue::List(
                values.get(1..).unwrap_or_default().to_vec().into(),
            ))
        }
        "reverse" => match value {
            BindingValue::List(mut values) => {
                values.reverse();
                Ok(BindingValue::List(values))
            }
            BindingValue::Value(ResultValue::Scalar(ScalarValue::String(value))) => Ok(
                BindingValue::Value(string_value(value.chars().rev().collect())),
            ),
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "reverse requires a LIST or STRING",
            )),
        },
        "tolist" => Ok(match value {
            BindingValue::List(values) => BindingValue::List(values),
            BindingValue::Path { nodes, .. } => {
                BindingValue::List(nodes.into_iter().map(BindingValue::Node).collect())
            }
            BindingValue::Value(ResultValue::Path { nodes, .. }) => BindingValue::List(
                nodes
                    .into_iter()
                    .map(|node| BindingValue::Value(ResultValue::Node(node)))
                    .collect(),
            ),
            value => BindingValue::List(vec![value].into()),
        }),
        "nodes" | "relationships" => match value {
            BindingValue::Path {
                nodes,
                relationships,
            } => Ok(if name == "nodes" {
                BindingValue::List(nodes.into_iter().map(BindingValue::Node).collect())
            } else {
                BindingValue::List(
                    relationships
                        .into_iter()
                        .map(BindingValue::Relationship)
                        .collect(),
                )
            }),
            value => {
                let ResultValue::Path {
                    nodes,
                    relationships,
                } = binding_to_result(&value, graph)?
                else {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "nodes/relationships requires a path",
                    ));
                };
                Ok(if name == "nodes" {
                    BindingValue::List(
                        nodes
                            .into_iter()
                            .map(|node| BindingValue::Value(ResultValue::Node(node)))
                            .collect(),
                    )
                } else {
                    BindingValue::List(
                        relationships
                            .into_iter()
                            .map(|edge| BindingValue::Value(ResultValue::Relationship(edge)))
                            .collect(),
                    )
                })
            }
        },
        "startnode" | "endnode" => match value {
            BindingValue::Relationship(dense) => {
                let edge = graph
                    .edge_dense(dense)
                    .ok_or_else(|| Error::new(ErrorCode::QueryType, "relationship is deleted"))?;
                let id = if name == "startnode" {
                    edge.source()
                } else {
                    edge.target()
                };
                let dense = graph
                    .node(id)
                    .ok_or_else(|| Error::new(ErrorCode::QueryType, "endpoint node is missing"))?
                    .dense();
                Ok(BindingValue::Node(dense))
            }
            value => {
                let ResultValue::Relationship(edge) = binding_to_result(&value, graph)? else {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "startNode/endNode requires a relationship",
                    ));
                };
                let id = if name == "startnode" {
                    edge.source
                } else {
                    edge.target
                };
                let dense = graph
                    .node(id)
                    .ok_or_else(|| Error::new(ErrorCode::QueryType, "endpoint node is missing"))?
                    .dense();
                materialize_node(graph, dense)
                    .map(ResultValue::Node)
                    .map(BindingValue::Value)
            }
        },
        _ => Err(Error::internal(
            "binding-preserving function dispatch is inconsistent",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_entity_label_predicate(
    source: &Expression,
    names: &[Expression],
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<ResultValue> {
    let names = names
        .iter()
        .map(|name| match name {
            Expression::Literal(ScalarValue::String(name)) => Ok(name.as_ref()),
            _ => Err(Error::internal(
                "entity label predicate contains a non-literal name",
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    let source =
        evaluate_binding_with_temporal(source, row, graph, context, temporal, visible_index)?;
    if binding_is_null(&source) {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    let matches = match source {
        BindingValue::Node(dense) => {
            let node = graph
                .node_dense(dense)
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "node is deleted"))?;
            names.iter().all(|name| {
                graph
                    .label(name)
                    .is_some_and(|label| node.labels().contains(&label))
            })
        }
        BindingValue::Relationship(dense) => {
            let edge = graph
                .edge_dense(dense)
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "relationship is deleted"))?;
            names.iter().all(|name| {
                graph
                    .relationship_type(name)
                    .is_some_and(|kind| kind == edge.relationship_type())
            })
        }
        BindingValue::Value(ResultValue::Node(node)) => names
            .iter()
            .all(|name| node.labels.iter().any(|label| label == name)),
        BindingValue::Value(ResultValue::Relationship(edge)) => names
            .iter()
            .all(|name| edge.relationship_type.as_str() == *name),
        BindingValue::Path { .. }
        | BindingValue::List(_)
        | BindingValue::Map(_)
        | BindingValue::Value(_)
        | BindingValue::Null => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentType: entity label predicate requires a NODE or RELATIONSHIP",
            ));
        }
    };
    Ok(boolean(matches))
}

fn evaluate_with_temporal(
    expression: &Expression,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<ResultValue> {
    if let Some((source, names)) = expression.entity_label_predicate_parts() {
        return evaluate_entity_label_predicate(
            source,
            names,
            row,
            graph,
            context,
            temporal,
            visible_index,
        );
    }
    match expression {
        Expression::Literal(value) => Ok(ResultValue::Scalar(value.clone())),
        Expression::Parameter(name) => context.parameters.get(name).cloned().ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                format!("parameter `${name}` is missing"),
            )
        }),
        Expression::Variable(name) => {
            binding_to_result(row.get(name).unwrap_or(&BindingValue::Null), graph)
        }
        Expression::Property(value, property) => {
            if let Expression::Variable(variable) = value.as_ref() {
                match row.get(variable) {
                    Some(BindingValue::Node(dense)) => {
                        let node = graph.node_dense(*dense);
                        if node.is_none() && graph.node_dense_was_deleted(*dense) {
                            return Err(deleted_entity_access("node"));
                        }
                        let Some(id) = graph.property(property) else {
                            return Ok(ResultValue::Scalar(ScalarValue::Null));
                        };
                        let value = match (context.resolved_query_at_time_nanos, temporal, node) {
                            (_, Some(temporal), Some(node)) if temporal.declares_property(id) => {
                                let targets = node
                                    .labels()
                                    .iter()
                                    .map(|label| label.0)
                                    .collect::<Vec<_>>();
                                match temporal.resolve_target(EntityKind::Node, &targets, id)? {
                                    Some(target) => context
                                        .resolved_query_at_time_nanos
                                        .map_or_else(
                                            || {
                                                temporal.current(
                                                    EntityKind::Node,
                                                    target,
                                                    node.id().0,
                                                    id,
                                                )
                                            },
                                            |when| {
                                                temporal.at_time(
                                                    EntityKind::Node,
                                                    target,
                                                    node.id().0,
                                                    id,
                                                    when,
                                                    visible_index,
                                                )
                                            },
                                        )
                                        .map(|sample| sample.value.clone())
                                        .unwrap_or(ScalarValue::Null),
                                    None => node.property(id).unwrap_or(ScalarValue::Null),
                                }
                            }
                            (_, _, Some(node)) => node.property(id).unwrap_or(ScalarValue::Null),
                            _ => ScalarValue::Null,
                        };
                        return ResultValue::from_property(value);
                    }
                    Some(BindingValue::Relationship(dense)) => {
                        let edge = graph.edge_dense(*dense);
                        if edge.is_none() && graph.deleted_edge_relationship_type(*dense).is_some()
                        {
                            return Err(deleted_entity_access("relationship"));
                        }
                        let Some(id) = graph.property(property) else {
                            return Ok(ResultValue::Scalar(ScalarValue::Null));
                        };
                        let value = match (context.resolved_query_at_time_nanos, temporal, edge) {
                            (_, Some(temporal), Some(edge)) if temporal.declares_property(id) => {
                                let targets = [edge.relationship_type().0];
                                match temporal.resolve_target(
                                    EntityKind::Relationship,
                                    &targets,
                                    id,
                                )? {
                                    Some(target) => context
                                        .resolved_query_at_time_nanos
                                        .map_or_else(
                                            || {
                                                temporal.current(
                                                    EntityKind::Relationship,
                                                    target,
                                                    edge.id().0,
                                                    id,
                                                )
                                            },
                                            |when| {
                                                temporal.at_time(
                                                    EntityKind::Relationship,
                                                    target,
                                                    edge.id().0,
                                                    id,
                                                    when,
                                                    visible_index,
                                                )
                                            },
                                        )
                                        .map(|sample| sample.value.clone())
                                        .unwrap_or(ScalarValue::Null),
                                    None => edge.property(id).unwrap_or(ScalarValue::Null),
                                }
                            }
                            (_, _, Some(edge)) => edge.property(id).unwrap_or(ScalarValue::Null),
                            _ => ScalarValue::Null,
                        };
                        return ResultValue::from_property(value);
                    }
                    Some(BindingValue::Map(values)) => {
                        return values
                            .get(property)
                            .map(|value| binding_to_result(value, graph))
                            .transpose()
                            .map(|value| value.unwrap_or(ResultValue::Scalar(ScalarValue::Null)));
                    }
                    Some(BindingValue::Value(ResultValue::Map(values))) => {
                        return Ok(values
                            .get(property)
                            .cloned()
                            .unwrap_or(ResultValue::Scalar(ScalarValue::Null)));
                    }
                    _ => {}
                }
            }
            match evaluate_with_temporal(value, row, graph, context, temporal, visible_index)? {
                ResultValue::Map(values) => Ok(values
                    .get(property)
                    .cloned()
                    .unwrap_or(ResultValue::Scalar(ScalarValue::Null))),
                ResultValue::Node(node) => Ok(node
                    .properties
                    .get(property)
                    .cloned()
                    .map(ResultValue::from_property)
                    .transpose()?
                    .unwrap_or(ResultValue::Scalar(ScalarValue::Null))),
                ResultValue::Relationship(edge) => Ok(edge
                    .properties
                    .get(property)
                    .cloned()
                    .map(ResultValue::from_property)
                    .transpose()?
                    .unwrap_or(ResultValue::Scalar(ScalarValue::Null))),
                ResultValue::Scalar(
                    value @ (ScalarValue::Date(_)
                    | ScalarValue::LocalTime(_)
                    | ScalarValue::ZonedTime { .. }
                    | ScalarValue::LocalDateTime { .. }
                    | ScalarValue::ZonedDateTime { .. }
                    | ScalarValue::Duration { .. }),
                ) => temporal_property(&value, property),
                ResultValue::Scalar(ScalarValue::Null) => {
                    Ok(ResultValue::Scalar(ScalarValue::Null))
                }
                _ => Err(Error::new(
                    ErrorCode::QueryType,
                    "property access requires node, relationship, or map",
                )),
            }
        }
        Expression::List(values) => Ok(ResultValue::List(
            values
                .iter()
                .map(|value| {
                    evaluate_with_temporal(value, row, graph, context, temporal, visible_index)
                })
                .collect::<Result<_>>()?,
        )),
        Expression::Map(values) => Ok(ResultValue::Map(
            values
                .iter()
                .map(|(name, value)| {
                    Ok((
                        name.clone(),
                        evaluate_with_temporal(
                            value,
                            row,
                            graph,
                            context,
                            temporal,
                            visible_index,
                        )?,
                    ))
                })
                .collect::<Result<_>>()?,
        )),
        Expression::MapProjection { source, items } => {
            evaluate_map_projection(source, items, row, graph, context, temporal, visible_index)
        }
        Expression::Case {
            operand,
            alternatives,
            default,
        } => evaluate_case(
            operand.as_deref(),
            alternatives,
            default.as_deref(),
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        Expression::ListComprehension {
            variable,
            list,
            predicate,
            projection,
        } => evaluate_list_comprehension(
            variable,
            list,
            predicate.as_deref(),
            projection.as_deref(),
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        Expression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => evaluate_reduce(
            accumulator,
            initial,
            variable,
            list,
            expression,
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        Expression::ListPredicate {
            kind,
            variable,
            list,
            predicate,
        } => evaluate_list_predicate(
            *kind,
            variable,
            list,
            predicate,
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        Expression::Function {
            name, arguments, ..
        } => evaluate_function(
            &name.join(".").to_ascii_lowercase(),
            arguments,
            row,
            graph,
            context,
            temporal,
            visible_index,
        ),
        Expression::Unary { operation, operand } => evaluate_unary(
            *operation,
            evaluate_with_temporal(operand, row, graph, context, temporal, visible_index)?,
        ),
        Expression::Binary {
            left,
            operation,
            right,
        } => {
            let left = evaluate_with_temporal(left, row, graph, context, temporal, visible_index)?;
            if let Some(decided) = logical_short_circuit(*operation, &left)? {
                return Ok(decided);
            }
            evaluate_binary(
                left,
                *operation,
                evaluate_with_temporal(right, row, graph, context, temporal, visible_index)?,
            )
        }
        Expression::IsNull {
            expression,
            negated,
        } => {
            let null = matches!(
                evaluate_with_temporal(expression, row, graph, context, temporal, visible_index,)?,
                ResultValue::Scalar(ScalarValue::Null)
            );
            Ok(ResultValue::Scalar(ScalarValue::Boolean(if *negated {
                !null
            } else {
                null
            })))
        }
        Expression::Index { expression, index } => {
            let value =
                evaluate_with_temporal(expression, row, graph, context, temporal, visible_index)?;
            let index =
                evaluate_with_temporal(index, row, graph, context, temporal, visible_index)?;
            evaluate_dynamic_index(value, index)
        }
        Expression::Slice {
            expression,
            start,
            end,
        } => {
            let ResultValue::List(values) =
                evaluate_with_temporal(expression, row, graph, context, temporal, visible_index)?
            else {
                return Err(Error::new(ErrorCode::QueryType, "slicing requires a list"));
            };
            let start = match start {
                None => 0,
                Some(expression) => {
                    let value = evaluate_with_temporal(
                        expression,
                        row,
                        graph,
                        context,
                        temporal,
                        visible_index,
                    )?;
                    if is_null_value(&value) {
                        return Ok(ResultValue::Scalar(ScalarValue::Null));
                    }
                    normalize_list_slice_bound(integer(&value)?, values.len())
                }
            };
            let end = match end {
                None => values.len(),
                Some(expression) => {
                    let value = evaluate_with_temporal(
                        expression,
                        row,
                        graph,
                        context,
                        temporal,
                        visible_index,
                    )?;
                    if is_null_value(&value) {
                        return Ok(ResultValue::Scalar(ScalarValue::Null));
                    }
                    normalize_list_slice_bound(integer(&value)?, values.len())
                }
            };
            let values = if start >= end {
                Vec::new()
            } else {
                match values.get(start..end) {
                    Some(values) => values.to_vec(),
                    None => Vec::new(),
                }
            };
            Ok(ResultValue::List(values))
        }
        Expression::ExistentialSubquery(_) => Err(Error::internal(
            "existential subquery bypassed correlated expression execution",
        )),
        Expression::Star => Err(Error::new(
            ErrorCode::QueryType,
            "star is legal only in a projection or aggregate",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_map_projection(
    source: &Expression,
    items: &[MapProjectionItem],
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<ResultValue> {
    let source = evaluate_with_temporal(source, row, graph, context, temporal, visible_index)?;
    if is_null_value(&source) {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    let source_properties = match source {
        ResultValue::Node(node) => node
            .properties
            .into_iter()
            .map(|(name, value)| Ok((name, ResultValue::from_property(value)?)))
            .collect::<Result<BTreeMap<_, _>>>()?,
        ResultValue::Relationship(edge) => edge
            .properties
            .into_iter()
            .map(|(name, value)| Ok((name, ResultValue::from_property(value)?)))
            .collect::<Result<BTreeMap<_, _>>>()?,
        ResultValue::Map(values) => values,
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "map projection source must be a map, node, or relationship",
            ));
        }
    };
    let mut projected = BTreeMap::new();
    for item in items {
        match item {
            MapProjectionItem::AllProperties => projected.extend(source_properties.clone()),
            MapProjectionItem::Property(name) => {
                projected.insert(
                    name.clone(),
                    source_properties
                        .get(name)
                        .cloned()
                        .unwrap_or(ResultValue::Scalar(ScalarValue::Null)),
                );
            }
            MapProjectionItem::Variable(name) => {
                projected.insert(
                    name.clone(),
                    binding_to_result(row.get(name).unwrap_or(&BindingValue::Null), graph)?,
                );
            }
            MapProjectionItem::Entry(name, expression) => {
                projected.insert(
                    name.clone(),
                    evaluate_with_temporal(
                        expression,
                        row,
                        graph,
                        context,
                        temporal,
                        visible_index,
                    )?,
                );
            }
        }
    }
    Ok(ResultValue::Map(projected))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_case(
    operand: Option<&Expression>,
    alternatives: &[CaseAlternative],
    default: Option<&Expression>,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<ResultValue> {
    let operand = operand
        .map(|operand| {
            evaluate_with_temporal(operand, row, graph, context, temporal, visible_index)
        })
        .transpose()?;
    for alternative in alternatives {
        let when = evaluate_with_temporal(
            &alternative.when,
            row,
            graph,
            context,
            temporal,
            visible_index,
        )?;
        let selected = match &operand {
            Some(operand) => equal(operand, &when)? == Truth::True,
            None => truth(&when)? == Truth::True,
        };
        if selected {
            return evaluate_with_temporal(
                &alternative.then,
                row,
                graph,
                context,
                temporal,
                visible_index,
            );
        }
    }
    default.map_or_else(
        || Ok(ResultValue::Scalar(ScalarValue::Null)),
        |default| evaluate_with_temporal(default, row, graph, context, temporal, visible_index),
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_list_comprehension(
    variable: &str,
    list: &Expression,
    predicate: Option<&Expression>,
    projection: Option<&Expression>,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<ResultValue> {
    let list = evaluate_with_temporal(list, row, graph, context, temporal, visible_index)?;
    let ResultValue::List(values) = list else {
        if is_null_value(&list) {
            return Ok(ResultValue::Scalar(ScalarValue::Null));
        }
        return Err(Error::new(
            ErrorCode::QueryType,
            "list comprehension input must be a list",
        ));
    };
    let mut output = Vec::with_capacity(values.len());
    for value in values {
        let mut nested = row.clone();
        nested.insert(variable.to_owned(), BindingValue::Value(value.clone()));
        if let Some(predicate) = predicate {
            let predicate = evaluate_with_temporal(
                predicate,
                &nested,
                graph,
                context,
                temporal,
                visible_index,
            )?;
            if truth(&predicate)? != Truth::True {
                continue;
            }
        }
        output.push(match projection {
            Some(projection) => evaluate_with_temporal(
                projection,
                &nested,
                graph,
                context,
                temporal,
                visible_index,
            )?,
            None => value,
        });
    }
    Ok(ResultValue::List(output))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_reduce(
    accumulator: &str,
    initial: &Expression,
    variable: &str,
    list: &Expression,
    expression: &Expression,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<ResultValue> {
    let mut result = evaluate_with_temporal(initial, row, graph, context, temporal, visible_index)?;
    let list = evaluate_with_temporal(list, row, graph, context, temporal, visible_index)?;
    let ResultValue::List(values) = list else {
        if is_null_value(&list) {
            return Ok(ResultValue::Scalar(ScalarValue::Null));
        }
        return Err(Error::new(
            ErrorCode::QueryType,
            "reduce input must be a list",
        ));
    };
    for value in values {
        let mut nested = row.clone();
        nested.insert(accumulator.to_owned(), BindingValue::Value(result));
        nested.insert(variable.to_owned(), BindingValue::Value(value));
        result =
            evaluate_with_temporal(expression, &nested, graph, context, temporal, visible_index)?;
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_list_predicate(
    kind: ListPredicateKind,
    variable: &str,
    list: &Expression,
    predicate: &Expression,
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<ResultValue> {
    let list = evaluate_with_temporal(list, row, graph, context, temporal, visible_index)?;
    let ResultValue::List(values) = list else {
        if is_null_value(&list) {
            return Ok(ResultValue::Scalar(ScalarValue::Null));
        }
        return Err(Error::new(
            ErrorCode::QueryType,
            "list predicate input must be a list",
        ));
    };
    let mut true_count = 0_usize;
    let mut false_count = 0_usize;
    let mut unknown_count = 0_usize;
    for value in values {
        let mut nested = row.clone();
        nested.insert(variable.to_owned(), BindingValue::Value(value));
        let value =
            evaluate_with_temporal(predicate, &nested, graph, context, temporal, visible_index)?;
        match truth(&value)? {
            Truth::True => true_count = true_count.saturating_add(1),
            Truth::False => false_count = false_count.saturating_add(1),
            Truth::Unknown => unknown_count = unknown_count.saturating_add(1),
        }
        match kind {
            ListPredicateKind::All if false_count > 0 => return Ok(boolean(false)),
            ListPredicateKind::Any if true_count > 0 => return Ok(boolean(true)),
            ListPredicateKind::None if true_count > 0 => return Ok(boolean(false)),
            ListPredicateKind::Single if true_count > 1 => return Ok(boolean(false)),
            _ => {}
        }
    }
    let result = match kind {
        ListPredicateKind::All => {
            if unknown_count > 0 {
                Truth::Unknown
            } else {
                Truth::True
            }
        }
        ListPredicateKind::Any => {
            if unknown_count > 0 {
                Truth::Unknown
            } else {
                Truth::False
            }
        }
        ListPredicateKind::None => {
            if unknown_count > 0 {
                Truth::Unknown
            } else {
                Truth::True
            }
        }
        ListPredicateKind::Single => match (true_count, unknown_count) {
            (1, 0) => Truth::True,
            (0 | 1, 1..) => Truth::Unknown,
            _ => Truth::False,
        },
    };
    Ok(result.into_value())
}

fn evaluate_function(
    name: &str,
    arguments: &[Expression],
    row: &Row,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    temporal: Option<&TemporalReadView<'_>>,
    visible_index: u64,
) -> Result<ResultValue> {
    if let Some(value) = evaluate_identity_function(name, arguments, row, graph)? {
        return Ok(value);
    }
    if let Some(value) = evaluate_entity_metadata_function(
        name,
        arguments,
        row,
        graph,
        context,
        temporal,
        visible_index,
    )? {
        return Ok(value);
    }
    let values = arguments
        .iter()
        .map(|argument| {
            evaluate_with_temporal(argument, row, graph, context, temporal, visible_index)
        })
        .collect::<Result<Vec<_>>>()?;
    if name != "coalesce" && values.iter().any(is_null_value) {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    match name {
        "abs" => {
            require_arity(name, &values, 1)?;
            match &values[0] {
                ResultValue::Scalar(ScalarValue::Integer(value)) => value
                    .checked_abs()
                    .map(ScalarValue::Integer)
                    .map(ResultValue::Scalar)
                    .ok_or_else(|| Error::new(ErrorCode::QueryType, "integer absolute overflow")),
                value => Ok(number(numeric(value)?.abs())),
            }
        }
        "ceil" | "floor" | "round" | "sqrt" | "exp" | "log" | "log10" | "acos" | "asin"
        | "atan" | "sin" | "cos" | "tan" | "cot" | "degrees" | "radians" => {
            require_arity(name, &values, 1)?;
            let value = numeric(&values[0])?;
            let result = match name {
                "ceil" => value.ceil(),
                "floor" => value.floor(),
                // Cypher rounds exact halves toward positive infinity (`round(-1.5)` is -1.0);
                // Rust's `round` would move them away from zero. `x - floor(x)` is exact for a
                // half, so ties are detected without the `floor(x + 0.5)` precision trap.
                "round" if value - value.floor() == 0.5 => value.ceil(),
                "round" => value.round(),
                "sqrt" => value.sqrt(),
                "exp" => value.exp(),
                "log" => value.ln(),
                "log10" => value.log10(),
                "acos" => value.acos(),
                "asin" => value.asin(),
                "atan" => value.atan(),
                "sin" => value.sin(),
                "cos" => value.cos(),
                "tan" => value.tan(),
                "cot" => value.tan().recip(),
                "degrees" => value.to_degrees(),
                "radians" => value.to_radians(),
                _ => value,
            };
            Ok(number(result))
        }
        "sign" => {
            require_arity(name, &values, 1)?;
            let value = numeric(&values[0])?;
            Ok(ResultValue::Scalar(ScalarValue::Integer(if value > 0.0 {
                1
            } else if value < 0.0 {
                -1
            } else {
                0
            })))
        }
        "atan2" | "power" => {
            require_arity(name, &values, 2)?;
            Ok(number(if name == "atan2" {
                numeric_arg(&values, 0)?.atan2(numeric_arg(&values, 1)?)
            } else {
                numeric_arg(&values, 0)?.powf(numeric_arg(&values, 1)?)
            }))
        }
        "pi" | "e" => {
            require_arity(name, &values, 0)?;
            Ok(number(if name == "pi" {
                std::f64::consts::PI
            } else {
                std::f64::consts::E
            }))
        }
        "rand" => {
            require_arity(name, &values, 0)?;
            Ok(number(rand::rng().random::<f64>()))
        }
        "lower" | "tolower" | "upper" | "trim" | "ltrim" | "rtrim" => {
            require_arity(name, &values, 1)?;
            let value = string_arg(&values, 0)?;
            let result = match name {
                "lower" | "tolower" => value.to_lowercase(),
                "upper" => value.to_uppercase(),
                "trim" => value.trim().to_owned(),
                "ltrim" => value.trim_start().to_owned(),
                "rtrim" => value.trim_end().to_owned(),
                _ => value,
            };
            Ok(ResultValue::Scalar(ScalarValue::String(Arc::from(result))))
        }
        "left" | "right" => {
            require_arity(name, &values, 2)?;
            let value = string_arg(&values, 0)?;
            let count = non_negative_usize_arg(&values, 1, name)?;
            let characters = value.chars().collect::<Vec<_>>();
            let start = if name == "right" {
                characters.len().saturating_sub(count)
            } else {
                0
            };
            let end = if name == "left" {
                count.min(characters.len())
            } else {
                characters.len()
            };
            Ok(string_value(characters[start..end].iter().collect()))
        }
        "substring" => {
            if !(2..=3).contains(&values.len()) {
                return Err(function_arity(name, "two or three", values.len()));
            }
            let value = string_arg(&values, 0)?;
            let start = non_negative_usize_arg(&values, 1, name)?;
            let characters = value.chars().collect::<Vec<_>>();
            let end = values.get(2).map_or(Ok(characters.len()), |value| {
                usize::try_from(integer(value)?).map_err(|_| {
                    Error::new(
                        ErrorCode::QueryType,
                        "substring length must be non-negative",
                    )
                })
            })?;
            let start = start.min(characters.len());
            let end = start.saturating_add(end).min(characters.len());
            Ok(string_value(characters[start..end].iter().collect()))
        }
        "replace" => {
            require_arity(name, &values, 3)?;
            Ok(string_value(string_arg(&values, 0)?.replace(
                &string_arg(&values, 1)?,
                &string_arg(&values, 2)?,
            )))
        }
        "split" => {
            require_arity(name, &values, 2)?;
            let value = string_arg(&values, 0)?;
            let separator = string_arg(&values, 1)?;
            Ok(ResultValue::List(
                value
                    .split(&separator)
                    .map(|part| string_value(part.to_owned()))
                    .collect(),
            ))
        }
        "head" | "last" => {
            require_arity(name, &values, 1)?;
            let ResultValue::List(items) = &values[0] else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "head/last requires a LIST",
                ));
            };
            Ok(if name == "head" {
                items.first().cloned()
            } else {
                items.last().cloned()
            }
            .unwrap_or(ResultValue::Scalar(ScalarValue::Null)))
        }
        "tail" => {
            require_arity(name, &values, 1)?;
            let ResultValue::List(items) = &values[0] else {
                return Err(Error::new(ErrorCode::QueryType, "tail requires a LIST"));
            };
            Ok(ResultValue::List(
                items.get(1..).unwrap_or_default().to_vec(),
            ))
        }
        "reverse" => {
            require_arity(name, &values, 1)?;
            match &values[0] {
                ResultValue::List(items) => Ok(ResultValue::List(
                    items.iter().rev().cloned().collect::<Vec<_>>(),
                )),
                ResultValue::Scalar(ScalarValue::String(value)) => {
                    Ok(string_value(value.chars().rev().collect()))
                }
                _ => Err(Error::new(
                    ErrorCode::QueryType,
                    "reverse requires a LIST or STRING",
                )),
            }
        }
        "range" => cypher_range(&values, context.max_result_rows, context),
        "isempty" => {
            require_arity(name, &values, 1)?;
            Ok(boolean(match &values[0] {
                ResultValue::List(items) => items.is_empty(),
                ResultValue::Map(items) => items.is_empty(),
                ResultValue::Scalar(ScalarValue::String(value)) => value.is_empty(),
                _ => {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "isEmpty requires a LIST, MAP, or STRING",
                    ));
                }
            }))
        }
        "size" | "length" => {
            require_arity(name, &values, 1)?;
            let size = match values.first() {
                Some(ResultValue::List(values)) => values.len(),
                Some(ResultValue::Map(values)) => values.len(),
                Some(ResultValue::Scalar(ScalarValue::String(value))) => value.chars().count(),
                Some(ResultValue::Path { relationships, .. }) if name == "length" => {
                    relationships.len()
                }
                _ => {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "size/length received an incompatible value",
                    ));
                }
            };
            Ok(ResultValue::Scalar(ScalarValue::Integer(
                i64::try_from(size)
                    .map_err(|_| Error::new(ErrorCode::ResultBudgetExceeded, "size overflow"))?,
            )))
        }
        "keys" => {
            require_arity(name, &values, 1)?;
            let keys = match &values[0] {
                ResultValue::Map(values) => values.keys().cloned().collect::<Vec<_>>(),
                ResultValue::Node(node) => node.properties.keys().cloned().collect(),
                ResultValue::Relationship(relationship) => {
                    relationship.properties.keys().cloned().collect()
                }
                _ => {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "keys requires a MAP, node, or relationship",
                    ));
                }
            };
            Ok(ResultValue::List(
                keys.into_iter().map(string_value).collect(),
            ))
        }
        "labels" => {
            require_arity(name, &values, 1)?;
            let ResultValue::Node(node) = &values[0] else {
                return Err(Error::new(ErrorCode::QueryType, "labels requires a node"));
            };
            Ok(ResultValue::List(
                node.labels.iter().cloned().map(string_value).collect(),
            ))
        }
        "properties" => {
            require_arity(name, &values, 1)?;
            match &values[0] {
                ResultValue::Map(values) => Ok(ResultValue::Map(values.clone())),
                ResultValue::Node(node) => property_map(&node.properties),
                ResultValue::Relationship(relationship) => property_map(&relationship.properties),
                _ => Err(Error::new(
                    ErrorCode::QueryType,
                    "properties requires a MAP, node, or relationship",
                )),
            }
        }
        "nodes" | "relationships" => {
            require_arity(name, &values, 1)?;
            let ResultValue::Path {
                nodes,
                relationships,
            } = &values[0]
            else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "nodes/relationships requires a path",
                ));
            };
            Ok(if name == "nodes" {
                ResultValue::List(nodes.iter().cloned().map(ResultValue::Node).collect())
            } else {
                ResultValue::List(
                    relationships
                        .iter()
                        .cloned()
                        .map(ResultValue::Relationship)
                        .collect(),
                )
            })
        }
        "startnode" | "endnode" => {
            require_arity(name, &values, 1)?;
            let ResultValue::Relationship(relationship) = &values[0] else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "startNode/endNode requires a relationship",
                ));
            };
            let id = if name == "startnode" {
                relationship.source
            } else {
                relationship.target
            };
            let dense = graph
                .node(id)
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "endpoint node is missing"))?
                .dense();
            materialize_node(graph, dense).map(ResultValue::Node)
        }
        "type" => {
            require_arity(name, &values, 1)?;
            let ResultValue::Relationship(relationship) = &values[0] else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "type requires a relationship",
                ));
            };
            Ok(string_value(relationship.relationship_type.clone()))
        }
        "tostring" => {
            require_arity(name, &values, 1)?;
            to_string_value(&values[0])
        }
        "toboolean" => {
            require_arity(name, &values, 1)?;
            to_boolean_value(&values[0])
        }
        "tointeger" => {
            require_arity(name, &values, 1)?;
            to_integer_value(&values[0])
        }
        "tofloat" => {
            require_arity(name, &values, 1)?;
            to_float_value(&values[0])
        }
        "tolist" => {
            require_arity(name, &values, 1)?;
            Ok(match &values[0] {
                ResultValue::List(values) => ResultValue::List(values.clone()),
                ResultValue::Path { nodes, .. } => {
                    ResultValue::List(nodes.iter().cloned().map(ResultValue::Node).collect())
                }
                value => ResultValue::List(vec![value.clone()]),
            })
        }
        "vector.dot" | "vector.cosine" | "vector.distance" => {
            require_arity(name, &values, 2)?;
            vector_binary(name, &values[0], &values[1])
        }
        "vector.normalize" => {
            require_arity(name, &values, 1)?;
            vector_normalize(&values[0])
        }
        "coalesce" => Ok(values
            .into_iter()
            .find(|value| !matches!(value, ResultValue::Scalar(ScalarValue::Null)))
            .unwrap_or(ResultValue::Scalar(ScalarValue::Null))),
        "id" => match arguments.first() {
            Some(Expression::Variable(variable)) => match row.get(variable) {
                Some(BindingValue::Node(dense)) => Ok(ResultValue::Scalar(ScalarValue::Integer(
                    state_id_node(graph, *dense)?,
                ))),
                Some(BindingValue::Relationship(dense)) => Ok(ResultValue::Scalar(
                    ScalarValue::Integer(state_id_edge(graph, *dense)?),
                )),
                _ => Ok(ResultValue::Scalar(ScalarValue::Null)),
            },
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "id requires an entity variable",
            )),
        },
        "revision" => match arguments.first() {
            Some(Expression::Variable(variable)) => match row.get(variable) {
                Some(BindingValue::Node(dense)) => {
                    let revision = graph
                        .node_dense(*dense)
                        .ok_or_else(|| Error::new(ErrorCode::QueryType, "node missing"))?
                        .revision();
                    Ok(ResultValue::Scalar(ScalarValue::Integer(
                        i64::try_from(revision).map_err(|_| {
                            Error::new(ErrorCode::QueryType, "revision exceeds Cypher INTEGER")
                        })?,
                    )))
                }
                Some(BindingValue::Relationship(dense)) => {
                    let revision = graph
                        .edge_dense(*dense)
                        .ok_or_else(|| Error::new(ErrorCode::QueryType, "relationship missing"))?
                        .revision();
                    Ok(ResultValue::Scalar(ScalarValue::Integer(
                        i64::try_from(revision).map_err(|_| {
                            Error::new(ErrorCode::QueryType, "revision exceeds Cypher INTEGER")
                        })?,
                    )))
                }
                _ => Ok(ResultValue::Scalar(ScalarValue::Null)),
            },
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "revision requires an entity variable",
            )),
        },
        "date" | "localtime" | "time" | "localdatetime" | "datetime" => {
            temporal_constructor(name, &values, context.resolved_time_nanos)
        }
        "date.transaction"
        | "date.statement"
        | "date.realtime"
        | "localtime.transaction"
        | "localtime.statement"
        | "localtime.realtime"
        | "time.transaction"
        | "time.statement"
        | "time.realtime"
        | "localdatetime.transaction"
        | "localdatetime.statement"
        | "localdatetime.realtime"
        | "datetime.transaction"
        | "datetime.statement"
        | "datetime.realtime" => temporal_clock(name, &values, context),
        "date.truncate"
        | "localtime.truncate"
        | "time.truncate"
        | "localdatetime.truncate"
        | "datetime.truncate" => temporal_truncate(name, &values),
        "datetime.fromepoch" => {
            require_arity(name, &values, 2)?;
            let seconds = integer(&values[0])?;
            let nanos = integer(&values[1])?;
            let nanos = u32::try_from(nanos)
                .ok()
                .filter(|nanos| *nanos < 1_000_000_000)
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::QueryType,
                        "datetime.fromepoch nanoseconds must be between 0 and 999999999",
                    )
                })?;
            chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos).ok_or_else(|| {
                Error::new(
                    ErrorCode::TemporalRange,
                    "datetime.fromepoch result is outside the temporal range",
                )
            })?;
            Ok(ResultValue::Scalar(ScalarValue::ZonedDateTime {
                seconds,
                nanos,
                timezone: Arc::from("UTC"),
            }))
        }
        "datetime.fromepochmillis" => {
            require_arity(name, &values, 1)?;
            let millis = integer(&values[0])?;
            let seconds = millis.div_euclid(1_000);
            let nanos = u32::try_from(millis.rem_euclid(1_000) * 1_000_000).map_err(|_| {
                Error::new(
                    ErrorCode::TemporalRange,
                    "datetime.fromepochmillis nanoseconds are invalid",
                )
            })?;
            chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos).ok_or_else(|| {
                Error::new(
                    ErrorCode::TemporalRange,
                    "datetime.fromepochmillis result is outside the temporal range",
                )
            })?;
            Ok(ResultValue::Scalar(ScalarValue::ZonedDateTime {
                seconds,
                nanos,
                timezone: Arc::from("UTC"),
            }))
        }
        "duration" => {
            require_arity(name, &values, 1)?;
            duration_constructor(&values[0])
        }
        "duration.between" | "duration.inmonths" | "duration.indays" | "duration.inseconds" => {
            temporal_duration_function(name, &values)
        }
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "built-in function has no scalar implementation in this operator",
        )),
    }
}

fn evaluate_unary(operation: UnaryOperator, value: ResultValue) -> Result<ResultValue> {
    if matches!(value, ResultValue::Scalar(ScalarValue::Null)) {
        return Ok(value);
    }
    match operation {
        UnaryOperator::Not => Ok(truth(&value)?.not().into_value()),
        UnaryOperator::Positive => match value {
            ResultValue::Scalar(ScalarValue::Integer(_) | ScalarValue::Float(_)) => Ok(value),
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "unary + requires a number",
            )),
        },
        UnaryOperator::Negative => match value {
            ResultValue::Scalar(ScalarValue::Integer(value)) => value
                .checked_neg()
                .map(ScalarValue::Integer)
                .map(ResultValue::Scalar)
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "integer negation overflow")),
            ResultValue::Scalar(ScalarValue::Float(value)) => Ok(ResultValue::Scalar(
                ScalarValue::Float(OrderedFloat(-value.into_inner())),
            )),
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "unary - requires a number",
            )),
        },
    }
}

fn evaluate_binary(
    left: ResultValue,
    operation: BinaryOperator,
    right: ResultValue,
) -> Result<ResultValue> {
    match operation {
        BinaryOperator::Equal => Ok(equal(&left, &right)?.into_value()),
        BinaryOperator::NotEqual => Ok(equal(&left, &right)?.not().into_value()),
        BinaryOperator::Less
        | BinaryOperator::LessOrEqual
        | BinaryOperator::Greater
        | BinaryOperator::GreaterOrEqual => {
            Ok(compare_predicate(&left, &right, operation)?.into_value())
        }
        BinaryOperator::And => Ok(truth(&left)?.and(truth(&right)?).into_value()),
        BinaryOperator::Or => Ok(truth(&left)?.or(truth(&right)?).into_value()),
        BinaryOperator::Xor => Ok(truth(&left)?.xor(truth(&right)?).into_value()),
        BinaryOperator::In => match right {
            ResultValue::List(values) => Ok(list_contains(&values, &left)?.into_value()),
            ResultValue::Scalar(ScalarValue::Null) => Ok(ResultValue::Scalar(ScalarValue::Null)),
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "IN right operand must be a list",
            )),
        },
        BinaryOperator::Add => {
            if let Some(value) = evaluate_duration_addition(&left, &right)? {
                return Ok(value);
            }
            match (left, right) {
                (
                    ResultValue::Scalar(ScalarValue::String(left)),
                    ResultValue::Scalar(ScalarValue::String(right)),
                ) => Ok(ResultValue::Scalar(ScalarValue::String(Arc::from(
                    format!("{left}{right}"),
                )))),
                (ResultValue::List(mut left), ResultValue::List(right)) => {
                    left.extend(right);
                    Ok(ResultValue::List(left))
                }
                (ResultValue::List(mut left), right) => {
                    left.push(right);
                    Ok(ResultValue::List(left))
                }
                (left, ResultValue::List(mut right)) => {
                    right.insert(0, left);
                    Ok(ResultValue::List(right))
                }
                (
                    ResultValue::Scalar(ScalarValue::Integer(left)),
                    ResultValue::Scalar(ScalarValue::Integer(right)),
                ) => left
                    .checked_add(right)
                    .map(ScalarValue::Integer)
                    .map(ResultValue::Scalar)
                    .ok_or_else(|| Error::new(ErrorCode::QueryType, "integer addition overflow")),
                (left, right) if is_null_value(&left) || is_null_value(&right) => {
                    Ok(ResultValue::Scalar(ScalarValue::Null))
                }
                (left, right) => Ok(number(numeric(&left)? + numeric(&right)?)),
            }
        }
        BinaryOperator::Subtract
        | BinaryOperator::Multiply
        | BinaryOperator::Divide
        | BinaryOperator::Modulo
        | BinaryOperator::Power
            if is_null_value(&left) || is_null_value(&right) =>
        {
            Ok(ResultValue::Scalar(ScalarValue::Null))
        }
        BinaryOperator::Subtract => {
            if let Some(value) = evaluate_duration_subtraction(&left, &right)? {
                return Ok(value);
            }
            numeric_binary(left, right, NumericOperation::Subtract)
        }
        BinaryOperator::Multiply => {
            if let Some(value) = evaluate_duration_multiplication(&left, &right)? {
                return Ok(value);
            }
            numeric_binary(left, right, NumericOperation::Multiply)
        }
        BinaryOperator::Divide => {
            if let Some(value) = evaluate_duration_division(&left, &right)? {
                return Ok(value);
            }
            evaluate_division(left, right)
        }
        BinaryOperator::Modulo => evaluate_modulo(left, right),
        BinaryOperator::Power => Ok(number(numeric(&left)?.powf(numeric(&right)?))),
        BinaryOperator::Concat => match (left, right) {
            (ResultValue::List(mut left), ResultValue::List(right)) => {
                left.extend(right);
                Ok(ResultValue::List(left))
            }
            (
                ResultValue::Scalar(ScalarValue::String(left)),
                ResultValue::Scalar(ScalarValue::String(right)),
            ) => Ok(ResultValue::Scalar(ScalarValue::String(Arc::from(
                format!("{left}{right}"),
            )))),
            (left, right) if is_null_value(&left) || is_null_value(&right) => {
                Ok(ResultValue::Scalar(ScalarValue::Null))
            }
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "|| requires two lists or two strings",
            )),
        },
        BinaryOperator::RegexMatch => {
            if is_null_value(&left) || is_null_value(&right) {
                return Ok(ResultValue::Scalar(ScalarValue::Null));
            }
            let (
                ResultValue::Scalar(ScalarValue::String(value)),
                ResultValue::Scalar(ScalarValue::String(pattern)),
            ) = (left, right)
            else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "=~ requires STRING operands",
                ));
            };
            Ok(boolean(full_regex_match(&pattern, &value)?))
        }
        BinaryOperator::StartsWith | BinaryOperator::EndsWith | BinaryOperator::Contains => {
            if is_null_value(&left) || is_null_value(&right) {
                return Ok(ResultValue::Scalar(ScalarValue::Null));
            }
            let (
                ResultValue::Scalar(ScalarValue::String(left)),
                ResultValue::Scalar(ScalarValue::String(right)),
            ) = (left, right)
            else {
                return Ok(ResultValue::Scalar(ScalarValue::Null));
            };
            Ok(boolean(match operation {
                BinaryOperator::StartsWith => left.starts_with(right.as_ref()),
                BinaryOperator::EndsWith => left.ends_with(right.as_ref()),
                BinaryOperator::Contains => left.contains(right.as_ref()),
                _ => false,
            }))
        }
    }
}

/// Result of `AND`/`OR` when the left operand alone decides it: `false AND x` is false and
/// `true OR x` is true for every `x`, so the right operand is not evaluated (and cannot raise an
/// error such as a division by zero it guards). A null left operand still needs the right one.
fn logical_short_circuit(
    operation: BinaryOperator,
    left: &ResultValue,
) -> Result<Option<ResultValue>> {
    Ok(match (operation, left) {
        (BinaryOperator::And, ResultValue::Scalar(ScalarValue::Boolean(false))) => {
            Some(ResultValue::Scalar(ScalarValue::Boolean(false)))
        }
        (BinaryOperator::Or, ResultValue::Scalar(ScalarValue::Boolean(true))) => {
            Some(ResultValue::Scalar(ScalarValue::Boolean(true)))
        }
        (BinaryOperator::And | BinaryOperator::Or, left) => {
            // Preserve the existing type error for a non-boolean left operand.
            truth(left)?;
            None
        }
        _ => None,
    })
}

/// Cypher `=~`: true only when the pattern matches the entire string.
///
/// The pattern is wrapped in absolute anchors (`\A`, `\z`), which inline flags such as `(?m)`
/// cannot turn into line anchors. A pattern repeats across the rows of one predicate, so the most
/// recent compilation is kept per thread.
fn full_regex_match(pattern: &str, value: &str) -> Result<bool> {
    thread_local! {
        static LAST: std::cell::RefCell<Option<(String, regex::Regex)>> =
            const { std::cell::RefCell::new(None) };
    }
    LAST.with(|last| {
        let mut last = last.borrow_mut();
        if let Some((cached, regex)) = last.as_ref()
            && cached == pattern
        {
            return Ok(regex.is_match(value));
        }
        let regex = match regex::Regex::new(&format!(r"\A(?:{pattern})\z")) {
            Ok(regex) => regex,
            Err(anchored) => {
                // Report the error against the pattern as the user wrote it.
                let error = regex::Regex::new(pattern)
                    .err()
                    .map_or_else(|| anchored.to_string(), |error| error.to_string());
                return Err(Error::new(
                    ErrorCode::QueryType,
                    format!("invalid regular expression: {error}"),
                ));
            }
        };
        let matched = regex.is_match(value);
        *last = Some((pattern.to_owned(), regex));
        Ok(matched)
    })
}

const DURATION_NANOS_PER_SECOND: i128 = 1_000_000_000;
const DURATION_SECONDS_PER_DAY: i128 = 86_400;
const DURATION_NANOS_PER_DAY: i128 = DURATION_SECONDS_PER_DAY * DURATION_NANOS_PER_SECOND;
const DURATION_DECIMAL_SCALE: i128 = DURATION_NANOS_PER_SECOND;
const DURATION_AVERAGE_SECONDS_PER_MONTH_INTEGER: i128 = 2_629_746;
const DURATION_AVERAGE_SECONDS_PER_MONTH: f64 = 2_629_746.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DurationParts {
    months: i64,
    days: i64,
    seconds: i64,
    nanos: i32,
}

#[derive(Clone, Copy, Debug)]
enum DurationNumber {
    Integer(i64),
    Float(f64),
}

impl DurationNumber {
    fn as_f64(self) -> f64 {
        match self {
            Self::Integer(value) => value as f64,
            Self::Float(value) => value,
        }
    }

    const fn is_float(self) -> bool {
        matches!(self, Self::Float(_))
    }

    fn as_i128(self) -> Result<i128> {
        match self {
            Self::Integer(value) => Ok(i128::from(value)),
            Self::Float(_) => Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentType: floating duration field reached integer construction",
            )),
        }
    }
}

fn duration_parts(value: &ResultValue) -> Option<DurationParts> {
    let ResultValue::Scalar(ScalarValue::Duration {
        months,
        days,
        seconds,
        nanos,
    }) = value
    else {
        return None;
    };
    Some(DurationParts {
        months: *months,
        days: *days,
        seconds: *seconds,
        nanos: *nanos,
    })
}

fn normalized_duration_scalar(
    months: i128,
    days: i128,
    seconds: i128,
    nanos: i128,
) -> Result<ScalarValue> {
    let seconds = seconds
        .checked_add(nanos.div_euclid(DURATION_NANOS_PER_SECOND))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))?;
    let nanos = nanos.rem_euclid(DURATION_NANOS_PER_SECOND);
    Ok(ScalarValue::Duration {
        months: i64::try_from(months)
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "duration months overflow"))?,
        days: i64::try_from(days)
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "duration days overflow"))?,
        seconds: i64::try_from(seconds)
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))?,
        nanos: i32::try_from(nanos)
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "duration nanoseconds overflow"))?,
    })
}

fn normalized_duration_value(
    months: i128,
    days: i128,
    seconds: i128,
    nanos: i128,
) -> Result<ResultValue> {
    normalized_duration_scalar(months, days, seconds, nanos).map(ResultValue::Scalar)
}

fn duration_property(
    months: i64,
    days: i64,
    seconds: i64,
    nanos: i32,
    property: &str,
) -> Result<ResultValue> {
    let nanos = i64::from(nanos);
    let value = match property.to_ascii_lowercase().as_str() {
        "years" => months / 12,
        "months" => months,
        "monthsofyear" => months % 12,
        "monthsofquarter" => months % 3,
        "quarters" => months / 3,
        "quartersofyear" => (months / 3) % 4,
        "weeks" => days / 7,
        "daysofweek" => days % 7,
        "days" => days,
        "hours" => seconds / 3_600,
        "minutesofhour" => (seconds / 60) % 60,
        "minutes" => seconds / 60,
        "secondsofminute" => seconds % 60,
        "seconds" => seconds,
        "millisecondsofsecond" => nanos / 1_000_000,
        "milliseconds" => seconds
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(nanos / 1_000_000))
            .ok_or_else(|| {
                Error::new(ErrorCode::TemporalRange, "duration milliseconds overflow")
            })?,
        "microsecondsofsecond" => nanos / 1_000,
        "microseconds" => seconds
            .checked_mul(1_000_000)
            .and_then(|value| value.checked_add(nanos / 1_000))
            .ok_or_else(|| {
                Error::new(ErrorCode::TemporalRange, "duration microseconds overflow")
            })?,
        "nanosecondsofsecond" => nanos,
        "nanoseconds" => seconds
            .checked_mul(1_000_000_000)
            .and_then(|value| value.checked_add(nanos))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration nanoseconds overflow"))?,
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                format!("UnsupportedTemporalUnit: no such DURATION field `{property}`"),
            ));
        }
    };
    Ok(ResultValue::Scalar(ScalarValue::Integer(value)))
}

fn temporal_property(value: &ScalarValue, property: &str) -> Result<ResultValue> {
    let Some(accessor) = ResidentTemporalAccessor::from_property_name(property) else {
        return Err(unsupported_temporal_property(value.type_name(), property));
    };
    evaluate_temporal_accessor(value, accessor).map(ResultValue::Scalar)
}

/// Canonical Rust semantic owner for temporal and duration field access. The ordinary evaluator
/// and the resident CPU reference both enter here; accelerator kernels remain an independent
/// implementation checked against this result.
pub fn evaluate_temporal_accessor(
    value: &ScalarValue,
    accessor: ResidentTemporalAccessor,
) -> Result<ScalarValue> {
    let property_name = accessor.property_name();
    let resolved = match value {
        ScalarValue::Date(epoch_day) => temporal_date_property(*epoch_day, property_name)?,
        ScalarValue::LocalTime(nanos_of_day) => {
            temporal_clock_property(*nanos_of_day, property_name)?
        }
        ScalarValue::ZonedTime {
            nanos,
            offset_seconds,
        } => match temporal_clock_property(*nanos, property_name)? {
            Some(value) => Some(value),
            None => temporal_zone_property(
                &temporal_offset_string(*offset_seconds)?,
                *offset_seconds,
                None,
                property_name,
            )?,
        },
        ScalarValue::LocalDateTime { seconds, nanos } => {
            let local = IntervalLocalDateTime::from_stored(*seconds, *nanos)?;
            match temporal_date_property(local.epoch_day, property_name)? {
                Some(value) => Some(value),
                None => temporal_clock_property(local.nanos_of_day, property_name)?,
            }
        }
        ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        } => temporal_zoned_datetime_property(*seconds, *nanos, timezone, property_name)?,
        ScalarValue::Duration {
            months,
            days,
            seconds,
            nanos,
        } => duration_property(*months, *days, *seconds, *nanos, property_name).map(Some)?,
        _ => None,
    };
    let resolved =
        resolved.ok_or_else(|| unsupported_temporal_property(value.type_name(), property_name))?;
    let ResultValue::Scalar(resolved) = resolved else {
        return Err(Error::internal(
            "temporal field accessor returned a non-scalar value",
        ));
    };
    Ok(resolved)
}

fn temporal_date_property(epoch_day: i64, property: &str) -> Result<Option<ResultValue>> {
    if !matches!(
        property,
        "year"
            | "quarter"
            | "month"
            | "week"
            | "weekyear"
            | "day"
            | "ordinalday"
            | "weekday"
            | "dayofweek"
            | "dayofquarter"
    ) {
        return Ok(None);
    }
    let date = CivilDate::from_epoch_day(epoch_day)?;
    let value = match property {
        "year" => date.year,
        "quarter" => i64::from((date.month - 1) / 3 + 1),
        "month" => i64::from(date.month),
        "week" => civil_iso_week(epoch_day)?.1,
        "weekyear" => civil_iso_week(epoch_day)?.0,
        "day" => i64::from(date.day),
        "ordinalday" => civil_ordinal_day(date)?,
        "weekday" | "dayofweek" => civil_iso_weekday(epoch_day),
        "dayofquarter" => civil_day_of_quarter(date)?,
        _ => return Ok(None),
    };
    Ok(Some(ResultValue::Scalar(ScalarValue::Integer(value))))
}

fn temporal_clock_property(nanos_of_day: i64, property: &str) -> Result<Option<ResultValue>> {
    if !matches!(
        property,
        "hour" | "minute" | "second" | "millisecond" | "microsecond" | "nanosecond"
    ) {
        return Ok(None);
    }
    validate_interval_clock(nanos_of_day)?;
    let seconds_of_day = nanos_of_day / 1_000_000_000;
    let nanos_of_second = nanos_of_day % 1_000_000_000;
    let value = match property {
        "hour" => seconds_of_day / 3_600,
        "minute" => (seconds_of_day / 60) % 60,
        "second" => seconds_of_day % 60,
        "millisecond" => nanos_of_second / 1_000_000,
        "microsecond" => nanos_of_second / 1_000,
        "nanosecond" => nanos_of_second,
        _ => return Ok(None),
    };
    Ok(Some(ResultValue::Scalar(ScalarValue::Integer(value))))
}

fn temporal_zoned_datetime_property(
    seconds: i64,
    nanos: u32,
    timezone: &str,
    property: &str,
) -> Result<Option<ResultValue>> {
    if property == "timezone" {
        return Ok(Some(string_value(timezone.to_owned())));
    }
    if property == "epochseconds" {
        return Ok(Some(ResultValue::Scalar(ScalarValue::Integer(seconds))));
    }
    if property == "epochmillis" {
        let milliseconds = seconds
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(i64::from(nanos / 1_000_000)))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "datetime epochMillis overflow"))?;
        return Ok(Some(ResultValue::Scalar(ScalarValue::Integer(
            milliseconds,
        ))));
    }

    let offset_seconds = timezone_offset_at(seconds, nanos, timezone)?;
    if let Some(value) =
        temporal_zone_property(timezone, offset_seconds, Some((seconds, nanos)), property)?
    {
        return Ok(Some(value));
    }
    let local_seconds = seconds
        .checked_add(i64::from(offset_seconds))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "datetime local clock overflow"))?;
    let local = IntervalLocalDateTime::from_stored(local_seconds, nanos)?;
    match temporal_date_property(local.epoch_day, property)? {
        Some(value) => Ok(Some(value)),
        None => temporal_clock_property(local.nanos_of_day, property),
    }
}

fn temporal_zone_property(
    timezone: &str,
    offset_seconds: i32,
    instant: Option<(i64, u32)>,
    property: &str,
) -> Result<Option<ResultValue>> {
    let value = match property {
        "timezone" => string_value(timezone.to_owned()),
        "offset" => string_value(temporal_offset_string(offset_seconds)?),
        "offsetminutes" => {
            ResultValue::Scalar(ScalarValue::Integer(i64::from(offset_seconds) / 60))
        }
        "offsetseconds" => ResultValue::Scalar(ScalarValue::Integer(i64::from(offset_seconds))),
        "epochseconds" => match instant {
            Some((seconds, _)) => ResultValue::Scalar(ScalarValue::Integer(seconds)),
            None => return Ok(None),
        },
        "epochmillis" => match instant {
            Some((seconds, nanos)) => {
                let milliseconds = seconds
                    .checked_mul(1_000)
                    .and_then(|value| value.checked_add(i64::from(nanos / 1_000_000)))
                    .ok_or_else(|| {
                        Error::new(ErrorCode::TemporalRange, "datetime epochMillis overflow")
                    })?;
                ResultValue::Scalar(ScalarValue::Integer(milliseconds))
            }
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    Ok(Some(value))
}

fn temporal_offset_string(offset_seconds: i32) -> Result<String> {
    chrono::FixedOffset::east_opt(offset_seconds)
        .map(|offset| offset.to_string())
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "temporal UTC offset is invalid"))
}

fn civil_iso_weekday(epoch_day: i64) -> i64 {
    (epoch_day.rem_euclid(7) + 3).rem_euclid(7) + 1
}

fn civil_iso_week(epoch_day: i64) -> Result<(i64, i64)> {
    let weekday = civil_iso_weekday(epoch_day);
    let thursday = epoch_day
        .checked_add(4 - weekday)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "ISO week date overflow"))?;
    let week_year = CivilDate::from_epoch_day(thursday)?.year;
    let january_fourth = CivilDate::new(week_year, 1, 4)?.epoch_day()?;
    let week_one_monday = january_fourth
        .checked_sub(civil_iso_weekday(january_fourth) - 1)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "ISO week date overflow"))?;
    Ok((week_year, (epoch_day - week_one_monday).div_euclid(7) + 1))
}

fn civil_ordinal_day(date: CivilDate) -> Result<i64> {
    let mut ordinal = i64::from(date.day);
    for month in 1..date.month {
        ordinal = ordinal
            .checked_add(i64::from(
                civil_days_in_month(date.year, month).ok_or_else(|| {
                    Error::new(ErrorCode::TemporalRange, "calendar month is invalid")
                })?,
            ))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "ordinal day overflow"))?;
    }
    Ok(ordinal)
}

fn civil_day_of_quarter(date: CivilDate) -> Result<i64> {
    let quarter_start = ((date.month - 1) / 3) * 3 + 1;
    let mut day = i64::from(date.day);
    for month in quarter_start..date.month {
        day = day
            .checked_add(i64::from(
                civil_days_in_month(date.year, month).ok_or_else(|| {
                    Error::new(ErrorCode::TemporalRange, "calendar month is invalid")
                })?,
            ))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "quarter day overflow"))?;
    }
    Ok(day)
}

fn unsupported_temporal_property(value_type: &str, property: &str) -> Error {
    Error::new(
        ErrorCode::QueryType,
        format!("UnsupportedTemporalUnit: no such {value_type} field `{property}`"),
    )
}

const TEMPORAL_MAX_YEAR: i64 = 999_999_999;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CivilDate {
    year: i64,
    month: u32,
    day: u32,
}

impl CivilDate {
    fn new(year: i64, month: u32, day: u32) -> Result<Self> {
        if !(-TEMPORAL_MAX_YEAR..=TEMPORAL_MAX_YEAR).contains(&year) {
            return Err(Error::new(
                ErrorCode::TemporalRange,
                "calendar year is outside the supported range",
            ));
        }
        let maximum = civil_days_in_month(year, month).ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: calendar month must be between 1 and 12",
            )
        })?;
        if day == 0 || day > maximum {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: calendar day is invalid for the month",
            ));
        }
        Ok(Self { year, month, day })
    }

    fn from_epoch_day(epoch_day: i64) -> Result<Self> {
        let shifted = i128::from(epoch_day)
            .checked_add(719_468)
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))?;
        let era = shifted.div_euclid(146_097);
        let day_of_era = shifted - era * 146_097;
        let year_of_era =
            (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
        let mut year = year_of_era + era * 400;
        let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
        let month_prime = (5 * day_of_year + 2) / 153;
        let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
        let month = month_prime + if month_prime < 10 { 3 } else { -9 };
        if month <= 2 {
            year += 1;
        }
        Self::new(
            i64::try_from(year)
                .map_err(|_| Error::new(ErrorCode::TemporalRange, "calendar year overflow"))?,
            u32::try_from(month)
                .map_err(|_| Error::new(ErrorCode::TemporalRange, "calendar month overflow"))?,
            u32::try_from(day)
                .map_err(|_| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))?,
        )
    }

    fn epoch_day(self) -> Result<i64> {
        let mut year = i128::from(self.year);
        if self.month <= 2 {
            year -= 1;
        }
        let era = year.div_euclid(400);
        let year_of_era = year - era * 400;
        let month_prime = i128::from(self.month) + if self.month > 2 { -3 } else { 9 };
        let day_of_year = (153 * month_prime + 2) / 5 + i128::from(self.day) - 1;
        let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
        let epoch_day = era
            .checked_mul(146_097)
            .and_then(|value| value.checked_add(day_of_era))
            .and_then(|value| value.checked_sub(719_468))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))?;
        i64::try_from(epoch_day)
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))
    }

    fn add_months(self, months: i64) -> Result<Self> {
        let total_month = i128::from(self.year)
            .checked_mul(12)
            .and_then(|value| value.checked_add(i128::from(self.month - 1)))
            .and_then(|value| value.checked_add(i128::from(months)))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar month overflow"))?;
        let year = i64::try_from(total_month.div_euclid(12))
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "calendar year overflow"))?;
        let month = u32::try_from(total_month.rem_euclid(12) + 1)
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "calendar month overflow"))?;
        let maximum = civil_days_in_month(year, month).ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "calendar month is outside its range",
            )
        })?;
        Self::new(year, month, self.day.min(maximum))
    }
}

const fn civil_is_leap_year(year: i64) -> bool {
    year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0)
}

const fn civil_days_in_month(year: i64, month: u32) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 if civil_is_leap_year(year) => Some(29),
        2 => Some(28),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IntervalLocalDateTime {
    epoch_day: i64,
    nanos_of_day: i64,
}

impl IntervalLocalDateTime {
    fn from_stored(seconds: i64, nanos: u32) -> Result<Self> {
        if nanos >= 1_000_000_000 {
            return Err(Error::new(
                ErrorCode::TemporalRange,
                "local datetime nanoseconds are invalid",
            ));
        }
        let epoch_day = seconds.div_euclid(86_400);
        let second_of_day = seconds.rem_euclid(86_400);
        let nanos_of_day = second_of_day
            .checked_mul(1_000_000_000)
            .and_then(|value| value.checked_add(i64::from(nanos)))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "local datetime overflow"))?;
        CivilDate::from_epoch_day(epoch_day)?;
        Ok(Self {
            epoch_day,
            nanos_of_day,
        })
    }

    fn stored(self) -> Result<(i64, u32)> {
        if !(0..DURATION_NANOS_PER_DAY as i64).contains(&self.nanos_of_day) {
            return Err(Error::new(
                ErrorCode::TemporalRange,
                "local datetime clock is outside one day",
            ));
        }
        let seconds = self
            .epoch_day
            .checked_mul(86_400)
            .and_then(|value| value.checked_add(self.nanos_of_day / 1_000_000_000))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "local datetime overflow"))?;
        let nanos = u32::try_from(self.nanos_of_day % 1_000_000_000).map_err(|_| {
            Error::new(
                ErrorCode::TemporalRange,
                "local datetime nanoseconds are invalid",
            )
        })?;
        Ok((seconds, nanos))
    }

    fn date(self) -> Result<CivilDate> {
        CivilDate::from_epoch_day(self.epoch_day)
    }

    fn add_months(self, months: i64) -> Result<Self> {
        let date = self.date()?.add_months(months)?;
        Ok(Self {
            epoch_day: date.epoch_day()?,
            nanos_of_day: self.nanos_of_day,
        })
    }

    fn add_days(self, days: i64) -> Result<Self> {
        Ok(Self {
            epoch_day: self
                .epoch_day
                .checked_add(days)
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))?,
            nanos_of_day: self.nanos_of_day,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum IntervalZone {
    Fixed(i32),
    Named(Arc<str>),
}

impl IntervalZone {
    fn parse(timezone: &str) -> Result<Self> {
        if timezone.eq_ignore_ascii_case("UTC") || timezone.eq_ignore_ascii_case("Z") {
            return Ok(Self::Fixed(0));
        }
        if let Ok(offset) = parse_fixed_timezone(timezone) {
            return Ok(Self::Fixed(offset.local_minus_utc()));
        }
        let zone = timezone.parse::<chrono_tz::Tz>().map_err(|_| {
            Error::new(
                ErrorCode::QueryType,
                format!("InvalidArgumentValue: unknown timezone `{timezone}`"),
            )
        })?;
        Ok(Self::Named(Arc::from(zone.name())))
    }

    fn offset_at(&self, seconds: i64, nanos: u32) -> Result<i32> {
        match self {
            Self::Fixed(offset) => Ok(*offset),
            Self::Named(timezone) => timezone_offset_at(seconds, nanos, timezone),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum IntervalTemporal {
    Date {
        epoch_day: i64,
    },
    LocalTime {
        nanos_of_day: i64,
    },
    ZonedTime {
        nanos_of_day: i64,
        offset_seconds: i32,
    },
    LocalDateTime(IntervalLocalDateTime),
    ZonedDateTime {
        seconds: i64,
        nanos: u32,
        zone: IntervalZone,
    },
}

impl IntervalTemporal {
    fn from_value(value: &ResultValue) -> Result<Self> {
        match value {
            ResultValue::Scalar(ScalarValue::Date(days)) => {
                let epoch_day = i64::from(*days);
                CivilDate::from_epoch_day(epoch_day)?;
                Ok(Self::Date { epoch_day })
            }
            ResultValue::Scalar(ScalarValue::LocalTime(nanos_of_day)) => {
                validate_interval_clock(*nanos_of_day)?;
                Ok(Self::LocalTime {
                    nanos_of_day: *nanos_of_day,
                })
            }
            ResultValue::Scalar(ScalarValue::ZonedTime {
                nanos,
                offset_seconds,
            }) => {
                validate_interval_clock(*nanos)?;
                Ok(Self::ZonedTime {
                    nanos_of_day: *nanos,
                    offset_seconds: *offset_seconds,
                })
            }
            ResultValue::Scalar(ScalarValue::LocalDateTime { seconds, nanos }) => Ok(
                Self::LocalDateTime(IntervalLocalDateTime::from_stored(*seconds, *nanos)?),
            ),
            ResultValue::Scalar(ScalarValue::ZonedDateTime {
                seconds,
                nanos,
                timezone,
            }) => Ok(Self::ZonedDateTime {
                seconds: *seconds,
                nanos: *nanos,
                zone: IntervalZone::parse(timezone)?,
            }),
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentType: duration between functions require temporal values",
            )),
        }
    }

    const fn has_date(&self) -> bool {
        matches!(
            self,
            Self::Date { .. } | Self::LocalDateTime(_) | Self::ZonedDateTime { .. }
        )
    }

    const fn has_time(&self) -> bool {
        !matches!(self, Self::Date { .. })
    }

    fn zone(&self) -> Option<IntervalZone> {
        match self {
            Self::ZonedTime { offset_seconds, .. } => Some(IntervalZone::Fixed(*offset_seconds)),
            Self::ZonedDateTime { zone, .. } => Some(zone.clone()),
            _ => None,
        }
    }

    fn date_epoch_day(&self) -> Result<i64> {
        match self {
            Self::Date { epoch_day } => Ok(*epoch_day),
            Self::LocalDateTime(local) => Ok(local.epoch_day),
            Self::ZonedDateTime {
                seconds,
                nanos,
                zone,
            } => Ok(zoned_interval_local(*seconds, *nanos, zone)?.epoch_day),
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "temporal value has no date component",
            )),
        }
    }

    fn attach_time(self) -> Self {
        match self {
            Self::Date { epoch_day } => Self::LocalDateTime(IntervalLocalDateTime {
                epoch_day,
                nanos_of_day: 0,
            }),
            value => value,
        }
    }

    fn attach_date(self, epoch_day: i64) -> Result<Self> {
        match self {
            Self::LocalTime { nanos_of_day } => Ok(Self::LocalDateTime(IntervalLocalDateTime {
                epoch_day,
                nanos_of_day,
            })),
            Self::ZonedTime {
                nanos_of_day,
                offset_seconds,
            } => interval_zoned_from_local(
                IntervalLocalDateTime {
                    epoch_day,
                    nanos_of_day,
                },
                IntervalZone::Fixed(offset_seconds),
            ),
            value => Ok(value),
        }
    }

    fn attach_zone(self, zone: IntervalZone) -> Result<Self> {
        match self {
            Self::LocalTime { nanos_of_day } => match zone {
                IntervalZone::Fixed(offset_seconds) => Ok(Self::ZonedTime {
                    nanos_of_day,
                    offset_seconds,
                }),
                IntervalZone::Named(_) => Err(Error::new(
                    ErrorCode::QueryType,
                    "named timezones cannot be attached to a local time without a date",
                )),
            },
            Self::LocalDateTime(local) => interval_zoned_from_local(local, zone),
            value => Ok(value),
        }
    }

    fn add_months(self, months: i64) -> Result<Self> {
        match self {
            Self::Date { epoch_day } => {
                let date = CivilDate::from_epoch_day(epoch_day)?.add_months(months)?;
                Ok(Self::Date {
                    epoch_day: date.epoch_day()?,
                })
            }
            Self::LocalDateTime(local) => Ok(Self::LocalDateTime(local.add_months(months)?)),
            Self::ZonedDateTime {
                seconds,
                nanos,
                zone,
            } => {
                let local = zoned_interval_local(seconds, nanos, &zone)?.add_months(months)?;
                interval_zoned_from_local(local, zone)
            }
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "months cannot be added to a temporal value without a date",
            )),
        }
    }

    fn add_days(self, days: i64) -> Result<Self> {
        match self {
            Self::Date { epoch_day } => Ok(Self::Date {
                epoch_day: epoch_day
                    .checked_add(days)
                    .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))?,
            }),
            Self::LocalDateTime(local) => Ok(Self::LocalDateTime(local.add_days(days)?)),
            Self::ZonedDateTime {
                seconds,
                nanos,
                zone,
            } => {
                let local = zoned_interval_local(seconds, nanos, &zone)?.add_days(days)?;
                interval_zoned_from_local(local, zone)
            }
            _ => Err(Error::new(
                ErrorCode::QueryType,
                "days cannot be added to a temporal value without a date",
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntervalUnit {
    Months,
    Days,
    Nanos,
}

fn validate_interval_clock(nanos_of_day: i64) -> Result<()> {
    if (0..DURATION_NANOS_PER_DAY as i64).contains(&nanos_of_day) {
        Ok(())
    } else {
        Err(Error::new(
            ErrorCode::TemporalRange,
            "temporal clock is outside one day",
        ))
    }
}

fn zoned_interval_local(
    seconds: i64,
    nanos: u32,
    zone: &IntervalZone,
) -> Result<IntervalLocalDateTime> {
    let offset = i64::from(zone.offset_at(seconds, nanos)?);
    let local_seconds = seconds
        .checked_add(offset)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "zoned datetime overflow"))?;
    IntervalLocalDateTime::from_stored(local_seconds, nanos)
}

fn interval_zoned_from_local(
    local: IntervalLocalDateTime,
    zone: IntervalZone,
) -> Result<IntervalTemporal> {
    let (local_seconds, nanos) = local.stored()?;
    let seconds = match &zone {
        IntervalZone::Fixed(offset_seconds) => local_seconds
            .checked_sub(i64::from(*offset_seconds))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "zoned datetime overflow"))?,
        IntervalZone::Named(timezone) => {
            let date = local.date()?;
            let year = i32::try_from(date.year).map_err(|_| {
                Error::new(
                    ErrorCode::TemporalRange,
                    "named-zone datetime is outside the supported calendar range",
                )
            })?;
            let date =
                chrono::NaiveDate::from_ymd_opt(year, date.month, date.day).ok_or_else(|| {
                    Error::new(
                        ErrorCode::TemporalRange,
                        "named-zone datetime is outside the supported calendar range",
                    )
                })?;
            let local = date.and_time(clock_from_nanos(local.nanos_of_day)?);
            let ResultValue::Scalar(ScalarValue::ZonedDateTime { seconds, .. }) =
                zoned_datetime_scalar(local, timezone)?
            else {
                return Err(Error::internal(
                    "zoned datetime construction returned the wrong value type",
                ));
            };
            seconds
        }
    };
    Ok(IntervalTemporal::ZonedDateTime {
        seconds,
        nanos,
        zone,
    })
}

fn normalize_interval_pair(
    mut from: IntervalTemporal,
    mut to: IntervalTemporal,
    unit: IntervalUnit,
) -> Result<(IntervalTemporal, IntervalTemporal)> {
    if unit == IntervalUnit::Nanos {
        from = from.attach_time();
        to = to.attach_time();
    } else if from.has_time() && !to.has_time() {
        to = to.attach_time();
    } else if to.has_time() && !from.has_time() {
        from = from.attach_time();
    }

    if from.has_date() && !to.has_date() {
        to = to.attach_date(from.date_epoch_day()?)?;
    } else if to.has_date() && !from.has_date() {
        from = from.attach_date(to.date_epoch_day()?)?;
    }

    if let Some(zone) = from.zone()
        && to.zone().is_none()
    {
        to = to.attach_zone(zone)?;
    } else if let Some(zone) = to.zone()
        && from.zone().is_none()
    {
        from = from.attach_zone(zone)?;
    }
    Ok((from, to))
}

fn adjusted_end_epoch_day(from: IntervalLocalDateTime, to: IntervalLocalDateTime) -> Result<i64> {
    if to.epoch_day > from.epoch_day && to.nanos_of_day < from.nanos_of_day {
        to.epoch_day
            .checked_sub(1)
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))
    } else if to.epoch_day < from.epoch_day && to.nanos_of_day > from.nanos_of_day {
        to.epoch_day
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))
    } else {
        Ok(to.epoch_day)
    }
}

fn complete_months_between_dates(from: CivilDate, to: CivilDate) -> Result<i64> {
    let packed = |date: CivilDate| {
        i128::from(date.year)
            .checked_mul(12)
            .and_then(|value| value.checked_add(i128::from(date.month - 1)))
            .and_then(|value| value.checked_mul(32))
            .and_then(|value| value.checked_add(i128::from(date.day)))
    };
    let from = packed(from)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar month overflow"))?;
    let to = packed(to)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar month overflow"))?;
    i64::try_from((to - from) / 32)
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "duration months overflow"))
}

fn interval_until_months(from: IntervalTemporal, to: IntervalTemporal) -> Result<i64> {
    let (from, to) = normalize_interval_pair(from, to, IntervalUnit::Months)?;
    match (from, to) {
        (
            IntervalTemporal::Date {
                epoch_day: from_day,
            },
            IntervalTemporal::Date { epoch_day: to_day },
        ) => complete_months_between_dates(
            CivilDate::from_epoch_day(from_day)?,
            CivilDate::from_epoch_day(to_day)?,
        ),
        (IntervalTemporal::LocalDateTime(from), IntervalTemporal::LocalDateTime(to)) => {
            let to_day = adjusted_end_epoch_day(from, to)?;
            complete_months_between_dates(from.date()?, CivilDate::from_epoch_day(to_day)?)
        }
        (
            IntervalTemporal::ZonedDateTime {
                seconds: from_seconds,
                nanos: from_nanos,
                zone: from_zone,
            },
            IntervalTemporal::ZonedDateTime {
                seconds: to_seconds,
                nanos: to_nanos,
                ..
            },
        ) => {
            let from = zoned_interval_local(from_seconds, from_nanos, &from_zone)?;
            let to = zoned_interval_local(to_seconds, to_nanos, &from_zone)?;
            let to_day = adjusted_end_epoch_day(from, to)?;
            complete_months_between_dates(from.date()?, CivilDate::from_epoch_day(to_day)?)
        }
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "UnsupportedTemporalUnit: months require temporal values with a date",
        )),
    }
}

fn interval_until_days(from: IntervalTemporal, to: IntervalTemporal) -> Result<i64> {
    let (from, to) = normalize_interval_pair(from, to, IntervalUnit::Days)?;
    match (from, to) {
        (
            IntervalTemporal::Date {
                epoch_day: from_day,
            },
            IntervalTemporal::Date { epoch_day: to_day },
        ) => to_day
            .checked_sub(from_day)
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration days overflow")),
        (IntervalTemporal::LocalDateTime(from), IntervalTemporal::LocalDateTime(to)) => {
            adjusted_end_epoch_day(from, to)?
                .checked_sub(from.epoch_day)
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration days overflow"))
        }
        (
            IntervalTemporal::ZonedDateTime {
                seconds: from_seconds,
                nanos: from_nanos,
                zone: from_zone,
            },
            IntervalTemporal::ZonedDateTime {
                seconds: to_seconds,
                nanos: to_nanos,
                ..
            },
        ) => {
            let from = zoned_interval_local(from_seconds, from_nanos, &from_zone)?;
            let to = zoned_interval_local(to_seconds, to_nanos, &from_zone)?;
            adjusted_end_epoch_day(from, to)?
                .checked_sub(from.epoch_day)
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration days overflow"))
        }
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "UnsupportedTemporalUnit: days require temporal values with a date",
        )),
    }
}

fn checked_interval_nanos(epoch_day: i64, nanos_of_day: i64) -> Result<i128> {
    i128::from(epoch_day)
        .checked_mul(DURATION_NANOS_PER_DAY)
        .and_then(|value| value.checked_add(i128::from(nanos_of_day)))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "temporal nanosecond overflow"))
}

fn checked_instant_nanos(seconds: i64, nanos: u32) -> Result<i128> {
    i128::from(seconds)
        .checked_mul(DURATION_NANOS_PER_SECOND)
        .and_then(|value| value.checked_add(i128::from(nanos)))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "temporal nanosecond overflow"))
}

fn interval_until_nanos(from: IntervalTemporal, to: IntervalTemporal) -> Result<i128> {
    let (from, to) = normalize_interval_pair(from, to, IntervalUnit::Nanos)?;
    let (from, to) = match (from, to) {
        (
            IntervalTemporal::LocalTime { nanos_of_day: from },
            IntervalTemporal::LocalTime { nanos_of_day: to },
        ) => (i128::from(from), i128::from(to)),
        (
            IntervalTemporal::ZonedTime {
                nanos_of_day: from,
                offset_seconds: from_offset,
            },
            IntervalTemporal::ZonedTime {
                nanos_of_day: to,
                offset_seconds: to_offset,
            },
        ) => (
            i128::from(from) - i128::from(from_offset) * DURATION_NANOS_PER_SECOND,
            i128::from(to) - i128::from(to_offset) * DURATION_NANOS_PER_SECOND,
        ),
        (IntervalTemporal::LocalDateTime(from), IntervalTemporal::LocalDateTime(to)) => (
            checked_interval_nanos(from.epoch_day, from.nanos_of_day)?,
            checked_interval_nanos(to.epoch_day, to.nanos_of_day)?,
        ),
        (
            IntervalTemporal::ZonedDateTime {
                seconds: from_seconds,
                nanos: from_nanos,
                ..
            },
            IntervalTemporal::ZonedDateTime {
                seconds: to_seconds,
                nanos: to_nanos,
                ..
            },
        ) => (
            checked_instant_nanos(from_seconds, from_nanos)?,
            checked_instant_nanos(to_seconds, to_nanos)?,
        ),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "temporal values cannot be normalized to a common clock",
            ));
        }
    };
    to.checked_sub(from)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))
}

fn temporal_duration_function(name: &str, values: &[ResultValue]) -> Result<ResultValue> {
    require_arity(name, values, 2)?;
    if values.iter().any(is_null_value) {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    let from = IntervalTemporal::from_value(&values[0])?;
    let to = IntervalTemporal::from_value(&values[1])?;
    match name {
        "duration.inmonths" => {
            normalized_duration_value(i128::from(interval_until_months(from, to)?), 0, 0, 0)
        }
        "duration.indays" => {
            normalized_duration_value(0, i128::from(interval_until_days(from, to)?), 0, 0)
        }
        "duration.inseconds" => normalized_duration_value(0, 0, 0, interval_until_nanos(from, to)?),
        "duration.between" => {
            let mut cursor = from.clone();
            let (months, days) = if from.has_date() && to.has_date() {
                let months = interval_until_months(cursor.clone(), to.clone())?;
                cursor = cursor.add_months(months)?;
                let days = interval_until_days(cursor.clone(), to.clone())?;
                cursor = cursor.add_days(days)?;
                (months, days)
            } else {
                (0, 0)
            };
            normalized_duration_value(
                i128::from(months),
                i128::from(days),
                0,
                interval_until_nanos(cursor, to)?,
            )
        }
        _ => Err(Error::internal(
            "temporal duration function dispatch is inconsistent",
        )),
    }
}

fn duration_constructor(value: &ResultValue) -> Result<ResultValue> {
    match value {
        ResultValue::Scalar(ScalarValue::String(value)) => {
            parse_duration(value).map(ResultValue::Scalar)
        }
        ResultValue::Map(map) => duration_from_map(map),
        ResultValue::Scalar(ScalarValue::Null) => Ok(ResultValue::Scalar(ScalarValue::Null)),
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentType: duration requires a STRING or MAP",
        )),
    }
}

fn duration_map_number(map: &BTreeMap<String, ResultValue>, key: &str) -> Result<DurationNumber> {
    match map.get(key) {
        None => Ok(DurationNumber::Integer(0)),
        Some(ResultValue::Scalar(ScalarValue::Integer(value))) => {
            Ok(DurationNumber::Integer(*value))
        }
        Some(ResultValue::Scalar(ScalarValue::Float(value))) => {
            let value = value.into_inner();
            if value.is_finite() {
                Ok(DurationNumber::Float(value))
            } else {
                Err(Error::new(
                    ErrorCode::QueryType,
                    format!("InvalidArgumentValue: duration field `{key}` must be finite"),
                ))
            }
        }
        Some(_) => Err(Error::new(
            ErrorCode::QueryType,
            format!("InvalidArgumentType: duration field `{key}` must be numeric"),
        )),
    }
}

fn duration_from_map(map: &BTreeMap<String, ResultValue>) -> Result<ResultValue> {
    for key in map.keys() {
        if !matches!(
            key.as_str(),
            "years"
                | "months"
                | "weeks"
                | "days"
                | "hours"
                | "minutes"
                | "seconds"
                | "milliseconds"
                | "microseconds"
                | "nanoseconds"
        ) {
            return Err(Error::new(
                ErrorCode::QueryType,
                format!("InvalidArgumentValue: `{key}` is not a duration field"),
            ));
        }
    }

    let years = duration_map_number(map, "years")?;
    let months = duration_map_number(map, "months")?;
    let weeks = duration_map_number(map, "weeks")?;
    let days = duration_map_number(map, "days")?;
    let hours = duration_map_number(map, "hours")?;
    let minutes = duration_map_number(map, "minutes")?;
    let seconds = duration_map_number(map, "seconds")?;
    let milliseconds = duration_map_number(map, "milliseconds")?;
    let microseconds = duration_map_number(map, "microseconds")?;
    let nanoseconds = duration_map_number(map, "nanoseconds")?;
    let has_float = [
        years,
        months,
        weeks,
        days,
        hours,
        minutes,
        seconds,
        milliseconds,
        microseconds,
        nanoseconds,
    ]
    .into_iter()
    .any(DurationNumber::is_float);

    if has_float {
        return approximate_duration_value(
            years.as_f64() * 12.0 + months.as_f64(),
            weeks.as_f64() * 7.0 + days.as_f64(),
            hours.as_f64() * 3_600.0 + minutes.as_f64() * 60.0 + seconds.as_f64(),
            milliseconds.as_f64() * 1_000_000.0
                + microseconds.as_f64() * 1_000.0
                + nanoseconds.as_f64(),
        );
    }

    let years = years.as_i128()?;
    let months = months.as_i128()?;
    let weeks = weeks.as_i128()?;
    let days = days.as_i128()?;
    let hours = hours.as_i128()?;
    let minutes = minutes.as_i128()?;
    let seconds = seconds.as_i128()?;
    let milliseconds = milliseconds.as_i128()?;
    let microseconds = microseconds.as_i128()?;
    let nanoseconds = nanoseconds.as_i128()?;

    let months = years
        .checked_mul(12)
        .and_then(|value| value.checked_add(months))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration months overflow"))?;
    let days = weeks
        .checked_mul(7)
        .and_then(|value| value.checked_add(days))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration days overflow"))?;
    let seconds = hours
        .checked_mul(3_600)
        .and_then(|value| {
            minutes
                .checked_mul(60)
                .and_then(|minutes| value.checked_add(minutes))
        })
        .and_then(|value| value.checked_add(seconds))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))?;
    let nanos = milliseconds
        .checked_mul(1_000_000)
        .and_then(|value| {
            microseconds
                .checked_mul(1_000)
                .and_then(|microseconds| value.checked_add(microseconds))
        })
        .and_then(|value| value.checked_add(nanoseconds))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration nanoseconds overflow"))?;
    normalized_duration_value(months, days, seconds, nanos)
}

fn approximate_duration_value(
    months: f64,
    mut days: f64,
    mut seconds: f64,
    mut nanos: f64,
) -> Result<ResultValue> {
    let months_whole = duration_f64_to_i64(months, "months")?;
    days += DURATION_AVERAGE_SECONDS_PER_MONTH * (months - months_whole as f64)
        / DURATION_SECONDS_PER_DAY as f64;
    let days_whole = duration_f64_to_i64(days, "days")?;
    seconds += DURATION_SECONDS_PER_DAY as f64 * (days - days_whole as f64);
    let seconds_whole = duration_f64_to_i64(seconds, "seconds")?;
    nanos += DURATION_NANOS_PER_SECOND as f64 * (seconds - seconds_whole as f64);
    let nanos_whole = duration_f64_to_i64(nanos, "nanoseconds")?;
    normalized_duration_value(
        i128::from(months_whole),
        i128::from(days_whole),
        i128::from(seconds_whole),
        i128::from(nanos_whole),
    )
}

fn duration_f64_to_i64(value: f64, component: &str) -> Result<i64> {
    const LOWER: f64 = i64::MIN as f64;
    const UPPER_EXCLUSIVE: f64 = 9_223_372_036_854_775_808.0;
    if value.is_finite() && value >= LOWER && value < UPPER_EXCLUSIVE {
        Ok(value.trunc() as i64)
    } else {
        Err(Error::new(
            ErrorCode::TemporalRange,
            format!("duration {component} component is outside the supported range"),
        ))
    }
}

fn evaluate_duration_addition(
    left: &ResultValue,
    right: &ResultValue,
) -> Result<Option<ResultValue>> {
    match (duration_parts(left), duration_parts(right)) {
        (Some(left), Some(right)) => duration_duration_arithmetic(left, right, 1).map(Some),
        (Some(duration), None) if is_temporal_value(right) => {
            apply_duration_to_temporal(right, duration, 1).map(Some)
        }
        (None, Some(duration)) if is_temporal_value(left) => {
            apply_duration_to_temporal(left, duration, 1).map(Some)
        }
        _ => Ok(None),
    }
}

fn evaluate_duration_subtraction(
    left: &ResultValue,
    right: &ResultValue,
) -> Result<Option<ResultValue>> {
    match (duration_parts(left), duration_parts(right)) {
        (Some(left), Some(right)) => duration_duration_arithmetic(left, right, -1).map(Some),
        (None, Some(duration)) if is_temporal_value(left) => {
            apply_duration_to_temporal(left, duration, -1).map(Some)
        }
        _ => Ok(None),
    }
}

fn evaluate_duration_multiplication(
    left: &ResultValue,
    right: &ResultValue,
) -> Result<Option<ResultValue>> {
    if let Some(duration) = duration_parts(left)
        && let Some(factor) = duration_numeric_value(right)
    {
        return scale_duration(duration, factor).map(Some);
    }
    if let Some(duration) = duration_parts(right)
        && let Some(factor) = duration_numeric_value(left)
    {
        return scale_duration(duration, factor).map(Some);
    }
    Ok(None)
}

fn evaluate_duration_division(
    left: &ResultValue,
    right: &ResultValue,
) -> Result<Option<ResultValue>> {
    let Some(duration) = duration_parts(left) else {
        return Ok(None);
    };
    let Some(divisor) = duration_numeric_value(right) else {
        return Ok(None);
    };
    let divisor = divisor.as_f64();
    if divisor == 0.0 {
        return Err(Error::new(
            ErrorCode::QueryType,
            "cannot divide a duration by zero",
        ));
    }
    approximate_duration_value(
        duration.months as f64 / divisor,
        duration.days as f64 / divisor,
        duration.seconds as f64 / divisor,
        f64::from(duration.nanos) / divisor,
    )
    .map(Some)
}

fn duration_numeric_value(value: &ResultValue) -> Option<DurationNumber> {
    match value {
        ResultValue::Scalar(ScalarValue::Integer(value)) => Some(DurationNumber::Integer(*value)),
        ResultValue::Scalar(ScalarValue::Float(value)) => {
            Some(DurationNumber::Float(value.into_inner()))
        }
        _ => None,
    }
}

fn duration_duration_arithmetic(
    left: DurationParts,
    right: DurationParts,
    right_sign: i128,
) -> Result<ResultValue> {
    let combine =
        |left: i64, right: i64| i128::from(left).checked_add(i128::from(right) * right_sign);
    normalized_duration_value(
        combine(left.months, right.months)
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration months overflow"))?,
        combine(left.days, right.days)
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration days overflow"))?,
        combine(left.seconds, right.seconds)
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))?,
        i128::from(left.nanos)
            .checked_add(i128::from(right.nanos) * right_sign)
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration nanoseconds overflow"))?,
    )
}

fn scale_duration(duration: DurationParts, factor: DurationNumber) -> Result<ResultValue> {
    match factor {
        DurationNumber::Integer(factor) => {
            let factor = i128::from(factor);
            normalized_duration_value(
                i128::from(duration.months)
                    .checked_mul(factor)
                    .ok_or_else(|| {
                        Error::new(ErrorCode::TemporalRange, "duration months overflow")
                    })?,
                i128::from(duration.days)
                    .checked_mul(factor)
                    .ok_or_else(|| {
                        Error::new(ErrorCode::TemporalRange, "duration days overflow")
                    })?,
                i128::from(duration.seconds)
                    .checked_mul(factor)
                    .ok_or_else(|| {
                        Error::new(ErrorCode::TemporalRange, "duration seconds overflow")
                    })?,
                i128::from(duration.nanos)
                    .checked_mul(factor)
                    .ok_or_else(|| {
                        Error::new(ErrorCode::TemporalRange, "duration nanoseconds overflow")
                    })?,
            )
        }
        DurationNumber::Float(factor) => approximate_duration_value(
            duration.months as f64 * factor,
            duration.days as f64 * factor,
            duration.seconds as f64 * factor,
            f64::from(duration.nanos) * factor,
        ),
    }
}

const fn is_temporal_value(value: &ResultValue) -> bool {
    matches!(
        value,
        ResultValue::Scalar(
            ScalarValue::Date(_)
                | ScalarValue::LocalTime(_)
                | ScalarValue::ZonedTime { .. }
                | ScalarValue::LocalDateTime { .. }
                | ScalarValue::ZonedDateTime { .. }
        )
    )
}

fn apply_duration_to_temporal(
    temporal: &ResultValue,
    duration: DurationParts,
    direction: i128,
) -> Result<ResultValue> {
    match temporal {
        ResultValue::Scalar(ScalarValue::Date(days)) => {
            let months = i128::from(duration.months)
                .checked_mul(direction)
                .and_then(|value| i64::try_from(value).ok())
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "date duration overflow"))?;
            let date = CivilDate::from_epoch_day(*days)?.add_months(months)?;
            let elapsed_days = i128::from(duration.seconds) / DURATION_SECONDS_PER_DAY;
            let days = i128::from(duration.days)
                .checked_add(elapsed_days)
                .and_then(|days| days.checked_mul(direction))
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "date duration overflow"))?;
            let days = i128::from(date.epoch_day()?)
                .checked_add(days)
                .and_then(|value| i64::try_from(value).ok())
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "date duration overflow"))?;
            CivilDate::from_epoch_day(days)?;
            Ok(ResultValue::Scalar(ScalarValue::Date(days)))
        }
        ResultValue::Scalar(ScalarValue::LocalTime(nanos)) => {
            let nanos = checked_add_clock_duration(*nanos, duration, direction)?;
            Ok(ResultValue::Scalar(ScalarValue::LocalTime(nanos)))
        }
        ResultValue::Scalar(ScalarValue::ZonedTime {
            nanos,
            offset_seconds,
        }) => {
            let nanos = checked_add_clock_duration(*nanos, duration, direction)?;
            Ok(ResultValue::Scalar(ScalarValue::ZonedTime {
                nanos,
                offset_seconds: *offset_seconds,
            }))
        }
        ResultValue::Scalar(ScalarValue::LocalDateTime { seconds, nanos }) => {
            let local = local_datetime_from_stored(*seconds, *nanos)?;
            let local = checked_add_calendar_to_local_datetime(local, duration, direction)?;
            let (seconds, nanos) = checked_add_timestamp_duration(
                local.and_utc().timestamp(),
                local.and_utc().timestamp_subsec_nanos(),
                duration,
                direction,
            )?;
            local_datetime_scalar(local_datetime_from_stored(seconds, nanos)?)
        }
        ResultValue::Scalar(ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        }) => {
            let (calendar_seconds, calendar_nanos) = if duration.months == 0 && duration.days == 0 {
                (*seconds, *nanos)
            } else {
                let local = zoned_datetime_local(*seconds, *nanos, timezone)?;
                let local = checked_add_calendar_to_local_datetime(local, duration, direction)?;
                let ResultValue::Scalar(ScalarValue::ZonedDateTime { seconds, nanos, .. }) =
                    zoned_datetime_scalar(local, timezone)?
                else {
                    return Err(Error::internal(
                        "zoned datetime construction returned the wrong value type",
                    ));
                };
                (seconds, nanos)
            };
            let (seconds, nanos) = checked_add_timestamp_duration(
                calendar_seconds,
                calendar_nanos,
                duration,
                direction,
            )?;
            zoned_datetime_at_instant(seconds, nanos, timezone)
        }
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "duration arithmetic requires a temporal value",
        )),
    }
}

/// Canonical scalar entrypoint shared by native row backends and the generic evaluator.
/// Backends provide the already-normalized four duration components and receive the exact
/// canonical temporal shape; no backend is allowed to manufacture a host-side sort key.
pub fn apply_duration_to_temporal_scalar(
    temporal: &ScalarValue,
    months: i64,
    days: i64,
    seconds: i64,
    nanos: i32,
) -> Result<ScalarValue> {
    let result = apply_duration_to_temporal(
        &ResultValue::Scalar(temporal.clone()),
        DurationParts {
            months,
            days,
            seconds,
            nanos,
        },
        1,
    )?;
    let ResultValue::Scalar(result) = result else {
        return Err(Error::internal(
            "temporal duration arithmetic returned a non-scalar value",
        ));
    };
    Ok(result)
}

fn checked_add_calendar_to_local_datetime(
    local: chrono::NaiveDateTime,
    duration: DurationParts,
    direction: i128,
) -> Result<chrono::NaiveDateTime> {
    let date = checked_add_calendar_months(local.date(), i128::from(duration.months) * direction)?;
    let date = checked_add_calendar_days(date, i128::from(duration.days) * direction)?;
    Ok(date.and_time(local.time()))
}

fn checked_add_calendar_months(date: chrono::NaiveDate, months: i128) -> Result<chrono::NaiveDate> {
    let total_month = i128::from(date.year())
        .checked_mul(12)
        .and_then(|value| value.checked_add(i128::from(date.month0())))
        .and_then(|value| value.checked_add(months))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar month overflow"))?;
    let year = i32::try_from(total_month.div_euclid(12))
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "calendar year overflow"))?;
    let month = u32::try_from(total_month.rem_euclid(12) + 1)
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "calendar month overflow"))?;
    let mut day = date.day();
    loop {
        if let Some(date) = chrono::NaiveDate::from_ymd_opt(year, month, day) {
            return Ok(date);
        }
        day = day.checked_sub(1).ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "calendar date is outside the supported range",
            )
        })?;
    }
}

fn checked_add_calendar_days(date: chrono::NaiveDate, days: i128) -> Result<chrono::NaiveDate> {
    let days = i128::from(date.num_days_from_ce())
        .checked_add(days)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))?;
    let days = i32::try_from(days)
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "calendar day overflow"))?;
    chrono::NaiveDate::from_num_days_from_ce_opt(days).ok_or_else(|| {
        Error::new(
            ErrorCode::TemporalRange,
            "calendar date is outside the supported range",
        )
    })
}

fn checked_add_clock_duration(
    clock_nanos: i64,
    duration: DurationParts,
    direction: i128,
) -> Result<i64> {
    let elapsed = duration_elapsed_nanos(duration, direction)?;
    let clock = i128::from(clock_nanos)
        .checked_add(elapsed)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "time duration overflow"))?
        .rem_euclid(DURATION_NANOS_PER_DAY);
    i64::try_from(clock).map_err(|_| Error::new(ErrorCode::TemporalRange, "time duration overflow"))
}

fn duration_elapsed_nanos(duration: DurationParts, direction: i128) -> Result<i128> {
    i128::from(duration.seconds)
        .checked_mul(DURATION_NANOS_PER_SECOND)
        .and_then(|value| value.checked_add(i128::from(duration.nanos)))
        .and_then(|value| value.checked_mul(direction))
        .ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "duration clock component overflow",
            )
        })
}

fn checked_add_timestamp_duration(
    seconds: i64,
    nanos: u32,
    duration: DurationParts,
    direction: i128,
) -> Result<(i64, u32)> {
    let elapsed = duration_elapsed_nanos(duration, direction)?;
    let timestamp = i128::from(seconds)
        .checked_mul(DURATION_NANOS_PER_SECOND)
        .and_then(|value| value.checked_add(i128::from(nanos)))
        .and_then(|value| value.checked_add(elapsed))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "datetime duration overflow"))?;
    let seconds = i64::try_from(timestamp.div_euclid(DURATION_NANOS_PER_SECOND))
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "datetime duration overflow"))?;
    let nanos = u32::try_from(timestamp.rem_euclid(DURATION_NANOS_PER_SECOND))
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "datetime duration overflow"))?;
    chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos).ok_or_else(|| {
        Error::new(
            ErrorCode::TemporalRange,
            "datetime is outside the supported range",
        )
    })?;
    Ok((seconds, nanos))
}

#[derive(Clone, Copy)]
enum NumericOperation {
    Subtract,
    Multiply,
}

fn evaluate_division(left: ResultValue, right: ResultValue) -> Result<ResultValue> {
    match (left, right) {
        (
            ResultValue::Scalar(ScalarValue::Integer(dividend)),
            ResultValue::Scalar(ScalarValue::Integer(divisor)),
        ) => {
            if divisor == 0 {
                return Err(Error::new(ErrorCode::QueryType, "division by zero"));
            }
            dividend
                .checked_div(divisor)
                .map(ScalarValue::Integer)
                .map(ResultValue::Scalar)
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "integer arithmetic overflow"))
        }
        (left, right) => Ok(number(numeric(&left)? / numeric(&right)?)),
    }
}

fn evaluate_modulo(left: ResultValue, right: ResultValue) -> Result<ResultValue> {
    match (left, right) {
        (
            ResultValue::Scalar(ScalarValue::Integer(dividend)),
            ResultValue::Scalar(ScalarValue::Integer(divisor)),
        ) => {
            if divisor == 0 {
                return Err(Error::new(ErrorCode::QueryType, "modulo by zero"));
            }
            Ok(ResultValue::Scalar(ScalarValue::Integer(
                dividend.wrapping_rem(divisor),
            )))
        }
        (left, right) => Ok(number(numeric(&left)? % numeric(&right)?)),
    }
}

fn numeric_binary(
    left: ResultValue,
    right: ResultValue,
    operation: NumericOperation,
) -> Result<ResultValue> {
    match (left, right) {
        (
            ResultValue::Scalar(ScalarValue::Integer(left)),
            ResultValue::Scalar(ScalarValue::Integer(right)),
        ) => {
            let result = match operation {
                NumericOperation::Subtract => left.checked_sub(right),
                NumericOperation::Multiply => left.checked_mul(right),
            };
            result
                .map(ScalarValue::Integer)
                .map(ResultValue::Scalar)
                .ok_or_else(|| Error::new(ErrorCode::QueryType, "integer arithmetic overflow"))
        }
        (left, right) => {
            let left = numeric(&left)?;
            let right = numeric(&right)?;
            Ok(number(match operation {
                NumericOperation::Subtract => left - right,
                NumericOperation::Multiply => left * right,
            }))
        }
    }
}

const fn is_null_value(value: &ResultValue) -> bool {
    matches!(value, ResultValue::Scalar(ScalarValue::Null))
}

/// Converts protocol/result data into an execution binding without granting entity authority.
/// Container shape is retained so later list/map operations can preserve any statement-owned
/// bindings alongside these leaves, but public node, relationship, and path values stay ordinary
/// values even when their IDs happen to exist in the current graph.
fn checked_result_binding(
    value: ResultValue,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    fn convert(
        value: ResultValue,
        context: &ExecutionContext<'_>,
        visited: &mut usize,
    ) -> Result<BindingValue> {
        if *visited & 4095 == 0 {
            check_execution(context)?;
        }
        *visited = visited.saturating_add(1);
        match value {
            ResultValue::List(values) => Ok(BindingValue::List(
                values
                    .into_iter()
                    .map(|value| convert(value, context, visited))
                    .collect::<Result<_>>()?,
            )),
            ResultValue::Map(values) => Ok(BindingValue::Map(
                values
                    .into_iter()
                    .map(|(name, value)| Ok((name, convert(value, context, visited)?)))
                    .collect::<Result<_>>()?,
            )),
            value => Ok(BindingValue::Value(value)),
        }
    }
    convert(value, context, &mut 0)
}

fn untrusted_result_binding(value: ResultValue) -> BindingValue {
    match value {
        ResultValue::List(values) => {
            BindingValue::List(values.into_iter().map(untrusted_result_binding).collect())
        }
        ResultValue::Map(values) => BindingValue::Map(
            values
                .into_iter()
                .map(|(name, value)| (name, untrusted_result_binding(value)))
                .collect(),
        ),
        value => BindingValue::Value(value),
    }
}

fn normalize_untrusted_container(value: BindingValue) -> BindingValue {
    match value {
        BindingValue::Value(ResultValue::List(values)) => {
            untrusted_result_binding(ResultValue::List(values))
        }
        BindingValue::Value(ResultValue::Map(values)) => {
            untrusted_result_binding(ResultValue::Map(values))
        }
        value => value,
    }
}

fn binding_to_result(value: &BindingValue, graph: &GraphReadView<'_>) -> Result<ResultValue> {
    match value {
        BindingValue::Node(dense) => materialize_node(graph, *dense).map(ResultValue::Node),
        BindingValue::Relationship(dense) => {
            materialize_edge(graph, *dense).map(ResultValue::Relationship)
        }
        BindingValue::Path {
            nodes,
            relationships,
        } => Ok(ResultValue::Path {
            nodes: nodes
                .iter()
                .map(|dense| materialize_node(graph, *dense))
                .collect::<Result<_>>()?,
            relationships: relationships
                .iter()
                .map(|dense| materialize_edge(graph, *dense))
                .collect::<Result<_>>()?,
        }),
        BindingValue::List(values) => Ok(ResultValue::List(
            values
                .iter()
                .map(|value| binding_to_result(value, graph))
                .collect::<Result<_>>()?,
        )),
        BindingValue::Map(values) => Ok(ResultValue::Map(
            values
                .iter()
                .map(|(name, value)| Ok((name.clone(), binding_to_result(value, graph)?)))
                .collect::<Result<_>>()?,
        )),
        BindingValue::Value(value) => Ok(value.clone()),
        BindingValue::Null => Ok(ResultValue::Scalar(ScalarValue::Null)),
    }
}

fn materialize_node(graph: &GraphReadView<'_>, dense: u32) -> Result<ResultNode> {
    let node = graph.node_dense(dense).ok_or_else(|| {
        if graph.node_dense_was_deleted(dense) {
            deleted_entity_access("node")
        } else {
            Error::new(ErrorCode::QueryType, "node binding does not exist")
        }
    })?;
    let labels = node
        .labels()
        .iter()
        .filter_map(|label| graph.label_name(*label).map(|name| name.to_string()))
        .collect();
    let properties = node
        .properties()
        .into_iter()
        .filter_map(|(property, value)| {
            graph
                .property_name(property)
                .map(|name| (name.to_string(), value))
        })
        .collect();
    Ok(ResultNode {
        id: node.id(),
        layer: node.layer(),
        revision: node.revision(),
        labels,
        properties,
    })
}

fn materialize_edge(graph: &GraphReadView<'_>, dense: u32) -> Result<ResultEdge> {
    let edge = graph.edge_dense(dense).ok_or_else(|| {
        if graph.deleted_edge_relationship_type(dense).is_some() {
            deleted_entity_access("relationship")
        } else {
            Error::new(ErrorCode::QueryType, "relationship binding does not exist")
        }
    })?;
    let relationship_type = graph
        .relationship_type_name(edge.relationship_type())
        .map_or_else(String::new, |name| name.to_string());
    let properties = edge
        .properties()
        .into_iter()
        .filter_map(|(property, value)| {
            graph
                .property_name(property)
                .map(|name| (name.to_string(), value))
        })
        .collect();
    Ok(ResultEdge {
        id: edge.id(),
        source: edge.source(),
        target: edge.target(),
        relationship_type,
        layer: edge.layer(),
        revision: edge.revision(),
        properties,
    })
}

fn rows_to_result(
    rows: &[Row],
    columns: &[String],
    graph: &GraphReadView<'_>,
    bookmark: Bookmark,
    statistics: StatementStats,
    max_batch_rows: usize,
    mut stream: Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<QueryResult> {
    let columns = if columns.is_empty() {
        rows.first()
            .map(|row| row.keys().cloned().collect())
            .unwrap_or_default()
    } else {
        columns.to_vec()
    };
    // A top-level Cypher statement with no result columns (for example `CREATE (n)`) has a
    // unit row internally so that later clauses can consume its bindings, but it exposes no
    // records to the client.  Do not leak that execution-only row through the query protocol.
    if columns.is_empty() {
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Schema(Vec::new()))?;
        }
        return Ok(QueryResult {
            schema: Vec::new(),
            batches: Vec::new(),
            bookmark,
            statistics,
            truncated: false,
        });
    }
    let mut types = vec![ColumnType::Null; columns.len()];
    for row in rows {
        for (index, name) in columns.iter().enumerate() {
            let value_type = row.get(name).map_or(ColumnType::Null, binding_column_type);
            if types[index] == ColumnType::Null {
                types[index] = value_type;
            } else if types[index] != value_type && value_type != ColumnType::Null {
                types[index] = ColumnType::Any;
            }
        }
    }
    let batch_size = max_batch_rows.max(1);
    let schema = columns
        .iter()
        .cloned()
        .zip(types.iter().cloned())
        .collect::<Vec<_>>();
    if let Some(emit) = stream.as_deref_mut() {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
    }
    let mut batches = Vec::new();
    for start in (0..rows.len()).step_by(batch_size) {
        let end = start.saturating_add(batch_size).min(rows.len());
        let batch_columns = columns
            .iter()
            .enumerate()
            .map(|(index, name)| {
                Ok(ResultColumn {
                    name: name.clone(),
                    value_type: types[index].clone(),
                    values: rows[start..end]
                        .iter()
                        .map(|row| {
                            binding_to_result(row.get(name).unwrap_or(&BindingValue::Null), graph)
                        })
                        .collect::<Result<Vec<_>>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let batch = ResultBatch {
            row_count: end - start,
            columns: batch_columns,
        };
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Batch(batch))?;
        } else {
            batches.push(batch);
        }
    }
    Ok(QueryResult {
        schema,
        batches,
        bookmark,
        statistics,
        truncated: false,
    })
}

fn binding_column_type(value: &BindingValue) -> ColumnType {
    match value {
        BindingValue::Node(_) => ColumnType::Node,
        BindingValue::Relationship(_) => ColumnType::Relationship,
        BindingValue::Path { .. } => ColumnType::Path,
        BindingValue::List(_) => ColumnType::List,
        BindingValue::Map(_) => ColumnType::Map,
        BindingValue::Value(value) => value.column_type(),
        BindingValue::Null => ColumnType::Null,
    }
}

const CREATED_AT_PROPERTY: &str = "created_at";

fn resolved_created_at(resolved_time_nanos: i64) -> Option<ScalarValue> {
    if resolved_time_nanos == 0 {
        return None;
    }
    Some(ScalarValue::ZonedDateTime {
        seconds: resolved_time_nanos.div_euclid(1_000_000_000),
        nanos: u32::try_from(resolved_time_nanos.rem_euclid(1_000_000_000)).ok()?,
        timezone: Arc::from("UTC"),
    })
}

fn add_automatic_created_at(
    properties: &mut Vec<(PropertyId, ScalarValue)>,
    property: PropertyId,
    created_at: ScalarValue,
) {
    if !properties
        .iter()
        .any(|(candidate, _)| *candidate == property)
    {
        properties.push((property, created_at));
    }
}

fn apply_mutation(state: &mut ExecutionState<'_>, mut mutation: GraphMutation) -> Result<()> {
    if let Some(created_at) = state.created_at.clone() {
        match &mut mutation {
            GraphMutation::InsertNode(input) => {
                let property = intern_property(CREATED_AT_PROPERTY, state)?;
                add_automatic_created_at(&mut input.properties, property, created_at);
            }
            GraphMutation::InsertEdge(input) => {
                let property = intern_property(CREATED_AT_PROPERTY, state)?;
                add_automatic_created_at(&mut input.properties, property, created_at);
            }
            _ => {}
        }
    }
    let write_target = match &mutation {
        GraphMutation::SetNodeProperty { node, .. }
        | GraphMutation::AddNodeLabels { node, .. }
        | GraphMutation::RemoveNodeLabels { node, .. }
        | GraphMutation::DeleteNode { node, .. } => Some(EntityDependency::Node(*node)),
        GraphMutation::SetEdgeProperty { edge, .. } | GraphMutation::DeleteEdge { edge, .. } => {
            Some(EntityDependency::Relationship(*edge))
        }
        GraphMutation::DeclareLabel { .. }
        | GraphMutation::DeclareProperty { .. }
        | GraphMutation::DeclareRelationshipType { .. }
        | GraphMutation::InsertNode(_)
        | GraphMutation::InsertEdge(_) => None,
    };
    state.graph.apply(&mutation)?;
    if let Some(write_target) = write_target {
        state.dependencies.write_targets.insert(write_target);
    }
    state.mutations.push(mutation);
    Ok(())
}

fn intern_label(name: &str, state: &mut ExecutionState<'_>) -> Result<LabelId> {
    if let Some(id) = state.graph.label(name) {
        return Ok(id);
    }
    let id = state.graph.intern_label(name)?;
    state.mutations.push(GraphMutation::DeclareLabel {
        name: name.to_owned(),
        id,
    });
    Ok(id)
}

fn intern_property(name: &str, state: &mut ExecutionState<'_>) -> Result<PropertyId> {
    if let Some(id) = state.graph.property(name) {
        return Ok(id);
    }
    let id = state.graph.intern_property(name)?;
    state.mutations.push(GraphMutation::DeclareProperty {
        name: name.to_owned(),
        id,
    });
    Ok(id)
}

fn intern_relationship_type(
    name: &str,
    state: &mut ExecutionState<'_>,
) -> Result<RelationshipTypeId> {
    if let Some(id) = state.graph.relationship_type(name) {
        return Ok(id);
    }
    let id = state.graph.intern_relationship_type(name)?;
    state
        .mutations
        .push(GraphMutation::DeclareRelationshipType {
            name: name.to_owned(),
            id,
        });
    Ok(id)
}

fn allocate_node_id(state: &mut ExecutionState<'_>) -> Result<NodeId> {
    loop {
        let id = state.graph.reserve_node_id(state.next_node_id)?;
        state.next_node_id = id.0 + 1;
        if !state.graph.contains_node_id(id) {
            return Ok(id);
        }
    }
}

fn allocate_edge_id(state: &mut ExecutionState<'_>) -> Result<EdgeId> {
    loop {
        let id = state.graph.reserve_edge_id(state.next_edge_id)?;
        state.next_edge_id = id.0 + 1;
        if !state.graph.contains_edge_id(id) {
            return Ok(id);
        }
    }
}

fn evaluate_properties(
    entries: &[(String, Expression)],
    row: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Vec<(PropertyId, ScalarValue)>> {
    let mut result = Vec::new();
    for (name, expression) in entries {
        let value = scalar(evaluate_state(expression, row, state, context)?)?;
        result.push((intern_property(name, state)?, value));
    }
    Ok(result)
}

fn validate_node_properties(
    _graph: &GraphStore,
    properties: &[(PropertyId, ScalarValue)],
) -> Result<()> {
    for (_, value) in properties {
        crate::graph::validate_property_value_shape(value)?;
    }
    Ok(())
}

fn validate_edge_properties(
    _graph: &GraphStore,
    properties: &[(PropertyId, ScalarValue)],
) -> Result<()> {
    for (_, value) in properties {
        crate::graph::validate_property_value_shape(value)?;
    }
    Ok(())
}

fn scalar(value: ResultValue) -> Result<ScalarValue> {
    value.into_property()
}

fn numeric(value: &ResultValue) -> Result<f64> {
    match value {
        ResultValue::Scalar(ScalarValue::Integer(value)) => Ok(*value as f64),
        ResultValue::Scalar(ScalarValue::Float(value)) => Ok(value.into_inner()),
        _ => Err(Error::new(ErrorCode::QueryType, "numeric value required")),
    }
}

fn integer(value: &ResultValue) -> Result<i64> {
    match value {
        ResultValue::Scalar(ScalarValue::Integer(value)) => Ok(*value),
        _ => Err(Error::new(ErrorCode::QueryType, "INTEGER value required")),
    }
}

fn normalize_list_slice_bound(bound: i64, length: usize) -> usize {
    if bound < 0 {
        match usize::try_from(bound.unsigned_abs()) {
            Ok(offset) => length.saturating_sub(offset),
            Err(_) => 0,
        }
    } else {
        match usize::try_from(bound) {
            Ok(bound) => bound.min(length),
            Err(_) => length,
        }
    }
}

/// Position addressed by a Cypher list index: non-negative indexes count from the start and
/// negative indexes from the end (`-1` is the last element). Out of range yields `None`, which
/// callers render as null.
fn list_position(index: i64, length: usize) -> Option<usize> {
    if index >= 0 {
        usize::try_from(index)
            .ok()
            .filter(|position| *position < length)
    } else {
        usize::try_from(index.unsigned_abs())
            .ok()
            .and_then(|from_end| length.checked_sub(from_end))
    }
}

fn evaluate_dynamic_index(value: ResultValue, index: ResultValue) -> Result<ResultValue> {
    if matches!(&value, ResultValue::Scalar(ScalarValue::Null))
        || matches!(&index, ResultValue::Scalar(ScalarValue::Null))
    {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    match value {
        ResultValue::List(values) => {
            let ResultValue::Scalar(ScalarValue::Integer(index)) = index else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentType: list index requires an INTEGER",
                ));
            };
            Ok(list_position(index, values.len())
                .and_then(|position| values.get(position).cloned())
                .unwrap_or(ResultValue::Scalar(ScalarValue::Null)))
        }
        ResultValue::Map(values) => {
            let ResultValue::Scalar(ScalarValue::String(index)) = index else {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "MapElementAccessByNonString: map index requires a STRING",
                ));
            };
            Ok(match values.get(index.as_ref()) {
                Some(value) => value.clone(),
                None => ResultValue::Scalar(ScalarValue::Null),
            })
        }
        ResultValue::Node(node) => dynamic_entity_property(&node.properties, index),
        ResultValue::Relationship(relationship) => {
            dynamic_entity_property(&relationship.properties, index)
        }
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentType: indexing requires a LIST, MAP, NODE, or RELATIONSHIP",
        )),
    }
}

fn dynamic_entity_property(
    properties: &BTreeMap<String, ScalarValue>,
    index: ResultValue,
) -> Result<ResultValue> {
    let ResultValue::Scalar(ScalarValue::String(index)) = index else {
        return Err(Error::new(
            ErrorCode::QueryType,
            "MapElementAccessByNonString: entity property index requires a STRING",
        ));
    };
    properties
        .get(index.as_ref())
        .cloned()
        .map(ResultValue::from_property)
        .transpose()
        .map(|value| value.unwrap_or(ResultValue::Scalar(ScalarValue::Null)))
}

fn range_integer(value: &ResultValue) -> Result<i64> {
    match value {
        ResultValue::Scalar(ScalarValue::Integer(value)) => Ok(*value),
        _ => Err(resident_range_type_error()),
    }
}

fn numeric_arg(values: &[ResultValue], index: usize) -> Result<f64> {
    numeric(
        values.get(index).ok_or_else(|| {
            Error::new(ErrorCode::QueryType, "numeric function argument is missing")
        })?,
    )
}

fn string_arg(values: &[ResultValue], index: usize) -> Result<String> {
    match values.get(index) {
        Some(ResultValue::Scalar(ScalarValue::String(value))) => Ok(value.to_string()),
        _ => Err(Error::new(ErrorCode::QueryType, "STRING argument required")),
    }
}

fn require_arity(name: &str, values: &[ResultValue], expected: usize) -> Result<()> {
    if values.len() == expected {
        Ok(())
    } else {
        Err(function_arity(name, &expected.to_string(), values.len()))
    }
}

fn function_arity(name: &str, expected: &str, actual: usize) -> Error {
    Error::new(
        ErrorCode::QueryType,
        format!("{name} requires {expected} arguments but received {actual}"),
    )
}

fn non_negative_usize_arg(values: &[ResultValue], index: usize, function: &str) -> Result<usize> {
    let value = values.get(index).ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            format!("{function} argument is missing"),
        )
    })?;
    usize::try_from(integer(value)?).map_err(|_| {
        Error::new(
            ErrorCode::QueryType,
            format!("{function} length must be non-negative"),
        )
    })
}

fn string_value(value: String) -> ResultValue {
    ResultValue::Scalar(ScalarValue::String(Arc::from(value)))
}

fn property_map(values: &BTreeMap<String, ScalarValue>) -> Result<ResultValue> {
    values
        .iter()
        .map(|(name, value)| Ok((name.clone(), ResultValue::from_property(value.clone())?)))
        .collect::<Result<BTreeMap<_, _>>>()
        .map(ResultValue::Map)
}

fn to_string_value(value: &ResultValue) -> Result<ResultValue> {
    let string = match value {
        ResultValue::Scalar(ScalarValue::Null) => {
            return Ok(ResultValue::Scalar(ScalarValue::Null));
        }
        ResultValue::Scalar(ScalarValue::Boolean(value)) => value.to_string(),
        ResultValue::Scalar(ScalarValue::Integer(value)) => value.to_string(),
        ResultValue::Scalar(ScalarValue::Float(value)) => value.to_string(),
        ResultValue::Scalar(ScalarValue::String(value)) => value.to_string(),
        ResultValue::Scalar(ScalarValue::Date(days)) => format_date(*days)?,
        ResultValue::Scalar(ScalarValue::LocalTime(nanos)) => format_local_time(*nanos)?,
        ResultValue::Scalar(ScalarValue::ZonedTime {
            nanos,
            offset_seconds,
        }) => format_zoned_time(*nanos, *offset_seconds)?,
        ResultValue::Scalar(ScalarValue::LocalDateTime { seconds, nanos }) => {
            format_local_datetime(*seconds, *nanos)?
        }
        ResultValue::Scalar(ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        }) => format_zoned_datetime(*seconds, *nanos, timezone)?,
        ResultValue::Scalar(ScalarValue::Duration {
            months,
            days,
            seconds,
            nanos,
        }) => format_duration(*months, *days, *seconds, *nanos),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: toString received an unsupported value type",
            ));
        }
    };
    Ok(string_value(string))
}

/// Canonical Cypher rendering for a typed temporal scalar. Native CPU execution calls this only
/// after it has produced the temporal value itself; sharing the formatter prevents the generic
/// evaluator and the selected CPU backend from drifting on fractions, offsets, expanded years,
/// named zones, or mixed-sign duration normalization.
pub fn format_temporal_scalar(value: &ScalarValue) -> Result<Option<String>> {
    Ok(match value {
        ScalarValue::Null => None,
        ScalarValue::Date(days) => Some(format_date(*days)?),
        ScalarValue::LocalTime(nanos) => Some(format_local_time(*nanos)?),
        ScalarValue::ZonedTime {
            nanos,
            offset_seconds,
        } => Some(format_zoned_time(*nanos, *offset_seconds)?),
        ScalarValue::LocalDateTime { seconds, nanos } => {
            Some(format_local_datetime(*seconds, *nanos)?)
        }
        ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        } => Some(format_zoned_datetime(*seconds, *nanos, timezone)?),
        ScalarValue::Duration {
            months,
            days,
            seconds,
            nanos,
        } => Some(format_duration(*months, *days, *seconds, *nanos)),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: temporal serialization requires a temporal value",
            ));
        }
    })
}

fn format_date(days: i64) -> Result<String> {
    let date = CivilDate::from_epoch_day(days)?;
    let year = if (0..=9_999).contains(&date.year) {
        format!("{:04}", date.year)
    } else if date.year < 0 {
        format!("-{:04}", date.year.unsigned_abs())
    } else {
        format!("+{}", date.year)
    };
    Ok(format!("{year}-{:02}-{:02}", date.month, date.day))
}

fn format_local_time(nanos: i64) -> Result<String> {
    const DAY_NANOS: i64 = 86_400 * 1_000_000_000;
    if !(0..DAY_NANOS).contains(&nanos) {
        return Err(Error::new(
            ErrorCode::TemporalRange,
            "local time is outside one day",
        ));
    }
    let seconds = u32::try_from(nanos / 1_000_000_000)
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "local time seconds are invalid"))?;
    let subsecond = u32::try_from(nanos % 1_000_000_000)
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "local time nanos are invalid"))?;
    let time = chrono::NaiveTime::from_num_seconds_from_midnight_opt(seconds, subsecond)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "local time is invalid"))?;
    Ok(time.format("%H:%M:%S%.f").to_string())
}

fn format_zoned_time(nanos: i64, offset_seconds: i32) -> Result<String> {
    let time = format_local_time(nanos)?;
    let offset = chrono::FixedOffset::east_opt(offset_seconds)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "time offset is invalid"))?;
    Ok(format!("{time}{offset}"))
}

fn format_local_datetime(seconds: i64, nanos: u32) -> Result<String> {
    chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos)
        .map(|value| value.naive_utc().format("%Y-%m-%dT%H:%M:%S%.f").to_string())
        .ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "local datetime is outside the format range",
            )
        })
}

fn format_zoned_datetime(seconds: i64, nanos: u32, timezone: &str) -> Result<String> {
    let value =
        chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos).ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "datetime is outside the format range",
            )
        })?;
    if timezone == "UTC" {
        return Ok(value.to_rfc3339());
    }
    if let Ok(zone) = timezone.parse::<chrono_tz::Tz>() {
        let local = value.with_timezone(&zone);
        return Ok(format!(
            "{}{}[{timezone}]",
            local.naive_local().format("%Y-%m-%dT%H:%M:%S%.f"),
            local.offset().fix(),
        ));
    }
    if let Ok(offset) = parse_fixed_timezone(timezone) {
        return Ok(format!(
            "{}{offset}",
            value
                .with_timezone(&offset)
                .naive_local()
                .format("%Y-%m-%dT%H:%M:%S%.f")
        ));
    }
    Err(Error::new(
        ErrorCode::TemporalRange,
        "datetime timezone is unknown",
    ))
}

fn format_duration(months: i64, days: i64, seconds: i64, nanos: i32) -> String {
    let mut rendered = String::from("P");
    let years = months / 12;
    let remaining_months = months % 12;
    if years != 0 {
        rendered.push_str(&format!("{years}Y"));
    }
    if remaining_months != 0 {
        rendered.push_str(&format!("{remaining_months}M"));
    }
    if days != 0 {
        rendered.push_str(&format!("{days}D"));
    }

    let total_nanos = i128::from(seconds) * DURATION_NANOS_PER_SECOND + i128::from(nanos);
    if total_nanos != 0 {
        rendered.push('T');
        let whole_seconds = total_nanos / DURATION_NANOS_PER_SECOND;
        let fractional_nanos = total_nanos % DURATION_NANOS_PER_SECOND;
        let hours = whole_seconds / 3_600;
        let after_hours = whole_seconds % 3_600;
        let minutes = after_hours / 60;
        let second_nanos = (after_hours % 60) * DURATION_NANOS_PER_SECOND + fractional_nanos;
        if hours != 0 {
            rendered.push_str(&format!("{hours}H"));
        }
        if minutes != 0 {
            rendered.push_str(&format!("{minutes}M"));
        }
        if second_nanos != 0 {
            rendered.push_str(&format_duration_seconds_component(second_nanos));
        }
    } else if years == 0 && remaining_months == 0 && days == 0 {
        rendered.push_str("T0S");
    }
    rendered
}

fn format_duration_seconds_component(total_nanos: i128) -> String {
    let sign = if total_nanos < 0 { "-" } else { "" };
    let absolute = total_nanos.abs();
    let seconds = absolute / DURATION_NANOS_PER_SECOND;
    let nanos = absolute % DURATION_NANOS_PER_SECOND;
    if nanos == 0 {
        return format!("{sign}{seconds}S");
    }
    let fraction = format!("{nanos:09}");
    format!("{sign}{seconds}.{}S", fraction.trim_end_matches('0'))
}

fn to_boolean_value(value: &ResultValue) -> Result<ResultValue> {
    match value {
        ResultValue::Scalar(ScalarValue::Boolean(value)) => Ok(boolean(*value)),
        ResultValue::Scalar(ScalarValue::String(value)) if value.eq_ignore_ascii_case("true") => {
            Ok(boolean(true))
        }
        ResultValue::Scalar(ScalarValue::String(value)) if value.eq_ignore_ascii_case("false") => {
            Ok(boolean(false))
        }
        ResultValue::Scalar(ScalarValue::String(_)) => Ok(ResultValue::Scalar(ScalarValue::Null)),
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: toBoolean requires a BOOLEAN or STRING",
        )),
    }
}

fn to_integer_value(value: &ResultValue) -> Result<ResultValue> {
    let converted = match value {
        ResultValue::Scalar(ScalarValue::Integer(value)) => Some(*value),
        ResultValue::Scalar(ScalarValue::Boolean(value)) => Some(i64::from(*value)),
        ResultValue::Scalar(ScalarValue::Float(value)) => {
            let value = value.into_inner();
            const LOWER: f64 = i64::MIN as f64;
            const UPPER_EXCLUSIVE: f64 = 9_223_372_036_854_775_808.0;
            (value.is_finite() && value >= LOWER && value < UPPER_EXCLUSIVE)
                .then(|| value.trunc() as i64)
        }
        ResultValue::Scalar(ScalarValue::String(value)) => {
            value.trim().parse::<i64>().ok().or_else(|| {
                let value = value.trim().parse::<f64>().ok()?;
                const LOWER: f64 = i64::MIN as f64;
                const UPPER_EXCLUSIVE: f64 = 9_223_372_036_854_775_808.0;
                (value.is_finite() && value >= LOWER && value < UPPER_EXCLUSIVE)
                    .then(|| value.trunc() as i64)
            })
        }
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: toInteger requires a BOOLEAN, INTEGER, FLOAT, or STRING",
            ));
        }
    };
    Ok(
        converted.map_or(ResultValue::Scalar(ScalarValue::Null), |value| {
            ResultValue::Scalar(ScalarValue::Integer(value))
        }),
    )
}

fn to_float_value(value: &ResultValue) -> Result<ResultValue> {
    let converted = match value {
        ResultValue::Scalar(ScalarValue::Integer(value)) => Some(*value as f64),
        ResultValue::Scalar(ScalarValue::Float(value)) => Some(value.into_inner()),
        ResultValue::Scalar(ScalarValue::String(value)) => value
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite()),
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: toFloat requires an INTEGER, FLOAT, or STRING",
            ));
        }
    };
    Ok(converted.map_or(ResultValue::Scalar(ScalarValue::Null), number))
}

fn vector_values(value: &ResultValue) -> Result<Vec<f64>> {
    let values = match value {
        ResultValue::Vector(values) => values.iter().map(|value| f64::from(*value)).collect(),
        ResultValue::List(values) => values.iter().map(numeric).collect::<Result<Vec<_>>>()?,
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "vector function requires a VECTOR or numeric LIST",
            ));
        }
    };
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(
            ErrorCode::QueryType,
            "vector function requires finite non-empty vectors",
        ));
    }
    Ok(values)
}

fn vector_binary(name: &str, left: &ResultValue, right: &ResultValue) -> Result<ResultValue> {
    let left = vector_values(left)?;
    let right = vector_values(right)?;
    if left.len() != right.len() {
        return Err(Error::new(ErrorCode::QueryType, "vector dimensions differ"));
    }
    let dot = left
        .iter()
        .zip(&right)
        .map(|(left, right)| left * right)
        .sum::<f64>();
    let value = match name {
        "vector.dot" => dot,
        "vector.distance" => left
            .iter()
            .zip(&right)
            .map(|(left, right)| {
                let difference = left - right;
                difference * difference
            })
            .sum::<f64>()
            .sqrt(),
        "vector.cosine" => {
            let left_norm = left.iter().map(|value| value * value).sum::<f64>().sqrt();
            let right_norm = right.iter().map(|value| value * value).sum::<f64>().sqrt();
            if left_norm <= f64::EPSILON || right_norm <= f64::EPSILON {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "cosine similarity is undefined for a zero vector",
                ));
            }
            dot / (left_norm * right_norm)
        }
        _ => return Err(Error::internal("vector function dispatch is inconsistent")),
    };
    Ok(number(value))
}

fn vector_normalize(value: &ResultValue) -> Result<ResultValue> {
    let values = vector_values(value)?;
    let norm = values.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm <= f64::EPSILON {
        return Err(Error::new(
            ErrorCode::QueryType,
            "cannot normalize a zero vector",
        ));
    }
    Ok(ResultValue::Vector(
        values
            .into_iter()
            .map(|value| (value / norm) as f32)
            .collect(),
    ))
}

fn cypher_range(
    values: &[ResultValue],
    maximum_rows: usize,
    context: &ExecutionContext<'_>,
) -> Result<ResultValue> {
    cypher_range_with_demand(values, maximum_rows, None, context)
}

fn cypher_range_with_demand(
    values: &[ResultValue],
    maximum_rows: usize,
    demand: Option<usize>,
    context: &ExecutionContext<'_>,
) -> Result<ResultValue> {
    if !(2..=3).contains(&values.len()) {
        return Err(function_arity("range", "two or three", values.len()));
    }
    let start = range_integer(&values[0])?;
    let end = range_integer(&values[1])?;
    let step = values.get(2).map_or(Ok(1), range_integer)?;
    if step == 0 {
        return Err(resident_range_step_error());
    }
    if (step > 0 && start > end) || (step < 0 && start < end) {
        return Ok(ResultValue::List(Vec::new()));
    }
    let mut output = Vec::new();
    let mut value = start;
    loop {
        if output.len() & 4095 == 0 {
            check_execution(context)?;
        }
        if demand.is_some_and(|demand| output.len() >= demand) {
            break;
        }
        if output.len() >= maximum_rows {
            return Err(resident_range_budget_error());
        }
        output.push(ResultValue::Scalar(ScalarValue::Integer(value)));
        if value == end {
            break;
        }
        let Some(next) = value.checked_add(step) else {
            break;
        };
        if (step > 0 && next > end) || (step < 0 && next < end) {
            break;
        }
        value = next;
    }
    Ok(ResultValue::List(output))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TemporalTruncateUnit {
    Millennium,
    Century,
    Decade,
    Year,
    WeekYear,
    Quarter,
    Month,
    Week,
    Day,
    Hour,
    Minute,
    Second,
    Millisecond,
    Microsecond,
}

impl TemporalTruncateUnit {
    fn parse(value: &str) -> Result<Self> {
        match value.to_ascii_lowercase().as_str() {
            "millennium" => Ok(Self::Millennium),
            "century" => Ok(Self::Century),
            "decade" => Ok(Self::Decade),
            "year" => Ok(Self::Year),
            "weekyear" => Ok(Self::WeekYear),
            "quarter" => Ok(Self::Quarter),
            "month" => Ok(Self::Month),
            "week" => Ok(Self::Week),
            "day" => Ok(Self::Day),
            "hour" => Ok(Self::Hour),
            "minute" => Ok(Self::Minute),
            "second" => Ok(Self::Second),
            "millisecond" => Ok(Self::Millisecond),
            "microsecond" => Ok(Self::Microsecond),
            _ => Err(Error::new(
                ErrorCode::QueryType,
                format!("InvalidArgumentValue: unsupported temporal truncation unit `{value}`"),
            )),
        }
    }

    const fn rank(self) -> u8 {
        match self {
            Self::Millennium => 0,
            Self::Century => 1,
            Self::Decade => 2,
            Self::Year | Self::WeekYear => 3,
            Self::Quarter => 4,
            Self::Month | Self::Week => 5,
            Self::Day => 6,
            Self::Hour => 7,
            Self::Minute => 8,
            Self::Second => 9,
            Self::Millisecond => 10,
            Self::Microsecond => 11,
        }
    }

    const fn is_date_unit(self) -> bool {
        self.rank() <= Self::Day.rank()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TemporalTruncateTarget {
    Date,
    LocalTime,
    Time,
    LocalDateTime,
    DateTime,
}

impl TemporalTruncateTarget {
    fn parse(function: &str) -> Result<Self> {
        match function {
            "date.truncate" => Ok(Self::Date),
            "localtime.truncate" => Ok(Self::LocalTime),
            "time.truncate" => Ok(Self::Time),
            "localdatetime.truncate" => Ok(Self::LocalDateTime),
            "datetime.truncate" => Ok(Self::DateTime),
            _ => Err(Error::internal(
                "temporal truncation function dispatch is inconsistent",
            )),
        }
    }

    const fn supports_unit(self, unit: TemporalTruncateUnit) -> bool {
        match self {
            Self::Date => unit.is_date_unit(),
            Self::LocalDateTime | Self::DateTime => true,
            Self::LocalTime | Self::Time => matches!(
                unit,
                TemporalTruncateUnit::Day
                    | TemporalTruncateUnit::Hour
                    | TemporalTruncateUnit::Minute
                    | TemporalTruncateUnit::Second
                    | TemporalTruncateUnit::Millisecond
                    | TemporalTruncateUnit::Microsecond
            ),
        }
    }
}

fn temporal_truncate(function: &str, values: &[ResultValue]) -> Result<ResultValue> {
    if !(2..=3).contains(&values.len()) {
        return Err(function_arity(function, "two or three", values.len()));
    }
    let target = TemporalTruncateTarget::parse(function)?;
    let unit = TemporalTruncateUnit::parse(&string_arg(values, 0)?)?;
    if !target.supports_unit(unit) {
        return Err(Error::new(
            ErrorCode::QueryType,
            format!(
                "InvalidArgumentValue: `{}` is not a valid unit for {function}",
                string_arg(values, 0)?
            ),
        ));
    }
    let map = match values.get(2) {
        None => None,
        Some(ResultValue::Map(values)) => Some(values),
        Some(_) => {
            return Err(Error::new(
                ErrorCode::QueryType,
                format!("InvalidArgumentType: {function} third argument must be a MAP"),
            ));
        }
    };
    validate_temporal_truncate_map(target, unit, map)?;

    match target {
        TemporalTruncateTarget::Date => {
            let source = temporal_source_date(&values[1])?;
            let date = apply_truncated_date_fields(truncate_date(source, unit)?, map)?;
            date_scalar(date)
        }
        TemporalTruncateTarget::LocalDateTime => {
            let local = temporal_source_datetime(&values[1], unit.is_date_unit())?;
            let truncated = truncate_local_datetime(local, unit, map)?;
            local_datetime_scalar(truncated)
        }
        TemporalTruncateTarget::DateTime => {
            let local = temporal_source_datetime(&values[1], unit.is_date_unit())?;
            let truncated = truncate_local_datetime(local, unit, map)?;
            let timezone = temporal_map_string(map, "timezone")?
                .map(str::to_owned)
                .unwrap_or(temporal_source_timezone(&values[1])?);
            zoned_datetime_scalar(truncated, &timezone)
        }
        TemporalTruncateTarget::LocalTime => {
            let (source, _) = temporal_source_clock(&values[1])?;
            let truncated = truncate_clock(source, unit)?;
            let nanos = apply_truncated_clock_fields(truncated, unit, map)?;
            Ok(ResultValue::Scalar(ScalarValue::LocalTime(nanos)))
        }
        TemporalTruncateTarget::Time => {
            let (source, source_offset) = temporal_source_clock(&values[1])?;
            let truncated = truncate_clock(source, unit)?;
            let nanos = apply_truncated_clock_fields(truncated, unit, map)?;
            let offset_seconds = temporal_map_string(map, "timezone")?
                .map_or(Ok(source_offset.unwrap_or(0)), parse_fixed_timezone_seconds)?;
            Ok(ResultValue::Scalar(ScalarValue::ZonedTime {
                nanos,
                offset_seconds,
            }))
        }
    }
}

fn validate_temporal_truncate_map(
    target: TemporalTruncateTarget,
    unit: TemporalTruncateUnit,
    map: Option<&BTreeMap<String, ResultValue>>,
) -> Result<()> {
    let Some(map) = map else {
        return Ok(());
    };
    for key in map.keys() {
        if key == "timezone" {
            if !matches!(
                target,
                TemporalTruncateTarget::Time | TemporalTruncateTarget::DateTime
            ) {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: timezone is valid only for zoned truncation",
                ));
            }
            continue;
        }
        let rank = temporal_field_rank(key).ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                format!("InvalidArgumentValue: `{key}` is not a temporal truncation field"),
            )
        })?;
        let target_accepts = match target {
            TemporalTruncateTarget::Date => rank <= TemporalTruncateUnit::Day.rank(),
            TemporalTruncateTarget::LocalDateTime | TemporalTruncateTarget::DateTime => true,
            TemporalTruncateTarget::LocalTime | TemporalTruncateTarget::Time => {
                rank > TemporalTruncateUnit::Day.rank()
            }
        };
        if !target_accepts || rank <= unit.rank() {
            return Err(Error::new(
                ErrorCode::QueryType,
                format!(
                    "InvalidArgumentValue: `{key}` is not smaller than the requested truncation unit"
                ),
            ));
        }
    }
    Ok(())
}

fn temporal_field_rank(field: &str) -> Option<u8> {
    match field {
        "year" | "weekYear" => Some(TemporalTruncateUnit::Year.rank()),
        "quarter" => Some(TemporalTruncateUnit::Quarter.rank()),
        "month" | "week" => Some(TemporalTruncateUnit::Month.rank()),
        "day" | "dayOfWeek" | "ordinalDay" | "dayOfQuarter" => {
            Some(TemporalTruncateUnit::Day.rank())
        }
        "hour" => Some(TemporalTruncateUnit::Hour.rank()),
        "minute" => Some(TemporalTruncateUnit::Minute.rank()),
        "second" => Some(TemporalTruncateUnit::Second.rank()),
        "millisecond" => Some(TemporalTruncateUnit::Millisecond.rank()),
        "microsecond" => Some(TemporalTruncateUnit::Microsecond.rank()),
        "nanosecond" => Some(TemporalTruncateUnit::Microsecond.rank() + 1),
        _ => None,
    }
}

fn temporal_source_date(value: &ResultValue) -> Result<chrono::NaiveDate> {
    match value {
        ResultValue::Scalar(ScalarValue::Date(days)) => date_from_days(*days),
        ResultValue::Scalar(ScalarValue::LocalDateTime { seconds, nanos }) => {
            local_datetime_from_stored(*seconds, *nanos).map(|value| value.date())
        }
        ResultValue::Scalar(ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        }) => zoned_datetime_local(*seconds, *nanos, timezone).map(|value| value.date()),
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentType: truncating to a date requires DATE, LOCAL DATETIME, or DATETIME",
        )),
    }
}

fn temporal_source_datetime(
    value: &ResultValue,
    date_allowed: bool,
) -> Result<chrono::NaiveDateTime> {
    match value {
        ResultValue::Scalar(ScalarValue::Date(days)) if date_allowed => date_from_days(*days)?
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "date midnight is invalid")),
        ResultValue::Scalar(ScalarValue::LocalDateTime { seconds, nanos }) => {
            local_datetime_from_stored(*seconds, *nanos)
        }
        ResultValue::Scalar(ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        }) => zoned_datetime_local(*seconds, *nanos, timezone),
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentType: datetime truncation input does not contain the required fields",
        )),
    }
}

fn temporal_source_timezone(value: &ResultValue) -> Result<String> {
    match value {
        ResultValue::Scalar(ScalarValue::ZonedDateTime { timezone, .. }) => {
            Ok(timezone.to_string())
        }
        ResultValue::Scalar(ScalarValue::Date(_) | ScalarValue::LocalDateTime { .. }) => {
            Ok("UTC".to_owned())
        }
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentType: datetime truncation input has no date-time fields",
        )),
    }
}

fn temporal_source_clock(value: &ResultValue) -> Result<(i64, Option<i32>)> {
    match value {
        ResultValue::Scalar(ScalarValue::LocalTime(nanos)) => Ok((*nanos, None)),
        ResultValue::Scalar(ScalarValue::ZonedTime {
            nanos,
            offset_seconds,
        }) => Ok((*nanos, Some(*offset_seconds))),
        ResultValue::Scalar(ScalarValue::LocalDateTime { seconds, nanos }) => {
            let local = local_datetime_from_stored(*seconds, *nanos)?;
            Ok((local_time_nanos(local.time())?, None))
        }
        ResultValue::Scalar(ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        }) => {
            let local = zoned_datetime_local(*seconds, *nanos, timezone)?;
            Ok((
                local_time_nanos(local.time())?,
                Some(timezone_offset_at(*seconds, *nanos, timezone)?),
            ))
        }
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentType: time truncation input has no time fields",
        )),
    }
}

fn truncate_date(
    value: chrono::NaiveDate,
    unit: TemporalTruncateUnit,
) -> Result<chrono::NaiveDate> {
    let date = match unit {
        TemporalTruncateUnit::Millennium => {
            chrono::NaiveDate::from_ymd_opt(value.year().div_euclid(1_000) * 1_000, 1, 1)
        }
        TemporalTruncateUnit::Century => {
            chrono::NaiveDate::from_ymd_opt(value.year().div_euclid(100) * 100, 1, 1)
        }
        TemporalTruncateUnit::Decade => {
            chrono::NaiveDate::from_ymd_opt(value.year().div_euclid(10) * 10, 1, 1)
        }
        TemporalTruncateUnit::Year => chrono::NaiveDate::from_ymd_opt(value.year(), 1, 1),
        TemporalTruncateUnit::WeekYear => {
            chrono::NaiveDate::from_isoywd_opt(value.iso_week().year(), 1, chrono::Weekday::Mon)
        }
        TemporalTruncateUnit::Quarter => {
            chrono::NaiveDate::from_ymd_opt(value.year(), (value.month0() / 3) * 3 + 1, 1)
        }
        TemporalTruncateUnit::Month => {
            chrono::NaiveDate::from_ymd_opt(value.year(), value.month(), 1)
        }
        TemporalTruncateUnit::Week => value.checked_sub_signed(chrono::Duration::days(i64::from(
            value.weekday().num_days_from_monday(),
        ))),
        TemporalTruncateUnit::Day => Some(value),
        _ => None,
    };
    date.ok_or_else(|| {
        Error::new(
            ErrorCode::TemporalRange,
            "temporal date truncation is outside the supported range",
        )
    })
}

fn apply_truncated_date_fields(
    base: chrono::NaiveDate,
    map: Option<&BTreeMap<String, ResultValue>>,
) -> Result<chrono::NaiveDate> {
    let Some(map) = map else {
        return Ok(base);
    };
    let week_mode = ["weekYear", "week", "dayOfWeek"]
        .iter()
        .any(|key| map.contains_key(*key));
    let ordinal_mode = map.contains_key("ordinalDay");
    let quarter_mode = map.contains_key("quarter") || map.contains_key("dayOfQuarter");
    let selected_modes =
        usize::from(week_mode) + usize::from(ordinal_mode) + usize::from(quarter_mode);
    if selected_modes > 1
        || (week_mode && (map.contains_key("month") || map.contains_key("day")))
        || (ordinal_mode && (map.contains_key("month") || map.contains_key("day")))
        || (quarter_mode && map.contains_key("month"))
    {
        return Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: conflicting temporal date fields",
        ));
    }

    if week_mode {
        let iso = base.iso_week();
        let year = temporal_map_i32(map, "weekYear")?
            .or(temporal_map_i32(map, "year")?)
            .unwrap_or(iso.year());
        let week = temporal_map_u32(map, "week")?.unwrap_or(iso.week());
        let weekday = temporal_map_u32(map, "dayOfWeek")?
            .map(iso_weekday)
            .transpose()?
            .unwrap_or(base.weekday());
        return chrono::NaiveDate::from_isoywd_opt(year, week, weekday).ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: invalid ISO week date",
            )
        });
    }
    if ordinal_mode {
        let year = temporal_map_i32(map, "year")?.unwrap_or(base.year());
        let ordinal = temporal_map_u32(map, "ordinalDay")?.unwrap_or(base.ordinal());
        return chrono::NaiveDate::from_yo_opt(year, ordinal).ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: invalid ordinal date",
            )
        });
    }
    if quarter_mode {
        let year = temporal_map_i32(map, "year")?.unwrap_or(base.year());
        let quarter = temporal_map_u32(map, "quarter")?.unwrap_or(base.month0() / 3 + 1);
        if !(1..=4).contains(&quarter) {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: quarter must be between 1 and 4",
            ));
        }
        let start =
            chrono::NaiveDate::from_ymd_opt(year, (quarter - 1) * 3 + 1, 1).ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: invalid quarter",
                )
            })?;
        let base_quarter_start =
            chrono::NaiveDate::from_ymd_opt(base.year(), (base.month0() / 3) * 3 + 1, 1)
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "base quarter is invalid"))?;
        let inherited_day = u32::try_from(
            base.signed_duration_since(base_quarter_start)
                .num_days()
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "quarter day overflows"))?,
        )
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "quarter day is outside its range"))?;
        let day = temporal_map_u32(map, "dayOfQuarter")?.unwrap_or(inherited_day);
        let date = start
            .checked_add_signed(chrono::Duration::days(i64::from(
                day.checked_sub(1).ok_or_else(|| {
                    Error::new(
                        ErrorCode::QueryType,
                        "InvalidArgumentValue: dayOfQuarter starts at 1",
                    )
                })?,
            )))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "quarter date overflows"))?;
        if date.month0() / 3 + 1 != quarter {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: dayOfQuarter exceeds the quarter",
            ));
        }
        return Ok(date);
    }

    let year = temporal_map_i32(map, "year")?.unwrap_or(base.year());
    let month = temporal_map_u32(map, "month")?.unwrap_or(base.month());
    let day = temporal_map_u32(map, "day")?.unwrap_or(base.day());
    chrono::NaiveDate::from_ymd_opt(year, month, day).ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: temporal map produces an invalid calendar date",
        )
    })
}

fn truncate_local_datetime(
    value: chrono::NaiveDateTime,
    unit: TemporalTruncateUnit,
    map: Option<&BTreeMap<String, ResultValue>>,
) -> Result<chrono::NaiveDateTime> {
    let date = if unit.is_date_unit() {
        truncate_date(value.date(), unit)?
    } else {
        value.date()
    };
    let clock = if unit.is_date_unit() {
        0
    } else {
        truncate_clock(local_time_nanos(value.time())?, unit)?
    };
    let date = apply_truncated_date_fields(date, map)?;
    let clock = apply_truncated_clock_fields(clock, unit, map)?;
    date.and_time(clock_from_nanos(clock)?)
        .checked_add_signed(chrono::Duration::zero())
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "local datetime overflows"))
}

fn truncate_clock(value: i64, unit: TemporalTruncateUnit) -> Result<i64> {
    const SECOND: i64 = 1_000_000_000;
    const MINUTE: i64 = 60 * SECOND;
    const HOUR: i64 = 60 * MINUTE;
    const DAY: i64 = 24 * HOUR;
    if !(0..DAY).contains(&value) {
        return Err(Error::new(
            ErrorCode::TemporalRange,
            "time value is outside one day",
        ));
    }
    let divisor = match unit {
        TemporalTruncateUnit::Day => DAY,
        TemporalTruncateUnit::Hour => HOUR,
        TemporalTruncateUnit::Minute => MINUTE,
        TemporalTruncateUnit::Second => SECOND,
        TemporalTruncateUnit::Millisecond => 1_000_000,
        TemporalTruncateUnit::Microsecond => 1_000,
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: date unit cannot truncate a time",
            ));
        }
    };
    Ok((value / divisor) * divisor)
}

fn apply_truncated_clock_fields(
    base: i64,
    unit: TemporalTruncateUnit,
    map: Option<&BTreeMap<String, ResultValue>>,
) -> Result<i64> {
    const SECOND: i64 = 1_000_000_000;
    let Some(map) = map else {
        return Ok(base);
    };
    let base_seconds = base / SECOND;
    let hour = temporal_map_i64(map, "hour")?.unwrap_or(base_seconds / 3_600);
    let minute = temporal_map_i64(map, "minute")?.unwrap_or((base_seconds / 60) % 60);
    let second = temporal_map_i64(map, "second")?.unwrap_or(base_seconds % 60);
    if !(0..=23).contains(&hour) || !(0..=59).contains(&minute) || !(0..=59).contains(&second) {
        return Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: invalid clock fields",
        ));
    }

    let base_fraction = base % SECOND;
    let millisecond = temporal_map_i64(map, "millisecond")?;
    let microsecond = temporal_map_i64(map, "microsecond")?;
    let nanosecond = temporal_map_i64(map, "nanosecond")?;
    let fraction = if let Some(millisecond) = millisecond {
        let microsecond = microsecond.unwrap_or(0);
        let nanosecond = nanosecond.unwrap_or(0);
        if !(0..=999).contains(&millisecond)
            || !(0..=999).contains(&microsecond)
            || !(0..=999).contains(&nanosecond)
        {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: invalid subsecond fields",
            ));
        }
        millisecond * 1_000_000 + microsecond * 1_000 + nanosecond
    } else if let Some(microsecond) = microsecond {
        let nanosecond = nanosecond.unwrap_or(0);
        if unit == TemporalTruncateUnit::Millisecond {
            if !(0..=999).contains(&microsecond) || !(0..=999).contains(&nanosecond) {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: invalid sub-millisecond fields",
                ));
            }
            (base_fraction / 1_000_000) * 1_000_000 + microsecond * 1_000 + nanosecond
        } else {
            if !(0..=999_999).contains(&microsecond) || !(0..=999).contains(&nanosecond) {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: invalid microsecond fields",
                ));
            }
            microsecond * 1_000 + nanosecond
        }
    } else if let Some(nanosecond) = nanosecond {
        if matches!(
            unit,
            TemporalTruncateUnit::Millisecond | TemporalTruncateUnit::Microsecond
        ) {
            if !(0..=999).contains(&nanosecond) {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: nanosecond remainder must be between 0 and 999",
                ));
            }
            (base_fraction / 1_000) * 1_000 + nanosecond
        } else {
            if !(0..1_000_000_000).contains(&nanosecond) {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: nanosecond must be between 0 and 999999999",
                ));
            }
            nanosecond
        }
    } else {
        base_fraction
    };
    (hour * 3_600 + minute * 60 + second)
        .checked_mul(SECOND)
        .and_then(|value| value.checked_add(fraction))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "clock fields overflow"))
}

fn temporal_map_i64(map: &BTreeMap<String, ResultValue>, key: &str) -> Result<Option<i64>> {
    match map.get(key) {
        None => Ok(None),
        Some(ResultValue::Scalar(ScalarValue::Integer(value))) => Ok(Some(*value)),
        Some(_) => Err(Error::new(
            ErrorCode::QueryType,
            format!("InvalidArgumentType: temporal field `{key}` must be an INTEGER"),
        )),
    }
}

fn temporal_map_i32(map: &BTreeMap<String, ResultValue>, key: &str) -> Result<Option<i32>> {
    temporal_map_i64(map, key)?
        .map(|value| {
            i32::try_from(value).map_err(|_| {
                Error::new(
                    ErrorCode::TemporalRange,
                    format!("temporal field `{key}` is outside its range"),
                )
            })
        })
        .transpose()
}

fn temporal_map_u32(map: &BTreeMap<String, ResultValue>, key: &str) -> Result<Option<u32>> {
    temporal_map_i64(map, key)?
        .map(|value| {
            u32::try_from(value).map_err(|_| {
                Error::new(
                    ErrorCode::QueryType,
                    format!("InvalidArgumentValue: temporal field `{key}` must be non-negative"),
                )
            })
        })
        .transpose()
}

fn temporal_map_string<'a>(
    map: Option<&'a BTreeMap<String, ResultValue>>,
    key: &str,
) -> Result<Option<&'a str>> {
    match map.and_then(|values| values.get(key)) {
        None => Ok(None),
        Some(ResultValue::Scalar(ScalarValue::String(value))) => Ok(Some(value)),
        Some(_) => Err(Error::new(
            ErrorCode::QueryType,
            format!("InvalidArgumentType: temporal field `{key}` must be a STRING"),
        )),
    }
}

fn iso_weekday(value: u32) -> Result<chrono::Weekday> {
    match value {
        1 => Ok(chrono::Weekday::Mon),
        2 => Ok(chrono::Weekday::Tue),
        3 => Ok(chrono::Weekday::Wed),
        4 => Ok(chrono::Weekday::Thu),
        5 => Ok(chrono::Weekday::Fri),
        6 => Ok(chrono::Weekday::Sat),
        7 => Ok(chrono::Weekday::Sun),
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: dayOfWeek must be between 1 and 7",
        )),
    }
}

fn unix_epoch_date() -> Result<chrono::NaiveDate> {
    chrono::NaiveDate::from_ymd_opt(1970, 1, 1)
        .ok_or_else(|| Error::internal("Unix epoch date is unavailable"))
}

fn date_from_days(days: i64) -> Result<chrono::NaiveDate> {
    unix_epoch_date()?
        .checked_add_signed(chrono::Duration::days(days))
        .ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "date is outside the supported range",
            )
        })
}

fn date_scalar(date: chrono::NaiveDate) -> Result<ResultValue> {
    let days = date.signed_duration_since(unix_epoch_date()?).num_days();
    Ok(ResultValue::Scalar(ScalarValue::Date(days)))
}

fn local_datetime_from_stored(seconds: i64, nanos: u32) -> Result<chrono::NaiveDateTime> {
    chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos)
        .map(|value| value.naive_utc())
        .ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "local datetime is outside the supported range",
            )
        })
}

fn local_datetime_scalar(value: chrono::NaiveDateTime) -> Result<ResultValue> {
    let value = value.and_utc();
    Ok(ResultValue::Scalar(ScalarValue::LocalDateTime {
        seconds: value.timestamp(),
        nanos: value.timestamp_subsec_nanos(),
    }))
}

fn clock_from_nanos(nanos: i64) -> Result<chrono::NaiveTime> {
    const SECOND: i64 = 1_000_000_000;
    const DAY: i64 = 86_400 * SECOND;
    if !(0..DAY).contains(&nanos) {
        return Err(Error::new(
            ErrorCode::TemporalRange,
            "time is outside one day",
        ));
    }
    chrono::NaiveTime::from_num_seconds_from_midnight_opt(
        u32::try_from(nanos / SECOND)
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "time seconds are invalid"))?,
        u32::try_from(nanos % SECOND)
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "time nanoseconds are invalid"))?,
    )
    .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "time is invalid"))
}

fn parse_fixed_timezone_seconds(timezone: &str) -> Result<i32> {
    if timezone.eq_ignore_ascii_case("UTC") || timezone.eq_ignore_ascii_case("Z") {
        return Ok(0);
    }
    let invalid = || {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: time timezone must be a fixed UTC offset",
        )
    };
    let (sign, digits) = match timezone.as_bytes().split_first() {
        Some((b'+', digits)) => (1_i32, digits),
        Some((b'-', digits)) => (-1_i32, digits),
        _ => return Err(invalid()),
    };
    let decimal = |digits: &[u8]| -> Option<i32> {
        digits.iter().try_fold(0_i32, |value, digit| {
            digit.is_ascii_digit().then_some(())?;
            value.checked_mul(10)?.checked_add(i32::from(*digit - b'0'))
        })
    };
    let components = (|| match digits {
        [_, _] => Some((decimal(digits)?, 0, 0)),
        [_, _, _, _] => Some((decimal(&digits[..2])?, decimal(&digits[2..])?, 0)),
        [_, _, b':', _, _] => Some((decimal(&digits[..2])?, decimal(&digits[3..])?, 0)),
        [_, _, _, _, _, _] => Some((
            decimal(&digits[..2])?,
            decimal(&digits[2..4])?,
            decimal(&digits[4..])?,
        )),
        [_, _, b':', _, _, b':', _, _] => Some((
            decimal(&digits[..2])?,
            decimal(&digits[3..5])?,
            decimal(&digits[6..])?,
        )),
        _ => None,
    })();
    let (hours, minutes, seconds) = components.ok_or_else(invalid)?;
    if hours > 18 || minutes > 59 || seconds > 59 || (hours == 18 && (minutes != 0 || seconds != 0))
    {
        return Err(invalid());
    }
    Ok(sign * (hours * 3_600 + minutes * 60 + seconds))
}

fn parse_fixed_timezone(timezone: &str) -> Result<chrono::FixedOffset> {
    chrono::FixedOffset::east_opt(parse_fixed_timezone_seconds(timezone)?)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "timezone offset is invalid"))
}

fn zoned_datetime_local(seconds: i64, nanos: u32, timezone: &str) -> Result<chrono::NaiveDateTime> {
    let instant =
        chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos).ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "datetime is outside the supported range",
            )
        })?;
    if timezone.eq_ignore_ascii_case("UTC") || timezone.eq_ignore_ascii_case("Z") {
        return Ok(instant.naive_utc());
    }
    if let Ok(offset) = parse_fixed_timezone(timezone) {
        return Ok(instant.with_timezone(&offset).naive_local());
    }
    let zone = timezone.parse::<chrono_tz::Tz>().map_err(|_| {
        Error::new(
            ErrorCode::QueryType,
            format!("InvalidArgumentValue: unknown timezone `{timezone}`"),
        )
    })?;
    Ok(instant.with_timezone(&zone).naive_local())
}

fn timezone_offset_at(seconds: i64, nanos: u32, timezone: &str) -> Result<i32> {
    if timezone.eq_ignore_ascii_case("UTC") || timezone.eq_ignore_ascii_case("Z") {
        return Ok(0);
    }
    if let Ok(offset) = parse_fixed_timezone(timezone) {
        return Ok(offset.local_minus_utc());
    }
    let instant =
        chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos).ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "datetime is outside the supported range",
            )
        })?;
    let zone = timezone.parse::<chrono_tz::Tz>().map_err(|_| {
        Error::new(
            ErrorCode::QueryType,
            format!("InvalidArgumentValue: unknown timezone `{timezone}`"),
        )
    })?;
    Ok(instant
        .with_timezone(&zone)
        .offset()
        .fix()
        .local_minus_utc())
}

fn zoned_datetime_scalar(local: chrono::NaiveDateTime, timezone: &str) -> Result<ResultValue> {
    let (seconds, nanos, timezone): (i64, u32, Arc<str>) =
        if timezone.eq_ignore_ascii_case("UTC") || timezone.eq_ignore_ascii_case("Z") {
            let value = local.and_utc();
            (
                value.timestamp(),
                value.timestamp_subsec_nanos(),
                Arc::from("UTC"),
            )
        } else if let Ok(offset) = parse_fixed_timezone(timezone) {
            let value = offset.from_local_datetime(&local).single().ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: local datetime is invalid in the fixed timezone",
                )
            })?;
            (
                value.timestamp(),
                value.timestamp_subsec_nanos(),
                Arc::from(offset.to_string()),
            )
        } else {
            let zone = timezone.parse::<chrono_tz::Tz>().map_err(|_| {
                Error::new(
                    ErrorCode::QueryType,
                    format!("InvalidArgumentValue: unknown timezone `{timezone}`"),
                )
            })?;
            let value = match zone.from_local_datetime(&local) {
                chrono::LocalResult::Single(value) => value,
                chrono::LocalResult::Ambiguous(_, _) => {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "InvalidArgumentValue: local datetime is ambiguous in the timezone",
                    ));
                }
                chrono::LocalResult::None => {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "InvalidArgumentValue: local datetime does not exist in the timezone",
                    ));
                }
            };
            (
                value.timestamp(),
                value.timestamp_subsec_nanos(),
                Arc::from(zone.name()),
            )
        };
    Ok(ResultValue::Scalar(ScalarValue::ZonedDateTime {
        seconds,
        nanos,
        timezone,
    }))
}

fn zoned_datetime_at_instant(seconds: i64, nanos: u32, timezone: &str) -> Result<ResultValue> {
    chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos).ok_or_else(|| {
        Error::new(
            ErrorCode::TemporalRange,
            "datetime is outside the supported range",
        )
    })?;
    let timezone: Arc<str> =
        if timezone.eq_ignore_ascii_case("UTC") || timezone.eq_ignore_ascii_case("Z") {
            Arc::from("UTC")
        } else if let Ok(offset) = parse_fixed_timezone(timezone) {
            Arc::from(offset.to_string())
        } else {
            let zone = timezone.parse::<chrono_tz::Tz>().map_err(|_| {
                Error::new(
                    ErrorCode::QueryType,
                    format!("InvalidArgumentValue: unknown timezone `{timezone}`"),
                )
            })?;
            Arc::from(zone.name())
        };
    Ok(ResultValue::Scalar(ScalarValue::ZonedDateTime {
        seconds,
        nanos,
        timezone,
    }))
}

#[derive(Clone, Debug)]
struct TemporalProjectionParts {
    date: Option<chrono::NaiveDate>,
    clock_nanos: Option<i64>,
    timezone: Option<String>,
    instant: Option<(i64, u32)>,
}

fn temporal_projection_parts(value: &ResultValue) -> Result<TemporalProjectionParts> {
    let parts = match value {
        ResultValue::Scalar(ScalarValue::Date(days)) => TemporalProjectionParts {
            date: Some(date_from_days(*days)?),
            clock_nanos: None,
            timezone: None,
            instant: None,
        },
        ResultValue::Scalar(ScalarValue::LocalTime(nanos)) => TemporalProjectionParts {
            date: None,
            clock_nanos: Some(*nanos),
            timezone: None,
            instant: None,
        },
        ResultValue::Scalar(ScalarValue::ZonedTime {
            nanos,
            offset_seconds,
        }) => {
            let offset = chrono::FixedOffset::east_opt(*offset_seconds).ok_or_else(|| {
                Error::new(
                    ErrorCode::TemporalRange,
                    "zoned time contains an invalid UTC offset",
                )
            })?;
            TemporalProjectionParts {
                date: None,
                clock_nanos: Some(*nanos),
                timezone: Some(offset.to_string()),
                instant: None,
            }
        }
        ResultValue::Scalar(ScalarValue::LocalDateTime { seconds, nanos }) => {
            let local = local_datetime_from_stored(*seconds, *nanos)?;
            TemporalProjectionParts {
                date: Some(local.date()),
                clock_nanos: Some(local_time_nanos(local.time())?),
                timezone: None,
                instant: None,
            }
        }
        ResultValue::Scalar(ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        }) => {
            let local = zoned_datetime_local(*seconds, *nanos, timezone)?;
            TemporalProjectionParts {
                date: Some(local.date()),
                clock_nanos: Some(local_time_nanos(local.time())?),
                timezone: Some(timezone.to_string()),
                instant: Some((*seconds, *nanos)),
            }
        }
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentType: temporal projection requires a temporal value",
            ));
        }
    };
    Ok(parts)
}

fn temporal_constructor_from_temporal(name: &str, value: &ResultValue) -> Result<ResultValue> {
    let parts = temporal_projection_parts(value)?;
    match name {
        "date" => date_scalar(parts.date.ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentType: date projection requires a value with a date",
            )
        })?),
        "localtime" => Ok(ResultValue::Scalar(ScalarValue::LocalTime(
            parts.clock_nanos.ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentType: localtime projection requires a value with a time",
                )
            })?,
        ))),
        "time" => {
            let clock_nanos = parts.clock_nanos.ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentType: time projection requires a value with a time",
                )
            })?;
            let offset_seconds = match (parts.timezone.as_deref(), parts.instant) {
                (Some(timezone), Some((seconds, nanos))) => {
                    timezone_offset_at(seconds, nanos, timezone)?
                }
                (Some(timezone), None) => parse_fixed_timezone_seconds(timezone)?,
                (None, _) => 0,
            };
            Ok(ResultValue::Scalar(ScalarValue::ZonedTime {
                nanos: clock_nanos,
                offset_seconds,
            }))
        }
        "localdatetime" => {
            let date = parts.date.ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentType: localdatetime projection requires a date and time",
                )
            })?;
            let clock = parts.clock_nanos.ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentType: localdatetime projection requires a date and time",
                )
            })?;
            local_datetime_scalar(date.and_time(clock_from_nanos(clock)?))
        }
        "datetime" => {
            let date = parts.date.ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentType: datetime projection requires a date and time",
                )
            })?;
            let clock = parts.clock_nanos.ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentType: datetime projection requires a date and time",
                )
            })?;
            match (parts.instant, parts.timezone.as_deref()) {
                (Some((seconds, nanos)), Some(timezone)) => {
                    zoned_datetime_at_instant(seconds, nanos, timezone)
                }
                _ => zoned_datetime_scalar(date.and_time(clock_from_nanos(clock)?), "UTC"),
            }
        }
        _ => Err(Error::internal(
            "temporal projection dispatch is inconsistent",
        )),
    }
}

fn temporal_clock(
    name: &str,
    values: &[ResultValue],
    context: &ExecutionContext<'_>,
) -> Result<ResultValue> {
    if values.len() > 1 {
        return Err(function_arity(name, "zero or one", values.len()));
    }
    let (family, clock) = name
        .split_once('.')
        .ok_or_else(|| Error::internal("invalid temporal clock dispatch"))?;
    let instant = match clock {
        "transaction" => context
            .transaction_time_nanos
            .unwrap_or(context.resolved_time_nanos),
        "statement" => context.resolved_time_nanos,
        "realtime" => chrono::Utc::now().timestamp_nanos_opt().ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "real-time clock is outside the temporal range",
            )
        })?,
        _ => return Err(Error::internal("invalid temporal clock dispatch")),
    };
    let timezone = if values.is_empty() {
        "UTC".to_owned()
    } else {
        string_arg(values, 0)?
    };
    let zone = IntervalZone::parse(&timezone)?;
    let seconds = instant.div_euclid(1_000_000_000);
    let nanos = u32::try_from(instant.rem_euclid(1_000_000_000))
        .map_err(|_| Error::new(ErrorCode::TemporalRange, "clock nanoseconds are invalid"))?;
    let offset_seconds = zone.offset_at(seconds, nanos)?;
    let local_seconds = seconds
        .checked_add(i64::from(offset_seconds))
        .ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "clock timezone conversion overflow",
            )
        })?;
    let local =
        chrono::DateTime::<chrono::Utc>::from_timestamp(local_seconds, nanos).ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "clock timezone conversion is outside the temporal range",
            )
        })?;
    let value = match family {
        "date" => ScalarValue::Date(
            local
                .date_naive()
                .signed_duration_since(unix_epoch_date()?)
                .num_days(),
        ),
        "localtime" => ScalarValue::LocalTime(local_time_nanos(local.time())?),
        "time" => ScalarValue::ZonedTime {
            nanos: local_time_nanos(local.time())?,
            offset_seconds,
        },
        "localdatetime" => ScalarValue::LocalDateTime {
            seconds: local_seconds,
            nanos,
        },
        "datetime" => ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone: Arc::from(timezone),
        },
        _ => return Err(Error::internal("invalid temporal clock dispatch")),
    };
    Ok(ResultValue::Scalar(value))
}

fn temporal_constructor(
    name: &str,
    values: &[ResultValue],
    resolved_time_nanos: i64,
) -> Result<ResultValue> {
    if values.len() > 1 {
        return Err(function_arity(name, "zero or one", values.len()));
    }
    let seconds = resolved_time_nanos.div_euclid(1_000_000_000);
    let nanos = u32::try_from(resolved_time_nanos.rem_euclid(1_000_000_000)).map_err(|_| {
        Error::new(
            ErrorCode::TemporalRange,
            "timestamp nanoseconds are invalid",
        )
    })?;
    let now = chrono::DateTime::<chrono::Utc>::from_timestamp(seconds, nanos).ok_or_else(|| {
        Error::new(
            ErrorCode::TemporalRange,
            "resolved query time is outside the temporal range",
        )
    })?;
    if let Some(value) = values.first() {
        if let ResultValue::Map(map) = value {
            return temporal_constructor_from_map(name, map);
        }
        if !matches!(value, ResultValue::Scalar(ScalarValue::String(_))) {
            return temporal_constructor_from_temporal(name, value);
        }
    }
    let text = values.first().map(|_| string_arg(values, 0)).transpose()?;
    match name {
        "date" => {
            let days = text.map_or_else(
                || {
                    Ok::<i64, Error>(
                        now.date_naive()
                            .signed_duration_since(unix_epoch_date()?)
                            .num_days(),
                    )
                },
                |text| parse_iso_civil_date(&text)?.epoch_day(),
            )?;
            Ok(ResultValue::Scalar(ScalarValue::Date(days)))
        }
        "localtime" => {
            let time = text.map_or(Ok(now.time()), |text| parse_local_time(&text))?;
            Ok(ResultValue::Scalar(ScalarValue::LocalTime(
                local_time_nanos(time)?,
            )))
        }
        "time" => {
            let (time, offset_seconds) =
                text.map_or_else(|| Ok((now.time(), 0_i32)), |text| parse_offset_time(&text))?;
            Ok(ResultValue::Scalar(ScalarValue::ZonedTime {
                nanos: local_time_nanos(time)?,
                offset_seconds,
            }))
        }
        "localdatetime" => {
            let (seconds, nanos) = text.map_or_else(
                || Ok((now.timestamp(), now.timestamp_subsec_nanos())),
                |text| parse_iso_local_datetime(&text),
            )?;
            Ok(ResultValue::Scalar(ScalarValue::LocalDateTime {
                seconds,
                nanos,
            }))
        }
        "datetime" => {
            let (seconds, nanos, timezone) = text.map_or_else(
                || {
                    Ok::<(i64, u32, Arc<str>), Error>((
                        now.timestamp(),
                        now.timestamp_subsec_nanos(),
                        Arc::from("UTC"),
                    ))
                },
                |text| parse_iso_zoned_datetime(&text),
            )?;
            Ok(ResultValue::Scalar(ScalarValue::ZonedDateTime {
                seconds,
                nanos,
                timezone,
            }))
        }
        _ => Err(Error::internal(
            "temporal function dispatch is inconsistent",
        )),
    }
}

fn temporal_constructor_from_map(
    name: &str,
    map: &BTreeMap<String, ResultValue>,
) -> Result<ResultValue> {
    validate_temporal_constructor_map(name, map)?;
    if name == "datetime" && (map.contains_key("epochSeconds") || map.contains_key("epochMillis")) {
        return temporal_constructor_from_epoch_map(map);
    }

    let date_source = map.get("date").map(temporal_projection_parts).transpose()?;
    let time_source = map.get("time").map(temporal_projection_parts).transpose()?;
    let datetime_source = map
        .get("datetime")
        .map(temporal_projection_parts)
        .transpose()?;
    let date_base = date_source.as_ref().or(datetime_source.as_ref());
    let clock_base = time_source.as_ref().or(datetime_source.as_ref());

    match name {
        "date" => date_scalar(temporal_constructor_date(map, date_base)?),
        "localtime" => Ok(ResultValue::Scalar(ScalarValue::LocalTime(
            temporal_constructor_clock(map, clock_base)?,
        ))),
        "time" => temporal_constructor_time(map, clock_base),
        "localdatetime" => {
            let local = temporal_constructor_date(map, date_base)?.and_time(clock_from_nanos(
                temporal_constructor_clock(map, clock_base)?,
            )?);
            local_datetime_scalar(local)
        }
        "datetime" => temporal_constructor_datetime(
            map,
            date_base,
            clock_base,
            time_source.as_ref().or(datetime_source.as_ref()),
            datetime_source.as_ref(),
        ),
        _ => Err(Error::internal(
            "temporal map constructor dispatch is inconsistent",
        )),
    }
}

fn temporal_constructor_from_epoch_map(map: &BTreeMap<String, ResultValue>) -> Result<ResultValue> {
    let timezone = temporal_map_string(Some(map), "timezone")?.unwrap_or("UTC");
    if let Some(milliseconds) = temporal_map_i64(map, "epochMillis")? {
        let seconds = milliseconds.div_euclid(1_000);
        let nanos = u32::try_from(milliseconds.rem_euclid(1_000) * 1_000_000).map_err(|_| {
            Error::new(
                ErrorCode::TemporalRange,
                "epoch millisecond fraction is outside the temporal range",
            )
        })?;
        return zoned_datetime_at_instant(seconds, nanos, timezone);
    }
    let seconds = temporal_map_i64(map, "epochSeconds")?.ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: datetime epoch map requires epochSeconds or epochMillis",
        )
    })?;
    let nanos = temporal_map_i64(map, "nanosecond")?.unwrap_or(0);
    let nanos = u32::try_from(nanos)
        .ok()
        .filter(|value| *value < 1_000_000_000)
        .ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: epoch nanosecond must be between 0 and 999999999",
            )
        })?;
    zoned_datetime_at_instant(seconds, nanos, timezone)
}

fn temporal_constructor_time(
    map: &BTreeMap<String, ResultValue>,
    source: Option<&TemporalProjectionParts>,
) -> Result<ResultValue> {
    const SECOND: i64 = 1_000_000_000;
    const DAY: i64 = 86_400 * SECOND;
    let mut clock = temporal_constructor_clock(map, source)?;
    let requested_timezone = temporal_map_string(Some(map), "timezone")?;
    let target_offset = requested_timezone
        .map(parse_fixed_timezone_seconds)
        .transpose()?;
    let source_offset = source
        .and_then(|source| {
            source
                .timezone
                .as_deref()
                .map(|timezone| (source, timezone))
        })
        .map(|(source, timezone)| temporal_projection_offset(source, timezone, clock))
        .transpose()?;
    let offset_seconds = match (source_offset, target_offset) {
        (Some(source_offset), Some(target_offset)) => {
            clock = clock
                .checked_sub(i64::from(source_offset) * SECOND)
                .and_then(|value| value.checked_add(i64::from(target_offset) * SECOND))
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "time conversion overflow"))?
                .rem_euclid(DAY);
            target_offset
        }
        (Some(source_offset), None) => source_offset,
        (None, Some(target_offset)) => target_offset,
        (None, None) => 0,
    };
    Ok(ResultValue::Scalar(ScalarValue::ZonedTime {
        nanos: clock,
        offset_seconds,
    }))
}

fn temporal_projection_offset(
    source: &TemporalProjectionParts,
    timezone: &str,
    adjusted_clock: i64,
) -> Result<i32> {
    if let Some(date) = source.date {
        let local = date.and_time(clock_from_nanos(adjusted_clock)?);
        let ResultValue::Scalar(ScalarValue::ZonedDateTime { seconds, nanos, .. }) =
            zoned_datetime_scalar(local, timezone)?
        else {
            return Err(Error::internal(
                "zoned datetime construction returned the wrong value type",
            ));
        };
        timezone_offset_at(seconds, nanos, timezone)
    } else {
        parse_fixed_timezone_seconds(timezone)
    }
}

fn temporal_constructor_datetime(
    map: &BTreeMap<String, ResultValue>,
    date_source: Option<&TemporalProjectionParts>,
    clock_source: Option<&TemporalProjectionParts>,
    zone_source: Option<&TemporalProjectionParts>,
    datetime_source: Option<&TemporalProjectionParts>,
) -> Result<ResultValue> {
    let date = temporal_constructor_date(map, date_source)?;
    let clock = temporal_constructor_clock(map, clock_source)?;
    let local = date.and_time(clock_from_nanos(clock)?);
    let source_timezone = zone_source.and_then(|source| source.timezone.as_deref());
    let requested_timezone = temporal_map_string(Some(map), "timezone")?;
    let has_field_overrides = map.keys().any(|key| {
        matches!(
            key.as_str(),
            "year"
                | "weekYear"
                | "quarter"
                | "month"
                | "week"
                | "day"
                | "dayOfWeek"
                | "ordinalDay"
                | "dayOfQuarter"
                | "hour"
                | "minute"
                | "second"
                | "millisecond"
                | "microsecond"
                | "nanosecond"
        )
    });

    if !has_field_overrides
        && map.contains_key("datetime")
        && let Some(source) = datetime_source
        && let Some((seconds, nanos)) = source.instant
    {
        return zoned_datetime_at_instant(
            seconds,
            nanos,
            requested_timezone
                .or(source.timezone.as_deref())
                .unwrap_or("UTC"),
        );
    }

    match (source_timezone, requested_timezone) {
        (Some(source_timezone), Some(target_timezone)) => {
            let ResultValue::Scalar(ScalarValue::ZonedDateTime { seconds, nanos, .. }) =
                zoned_datetime_scalar(local, source_timezone)?
            else {
                return Err(Error::internal(
                    "zoned datetime construction returned the wrong value type",
                ));
            };
            zoned_datetime_at_instant(seconds, nanos, target_timezone)
        }
        (Some(source_timezone), None) => zoned_datetime_scalar(local, source_timezone),
        (None, Some(target_timezone)) => zoned_datetime_scalar(local, target_timezone),
        (None, None) => zoned_datetime_scalar(local, "UTC"),
    }
}

fn validate_temporal_constructor_map(
    name: &str,
    map: &BTreeMap<String, ResultValue>,
) -> Result<()> {
    for key in map.keys() {
        let date_field = matches!(
            key.as_str(),
            "year"
                | "weekYear"
                | "quarter"
                | "month"
                | "week"
                | "day"
                | "dayOfWeek"
                | "ordinalDay"
                | "dayOfQuarter"
        );
        let time_field = matches!(
            key.as_str(),
            "hour" | "minute" | "second" | "millisecond" | "microsecond" | "nanosecond"
        );
        let accepted = match name {
            "date" => date_field || key == "date",
            "localtime" => time_field || key == "time",
            "time" => time_field || matches!(key.as_str(), "time" | "timezone"),
            "localdatetime" => {
                date_field || time_field || matches!(key.as_str(), "date" | "time" | "datetime")
            }
            "datetime" => {
                date_field
                    || time_field
                    || matches!(
                        key.as_str(),
                        "date" | "time" | "datetime" | "timezone" | "epochSeconds" | "epochMillis"
                    )
            }
            _ => false,
        };
        if !accepted {
            return Err(Error::new(
                ErrorCode::QueryType,
                format!("InvalidArgumentValue: `{key}` is not valid in {name} map construction"),
            ));
        }
    }
    if map.contains_key("datetime") && (map.contains_key("date") || map.contains_key("time")) {
        return Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: datetime source cannot be combined with date or time sources",
        ));
    }
    if map.contains_key("epochSeconds") && map.contains_key("epochMillis") {
        return Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: epochSeconds and epochMillis are mutually exclusive",
        ));
    }
    if map.contains_key("epochSeconds") || map.contains_key("epochMillis") {
        let invalid = map.keys().any(|key| {
            !matches!(
                key.as_str(),
                "epochSeconds" | "epochMillis" | "nanosecond" | "timezone"
            )
        }) || (map.contains_key("epochMillis") && map.contains_key("nanosecond"));
        if invalid {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: epoch datetime construction cannot mix calendar fields",
            ));
        }
    }
    Ok(())
}

fn temporal_constructor_date(
    map: &BTreeMap<String, ResultValue>,
    source: Option<&TemporalProjectionParts>,
) -> Result<chrono::NaiveDate> {
    let base = if let Some(source) = source {
        source.date.ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentType: temporal date source has no date component",
            )
        })?
    } else {
        let year = temporal_map_i32(map, "year")?
            .or(temporal_map_i32(map, "weekYear")?)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: temporal date map requires a year or date source",
                )
            })?;
        if map.contains_key("week") || map.contains_key("weekYear") || map.contains_key("dayOfWeek")
        {
            chrono::NaiveDate::from_isoywd_opt(year, 1, chrono::Weekday::Mon)
        } else {
            chrono::NaiveDate::from_ymd_opt(year, 1, 1)
        }
        .ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: temporal map year is outside the supported range",
            )
        })?
    };
    apply_truncated_date_fields(base, Some(map))
}

fn temporal_constructor_clock(
    map: &BTreeMap<String, ResultValue>,
    source: Option<&TemporalProjectionParts>,
) -> Result<i64> {
    let base = source
        .map(|source| {
            source.clock_nanos.ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentType: temporal time source has no time component",
                )
            })
        })
        .transpose()?
        .unwrap_or(0);
    apply_truncated_clock_fields(base, TemporalTruncateUnit::Day, Some(map))
}

fn parse_iso_civil_date(text: &str) -> Result<CivilDate> {
    // Keep the wide signed calendar-year path; the other ISO forms use four-digit years.
    if let Some(date) = parse_iso_short_date(text) {
        return CivilDate::new(i64::from(date.year()), date.month(), date.day());
    }
    let (year_month, day) = text.rsplit_once('-').ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: date requires an ISO calendar date",
        )
    })?;
    let (year, month) = year_month.rsplit_once('-').ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: date requires an ISO calendar date",
        )
    })?;
    if year.is_empty() || month.len() != 2 || day.len() != 2 {
        return Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: date requires an ISO calendar date",
        ));
    }
    let year = year.parse::<i64>().map_err(|_| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: date year is invalid",
        )
    })?;
    let month = month.parse::<u32>().map_err(|_| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: date month is invalid",
        )
    })?;
    let day = day.parse::<u32>().map_err(|_| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: date day is invalid",
        )
    })?;
    CivilDate::new(year, month, day)
}

fn parse_iso_short_date(text: &str) -> Option<chrono::NaiveDate> {
    let bytes = text.as_bytes();
    let decimal = |start: usize, width: usize| -> Option<i32> {
        bytes
            .get(start..start.checked_add(width)?)?
            .iter()
            .try_fold(0_i32, |value, digit| {
                digit.is_ascii_digit().then_some(())?;
                value.checked_mul(10)?.checked_add(i32::from(*digit - b'0'))
            })
    };
    let weekday = |day: i32| match day {
        1 => Some(chrono::Weekday::Mon),
        2 => Some(chrono::Weekday::Tue),
        3 => Some(chrono::Weekday::Wed),
        4 => Some(chrono::Weekday::Thu),
        5 => Some(chrono::Weekday::Fri),
        6 => Some(chrono::Weekday::Sat),
        7 => Some(chrono::Weekday::Sun),
        _ => None,
    };
    match bytes {
        [_, _, _, _, b'W', _, _, _] => chrono::NaiveDate::from_isoywd_opt(
            decimal(0, 4)?,
            u32::try_from(decimal(5, 2)?).ok()?,
            weekday(decimal(7, 1)?)?,
        ),
        [_, _, _, _, b'-', b'W', _, _, b'-', _] => chrono::NaiveDate::from_isoywd_opt(
            decimal(0, 4)?,
            u32::try_from(decimal(6, 2)?).ok()?,
            weekday(decimal(9, 1)?)?,
        ),
        [_, _, _, _, b'-', b'W', _, _] => chrono::NaiveDate::from_isoywd_opt(
            decimal(0, 4)?,
            u32::try_from(decimal(6, 2)?).ok()?,
            chrono::Weekday::Mon,
        ),
        [_, _, _, _, b'W', _, _] => chrono::NaiveDate::from_isoywd_opt(
            decimal(0, 4)?,
            u32::try_from(decimal(5, 2)?).ok()?,
            chrono::Weekday::Mon,
        ),
        [_, _, _, _, b'-', _, _, _] => {
            chrono::NaiveDate::from_yo_opt(decimal(0, 4)?, u32::try_from(decimal(5, 3)?).ok()?)
        }
        [_, _, _, _, _, _, _, _] => chrono::NaiveDate::from_ymd_opt(
            decimal(0, 4)?,
            u32::try_from(decimal(4, 2)?).ok()?,
            u32::try_from(decimal(6, 2)?).ok()?,
        ),
        [_, _, _, _, b'-', _, _] => {
            chrono::NaiveDate::from_ymd_opt(decimal(0, 4)?, u32::try_from(decimal(5, 2)?).ok()?, 1)
        }
        [_, _, _, _, _, _, _] => {
            chrono::NaiveDate::from_yo_opt(decimal(0, 4)?, u32::try_from(decimal(4, 3)?).ok()?)
        }
        [_, _, _, _, _, _] => {
            chrono::NaiveDate::from_ymd_opt(decimal(0, 4)?, u32::try_from(decimal(4, 2)?).ok()?, 1)
        }
        [_, _, _, _] => chrono::NaiveDate::from_ymd_opt(decimal(0, 4)?, 1, 1),
        _ => None,
    }
}

fn parse_iso_local_datetime(text: &str) -> Result<(i64, u32)> {
    let (date, time) = text
        .split_once('T')
        .map_or((text, None), |(date, time)| (date, Some(time)));
    let date = parse_iso_civil_date(date)?;
    let nanos_of_day = time
        .map(parse_local_time)
        .transpose()?
        .map(local_time_nanos)
        .transpose()?
        .unwrap_or(0);
    IntervalLocalDateTime {
        epoch_day: date.epoch_day()?,
        nanos_of_day,
    }
    .stored()
}

fn parse_compact_or_colon_offset(text: &str) -> Result<i32> {
    parse_fixed_timezone_seconds(text)
}

fn split_datetime_offset(text: &str) -> Result<(&str, i32, bool)> {
    let time_start = text.find('T').ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: datetime requires an ISO local date-time and offset",
        )
    })?;
    if let Some(local) = text.strip_suffix('Z').or_else(|| text.strip_suffix('z')) {
        return Ok((local, 0, true));
    }
    let time = text.get(time_start + 1..).ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: datetime time is invalid",
        )
    })?;
    let relative = time.rfind(['+', '-']).ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: datetime requires an ISO-8601 offset",
        )
    })?;
    let offset_start = time_start + 1 + relative;
    let local = text.get(..offset_start).ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: datetime local value is invalid",
        )
    })?;
    let offset = text.get(offset_start..).ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: datetime offset is invalid",
        )
    })?;
    Ok((local, parse_compact_or_colon_offset(offset)?, false))
}

fn parse_iso_zoned_datetime(text: &str) -> Result<(i64, u32, Arc<str>)> {
    let (datetime, named_zone) = if let Some(without_close) = text.strip_suffix(']') {
        let open = without_close.rfind('[').ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: datetime timezone suffix is invalid",
            )
        })?;
        let datetime = without_close.get(..open).ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: datetime value is invalid",
            )
        })?;
        let zone = without_close
            .get(open + 1..)
            .filter(|zone| !zone.is_empty())
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: datetime timezone suffix is empty",
                )
            })?;
        (datetime, Some(zone))
    } else if text.contains(['[', ']']) {
        return Err(Error::new(
            ErrorCode::QueryType,
            "InvalidArgumentValue: datetime timezone suffix is invalid",
        ));
    } else {
        (text, None)
    };
    if let Some(timezone) = named_zone {
        let clock = datetime.split_once('T').map(|(_, clock)| clock);
        if clock.is_some_and(|clock| !clock.contains(['+', '-', 'Z', 'z'])) {
            let (seconds, nanos) = parse_iso_local_datetime(datetime)?;
            let local = local_datetime_from_stored(seconds, nanos)?;
            let ResultValue::Scalar(ScalarValue::ZonedDateTime {
                seconds,
                nanos,
                timezone,
            }) = zoned_datetime_scalar(local, timezone)?
            else {
                return Err(Error::internal(
                    "named datetime constructor returned another type",
                ));
            };
            return Ok((seconds, nanos, timezone));
        }
    }
    let (local, offset_seconds, was_utc_designator) = split_datetime_offset(datetime)?;
    let (local_seconds, nanos) = parse_iso_local_datetime(local)?;
    let seconds = local_seconds
        .checked_sub(i64::from(offset_seconds))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "datetime instant overflow"))?;
    let timezone = if let Some(timezone) = named_zone {
        let zone = timezone.parse::<chrono_tz::Tz>().map_err(|_| {
            Error::new(
                ErrorCode::QueryType,
                format!("InvalidArgumentValue: unknown timezone `{timezone}`"),
            )
        })?;
        let actual = timezone_offset_at(seconds, nanos, zone.name())?;
        if actual != offset_seconds {
            return Err(Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: datetime offset does not match the named timezone",
            ));
        }
        Arc::from(zone.name())
    } else if was_utc_designator {
        Arc::from("UTC")
    } else {
        let offset = chrono::FixedOffset::east_opt(offset_seconds).ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "InvalidArgumentValue: datetime offset is outside its range",
            )
        })?;
        Arc::from(offset.to_string())
    };
    Ok((seconds, nanos, timezone))
}

fn parse_local_time(text: &str) -> Result<chrono::NaiveTime> {
    ["%H:%M:%S%.f", "%H:%M"]
        .into_iter()
        .find_map(|format| chrono::NaiveTime::parse_from_str(text, format).ok())
        .or_else(|| parse_compact_local_time(text))
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "local time is invalid"))
}

fn parse_compact_local_time(text: &str) -> Option<chrono::NaiveTime> {
    let (whole, fraction) = text
        .split_once('.')
        .map_or((text, None), |(whole, fraction)| (whole, Some(fraction)));
    let digits = whole.as_bytes();
    if !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let decimal = |digits: &[u8]| {
        digits.iter().try_fold(0_u32, |value, digit| {
            value.checked_mul(10)?.checked_add(u32::from(*digit - b'0'))
        })
    };
    let (hour, minute, second) = match digits {
        [hour_a, hour_b] if fraction.is_none() => (decimal(&[*hour_a, *hour_b])?, 0, 0),
        [hour_a, hour_b, minute_a, minute_b] if fraction.is_none() => (
            decimal(&[*hour_a, *hour_b])?,
            decimal(&[*minute_a, *minute_b])?,
            0,
        ),
        [hour_a, hour_b, minute_a, minute_b, second_a, second_b] => (
            decimal(&[*hour_a, *hour_b])?,
            decimal(&[*minute_a, *minute_b])?,
            decimal(&[*second_a, *second_b])?,
        ),
        _ => return None,
    };
    let nanos = match fraction {
        None => 0,
        Some(fraction)
            if !fraction.is_empty()
                && fraction.len() <= 9
                && fraction.as_bytes().iter().all(u8::is_ascii_digit) =>
        {
            decimal(fraction.as_bytes())?.checked_mul(
                10_u32.pow(u32::try_from(9_usize.checked_sub(fraction.len())?).ok()?),
            )?
        }
        Some(_) => return None,
    };
    chrono::NaiveTime::from_hms_nano_opt(hour, minute, second, nanos)
}

fn parse_offset_time(text: &str) -> Result<(chrono::NaiveTime, i32)> {
    if let Ok(time) = parse_local_time(text) {
        return Ok((time, 0));
    }
    if let Some(local) = text.strip_suffix('Z').or_else(|| text.strip_suffix('z')) {
        return Ok((parse_local_time(local)?, 0));
    }
    let offset_start = text.rfind(['+', '-']).ok_or_else(|| {
        Error::new(
            ErrorCode::QueryType,
            "time requires an ISO time with an optional offset",
        )
    })?;
    let local = text
        .get(..offset_start)
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "time local component is invalid"))?;
    let offset = text
        .get(offset_start..)
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "time offset is invalid"))?;
    Ok((
        parse_local_time(local)?,
        parse_compact_or_colon_offset(offset)?,
    ))
}

fn local_time_nanos(time: chrono::NaiveTime) -> Result<i64> {
    i64::from(time.num_seconds_from_midnight())
        .checked_mul(1_000_000_000)
        .and_then(|seconds| seconds.checked_add(i64::from(time.nanosecond())))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "local time overflows"))
}

fn timestamp_nanos(value: &ResultValue) -> Result<i64> {
    match value {
        ResultValue::Scalar(ScalarValue::Integer(value)) => Ok(*value),
        ResultValue::Scalar(
            ScalarValue::ZonedDateTime { seconds, nanos, .. }
            | ScalarValue::LocalDateTime { seconds, nanos },
        ) => seconds
            .checked_mul(1_000_000_000)
            .and_then(|value| value.checked_add(i64::from(*nanos)))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "timestamp overflow")),
        _ => Err(Error::new(
            ErrorCode::QueryType,
            "temporal instant is required",
        )),
    }
}

fn duration_nanos(value: &ResultValue) -> Result<i64> {
    match value {
        ResultValue::Scalar(ScalarValue::Duration {
            months: 0,
            days,
            seconds,
            nanos,
        }) => days
            .checked_mul(86_400)
            .and_then(|value| value.checked_add(*seconds))
            .and_then(|value| value.checked_mul(1_000_000_000))
            .and_then(|value| value.checked_add(i64::from(*nanos)))
            .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration overflow")),
        ResultValue::Scalar(ScalarValue::Integer(value)) => Ok(*value),
        _ => Err(Error::new(
            ErrorCode::TemporalRange,
            "fixed WINDOW requires an elapsed duration",
        )),
    }
}

pub fn parse_duration(input: &str) -> Result<ScalarValue> {
    let (sign, body) = input
        .strip_prefix("-P")
        .map(|value| (-1_i128, value))
        .or_else(|| input.strip_prefix("+P").map(|value| (1_i128, value)))
        .or_else(|| input.strip_prefix('P').map(|value| (1_i128, value)))
        .ok_or_else(|| {
            Error::new(
                ErrorCode::QueryType,
                "duration must use ISO-8601 P notation",
            )
        })?;
    if body.is_empty() {
        return Err(Error::new(
            ErrorCode::QueryType,
            "duration must contain at least one component",
        ));
    }
    if body.contains(':') {
        return parse_extended_duration(body, sign);
    }
    let mut months = 0_i128;
    let mut days = 0_i128;
    let mut clock_nanos = 0_i128;
    let mut number = String::new();
    let mut time = false;
    let mut seen_time_separator = false;
    let mut seen_components = BTreeSet::new();
    for character in body.chars() {
        if character == 'T' {
            if !number.is_empty() || seen_time_separator {
                return Err(Error::new(ErrorCode::QueryType, "invalid duration"));
            }
            time = true;
            seen_time_separator = true;
            continue;
        }
        if character.is_ascii_digit()
            || character == '.'
            || ((character == '+' || character == '-') && number.is_empty())
        {
            number.push(character);
            continue;
        }
        if number.is_empty() {
            return Err(Error::new(
                ErrorCode::QueryType,
                "invalid duration component",
            ));
        }
        if !seen_components.insert((time, character)) {
            return Err(Error::new(
                ErrorCode::QueryType,
                "duration repeats a component",
            ));
        }
        let component = std::mem::take(&mut number);
        let component = parse_duration_decimal(&component)?;
        match (character, time) {
            ('Y', false) => {
                months = months
                    .checked_add(component.checked_mul(12).ok_or_else(|| {
                        Error::new(ErrorCode::TemporalRange, "duration years overflow")
                    })?)
                    .ok_or_else(|| {
                        Error::new(ErrorCode::TemporalRange, "duration months overflow")
                    })?;
            }
            ('M', false) => {
                months = months.checked_add(component).ok_or_else(|| {
                    Error::new(ErrorCode::TemporalRange, "duration months overflow")
                })?;
            }
            ('W', false) => {
                days = days
                    .checked_add(component.checked_mul(7).ok_or_else(|| {
                        Error::new(ErrorCode::TemporalRange, "duration weeks overflow")
                    })?)
                    .ok_or_else(|| {
                        Error::new(ErrorCode::TemporalRange, "duration days overflow")
                    })?;
            }
            ('D', false) => {
                days = days.checked_add(component).ok_or_else(|| {
                    Error::new(ErrorCode::TemporalRange, "duration days overflow")
                })?;
            }
            ('H', true) => {
                clock_nanos = checked_duration_clock_nanos(clock_nanos, component, 3_600)?;
            }
            ('M', true) => {
                clock_nanos = checked_duration_clock_nanos(clock_nanos, component, 60)?;
            }
            ('S', true) => {
                clock_nanos = clock_nanos.checked_add(component).ok_or_else(|| {
                    Error::new(ErrorCode::TemporalRange, "duration seconds overflow")
                })?;
            }
            _ => {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "unsupported duration component",
                ));
            }
        }
    }
    if !number.is_empty()
        || seen_components.is_empty()
        || (time && number.is_empty() && seen_components.iter().all(|(is_time, _)| !is_time))
    {
        return Err(Error::new(
            ErrorCode::QueryType,
            "duration component is missing a unit or time component",
        ));
    }
    let months = months
        .checked_mul(sign)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration months overflow"))?;
    let days = days
        .checked_mul(sign)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration days overflow"))?;
    let clock_nanos = clock_nanos
        .checked_mul(sign)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))?;
    let whole_months = months / DURATION_DECIMAL_SCALE;
    let fractional_months = months % DURATION_DECIMAL_SCALE;
    let calendar_nanos = fractional_months
        .checked_mul(DURATION_AVERAGE_SECONDS_PER_MONTH_INTEGER)
        .and_then(|value| {
            days.checked_mul(DURATION_SECONDS_PER_DAY)
                .and_then(|days| value.checked_add(days))
        })
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration days overflow"))?;
    let whole_days = calendar_nanos / DURATION_NANOS_PER_DAY;
    let remaining_calendar_nanos = calendar_nanos % DURATION_NANOS_PER_DAY;
    let clock_nanos = remaining_calendar_nanos
        .checked_add(clock_nanos)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))?;
    normalized_duration_scalar(whole_months, whole_days, 0, clock_nanos)
}

fn parse_extended_duration(body: &str, sign: i128) -> Result<ScalarValue> {
    let invalid = || Error::new(ErrorCode::QueryType, "invalid extended ISO duration");
    let (date, time) = body.split_once('T').ok_or_else(invalid)?;
    let mut date_parts = date.split('-');
    let mut time_parts = time.split(':');
    let whole = |value: Option<&str>| -> Result<i128> {
        let value = value.ok_or_else(invalid)?;
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(invalid());
        }
        value
            .parse::<i128>()
            .map_err(|_| Error::new(ErrorCode::TemporalRange, "duration component overflow"))
    };
    let years = whole(date_parts.next())?;
    let months = whole(date_parts.next())?;
    let days = whole(date_parts.next())?;
    let hours = whole(time_parts.next())?;
    let minutes = whole(time_parts.next())?;
    let second = time_parts.next().ok_or_else(invalid)?;
    if date_parts.next().is_some()
        || time_parts.next().is_some()
        || second.bytes().any(|byte| byte == b'+' || byte == b'-')
    {
        return Err(invalid());
    }
    let nanos = parse_duration_decimal(second)?;
    let months = years
        .checked_mul(12)
        .and_then(|years| years.checked_add(months))
        .and_then(|value| value.checked_mul(sign))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration months overflow"))?;
    let days = days
        .checked_mul(sign)
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration days overflow"))?;
    let clock_nanos = hours
        .checked_mul(3_600)
        .and_then(|hours| {
            minutes
                .checked_mul(60)
                .and_then(|minutes| hours.checked_add(minutes))
        })
        .and_then(|value| value.checked_mul(DURATION_DECIMAL_SCALE))
        .and_then(|value| value.checked_add(nanos))
        .and_then(|value| value.checked_mul(sign))
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))?;
    normalized_duration_scalar(months, days, 0, clock_nanos)
}

fn parse_duration_decimal(value: &str) -> Result<i128> {
    let (negative, unsigned) = value
        .strip_prefix('-')
        .map(|value| (true, value))
        .or_else(|| value.strip_prefix('+').map(|value| (false, value)))
        .unwrap_or((false, value));
    let (whole, fraction) = unsigned
        .split_once('.')
        .map_or((unsigned, None), |(whole, fraction)| {
            (whole, Some(fraction))
        });
    if whole.is_empty()
        || !whole.bytes().all(|byte| byte.is_ascii_digit())
        || fraction.is_some_and(|fraction| {
            fraction.is_empty()
                || fraction.len() > 9
                || !fraction.bytes().all(|byte| byte.is_ascii_digit())
        })
    {
        return Err(Error::new(
            ErrorCode::QueryType,
            "invalid duration component",
        ));
    }
    let whole = whole.parse::<i128>().map_err(|_| {
        Error::new(
            ErrorCode::TemporalRange,
            "duration component is out of range",
        )
    })?;
    let fractional = fraction.map_or(Ok(0_i128), |fraction| {
        let padding = u32::try_from(9_usize.saturating_sub(fraction.len())).map_err(|_| {
            Error::new(
                ErrorCode::TemporalRange,
                "duration fractional component is invalid",
            )
        })?;
        let fraction = fraction.parse::<i128>().map_err(|_| {
            Error::new(
                ErrorCode::TemporalRange,
                "duration fractional component is invalid",
            )
        })?;
        fraction.checked_mul(10_i128.pow(padding)).ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "duration fractional component is out of range",
            )
        })
    })?;
    let scaled = whole
        .checked_mul(DURATION_DECIMAL_SCALE)
        .and_then(|whole| whole.checked_add(fractional))
        .ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "duration component is out of range",
            )
        })?;
    if negative {
        scaled.checked_neg().ok_or_else(|| {
            Error::new(
                ErrorCode::TemporalRange,
                "duration component is out of range",
            )
        })
    } else {
        Ok(scaled)
    }
}

fn checked_duration_clock_nanos(current: i128, component: i128, seconds: i128) -> Result<i128> {
    current
        .checked_add(
            component
                .checked_mul(seconds)
                .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))?,
        )
        .ok_or_else(|| Error::new(ErrorCode::TemporalRange, "duration seconds overflow"))
}

fn evaluate_non_negative_usize(
    expression: &Expression,
    row: Option<&Row>,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<usize> {
    let empty = Row::new();
    let value = evaluate_state(expression, row.unwrap_or(&empty), state, context)?;
    evaluate_row_count_value(value)
}

fn evaluate_row_count_value(value: ResultValue) -> Result<usize> {
    match value {
        ResultValue::Scalar(ScalarValue::Integer(value)) if value < 0 => Err(Error::new(
            ErrorCode::QuerySyntax,
            "NegativeIntegerArgument: SKIP/LIMIT must be non-negative",
        )),
        ResultValue::Scalar(ScalarValue::Integer(value)) => usize::try_from(value).map_err(|_| {
            Error::new(
                ErrorCode::QueryType,
                "SKIP/LIMIT value exceeds the supported row-count range",
            )
        }),
        _ => Err(Error::new(
            ErrorCode::QuerySyntax,
            "InvalidArgumentType: SKIP/LIMIT requires an INTEGER",
        )),
    }
}

fn number(value: f64) -> ResultValue {
    ResultValue::Scalar(ScalarValue::Float(OrderedFloat(value)))
}
fn boolean(value: bool) -> ResultValue {
    ResultValue::Scalar(ScalarValue::Boolean(value))
}

fn is_aggregate(expression: &Expression) -> bool {
    contains_aggregate(expression)
}

/// Appends the equality key of `binding`, byte for byte what encoding `binding_to_result` would
/// produce, without materializing the labels and properties of live entities: an entity key is
/// its identity alone. Missing or deleted entities, maps, and wrapped values take the
/// materializing path, which also reports the same errors.
fn append_binding_equality(
    output: &mut Vec<u8>,
    binding: &BindingValue,
    graph: &GraphReadView<'_>,
) -> Result<()> {
    match binding {
        BindingValue::Node(dense) => {
            if let Some(node) = graph.node_dense(*dense) {
                append_node_identity(output, node.id().0);
                return Ok(());
            }
        }
        BindingValue::Relationship(dense) => {
            if let Some(edge) = graph.edge_dense(*dense) {
                append_relationship_identity(output, edge.id().0);
                return Ok(());
            }
        }
        BindingValue::Path {
            nodes,
            relationships,
        } => {
            let node_ids = nodes
                .iter()
                .map(|dense| graph.node_dense(*dense).map(|node| node.id().0))
                .collect::<Option<Vec<_>>>();
            let edge_ids = relationships
                .iter()
                .map(|dense| graph.edge_dense(*dense).map(|edge| edge.id().0))
                .collect::<Option<Vec<_>>>();
            if let (Some(node_ids), Some(edge_ids)) = (node_ids, edge_ids) {
                let total = node_ids.len().saturating_add(edge_ids.len());
                append_list_header(output, total);
                for index in 0..total {
                    if index % 2 == 0 {
                        append_node_identity(output, node_ids[index / 2]);
                    } else {
                        append_relationship_identity(output, edge_ids[index / 2]);
                    }
                }
                return Ok(());
            }
        }
        BindingValue::List(values) => {
            append_list_header(output, values.len());
            for value in values {
                append_binding_equality(output, value, graph)?;
            }
            return Ok(());
        }
        BindingValue::Value(value) => {
            append_equality_value(output, value);
            return Ok(());
        }
        BindingValue::Null | BindingValue::Map(_) => {}
    }
    append_equality_value(output, &binding_to_result(binding, graph)?);
    Ok(())
}

fn deduplicate_rows(rows: &mut Vec<Row>, graph: &GraphReadView<'_>) -> Result<()> {
    let mut seen = BTreeSet::new();
    let mut unique = Vec::with_capacity(rows.len());
    for row in rows.drain(..) {
        let mut encoded = Vec::new();
        for (name, binding) in &row {
            encoded.extend_from_slice(&u64::try_from(name.len()).unwrap_or(u64::MAX).to_be_bytes());
            encoded.extend_from_slice(name.as_bytes());
            append_binding_equality(&mut encoded, binding, graph)?;
        }
        if seen.insert(encoded) {
            unique.push(row);
        }
    }
    *rows = unique;
    Ok(())
}

fn state_id_node(graph: &GraphReadView<'_>, dense: u32) -> Result<i64> {
    let id = graph
        .node_dense(dense)
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "node missing"))?
        .id()
        .0;
    i64::try_from(id)
        .map_err(|_| Error::new(ErrorCode::QueryType, "node ID exceeds Cypher INTEGER"))
}
fn state_id_edge(graph: &GraphReadView<'_>, dense: u32) -> Result<i64> {
    let id = graph
        .edge_dense(dense)
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "relationship missing"))?
        .id()
        .0;
    i64::try_from(id).map_err(|_| {
        Error::new(
            ErrorCode::QueryType,
            "relationship ID exceeds Cypher INTEGER",
        )
    })
}

#[cfg(test)]
mod temporal_duration_cpu_tests {
    use super::*;

    #[test]
    fn temporal_iso_date_forms_validate_calendar_week_and_ordinal_boundaries() -> Result<()> {
        let expected = date_value("2015-07-21")?;
        for text in ["20150721", "2015-W30-2", "2015W302", "2015-202", "2015202"] {
            assert_eq!(date_value(text)?, expected, "{text}");
        }
        for (text, expected) in [
            ("2015-07", "2015-07-01"),
            ("201507", "2015-07-01"),
            ("2015-W30", "2015-07-20"),
            ("2015W30", "2015-07-20"),
            ("2015", "2015-01-01"),
            ("2015-W01-1", "2014-12-29"),
            ("2016-366", "2016-12-31"),
        ] {
            assert_eq!(date_value(text)?, date_value(expected)?, "{text}");
        }
        for text in [
            "2015-366",
            "2015-W53-8",
            "2014-W53-1",
            "2015W001",
            "2015-00",
            "2015-13",
            "20150229",
            "2015-000",
            "2015abc",
            "é2015",
        ] {
            assert!(date_value(text).is_err(), "accepted invalid date {text}");
        }
        assert_eq!(
            date_value("+100000000-01-01")?,
            date_value("100000000-01-01")?
        );
        Ok(())
    }

    #[test]
    fn temporal_fixed_offsets_preserve_seconds_and_reject_invalid_components() -> Result<()> {
        for (text, expected) in [
            ("+02", 7_200),
            ("-0205", -7_500),
            ("+02:05:59", 7_559),
            ("-020507", -7_507),
            ("+18:00", 64_800),
        ] {
            assert_eq!(parse_fixed_timezone_seconds(text)?, expected);
        }
        for text in [
            "+18:00:01",
            "+19",
            "+02:60",
            "+02:05:60",
            "+02:05:59junk",
            "+2",
            "+020",
            "+é2",
            "Europe/London",
        ] {
            assert!(
                parse_fixed_timezone_seconds(text).is_err(),
                "accepted offset {text}"
            );
        }
        let value = zoned_datetime_value("1984-10-11T12:34:56+02:05:59")?;
        let ResultValue::Scalar(ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        }) = value
        else {
            return Err(Error::internal("expected zoned datetime"));
        };
        assert_eq!(timezone.as_ref(), "+02:05:59");
        assert_eq!(timezone_offset_at(seconds, nanos, &timezone)?, 7_559);
        assert_eq!(
            format_zoned_datetime(seconds, nanos, &timezone)?,
            "1984-10-11T12:34:56+02:05:59"
        );
        assert_eq!(
            zoned_datetime_local(seconds, nanos, &timezone)?,
            local_datetime_from_stored(parse_iso_local_datetime("1984-10-11T12:34:56")?.0, 0)?
        );
        Ok(())
    }

    #[test]
    fn temporal_named_timezones_resolve_history_and_validate_declared_offsets() -> Result<()> {
        let (seconds, nanos, timezone) =
            parse_iso_zoned_datetime("1818-07-21T21:40:32.142[Europe/Stockholm]")?;
        assert_eq!(
            format_zoned_datetime(seconds, nanos, &timezone)?,
            "1818-07-21T21:40:32.142+00:53:28[Europe/Stockholm]"
        );
        assert_eq!(
            zoned_datetime_value("1818-07-21T21:40:32.142[Europe/Stockholm]")?,
            zoned_datetime_value("1818-07-21T21:40:32.142+00:53:28[Europe/Stockholm]")?
        );
        assert_eq!(
            zoned_datetime_value("2015-07-21T21:40:32.142[Europe/London]")?,
            zoned_datetime_value("2015-07-21T21:40:32.142+01[Europe/London]")?
        );
        assert!(zoned_datetime_value("2015-07-21T21:40:32+02[Europe/London]").is_err());
        assert!(zoned_datetime_value("2024-03-10T02:30:00[America/New_York]").is_err());
        assert!(zoned_datetime_value("2024-11-03T01:30:00[America/New_York]").is_err());
        assert_ne!(
            zoned_datetime_value("2024-11-03T01:30:00-04[America/New_York]")?,
            zoned_datetime_value("2024-11-03T01:30:00-05[America/New_York]")?
        );
        Ok(())
    }

    #[test]
    fn temporal_extended_duration_preserves_large_components_and_signed_nanos() -> Result<()> {
        let value = parse_duration("P2012-02-02T14:37:21.545")?;
        assert_eq!(
            value,
            ScalarValue::Duration {
                months: 24_146,
                days: 2,
                seconds: 52_641,
                nanos: 545_000_000
            }
        );
        let negative = parse_duration("-P2012-02-02T14:37:21.545")?;
        assert_eq!(
            negative,
            ScalarValue::Duration {
                months: -24_146,
                days: -2,
                seconds: -52_642,
                nanos: 455_000_000
            }
        );
        let ScalarValue::Duration { seconds, nanos, .. } = negative else {
            return Err(Error::internal("negative duration changed its value type"));
        };
        assert_eq!(
            i128::from(seconds) * 1_000_000_000 + i128::from(nanos),
            -52_641_i128 * 1_000_000_000 - 545_000_000,
            "normalization must preserve the signed elapsed nanoseconds"
        );
        assert_eq!(
            parse_duration("P0000-00-00T00:00:00.000000001")?,
            ScalarValue::Duration {
                months: 0,
                days: 0,
                seconds: 0,
                nanos: 1
            }
        );
        for text in [
            "P2012-02T14:37:21",
            "P2012-02-02T14:37",
            "P2012-02-02T14:37:21:00",
            "P2012-02-02T14:37:-21",
            "P2012-02-02T14:37:21.1234567890",
        ] {
            assert!(parse_duration(text).is_err(), "accepted duration {text}");
        }
        Ok(())
    }

    fn date_value(text: &str) -> Result<ResultValue> {
        let days = parse_iso_civil_date(text)?.epoch_day()?;
        Ok(ResultValue::Scalar(ScalarValue::Date(days)))
    }

    fn local_datetime_value(text: &str) -> Result<ResultValue> {
        let (seconds, nanos) = parse_iso_local_datetime(text)?;
        Ok(ResultValue::Scalar(ScalarValue::LocalDateTime {
            seconds,
            nanos,
        }))
    }

    fn zoned_datetime_value(text: &str) -> Result<ResultValue> {
        let (seconds, nanos, timezone) = parse_iso_zoned_datetime(text)?;
        Ok(ResultValue::Scalar(ScalarValue::ZonedDateTime {
            seconds,
            nanos,
            timezone,
        }))
    }

    fn local_time_value(text: &str) -> Result<ResultValue> {
        Ok(ResultValue::Scalar(ScalarValue::LocalTime(
            local_time_nanos(parse_local_time(text)?)?,
        )))
    }

    fn expected_duration(months: i64, days: i64, seconds: i64, nanos: i32) -> ResultValue {
        ResultValue::Scalar(ScalarValue::Duration {
            months,
            days,
            seconds,
            nanos,
        })
    }

    #[test]
    fn temporal_duration_units_use_complete_calendar_and_elapsed_time() -> Result<()> {
        let start = date_value("1984-10-11")?;
        let end = date_value("2015-06-24")?;
        assert_eq!(
            temporal_duration_function("duration.between", &[start.clone(), end.clone()])?,
            expected_duration(368, 13, 0, 0)
        );
        assert_eq!(
            temporal_duration_function("duration.inmonths", &[start.clone(), end.clone()])?,
            expected_duration(368, 0, 0, 0)
        );
        assert_eq!(
            temporal_duration_function("duration.indays", &[start.clone(), end.clone()])?,
            expected_duration(0, 11_213, 0, 0)
        );
        assert_eq!(
            temporal_duration_function("duration.inseconds", &[start, end])?,
            expected_duration(0, 0, 968_803_200, 0)
        );
        Ok(())
    }

    #[test]
    fn temporal_duration_boundaries_and_subseconds_are_canonical() -> Result<()> {
        let forward = temporal_duration_function(
            "duration.between",
            &[
                local_datetime_value("2018-01-01T10:00:00.2")?,
                local_datetime_value("2018-01-02T10:00:00.1")?,
            ],
        )?;
        let reverse = temporal_duration_function(
            "duration.between",
            &[
                local_datetime_value("2018-01-02T10:00:00.1")?,
                local_datetime_value("2018-01-01T10:00:00.2")?,
            ],
        )?;
        let negative_fraction = temporal_duration_function(
            "duration.inseconds",
            &[
                local_time_value("12:34:54.7")?,
                local_time_value("12:34:54.3")?,
            ],
        )?;
        assert_eq!(forward, expected_duration(0, 0, 86_399, 900_000_000));
        assert_eq!(reverse, expected_duration(0, 0, -86_400, 100_000_000));
        assert_eq!(negative_fraction, expected_duration(0, 0, -1, 600_000_000));
        Ok(())
    }

    #[test]
    fn temporal_duration_named_zones_follow_elapsed_dst_time() -> Result<()> {
        let bracketed = temporal_duration_function(
            "duration.between",
            &[
                zoned_datetime_value("2017-10-28T23:00+02:00[Europe/Stockholm]")?,
                zoned_datetime_value("2017-10-29T04:00+01:00[Europe/Stockholm]")?,
            ],
        )?;
        let start = temporal_constructor_from_map(
            "datetime",
            &BTreeMap::from([
                (
                    "year".to_owned(),
                    ResultValue::Scalar(ScalarValue::Integer(2017)),
                ),
                (
                    "month".to_owned(),
                    ResultValue::Scalar(ScalarValue::Integer(10)),
                ),
                (
                    "day".to_owned(),
                    ResultValue::Scalar(ScalarValue::Integer(29)),
                ),
                (
                    "timezone".to_owned(),
                    ResultValue::Scalar(ScalarValue::String(Arc::from("Europe/Stockholm"))),
                ),
            ]),
        )?;
        let end = local_datetime_value("2017-10-29T04:00")?;
        let mixed = temporal_duration_function("duration.inseconds", &[start, end])?;
        assert_eq!(bracketed, expected_duration(0, 0, 21_600, 0));
        assert_eq!(mixed, expected_duration(0, 0, 18_000, 0));
        Ok(())
    }

    #[test]
    fn temporal_duration_wide_local_datetimes_and_nulls_are_supported() -> Result<()> {
        let wide = temporal_duration_function(
            "duration.inseconds",
            &[
                local_datetime_value("-999999999-01-01")?,
                local_datetime_value("+999999999-12-31T23:59:59")?,
            ],
        )?;
        assert_eq!(wide, expected_duration(0, 0, 63_113_903_968_377_599, 0));
        let null = ResultValue::Scalar(ScalarValue::Null);
        assert_eq!(
            temporal_duration_function(
                "duration.inmonths",
                &[null.clone(), date_value("2015-06-24")?],
            )?,
            null
        );
        Ok(())
    }
}
