//! Breadth-first evaluation of shortest-path selectors on the host path.
//!
//! `shortestPath`, `allShortestPaths`, and the `ANY` / `ANY SHORTEST` / `ALL SHORTEST` selectors
//! keep, for every (start, end) pair, the minimum paths under `path_order`: fewest relationships,
//! then the smallest node-id sequence, then the smallest relationship-id sequence. Enumerating
//! every trail first and selecting afterwards is exponential on any cyclic graph. For a single
//! variable-length step with a minimum of at most one hop, a shortest path never repeats a node or
//! a relationship, so a breadth-first search over the same filtered adjacency finds exactly the
//! paths enumeration would keep:
//!
//! * the BFS layers give every node's shortest distance and all of its shortest predecessors;
//! * ranking each layer by (rank of the best parent, node id) yields the lexicographically
//!   smallest node sequence to every node, and the smallest relationship id per step breaks the
//!   remaining tie;
//! * a path that returns to its start (minimum one hop) is one first relationship followed by a
//!   shortest path back that does not reuse it.
//!
//! Every relationship and node the search reaches is recorded as a transaction dependency, the
//! same reachable region exhaustive enumeration records, so conflict detection is unchanged.

use super::*;
use std::collections::HashMap;

/// Whether `pattern` can be answered by breadth-first search with results identical to
/// enumeration followed by `select_paths`.
pub(super) fn eligible(
    pattern: &Pattern,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> bool {
    let [step] = pattern.steps.as_slice() else {
        return false;
    };
    if !matches!(
        pattern.selector,
        PathSelector::Any | PathSelector::AnyShortest | PathSelector::AllShortest
    ) || !step.relationship.variable_length
        || step.relationship.min_hops.unwrap_or(1) > 1
        || current_backend(state, context).is_some()
        || enumeration_forced()
    {
        return false;
    }
    // The end-node check must depend only on the end node (and the incoming row), so it can be
    // decided before choosing among that node's shortest paths.
    let path_bound = [
        step.relationship.variable.as_deref(),
        pattern.variable.as_deref(),
    ];
    !step.node.properties.iter().any(|(_, expression)| {
        let variables = crate::optimizer::expression_variables(expression);
        path_bound
            .iter()
            .flatten()
            .any(|name| variables.contains(*name))
    })
}

/// Whether this row leaves the relationship variable unbound. A bound variable would make the
/// result depend on which path is chosen, so such rows use enumeration.
pub(super) fn relationship_unbound(pattern: &Pattern, row: &Row) -> bool {
    pattern
        .steps
        .first()
        .and_then(|step| step.relationship.variable.as_ref())
        .is_none_or(|variable| row.get(variable).is_none())
}

#[cfg(test)]
thread_local! {
    /// Test-only switch that forces enumeration, so results can be compared path for path.
    pub(super) static FORCE_ENUMERATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn enumeration_forced() -> bool {
    #[cfg(test)]
    {
        FORCE_ENUMERATION.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Shortest-distance layers and predecessors from one source.
struct Search {
    /// Node dense id to its distance from the source.
    distance: HashMap<u32, usize>,
    /// Node dense id to every (relationship dense id, predecessor dense id) on a shortest path.
    predecessors: HashMap<u32, Vec<(u32, u32)>>,
    /// Nodes by distance; `layers[0]` is the source.
    layers: Vec<Vec<u32>>,
}

/// Inputs shared by every search for one pattern step and input row.
struct StepFilter<'a> {
    step: &'a PatternStep,
    types: &'a [RelationshipTypeId],
    row: &'a Row,
}

impl StepFilter<'_> {
    /// Relationships leaving `node` that the step admits, as (relationship, neighbor) pairs.
    /// Records the same node and relationship dependencies enumeration records when it expands
    /// these relationships.
    fn neighbors(
        &self,
        node: u32,
        forbidden: &BTreeSet<u32>,
        state: &mut ExecutionState<'_>,
        context: &ExecutionContext<'_>,
    ) -> Result<Vec<(u32, u32)>> {
        let mut admitted = Vec::new();
        for (edge_dense, node_dense) in expand_relationship(node, self.step, state, context)? {
            let (edge_type, edge_id, node_id) = {
                let (Some(edge), Some(neighbor)) = (
                    state.graph.edge_dense(edge_dense),
                    state.graph.node_dense(node_dense),
                ) else {
                    continue;
                };
                (edge.relationship_type(), edge.id(), neighbor.id())
            };
            if !self.types.is_empty() && !self.types.contains(&edge_type) {
                continue;
            }
            if forbidden.contains(&edge_dense) {
                continue;
            }
            if !relationship_properties_match(edge_dense, self.step, self.row, state, context)? {
                continue;
            }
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
            admitted.push((edge_dense, node_dense));
        }
        Ok(admitted)
    }

    /// Breadth-first search from `source` up to `maximum` hops, never using `forbidden`.
    fn search(
        &self,
        source: u32,
        maximum: usize,
        forbidden: &BTreeSet<u32>,
        state: &mut ExecutionState<'_>,
        context: &ExecutionContext<'_>,
    ) -> Result<Search> {
        let mut distance = HashMap::from([(source, 0_usize)]);
        let mut predecessors: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        let mut layers = vec![vec![source]];
        while layers.len() <= maximum {
            let depth = layers.len();
            let mut next = Vec::new();
            for &node in layers.last().map_or(&[][..], Vec::as_slice) {
                check_execution(context)?;
                for (edge, neighbor) in self.neighbors(node, forbidden, state, context)? {
                    match distance.get(&neighbor) {
                        None => {
                            distance.insert(neighbor, depth);
                            predecessors.insert(neighbor, vec![(edge, node)]);
                            next.push(neighbor);
                        }
                        Some(&known) if known == depth => {
                            if let Some(entries) = predecessors.get_mut(&neighbor) {
                                entries.push((edge, node));
                            }
                        }
                        Some(_) => {}
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            layers.push(next);
        }
        Ok(Search {
            distance,
            predecessors,
            layers,
        })
    }
}

fn node_id(state: &ExecutionState<'_>, dense: u32) -> u64 {
    state
        .graph
        .node_dense(dense)
        .map_or(u64::MAX, |node| node.id().0)
}

fn edge_id(state: &ExecutionState<'_>, dense: u32) -> u64 {
    state
        .graph
        .edge_dense(dense)
        .map_or(u64::MAX, |edge| edge.id().0)
}

impl Search {
    /// For every reached node, its parent on the lexicographically smallest shortest path and the
    /// relationship used to reach it.
    fn smallest_tree(&self, state: &ExecutionState<'_>) -> HashMap<u32, (u32, u32)> {
        let mut rank: HashMap<u32, usize> = HashMap::new();
        let mut parent: HashMap<u32, (u32, u32)> = HashMap::new();
        if let Some(source) = self.layers.first().and_then(|layer| layer.first()) {
            rank.insert(*source, 0);
        }
        for layer in self.layers.iter().skip(1) {
            let mut ranked = Vec::with_capacity(layer.len());
            for &node in layer {
                // The best parent has the smallest rank; among parallel relationships from it,
                // the smallest relationship id.
                let best = self
                    .predecessors
                    .get(&node)
                    .into_iter()
                    .flatten()
                    .filter_map(|&(edge, from)| {
                        rank.get(&from)
                            .map(|from_rank| (*from_rank, edge_id(state, edge), edge, from))
                    })
                    .min();
                if let Some((from_rank, _, edge, from)) = best {
                    parent.insert(node, (from, edge));
                    ranked.push((from_rank, node_id(state, node), node));
                }
            }
            ranked.sort_unstable();
            for (position, (_, _, node)) in ranked.into_iter().enumerate() {
                rank.insert(node, position);
            }
        }
        parent
    }

    /// The path from the source to `target` along `tree`, as (nodes, relationships).
    fn tree_path(
        tree: &HashMap<u32, (u32, u32)>,
        source: u32,
        target: u32,
    ) -> (Vec<u32>, Vec<u32>) {
        let mut nodes = vec![target];
        let mut relationships = Vec::new();
        let mut current = target;
        while current != source {
            let Some(&(from, edge)) = tree.get(&current) else {
                break;
            };
            relationships.push(edge);
            nodes.push(from);
            current = from;
        }
        nodes.reverse();
        relationships.reverse();
        (nodes, relationships)
    }

    /// Every shortest path from the source to `target`, as (nodes, relationships).
    fn all_paths(
        &self,
        source: u32,
        target: u32,
        context: &ExecutionContext<'_>,
    ) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        let mut paths = Vec::new();
        let mut nodes = vec![target];
        let mut relationships = Vec::new();
        self.collect_paths(
            source,
            target,
            &mut nodes,
            &mut relationships,
            &mut paths,
            context,
        )?;
        Ok(paths)
    }

    fn collect_paths(
        &self,
        source: u32,
        current: u32,
        nodes: &mut Vec<u32>,
        relationships: &mut Vec<u32>,
        paths: &mut Vec<(Vec<u32>, Vec<u32>)>,
        context: &ExecutionContext<'_>,
    ) -> Result<()> {
        check_execution(context)?;
        if current == source {
            let mut forward_nodes = nodes.clone();
            forward_nodes.reverse();
            let mut forward_relationships = relationships.clone();
            forward_relationships.reverse();
            paths.push((forward_nodes, forward_relationships));
            return Ok(());
        }
        for &(edge, from) in self.predecessors.get(&current).into_iter().flatten() {
            nodes.push(from);
            relationships.push(edge);
            stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || {
                self.collect_paths(source, from, nodes, relationships, paths, context)
            })?;
            nodes.pop();
            relationships.pop();
        }
        Ok(())
    }
}

/// Matches one start candidate of a breadth-first eligible pattern, pushing the paths that
/// `select_paths` keeps for each (start, end) pair. Final ordering is left to `select_paths`.
#[allow(clippy::too_many_arguments)]
pub(super) fn match_start(
    start: u32,
    pattern: &Pattern,
    candidate: &Row,
    inherited_relationships: &BTreeSet<u32>,
    output: &mut Vec<MatchedPath>,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    let [step] = pattern.steps.as_slice() else {
        return Err(Error::internal(
            "breadth-first shortest path needs one step",
        ));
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
    if maximum < minimum {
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
    let filter = StepFilter {
        step,
        types: &types,
        row: candidate,
    };
    // Relationships matched by earlier patterns of the same MATCH may not be reused by a trail.
    let forbidden = if pattern.mode == PathMode::DifferentRelationships {
        inherited_relationships.clone()
    } else {
        BTreeSet::new()
    };
    let search = filter.search(start, maximum, &forbidden, state, context)?;
    let all = pattern.selector == PathSelector::AllShortest;
    let tree = (!all).then(|| search.smallest_tree(state));

    let mut ends = search
        .distance
        .iter()
        .filter(|(node, distance)| **node != start && **distance >= minimum.max(1))
        .map(|(node, _)| *node)
        .collect::<Vec<_>>();
    ends.sort_unstable();
    for end in ends {
        check_execution(context)?;
        if !end_matches(end, step, candidate, state, context)? {
            continue;
        }
        let paths = match &tree {
            Some(tree) => vec![Search::tree_path(tree, start, end)],
            None => search.all_paths(start, end, context)?,
        };
        for (nodes, relationships) in paths {
            output.push(matched(candidate, step, end, nodes, relationships));
        }
    }

    // The start itself as an end: the empty path when zero hops are allowed, otherwise the
    // shortest paths that leave and return.
    if minimum == 0 {
        if end_matches(start, step, candidate, state, context)? {
            output.push(matched(candidate, step, start, vec![start], Vec::new()));
        }
        return Ok(());
    }
    if pattern.mode == PathMode::Acyclic || maximum == 0 {
        // An acyclic path cannot revisit its start.
        return Ok(());
    }
    if !end_matches(start, step, candidate, state, context)? {
        return Ok(());
    }
    let mut cycles: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut shortest = usize::MAX;
    for (first, neighbor) in filter.neighbors(start, &forbidden, state, context)? {
        let mut excluded = forbidden.clone();
        if pattern.mode == PathMode::DifferentRelationships {
            excluded.insert(first);
        }
        let candidates: Vec<(Vec<u32>, Vec<u32>)> = if neighbor == start {
            // A self-loop is a complete one-hop cycle.
            vec![(vec![start], Vec::new())]
        } else {
            let back = filter.search(neighbor, maximum - 1, &excluded, state, context)?;
            let Some(&length) = back.distance.get(&start) else {
                continue;
            };
            if length + 1 > maximum {
                continue;
            }
            if all {
                back.all_paths(neighbor, start, context)?
            } else {
                let tree = back.smallest_tree(state);
                vec![Search::tree_path(&tree, neighbor, start)]
            }
        };
        for (tail_nodes, tail_relationships) in candidates {
            let length = tail_relationships.len() + 1;
            if length > shortest {
                continue;
            }
            if length < shortest {
                shortest = length;
                cycles.clear();
            }
            let mut nodes = vec![start];
            nodes.extend(tail_nodes);
            let mut relationships = vec![first];
            relationships.extend(tail_relationships);
            cycles.push((nodes, relationships));
        }
    }
    for (nodes, relationships) in cycles {
        output.push(matched(candidate, step, start, nodes, relationships));
    }
    Ok(())
}

/// Whether `end` is compatible with the row's existing binding for the end variable and matches
/// the step's node pattern. Records the end node dependency enumeration records on a match.
fn end_matches(
    end: u32,
    step: &PatternStep,
    candidate: &Row,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<bool> {
    let mut probe = candidate.clone();
    if let Some(variable) = &step.node.variable {
        let binding = BindingValue::Node(end);
        if !binding_compatible(probe.get(variable), binding.clone()) {
            return Ok(false);
        }
        probe.insert(variable.clone(), binding);
    }
    if !node_matches(end, &step.node, &probe, state, context)? {
        return Ok(false);
    }
    if let Some(node) = state.graph.node_dense(end)
        && let Some(base) = context.graph.node(node.id())
    {
        state
            .dependencies
            .entities
            .insert(EntityDependency::Node(node.id()), base.revision());
    }
    Ok(true)
}

/// A matched path whose row binds the relationship list and then the end node, in the order
/// enumeration binds them.
fn matched(
    candidate: &Row,
    step: &PatternStep,
    end: u32,
    nodes: Vec<u32>,
    relationships: Vec<u32>,
) -> MatchedPath {
    let mut row = candidate.clone();
    if let Some(variable) = &step.relationship.variable {
        row.insert(
            variable.clone(),
            BindingValue::List(
                relationships
                    .iter()
                    .copied()
                    .map(BindingValue::Relationship)
                    .collect(),
            ),
        );
    }
    if let Some(variable) = &step.node.variable {
        row.insert(variable.clone(), BindingValue::Node(end));
    }
    MatchedPath {
        row,
        nodes,
        relationships,
    }
}
